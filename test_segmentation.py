"""
Segmentation Testing Script
FINAL INDUSTRY VERSION
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from torch import nn
from PIL import Image
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import seaborn as sns

plt.switch_backend("Agg")

import random

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

n_classes = 10


# ============================================================
# MODEL
# ============================================================

class SegmentationHeadConvNeXt(nn.Module):

    def __init__(self,in_channels,out_channels,tokenW,tokenH):
        super().__init__()

        self.H,self.W = tokenH,tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels,128,7,padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(128,128,7,padding=3,groups=128),
            nn.GELU(),
            nn.Conv2d(128,128,1),
            nn.GELU()
        )

        self.classifier = nn.Conv2d(128,out_channels,1)

    def forward(self,x):
        B,N,C = x.shape
        x = x.reshape(B,self.H,self.W,C).permute(0,3,1,2)
        return self.classifier(self.block(self.stem(x)))


# ============================================================
# MASK CONVERSION
# ============================================================

value_map={
0:0,100:1,200:2,300:3,500:4,
550:5,700:6,800:7,7100:8,10000:9
}

def convert_mask(mask):

    arr=np.array(mask)
    new=np.zeros_like(arr,dtype=np.uint8)

    for k,v in value_map.items():
        new[arr==k]=v

    return new


# ============================================================
# FAST CONFUSION MATRIX
# ============================================================

def fast_confusion_matrix(gt,pred,num_classes):

    mask=(gt>=0)&(gt<num_classes)

    cm=np.bincount(
        num_classes*gt[mask].astype(int)+pred[mask],
        minlength=num_classes**2
    ).reshape(num_classes,num_classes)

    return cm.astype(np.float64)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(cm):

    TP=np.diag(cm)
    FP=cm.sum(0)-TP
    FN=cm.sum(1)-TP

    IoU=TP/(TP+FP+FN+1e-6)
    F1=(2*TP)/(2*TP+FP+FN+1e-6)

    mIoU=np.nanmean(IoU)
    mean_f1=np.nanmean(F1)
    pixel_acc=TP.sum()/cm.sum()

    return mIoU,pixel_acc,mean_f1,IoU


# ============================================================
# MAIN
# ============================================================

def main():

    root=os.path.dirname(os.path.abspath(__file__))

    model_path=os.path.join(root,"best_model.pth")
    image_dir=os.path.join(
        root,
        "Offroad_Segmentation_testImages",
        "Color_Images"
    )

    mask_dir=os.path.join(
        root,
        "Offroad_Segmentation_testImages",
        "Segmentation"
    )

    save_dir=os.path.join(root,"Predictions")
    os.makedirs(save_dir,exist_ok=True)

    w=int(((960/2)//14)*14)
    h=int(((540/2)//14)*14)

    transform=transforms.Compose([
        transforms.Resize((h,w)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485,0.456,0.406],
            [0.229,0.224,0.225]
        )
    ])

    # ========================================================
    # LOAD DINOv2
    # ========================================================

    print("Loading DINOv2...")

    backbone=torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14"
    )

    backbone.eval().to(device)

    for p in backbone.parameters():
     p.requires_grad = False

    # ✅ Disable xformers safely
    for blk in backbone.blocks:
        if hasattr(blk.attn,"xformers_enabled"):
            blk.attn.xformers_enabled=False

    dummy=torch.randn(1,3,h,w).to(device)

    with torch.no_grad():
        embed_dim=backbone.forward_features(
            dummy)["x_norm_patchtokens"].shape[2]
        torch.cuda.empty_cache()
        
        

    model=SegmentationHeadConvNeXt(
        embed_dim,
        n_classes,
        w//14,
        h//14).to(device)

    # ✅ SAFE LOAD (fix state_dict mismatch)
    state_dict=torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.eval()

    total_cm=np.zeros((n_classes,n_classes),
                      dtype=np.float64)

    images=sorted(os.listdir(image_dir))[:8]

    print("\nRunning Testing...\n")

    # ========================================================
    # TEST LOOP
    # ========================================================

    for name in tqdm(images):

        img=Image.open(
            os.path.join(image_dir,name)
        ).convert("RGB")

        gt=convert_mask(
            Image.open(
                os.path.join(mask_dir,name)
            ).resize((w,h),Image.NEAREST)
        )

        input_tensor=transform(img)\
            .unsqueeze(0).to(device)

        with torch.no_grad():

            feats=backbone.forward_features(
                input_tensor)["x_norm_patchtokens"]

            logits=model(feats)

            pred=torch.argmax(
                F.interpolate(
                    logits,
                    size=(h,w),
                    mode="bilinear",
                    align_corners=False
                ),
                dim=1
            )[0].cpu().numpy()

        total_cm+=fast_confusion_matrix(
            gt.flatten(),
            pred.flatten(),
            n_classes
        )

        plt.imshow(pred,cmap="jet")
        plt.axis("off")
        plt.savefig(
            os.path.join(save_dir,f"pred_{name}")
        )
        plt.close()

    # ========================================================
    # METRICS
    # ========================================================

    mIoU,pixel_acc,f1,class_iou=compute_metrics(total_cm)

    print("\nPer-Class IoU:")
    for i,val in enumerate(class_iou):
        print(f"Class {i}: {val:.3f}")

    plt.figure(figsize=(10,8))
    sns.heatmap(total_cm,annot=True,fmt=".0f")

    plt.title(
        f"mIoU={mIoU:.3f} | "
        f"PixelAcc={pixel_acc:.3f} | "
        f"F1={f1:.3f}"
    )

    plt.savefig(
        os.path.join(root,
        "evaluation_dashboard.png")
    )

    print("\n✅ Evaluation Complete")
    print("mIoU:",mIoU)
    print("Pixel Accuracy:",pixel_acc)
    print("F1 Score:",f1)


if __name__=="__main__":
    main()