"""
Segmentation Visualization Script
FINAL VERSION
✅ Uses Offroad_Segmentation_testImages
✅ Auto PNG Detection
✅ Multi Image Prediction
✅ Stable GPU/CPU Output
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from torch import nn
from PIL import Image
import matplotlib.pyplot as plt
import os
import random

plt.switch_backend("Agg")

# ============================================================
# STABLE RESULTS
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

set_seed(42)

# ============================================================
# DEVICE
# ============================================================

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:",device)

# ============================================================
# CLASS MAP
# ============================================================

value_map={
0:0,100:1,200:2,300:3,500:4,
550:5,700:6,800:7,7100:8,10000:9
}

n_classes=len(value_map)

# ============================================================
# MODEL
# ============================================================

class SegmentationHeadConvNeXt(nn.Module):

    def __init__(self,in_channels,out_channels,tokenW,tokenH):
        super().__init__()

        self.H,self.W = tokenH,tokenW

        # ✅ SAME AS TRAINING MODEL
        self.net = nn.Sequential(

            nn.Conv2d(in_channels,128,7,padding=3),
            nn.GELU(),

            nn.Conv2d(128,128,7,padding=3,groups=128),
            nn.GELU(),

            nn.Conv2d(128,128,1),
            nn.GELU(),

            nn.Conv2d(128,out_channels,1)
        )

    def forward(self,x):

        B,N,C=x.shape
        x=x.reshape(B,self.H,self.W,C).permute(0,3,1,2)

        return self.net(x)
# ============================================================
# MAIN
# ============================================================

def main():

    root=os.path.dirname(os.path.abspath(__file__))

    model_path=os.path.join(root,"best_model.pth")

    # ✅ YOUR REAL IMAGE FOLDER
    image_dir=os.path.join(
        root,
        "Offroad_Segmentation_testImages",
        "Color_Images"
    )

    save_dir=os.path.join(root,"Predictions")
    os.makedirs(save_dir,exist_ok=True)

    images=sorted([
        f for f in os.listdir(image_dir)
        if f.endswith(".png")
    ])

    print(f"Found {len(images)} test images")

    # ========================================================
    # SIZE SAME AS TRAINING
    # ========================================================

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
        p.requires_grad=False

    dummy=torch.randn(1,3,h,w).to(device)

    with torch.no_grad():
        embed_dim=backbone.forward_features(
            dummy)["x_norm_patchtokens"].shape[2]

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model=SegmentationHeadConvNeXt(
        embed_dim,
        n_classes,
        w//14,
        h//14
    ).to(device)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    print("\nRunning Predictions...\n")

    # ========================================================
    # MULTI IMAGE INFERENCE
    # ========================================================

    for name in images:

        img_path=os.path.join(image_dir,name)

        img=Image.open(img_path).convert("RGB")
        input_tensor=transform(img).unsqueeze(0).to(device)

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

        plt.figure(figsize=(10,5))

        plt.subplot(1,2,1)
        plt.imshow(img)
        plt.title("Input")
        plt.axis("off")

        plt.subplot(1,2,2)
        plt.imshow(pred,cmap="jet")
        plt.title("Prediction")
        plt.axis("off")

        plt.savefig(
            os.path.join(save_dir,f"pred_{name}"),
            bbox_inches="tight"
        )
        plt.close()

    print("\n✅ All predictions saved in /Predictions")

if __name__=="__main__":
    main()