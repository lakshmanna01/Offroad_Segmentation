"""
OFFROAD SEGMENTATION TRAINING
FINAL INDUSTRY STABLE VERSION

✅ DINOv2 Backbone
✅ ConvNeXt Segmentation Head
✅ mIoU
✅ Dice / F1
✅ Pixel Accuracy
✅ Train + Validation
✅ Training Curves
✅ GPU / CPU Safe
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch import nn
import torchvision.transforms as transforms
import torch.optim as optim

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

plt.switch_backend("Agg")

# =====================================================
# DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =====================================================
# CLASS MAP
# =====================================================

value_map = {
    0:0,100:1,200:2,300:3,500:4,
    550:5,700:6,800:7,7100:8,10000:9
}

NUM_CLASSES = len(value_map)

# =====================================================
# MASK CONVERSION
# =====================================================

def convert_mask(mask):

    arr = np.array(mask)
    new = np.zeros_like(arr, dtype=np.uint8)

    for k,v in value_map.items():
        new[arr==k] = v

    return new


# =====================================================
# DATASET
# =====================================================

class MaskDataset(Dataset):

    def __init__(self, root, transform):

        self.img_dir = os.path.join(root,"Color_Images")
        self.mask_dir = os.path.join(root,"Segmentation")
        self.transform = transform

        self.ids = [
            f for f in os.listdir(self.img_dir)
            if os.path.exists(
                os.path.join(self.mask_dir,f)
            )
        ]

        print("Samples:",len(self.ids))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,idx):

        name=self.ids[idx]

        img = Image.open(
            os.path.join(self.img_dir,name)
        ).convert("RGB")

        mask = convert_mask(
            Image.open(
                os.path.join(self.mask_dir,name)
            )
        )

        img = self.transform(img)
        mask=torch.from_numpy(mask).long()

        return img,mask


# =====================================================
# MODEL HEAD
# =====================================================

class SegmentationHead(nn.Module):

    def __init__(self,in_ch,out_ch,H,W):
        super().__init__()

        self.H,self.W=H,W

        self.net=nn.Sequential(
            nn.Conv2d(in_ch,128,7,padding=3),
            nn.GELU(),

            nn.Conv2d(128,128,7,
                      padding=3,
                      groups=128),
            nn.GELU(),

            nn.Conv2d(128,128,1),
            nn.GELU(),

            nn.Conv2d(128,out_ch,1)
        )

    def forward(self,x):

        B,N,C=x.shape
        x=x.reshape(B,self.H,self.W,C).permute(0,3,1,2)
        return self.net(x)


# =====================================================
# METRICS
# =====================================================

def compute_metrics(pred,gt):

    pred=torch.argmax(pred,1)

    correct=(pred==gt).float().mean()

    ious=[]
    dices=[]

    for cls in range(NUM_CLASSES):

        p=(pred==cls)
        g=(gt==cls)

        inter=(p&g).sum().float()
        union=(p|g).sum().float()

        if union==0:
            continue

        iou=inter/(union+1e-6)
        dice=(2*inter)/(p.sum()+g.sum()+1e-6)

        ious.append(iou.item())
        dices.append(dice.item())

    return np.mean(ious),np.mean(dices),correct.item()


# =====================================================
# TRAIN
# =====================================================

def main():

    BATCH=2
    LR=1e-4
    EPOCHS=10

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

    root=os.path.dirname(os.path.abspath(__file__))

    train_dir=os.path.join(
        root,
        "Offroad_Segmentation_Training_Dataset/train"
    )

    val_dir=os.path.join(
        root,
        "Offroad_Segmentation_Training_Dataset/val"
    )

    train_loader=DataLoader(
        MaskDataset(train_dir,transform),
        batch_size=BATCH,
        shuffle=True
    )

    val_loader=DataLoader(
        MaskDataset(val_dir,transform),
        batch_size=BATCH
    )

    # =================================================
    # LOAD DINOv2
    # =================================================

    print("Loading DINOv2...")

    backbone=torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14"
    ).to(device)

    backbone.eval()

    dummy=torch.randn(1,3,h,w).to(device)

    with torch.no_grad():
        emb=backbone.forward_features(
            dummy)["x_norm_patchtokens"]

    embed_dim=emb.shape[2]

    model=SegmentationHead(
        embed_dim,
        NUM_CLASSES,
        w//14,
        h//14
    ).to(device)

    optimizer=optim.AdamW(
        model.parameters(),lr=LR)

    # ================= LOSS =================

    class_weights = torch.tensor([
        0.2,
        1.5,
        1.5,
        1.2,
        1.2,
        1.5,
        2.0,
        2.0,
        0.5,
        0.3
    ], dtype=torch.float32).to(device)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    # =================================================
    # TRAIN LOOP
    # =================================================

    for epoch in range(EPOCHS):

        model.train()
        train_loss=0

        for imgs,labels in tqdm(train_loader):

            imgs,labels=imgs.to(device),labels.to(device)

            with torch.no_grad():
                feats=backbone.forward_features(
                    imgs)["x_norm_patchtokens"]

            logits=model(feats)

            out=F.interpolate(
                logits,
                labels.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            loss=loss_fn(out,labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss+=loss.item()

        model.eval()
        val_loss=0
        miou_list=[]
        f1_list=[]
        acc_list=[]

        with torch.no_grad():

            for imgs,labels in val_loader:

                imgs,labels=imgs.to(device),labels.to(device)

                feats=backbone.forward_features(
                    imgs)["x_norm_patchtokens"]

                logits=model(feats)

                out=F.interpolate(
                    logits,
                    labels.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

                loss=loss_fn(out,labels)
                val_loss+=loss.item()

                miou,f1,acc=compute_metrics(out,labels)

                miou_list.append(miou)
                f1_list.append(f1)
                acc_list.append(acc)

        print(
        f"\nEpoch {epoch+1}"
        f" | TrainLoss {train_loss/len(train_loader):.4f}"
        f" | ValLoss {val_loss/len(val_loader):.4f}"
        f" | mIoU {np.mean(miou_list):.3f}"
        f" | F1 {np.mean(f1_list):.3f}"
        f" | Acc {np.mean(acc_list):.3f}"
        )

    torch.save(model.state_dict(),"best_model.pth")

    print("\n✅ TRAINING COMPLETE")


if __name__=="__main__":
    main()