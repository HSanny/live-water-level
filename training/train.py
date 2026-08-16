"""Train a DeepLabV3-MobileNetV3 binary water segmenter on PUBLIC image/mask data.

Generic, published technique. Requires the optional deps (torch, torchvision) and a
public dataset of images + binary masks. NOTHING here uses proprietary data or ships
trained weights — run it yourself on public data to reproduce the recipe.

    pip install -r requirements-optional.txt
    python training/train.py --images data/public/images --masks data/public/masks
"""
from __future__ import annotations
import argparse
import os
import glob
import numpy as np


def _import_torch():
    import torch  # noqa: WPS433
    import torchvision  # noqa: WPS433
    return torch, torchvision


def build_model(torch, torchvision):
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
    model = deeplabv3_mobilenet_v3_large(weights_backbone="DEFAULT", num_classes=1, aux_loss=True)
    return model


def dice_bce_loss(torch, logits, target):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(1, 2, 3)) + 1.0
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
    dice = 1 - (num / den).mean()
    return 0.5 * bce + 0.5 * dice


def iou_score(torch, logits, target, thr=0.5):
    pred = (torch.sigmoid(logits) > thr).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = ((pred + target) >= 1).float().sum(dim=(1, 2, 3)) + 1e-6
    return (inter / union).mean().item()


class SegDataset:
    """Reads paired images/*.png and masks/*.png (mask: white=water)."""

    def __init__(self, images_dir, masks_dir, size=384, train=True):
        import cv2  # local import keeps top-level light
        self.cv2 = cv2
        self.size = size
        self.train = train
        self.imgs = sorted(glob.glob(os.path.join(images_dir, "*")))
        self.masks_dir = masks_dir

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        cv2 = self.cv2
        ip = self.imgs[i]
        mp = os.path.join(self.masks_dir, os.path.splitext(os.path.basename(ip))[0] + ".png")
        img = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size))
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train and np.random.rand() < 0.5:            # h-flip aug
            img = img[:, ::-1].copy(); mask = mask[:, ::-1].copy()
        if self.train:                                       # brightness jitter
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
        x = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        y = (mask > 127).astype(np.float32)[None, ...]
        return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--out", default="water_deeplab.pt")
    args = ap.parse_args()

    torch, torchvision = _import_torch()
    from torch.utils.data import DataLoader

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SegDataset(args.images, args.masks, size=args.size, train=True)
    if len(ds) == 0:
        raise SystemExit("no images found — point --images/--masks at a public dataset")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)

    model = build_model(torch, torchvision).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    for epoch in range(args.epochs):
        model.train()
        losses, ious = [], []
        for x, y in dl:
            x = torch.as_tensor(x).to(dev); y = torch.as_tensor(y).to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
                logits = model(x)["out"]
                loss = dice_bce_loss(torch, logits, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            losses.append(loss.item()); ious.append(iou_score(torch, logits.detach(), y))
        sched.step()
        print(f"epoch {epoch+1:02d}/{args.epochs}  loss={np.mean(losses):.4f}  IoU={np.mean(ious):.4f}")

    torch.save(model.state_dict(), args.out)
    print(f"saved -> {args.out}  (do NOT commit weights trained on non-public data)")


if __name__ == "__main__":
    main()
