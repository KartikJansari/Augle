"""Phase 2: Custom CNN architecture, manual PyTorch training loop, and TensorBoard tracking.

Defines CustomMultiTaskPCBNet from scratch (no pre-built ResNet or off-the-shelf
backbones), a custom multi-task loss (BCE + Dice + SmoothL1 + GIoU + CrossEntropy),
CosineAnnealingLR scheduler, EarlyStopping, and TensorBoard logging of scalar
metrics and augmented sample images at every epoch checkpoint.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import create_dataloaders, unnormalize_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("train")


def set_seed(seed: int = 42) -> None:
    """Ensure deterministic reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResidualConvBlock(nn.Module):
    """Custom residual block with two 3x3 convolutions and a 1x1 projection skip."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class CustomMultiTaskPCBNet(nn.Module):
    """Custom U-Net-like Multi-Task CNN built from scratch for PCB analysis.

    Outputs:
      - mask_logits: [B, 1, H, W] foreground segmentation logits
      - box_pred:    [B, 4] normalized [cx, cy, w, h] in (0, 1)
      - cls_logits:  [B, num_classes] dominant component class logits
    """

    def __init__(self, num_classes: int = 4, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # Encoder
        self.enc1 = ResidualConvBlock(3, c1)
        self.enc2 = ResidualConvBlock(c1, c2)
        self.enc3 = ResidualConvBlock(c2, c3)
        self.enc4 = ResidualConvBlock(c3, c4, dilation=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ResidualConvBlock(c4, c4, dilation=2)

        # Decoder with skip connections
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResidualConvBlock(c3 + c3, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(c2 + c2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(c1 + c1, c1)

        self.mask_head = nn.Conv2d(c1, 1, kernel_size=1)

        # Global Avg + Max Pooling heads for bounding box regression & classification
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        feat_dim = c4 * 2

        self.box_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)              # [B, 32, H, W]
        e2 = self.enc2(self.pool(e1))  # [B, 64, H/2, W/2]
        e3 = self.enc3(self.pool(e2))  # [B, 128, H/4, W/4]
        e4 = self.enc4(self.pool(e3))  # [B, 256, H/8, W/8]
        b = self.bottleneck(e4)        # [B, 256, H/8, W/8]

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        mask_logits = self.mask_head(d1)

        pooled = torch.cat(
            [self.avg_pool(b).flatten(1), self.max_pool(b).flatten(1)],
            dim=1,
        )
        box_pred = self.box_head(pooled)
        cls_logits = self.cls_head(pooled)
        return mask_logits, box_pred, cls_logits


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [N, 4] normalized (cx, cy, w, h) to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def compute_box_iou_and_giou(pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute element-wise IoU and Generalized IoU between predicted and target boxes."""
    p = cxcywh_to_xyxy(pred_cxcywh)
    t = cxcywh_to_xyxy(target_cxcywh)

    inter_x1 = torch.max(p[:, 0], t[:, 0])
    inter_y1 = torch.max(p[:, 1], t[:, 1])
    inter_x2 = torch.min(p[:, 2], t[:, 2])
    inter_y2 = torch.min(p[:, 3], t[:, 3])
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    area_p = (p[:, 2] - p[:, 0]).clamp(min=0) * (p[:, 3] - p[:, 1]).clamp(min=0)
    area_t = (t[:, 2] - t[:, 0]).clamp(min=0) * (t[:, 3] - t[:, 1]).clamp(min=0)
    union = (area_p + area_t - inter_area).clamp(min=1e-6)
    iou = inter_area / union

    enc_x1 = torch.min(p[:, 0], t[:, 0])
    enc_y1 = torch.min(p[:, 1], t[:, 1])
    enc_x2 = torch.max(p[:, 2], t[:, 2])
    enc_y2 = torch.max(p[:, 3], t[:, 3])
    enc_area = ((enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0)).clamp(min=1e-6)

    giou = iou - (enc_area - union) / enc_area
    return iou, giou


class CustomMultiTaskLoss(nn.Module):
    """Combined BCE + Soft Dice (mask), SmoothL1 + GIoU (box), and CrossEntropy (class)."""

    def __init__(self, w_mask: float = 1.0, w_box: float = 1.5, w_cls: float = 0.5) -> None:
        super().__init__()
        self.w_mask = w_mask
        self.w_box = w_box
        self.w_cls = w_cls
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth_l1 = nn.SmoothL1Loss()
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(
        self,
        mask_logits: torch.Tensor,
        box_pred: torch.Tensor,
        cls_logits: torch.Tensor,
        mask_gt: torch.Tensor,
        box_gt: torch.Tensor,
        cls_gt: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bce_loss = self.bce(mask_logits, mask_gt)
        probs = torch.sigmoid(mask_logits)
        inter = (probs * mask_gt).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3))
        dice_loss = (1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
        mask_loss = 0.5 * bce_loss + 0.5 * dice_loss

        _, giou = compute_box_iou_and_giou(box_pred, box_gt)
        box_loss = self.smooth_l1(box_pred, box_gt) + (1.0 - giou).mean()
        cls_loss = self.ce(cls_logits, cls_gt)

        total = self.w_mask * mask_loss + self.w_box * box_loss + self.w_cls * cls_loss
        parts = {
            "mask": float(mask_loss.item()),
            "box": float(box_loss.item()),
            "cls": float(cls_loss.item()),
        }
        return total, parts


class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Return True if this epoch achieved a new best validation loss."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def render_epoch_visual_grid(
    images: torch.Tensor,
    masks_gt: torch.Tensor,
    masks_pred_logits: torch.Tensor,
    boxes_gt: torch.Tensor,
    boxes_pred: torch.Tensor,
    max_samples: int = 4,
) -> np.ndarray:
    """Render augmented samples with GT (green) & Pred (red) boxes and mask overlays."""
    n = min(max_samples, images.size(0))
    panels: list[np.ndarray] = []
    probs = torch.sigmoid(masks_pred_logits).detach().cpu().numpy()

    for i in range(n):
        rgb = unnormalize_image(images[i])
        h, w = rgb.shape[:2]

        # Left panel: RGB + GT box (green) + Pred box (red)
        box_vis = rgb.copy()
        gx, gy, gw, gh = boxes_gt[i].detach().cpu().numpy()
        px, py, pw, ph = boxes_pred[i].detach().cpu().numpy()
        cv2.rectangle(
            box_vis,
            (int((gx - gw / 2) * w), int((gy - gh / 2) * h)),
            (int((gx + gw / 2) * w), int((gy + gh / 2) * h)),
            (0, 255, 0),
            2,
        )
        cv2.rectangle(
            box_vis,
            (int((px - pw / 2) * w), int((py - ph / 2) * h)),
            (int((px + pw / 2) * w), int((py + ph / 2) * h)),
            (255, 50, 50),
            2,
        )

        # Middle panel: GT mask overlay
        gt_m = (masks_gt[i, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        gt_vis = rgb.copy()
        gt_vis[gt_m == 1] = (gt_vis[gt_m == 1] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)

        # Right panel: Predicted mask overlay
        pr_m = (probs[i, 0] > 0.5).astype(np.uint8)
        pr_vis = rgb.copy()
        pr_vis[pr_m == 1] = (pr_vis[pr_m == 1] * 0.5 + np.array([220, 60, 60]) * 0.5).astype(np.uint8)

        panels.append(np.concatenate([box_vis, gt_vis, pr_vis], axis=1))

    grid_hwc = np.concatenate(panels, axis=0)
    return np.transpose(grid_hwc, (2, 0, 1))  # CHW for TensorBoard


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training CustomMultiTaskPCBNet on device: %s", device)

    train_loader, val_loader, categories = create_dataloaders(
        annotations_path=args.annotations,
        image_dir=args.image_dir,
        target_size=args.img_size,
        batch_size=args.batch_size,
        val_split=0.2,
        seed=args.seed,
    )
    num_classes = len(categories)

    model = CustomMultiTaskPCBNet(num_classes=num_classes, base_channels=32).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model trainable parameters: %s", f"{param_count:,}")

    criterion = CustomMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )
    early_stopper = EarlyStopping(patience=args.patience, min_delta=1e-4)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.parent.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.tb_dir))

    history: list[dict[str, Any]] = []
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_mask_loss = 0.0
        train_box_loss = 0.0
        train_cls_loss = 0.0
        sample_vis_batch: tuple[torch.Tensor, ...] | None = None

        for batch_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            boxes = batch["primary_box"].to(device)
            labels = batch["primary_label"].to(device)

            optimizer.zero_grad()
            mask_logits, box_pred, cls_logits = model(imgs)
            loss, parts = criterion(mask_logits, box_pred, cls_logits, masks, boxes, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = imgs.size(0)
            train_loss += loss.item() * bs
            train_mask_loss += parts["mask"] * bs
            train_box_loss += parts["box"] * bs
            train_cls_loss += parts["cls"] * bs

            if batch_idx == 0:
                sample_vis_batch = (imgs, masks, mask_logits, boxes, box_pred)

        n_train = len(train_loader.dataset)
        train_loss /= n_train
        train_mask_loss /= n_train
        train_box_loss /= n_train
        train_cls_loss /= n_train

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_mask_iou = 0.0
        val_box_iou = 0.0
        val_correct = 0

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                boxes = batch["primary_box"].to(device)
                labels = batch["primary_label"].to(device)

                mask_logits, box_pred, cls_logits = model(imgs)
                loss, _ = criterion(mask_logits, box_pred, cls_logits, masks, boxes, labels)

                bs = imgs.size(0)
                val_loss += loss.item() * bs

                pred_bin = (torch.sigmoid(mask_logits) > 0.5).float()
                inter = (pred_bin * masks).sum(dim=(1, 2, 3))
                union = ((pred_bin + masks) > 0).float().sum(dim=(1, 2, 3)).clamp(min=1.0)
                val_mask_iou += (inter / union).sum().item()

                box_iou, _ = compute_box_iou_and_giou(box_pred, boxes)
                val_box_iou += box_iou.sum().item()

                val_correct += (cls_logits.argmax(dim=1) == labels).sum().item()

        n_val = len(val_loader.dataset)
        val_loss /= n_val
        val_mask_iou /= n_val
        val_box_iou /= n_val
        val_acc = val_correct / n_val

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # TensorBoard scalar & image checkpoint logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Loss/train_mask", train_mask_loss, epoch)
        writer.add_scalar("Loss/train_box", train_box_loss, epoch)
        writer.add_scalar("Loss/train_cls", train_cls_loss, epoch)
        writer.add_scalar("Metrics/val_mask_iou", val_mask_iou, epoch)
        writer.add_scalar("Metrics/val_box_iou", val_box_iou, epoch)
        writer.add_scalar("Metrics/val_cls_acc", val_acc, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        if sample_vis_batch is not None:
            grid = render_epoch_visual_grid(*sample_vis_batch)
            writer.add_image("AugmentedSamples/GT_vs_Pred", grid, epoch)

        is_best = early_stopper.step(val_loss)
        if is_best:
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "categories": categories,
                },
                args.checkpoint_dir / "best_model.pt",
            )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_mask_iou": round(val_mask_iou, 4),
            "val_box_iou": round(val_box_iou, 4),
            "val_cls_acc": round(val_acc, 4),
            "lr": round(current_lr, 6),
            "is_best": is_best,
            "duration_sec": round(time.time() - t0, 2),
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | mask_IoU=%.3f | box_IoU=%.3f | cls_acc=%.3f%s",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_mask_iou,
            val_box_iou,
            val_acc,
            " [BEST]" if is_best else "",
        )

        if early_stopper.should_stop:
            logger.info("Early stopping triggered at epoch %d (patience=%d).", epoch, args.patience)
            break

    writer.close()

    summary = {
        "model": "CustomMultiTaskPCBNet",
        "trainable_parameters": param_count,
        "device": str(device),
        "img_size": args.img_size,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "early_stopped": early_stopper.should_stop,
        "epochs_completed": len(history),
        "history": history,
    }
    args.log_dir.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved training metrics log to %s", args.log_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CustomMultiTaskPCBNet from scratch.")
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--tb-dir", type=Path, default=Path("runs/pcb_custom_cnn"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs/training_metrics.json"))
    parser.add_argument("--img-size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
