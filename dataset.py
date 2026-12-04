"""Phase 1.4 & Phase 2.1: Custom PyTorch Dataset and OpenCV affine preprocessing.

Implements a from-scratch COCO JSON parser, OpenCV resizing, normalization,
and geometrically exact affine augmentations (rotation, scaling, translation,
horizontal flip) that consistently transform images, bounding boxes, and
segmentation masks.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def unnormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized CHW float tensor back to uint8 RGB HWC numpy array."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


class OpenCVAffineTransformPipeline:
    """OpenCV-based resizing, affine augmentation, and normalization pipeline.

    Applies identical geometric transformations to the RGB image, binary/class
    segmentation mask, and all COCO bounding boxes.
    """

    def __init__(
        self,
        target_size: int = 256,
        augment: bool = True,
        max_rotate_deg: float = 18.0,
        scale_range: tuple[float, float] = (0.85, 1.15),
        max_translate_frac: float = 0.08,
        hflip_prob: float = 0.5,
    ) -> None:
        self.target_size = target_size
        self.augment = augment
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.max_translate_frac = max_translate_frac
        self.hflip_prob = hflip_prob

    @staticmethod
    def _transform_boxes_affine(
        boxes_xyxy: np.ndarray,
        matrix_2x3: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform [N, 4] xyxy boxes by a 2x3 affine matrix and clip to bounds.

        Returns:
            transformed_boxes: [M, 4] valid xyxy boxes
            keep_mask: [N] boolean mask of boxes that remained valid
        """
        if len(boxes_xyxy) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool)

        x1, y1, x2, y2 = (
            boxes_xyxy[:, 0],
            boxes_xyxy[:, 1],
            boxes_xyxy[:, 2],
            boxes_xyxy[:, 3],
        )
        # Build [N, 4, 3] homogeneous corner coordinates
        corners = np.stack(
            [
                np.stack([x1, y1, np.ones_like(x1)], axis=-1),
                np.stack([x2, y1, np.ones_like(x1)], axis=-1),
                np.stack([x2, y2, np.ones_like(x1)], axis=-1),
                np.stack([x1, y2, np.ones_like(x1)], axis=-1),
            ],
            axis=1,
        )  # [N, 4, 3]

        warped = corners @ matrix_2x3.T  # [N, 4, 2]
        nx1 = np.clip(warped[:, :, 0].min(axis=1), 0.0, float(width))
        ny1 = np.clip(warped[:, :, 1].min(axis=1), 0.0, float(height))
        nx2 = np.clip(warped[:, :, 0].max(axis=1), 0.0, float(width))
        ny2 = np.clip(warped[:, :, 1].max(axis=1), 0.0, float(height))

        new_boxes = np.stack([nx1, ny1, nx2, ny2], axis=-1).astype(np.float32)
        keep = ((nx2 - nx1) >= 2.0) & ((ny2 - ny1) >= 2.0)
        return new_boxes[keep], keep

    def __call__(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply resize, optional affine/flip augmentations, and normalization."""
        orig_h, orig_w = image_bgr.shape[:2]
        size = self.target_size

        # 1. Deterministic resize to (size, size)
        img = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

        sx = size / float(orig_w)
        sy = size / float(orig_h)
        boxes = boxes_xyxy.copy().astype(np.float32)
        if len(boxes) > 0:
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
        lbls = labels.copy()

        # 2. Optional affine augmentations
        if self.augment:
            if random.random() < self.hflip_prob:
                img = cv2.flip(img, 1)
                msk = cv2.flip(msk, 1)
                if len(boxes) > 0:
                    old_x1 = boxes[:, 0].copy()
                    old_x2 = boxes[:, 2].copy()
                    boxes[:, 0] = size - old_x2
                    boxes[:, 2] = size - old_x1

            angle = random.uniform(-self.max_rotate_deg, self.max_rotate_deg)
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            tx = random.uniform(-self.max_translate_frac, self.max_translate_frac) * size
            ty = random.uniform(-self.max_translate_frac, self.max_translate_frac) * size

            center = (size / 2.0, size / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, scale)
            matrix[0, 2] += tx
            matrix[1, 2] += ty

            img = cv2.warpAffine(
                img,
                matrix,
                (size, size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
            msk = cv2.warpAffine(
                msk,
                matrix,
                (size, size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            boxes, keep = self._transform_boxes_affine(boxes, matrix, size, size)
            lbls = lbls[keep]

        # 3. Normalize (BGR -> RGB, [0, 1], ImageNet mean/std)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        img_chw = np.transpose(img_norm, (2, 0, 1)).astype(np.float32)

        msk_bin = (msk > 0).astype(np.float32)[None, :, :]  # [1, H, W]
        return img_chw, msk_bin, boxes, lbls


class COCOPCBDataset(Dataset):
    """From-scratch PyTorch Dataset parsing COCO JSON annotations."""

    def __init__(
        self,
        annotations_path: Path,
        image_dir: Path,
        image_ids: list[int] | None = None,
        transform: OpenCVAffineTransformPipeline | None = None,
    ) -> None:
        self.annotations_path = Path(annotations_path)
        self.image_dir = Path(image_dir)
        self.transform = transform

        with self.annotations_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        self.categories: list[dict[str, Any]] = sorted(
            coco["categories"], key=lambda c: c["id"]
        )
        self.cat_id_to_idx: dict[int, int] = {
            cat["id"]: idx for idx, cat in enumerate(self.categories)
        }
        self.idx_to_cat_name: dict[int, str] = {
            idx: cat["name"] for idx, cat in enumerate(self.categories)
        }

        self.images_by_id: dict[int, dict[str, Any]] = {
            img["id"]: img for img in coco["images"]
        }
        self.anns_by_img_id: dict[int, list[dict[str, Any]]] = {
            img_id: [] for img_id in self.images_by_id
        }
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            if img_id in self.anns_by_img_id:
                self.anns_by_img_id[img_id].append(ann)

        if image_ids is not None:
            self.image_ids = list(image_ids)
        else:
            self.image_ids = sorted(self.images_by_id.keys())

    def __len__(self) -> int:
        return len(self.image_ids)

    @staticmethod
    def _rasterize_polygons(
        annotations: list[dict[str, Any]],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Rasterize COCO polygon segmentations into a 2D uint8 mask."""
        mask = np.zeros((height, width), dtype=np.uint8)
        for ann in annotations:
            for poly in ann.get("segmentation", []):
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts = np.round(pts).astype(np.int32)
                cv2.fillPoly(mask, [pts], color=1)
        return mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        img_id = self.image_ids[index]
        img_meta = self.images_by_id[img_id]
        img_path = self.image_dir / img_meta["file_name"]

        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")

        h, w = image_bgr.shape[:2]
        anns = self.anns_by_img_id.get(img_id, [])

        boxes_xyxy: list[list[float]] = []
        labels: list[int] = []
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            boxes_xyxy.append([x, y, x + bw, y + bh])
            labels.append(self.cat_id_to_idx[ann["category_id"]])

        boxes_arr = (
            np.array(boxes_xyxy, dtype=np.float32)
            if boxes_xyxy
            else np.zeros((0, 4), dtype=np.float32)
        )
        labels_arr = (
            np.array(labels, dtype=np.int64)
            if labels
            else np.zeros((0,), dtype=np.int64)
        )
        mask = self._rasterize_polygons(anns, w, h)

        if self.transform is not None:
            img_chw, msk_bin, boxes_arr, labels_arr = self.transform(
                image_bgr, mask, boxes_arr, labels_arr
            )
            target_size = self.transform.target_size
        else:
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img_chw = np.transpose((img_rgb - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))
            msk_bin = (mask > 0).astype(np.float32)[None, :, :]
            target_size = max(h, w)

        # Primary target (largest-area remaining object) for single-head box+class supervision
        if len(boxes_arr) > 0:
            areas = (boxes_arr[:, 2] - boxes_arr[:, 0]) * (boxes_arr[:, 3] - boxes_arr[:, 1])
            primary_idx = int(np.argmax(areas))
            px1, py1, px2, py2 = boxes_arr[primary_idx]
            primary_box_cxcywh = np.array(
                [
                    ((px1 + px2) / 2.0) / target_size,
                    ((py1 + py2) / 2.0) / target_size,
                    (px2 - px1) / target_size,
                    (py2 - py1) / target_size,
                ],
                dtype=np.float32,
            )
            primary_label = int(labels_arr[primary_idx])
        else:
            primary_box_cxcywh = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
            primary_label = 0

        return {
            "image_id": img_id,
            "image": torch.from_numpy(img_chw),
            "mask": torch.from_numpy(msk_bin),
            "primary_box": torch.from_numpy(primary_box_cxcywh),
            "primary_label": torch.tensor(primary_label, dtype=torch.long),
            "boxes_xyxy": torch.from_numpy(boxes_arr),
            "labels": torch.from_numpy(labels_arr),
        }


def coco_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate_fn handling fixed tensors + variable-length box lists."""
    return {
        "image_id": [item["image_id"] for item in batch],
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "primary_box": torch.stack([item["primary_box"] for item in batch], dim=0),
        "primary_label": torch.stack([item["primary_label"] for item in batch], dim=0),
        "boxes_xyxy": [item["boxes_xyxy"] for item in batch],
        "labels": [item["labels"] for item in batch],
    }


def create_dataloaders(
    annotations_path: Path,
    image_dir: Path,
    target_size: int = 256,
    batch_size: int = 16,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, list[dict[str, Any]]]:
    """Create reproducible train and validation DataLoaders from COCO JSON."""
    with Path(annotations_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)

    all_ids = sorted(img["id"] for img in coco["images"])
    rng = random.Random(seed)
    rng.shuffle(all_ids)

    val_count = max(1, int(math.floor(len(all_ids) * val_split)))
    val_ids = sorted(all_ids[:val_count])
    train_ids = sorted(all_ids[val_count:])

    train_tf = OpenCVAffineTransformPipeline(target_size=target_size, augment=True)
    val_tf = OpenCVAffineTransformPipeline(target_size=target_size, augment=False)

    train_ds = COCOPCBDataset(annotations_path, image_dir, image_ids=train_ids, transform=train_tf)
    val_ds = COCOPCBDataset(annotations_path, image_dir, image_ids=val_ids, transform=val_tf)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
    )
    return train_loader, val_loader, coco["categories"]


def _verify_affine_geometry() -> None:
    """Quick mathematical sanity check for affine box + mask consistency."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50:150, 60:140] = 1
    boxes = np.array([[60.0, 50.0, 140.0, 150.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)

    tf = OpenCVAffineTransformPipeline(target_size=128, augment=True)
    img_t, msk_t, boxes_t, _ = tf(img, mask, boxes, labels)
    assert img_t.shape == (3, 128, 128)
    assert msk_t.shape == (1, 128, 128)
    assert len(boxes_t) == 1
    ys, xs = np.where(msk_t[0] > 0)
    # Transformed bbox must enclose the transformed mask pixels
    assert boxes_t[0, 0] <= xs.min() + 1.5
    assert boxes_t[0, 1] <= ys.min() + 1.5
    assert boxes_t[0, 2] >= xs.max() - 1.5
    assert boxes_t[0, 3] >= ys.max() - 1.5
    print("Affine geometry verification PASSED.")


if __name__ == "__main__":
    _verify_affine_geometry()
