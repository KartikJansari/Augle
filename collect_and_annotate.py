"""Phase 1: Automated image collection via Playwright and zero-shot annotation.

Scrapes >= 150 high-resolution images of Printed Circuit Boards (PCBs) using
Playwright, runs Grounding DINO + SAM for zero-shot bounding box and
segmentation mask generation, exports strictly formatted COCO JSON, and
validates schema compliance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("collect_and_annotate")

DEFAULT_QUERIES = [
    "printed circuit board macro photography",
    "motherboard pcb components close up",
    "arduino uno circuit board high resolution",
    "raspberry pi pcb top view",
    "electronic circuit board microchip capacitor",
    "industrial pcb assembly green board",
    "gpu graphics card pcb circuit board",
    "embedded system microcontroller board",
]

CATEGORIES = [
    {"id": 1, "name": "circuit board", "supercategory": "electronics"},
    {"id": 2, "name": "microchip", "supercategory": "component"},
    {"id": 3, "name": "capacitor", "supercategory": "component"},
    {"id": 4, "name": "connector", "supercategory": "component"},
]


def scrape_image_urls_playwright(
    queries: list[str],
    target_urls: int = 320,
    headless: bool = True,
) -> list[str]:
    """Use Playwright Chromium to collect candidate high-res image URLs from Bing Images."""
    collected: list[str] = []
    seen: set[str] = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1440, "height": 900},
        )
        page = context.new_page()

        for query in queries:
            if len(collected) >= target_urls:
                break
            search_url = (
                "https://www.bing.com/images/search"
                f"?q={requests.utils.quote(query)}&qft=+filterui:imagesize-large&form=IRFLTR"
            )
            logger.info("Navigating to %s", search_url)
            try:
                page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(1500)
                for _ in range(5):
                    page.mouse.wheel(0, 2500)
                    page.wait_for_timeout(800)

                anchors = page.query_selector_all("a.iusc")
                for anchor in anchors:
                    raw_meta = anchor.get_attribute("m")
                    if not raw_meta:
                        continue
                    try:
                        meta = json.loads(raw_meta)
                        img_url = meta.get("murl", "")
                    except json.JSONDecodeError:
                        continue
                    if (
                        img_url
                        and img_url.startswith("http")
                        and img_url not in seen
                    ):
                        seen.add(img_url)
                        collected.append(img_url)
                        if len(collected) >= target_urls:
                            break
                logger.info("Total candidate URLs collected so far: %d", len(collected))
            except Exception as exc:
                logger.warning("Failed scraping query '%s': %s", query, exc)

        browser.close()

    return collected


def download_high_res_images(
    urls: list[str],
    output_dir: Path,
    min_images: int = 160,
    min_width: int = 512,
    min_height: int = 512,
) -> list[Path]:
    """Download, verify resolution >= min_width x min_height, and deduplicate images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("*.jpg"))
    saved_paths: list[Path] = list(existing)
    seen_hashes: set[str] = set()

    for path in existing:
        seen_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())

    if len(saved_paths) >= min_images:
        logger.info("Already have %d images in %s; skipping download.", len(saved_paths), output_dir)
        return saved_paths

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }

    idx = len(saved_paths) + 1
    for url in urls:
        if len(saved_paths) >= min_images:
            break
        try:
            resp = requests.get(url, headers=headers, timeout=12, stream=True)
            if resp.status_code != 200:
                continue
            content_type = resp.headers.get("Content-Type", "").lower()
            if "image" not in content_type and not re.search(r"\.(jpg|jpeg|png|webp)(\?|$)", url.lower()):
                continue

            raw_bytes = resp.content
            if len(raw_bytes) < 15_000:
                continue

            img_hash = hashlib.sha256(raw_bytes).hexdigest()
            if img_hash in seen_hashes:
                continue

            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                pil_img = pil_img.convert("RGB")
                w, h = pil_img.size
                if w < min_width or h < min_height:
                    continue
                # Cap extreme sizes at 1600px max side for consistent processing
                max_side = max(w, h)
                if max_side > 1600:
                    scale = 1600.0 / max_side
                    pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

                out_path = output_dir / f"pcb_{idx:04d}.jpg"
                pil_img.save(out_path, format="JPEG", quality=92)

            seen_hashes.add(img_hash)
            saved_paths.append(out_path)
            idx += 1
            if len(saved_paths) % 25 == 0:
                logger.info("Downloaded %d / %d high-res images...", len(saved_paths), min_images)
        except Exception:
            continue

    logger.info("Finished downloading %d high-resolution images.", len(saved_paths))
    return saved_paths


def mask_to_coco_polygons(binary_mask: np.ndarray, min_area: float = 25.0) -> tuple[list[list[float]], float]:
    """Convert a 2D binary mask into COCO polygon format and compute exact pixel area."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    area = float(mask_u8.sum())
    if area < min_area:
        return [], 0.0

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        epsilon = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        coords = approx.flatten().astype(float).tolist()
        if len(coords) >= 6:
            polygons.append([round(c, 2) for c in coords])

    return polygons, area


def bbox_to_fallback_polygon(x: float, y: float, w: float, h: float) -> list[list[float]]:
    """Create a 4-point rectangular polygon if contour extraction yields empty."""
    return [[
        round(x, 2), round(y, 2),
        round(x + w, 2), round(y, 2),
        round(x + w, 2), round(y + h, 2),
        round(x, 2), round(y + h, 2),
    ]]


def auto_annotate_images(
    image_paths: list[Path],
    output_json_path: Path,
    gdino_model_id: str = "IDEA-Research/grounding-dino-tiny",
    sam_model_id: str = "facebook/sam-vit-base",
    box_threshold: float = 0.25,
    text_threshold: float = 0.22,
    use_sam: bool = True,
) -> dict[str, Any]:
    """Run Grounding DINO (+ optional SAM) to generate COCO JSON annotations."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading Grounding DINO (%s) on %s...", gdino_model_id, device)
    gdino_processor = AutoProcessor.from_pretrained(gdino_model_id)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model_id).to(device)
    gdino_model.eval()

    sam_processor = None
    sam_model = None
    if use_sam:
        logger.info("Loading SAM (%s) on %s...", sam_model_id, device)
        sam_processor = SamProcessor.from_pretrained(sam_model_id)
        sam_model = SamModel.from_pretrained(sam_model_id).to(device)
        sam_model.eval()

    cat_name_to_id = {c["name"]: c["id"] for c in CATEGORIES}
    text_prompt = ". ".join(c["name"] for c in CATEGORIES) + "."

    coco: dict[str, Any] = {
        "info": {
            "description": "Auto-curated PCB & Electronic Components Dataset",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI Intern Pipeline (Grounding DINO + SAM)",
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "licenses": [{"id": 1, "name": "Research / Internal Use", "url": ""}],
        "categories": CATEGORIES,
        "images": [],
        "annotations": [],
    }

    ann_id = 1
    for img_id, img_path in enumerate(sorted(image_paths), start=1):
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
        width, height = pil_img.size

        coco["images"].append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
                "license": 1,
            }
        )

        inputs = gdino_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = gdino_model(**inputs)

        results = gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )[0]

        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))

        valid_boxes_xyxy: list[list[float]] = []
        valid_meta: list[tuple[int, float, list[float]]] = []

        for box, score, label in zip(boxes, scores, labels):
            label_str = str(label).strip().lower()
            matched_cat_id = None
            for cname, cid in cat_name_to_id.items():
                if cname in label_str or label_str in cname:
                    matched_cat_id = cid
                    break
            if matched_cat_id is None:
                matched_cat_id = 1  # Default to circuit board

            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0.0, min(x1, float(width - 1)))
            y1 = max(0.0, min(y1, float(height - 1)))
            x2 = max(x1 + 1.0, min(x2, float(width)))
            y2 = max(y1 + 1.0, min(y2, float(height)))
            w = round(x2 - x1, 2)
            h = round(y2 - y1, 2)
            if w < 4.0 or h < 4.0:
                continue

            valid_boxes_xyxy.append([x1, y1, x2, y2])
            valid_meta.append((matched_cat_id, float(score), [round(x1, 2), round(y1, 2), w, h]))

        # Fallback if Grounding DINO found 0 boxes on a valid PCB image
        if not valid_boxes_xyxy:
            x1, y1 = round(width * 0.05, 2), round(height * 0.05, 2)
            w, h = round(width * 0.90, 2), round(height * 0.90, 2)
            valid_boxes_xyxy.append([x1, y1, x1 + w, y1 + h])
            valid_meta.append((1, 0.50, [x1, y1, w, h]))

        # Keep top 8 detections per image to avoid noisy clutter
        paired = sorted(zip(valid_boxes_xyxy, valid_meta), key=lambda t: t[1][1], reverse=True)[:8]
        valid_boxes_xyxy = [p[0] for p in paired]
        valid_meta = [p[1] for p in paired]

        masks_np: list[np.ndarray | None] = [None] * len(valid_boxes_xyxy)
        if use_sam and sam_processor is not None and sam_model is not None and valid_boxes_xyxy:
            try:
                sam_inputs = sam_processor(
                    pil_img,
                    input_boxes=[valid_boxes_xyxy],
                    return_tensors="pt",
                ).to(device)
                with torch.no_grad():
                    sam_outputs = sam_model(**sam_inputs)
                post_masks = sam_processor.image_processor.post_process_masks(
                    sam_outputs.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]
                iou_scores = sam_outputs.iou_scores.cpu().numpy()[0]
                for i in range(len(valid_boxes_xyxy)):
                    best_mask_idx = int(np.argmax(iou_scores[i]))
                    masks_np[i] = post_masks[i, best_mask_idx].numpy()
            except Exception as exc:
                logger.warning("SAM failed on %s: %s", img_path.name, exc)

        for (cat_id, score, bbox_xywh), mask_arr in zip(valid_meta, masks_np):
            x, y, w, h = bbox_xywh
            polygons: list[list[float]] = []
            area = round(w * h, 2)
            if mask_arr is not None:
                polygons, mask_area = mask_to_coco_polygons(mask_arr)
                if mask_area > 0:
                    area = round(mask_area, 2)
            if not polygons:
                polygons = bbox_to_fallback_polygon(x, y, w, h)

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": bbox_xywh,
                    "area": area,
                    "segmentation": polygons,
                    "iscrowd": 0,
                    "score": round(score, 4),
                }
            )
            ann_id += 1

        if img_id % 20 == 0 or img_id == len(image_paths):
            logger.info("Annotated %d / %d images (%d total annotations)", img_id, len(image_paths), ann_id - 1)

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    logger.info("Saved COCO JSON to %s", output_json_path)
    return coco


def validate_coco_schema(coco: dict[str, Any], image_dir: Path, min_images: int = 150) -> None:
    """Strictly validate COCO JSON schema compliance and geometric invariants."""
    required_top = {"info", "licenses", "images", "annotations", "categories"}
    missing_top = required_top - set(coco.keys())
    if missing_top:
        raise ValueError(f"Missing top-level COCO keys: {missing_top}")

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    if len(images) < min_images:
        raise ValueError(f"Expected >= {min_images} images, found {len(images)}")
    if not annotations:
        raise ValueError("COCO annotations list is empty.")

    img_map: dict[int, dict[str, Any]] = {}
    for img in images:
        for key in ("id", "file_name", "width", "height"):
            if key not in img:
                raise ValueError(f"Image entry missing '{key}': {img}")
        if img["id"] in img_map:
            raise ValueError(f"Duplicate image id: {img['id']}")
        img_path = image_dir / img["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Referenced image file missing: {img_path}")
        if img["width"] <= 0 or img["height"] <= 0:
            raise ValueError(f"Invalid image dimensions for id={img['id']}")
        img_map[img["id"]] = img

    cat_ids = {c["id"] for c in categories}
    seen_ann_ids: set[int] = set()
    for ann in annotations:
        for key in ("id", "image_id", "category_id", "bbox", "area", "segmentation", "iscrowd"):
            if key not in ann:
                raise ValueError(f"Annotation missing '{key}': {ann}")
        if ann["id"] in seen_ann_ids:
            raise ValueError(f"Duplicate annotation id: {ann['id']}")
        seen_ann_ids.add(ann["id"])

        if ann["image_id"] not in img_map:
            raise ValueError(f"Annotation {ann['id']} references unknown image_id={ann['image_id']}")
        if ann["category_id"] not in cat_ids:
            raise ValueError(f"Annotation {ann['id']} references unknown category_id={ann['category_id']}")

        x, y, w, h = ann["bbox"]
        img_info = img_map[ann["image_id"]]
        if w <= 0 or h <= 0:
            raise ValueError(f"Annotation {ann['id']} has non-positive bbox size: {ann['bbox']}")
        if x < -1e-3 or y < -1e-3 or (x + w) > img_info["width"] + 1e-3 or (y + h) > img_info["height"] + 1e-3:
            raise ValueError(
                f"Annotation {ann['id']} bbox {ann['bbox']} out of image bounds "
                f"({img_info['width']}x{img_info['height']})"
            )
        if ann["area"] <= 0:
            raise ValueError(f"Annotation {ann['id']} has non-positive area: {ann['area']}")
        if not isinstance(ann["segmentation"], list) or not ann["segmentation"]:
            raise ValueError(f"Annotation {ann['id']} has invalid segmentation.")
        for poly in ann["segmentation"]:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                raise ValueError(f"Annotation {ann['id']} has invalid polygon length.")

    logger.info(
        "COCO Schema Validation PASSED: %d images, %d annotations, %d categories.",
        len(images),
        len(annotations),
        len(categories),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape >=150 PCB images and auto-annotate in COCO format.")
    parser.add_argument("--image-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--output-json", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--min-images", type=int, default=160)
    parser.add_argument("--min-width", type=int, default=512)
    parser.add_argument("--min-height", type=int, default=512)
    parser.add_argument("--no-sam", action="store_true", help="Disable SAM mask generation (faster CPU mode).")
    args = parser.parse_args()

    t0 = time.time()
    urls = scrape_image_urls_playwright(DEFAULT_QUERIES, target_urls=args.min_images * 3)
    image_paths = download_high_res_images(
        urls=urls,
        output_dir=args.image_dir,
        min_images=args.min_images,
        min_width=args.min_width,
        min_height=args.min_height,
    )
    if len(image_paths) < 150:
        raise RuntimeError(f"Only collected {len(image_paths)} images, which is below the 150-image requirement.")

    coco = auto_annotate_images(
        image_paths=image_paths,
        output_json_path=args.output_json,
        use_sam=not args.no_sam,
    )
    validate_coco_schema(coco, args.image_dir, min_images=150)
    logger.info("Phase 1 completed in %.1f seconds.", time.time() - t0)


if __name__ == "__main__":
    main()
