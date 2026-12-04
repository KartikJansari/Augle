# End-to-End Intelligent Vision & Agentic Data Auditing Pipeline

An end-to-end ML engineering pipeline covering automated high-resolution web scraping, zero-shot foundation-model annotation in strict COCO JSON format, mathematically consistent OpenCV affine preprocessing, a custom multi-task PyTorch CNN trained from scratch with TensorBoard tracking, and an Agentic RAG Data Auditor powered by ChromaDB and Ollama tool calling.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [collect_and_annotate.py](collect_and_annotate.py) | Playwright Chromium scraper (>=150 high-res PCB images), Grounding DINO + SAM zero-shot annotation, COCO JSON export & schema validator |
| [dataset.py](dataset.py) | From-scratch PyTorch `Dataset` / `DataLoader` parsing COCO JSON, plus OpenCV resizing, normalization, and exact affine box/mask transformations |
| [train.py](train.py) | Custom `CustomMultiTaskPCBNet` CNN, custom multi-task loss (BCE + Dice + SmoothL1 + GIoU + CrossEntropy), `CosineAnnealingLR`, `EarlyStopping`, TensorBoard hooks |
| [llm_auditor.py](llm_auditor.py) | ChromaDB RAG ingestion & retrieval + Ollama (`llama3:latest`) agentic tool-calling auditor (`analyze_bbox_areas`, `analyze_class_imbalance`, `inspect_training_metrics`) |
| [requirements.txt](requirements.txt) | Exact pinned dependency versions |
| `data/` | Scraped high-resolution PCB images (`data/images/`) and validated COCO JSON (`data/annotations.json`) |
| `logs/` | Training metrics (`logs/training_metrics.json`) and auditor demo log (`logs/auditor_demo.txt`) |
| `runs/` | TensorBoard event logs (`runs/pcb_custom_cnn/`) |

---

## Setup Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
python -m playwright install chromium
```

### 2. Local LLM Prerequisite (Phase 3)
Ensure [Ollama](https://ollama.com/) is running locally with `llama3:latest` pulled:
```bash
ollama pull llama3:latest
```

### 3. Run End-to-End Pipeline
```bash
# Phase 1: Scrape >=150 high-res PCB images & auto-annotate with Grounding DINO + SAM
python collect_and_annotate.py --min-images 160

# Verify OpenCV affine box/mask geometry
python dataset.py

# Phase 2: Train custom multi-task CNN from scratch + log to TensorBoard
python train.py --epochs 8 --batch-size 16 --img-size 192

# Launch TensorBoard (optional)
tensorboard --logdir runs/pcb_custom_cnn

# Phase 3: Run Agentic RAG Data Auditor demo (2+ distinct tool-call scenarios)
python llm_auditor.py --demo
```

---

## Architecture Notes & Justification (`CustomMultiTaskPCBNet`)

`CustomMultiTaskPCBNet` (`3,327,561` trainable parameters) is built **100% from scratch** in [train.py](train.py) without any pre-built ResNet or off-the-shelf backbone:

1. **Depth (4 Encoder Stages + Bottleneck + 3 Decoder Stages)**:
   - Four encoder stages (`3 -> 32 -> 64 -> 128 -> 256` channels) with `2x2` max-pooling downsample the `192x192` input to `24x24` (`H/8`). This provides sufficient semantic abstraction to distinguish PCB macro-structures (board outline, connectors) from small SMD components (microchips, capacitors) while keeping parameter count compact (`3.33M`) to prevent overfitting on a 160-image dataset.
2. **Kernel Sizes (`3x3` Standard + `dilation=2` in Stage 4 & Bottleneck + `1x1` Projections)**:
   - Stacking two `3x3` convolutions per `ResidualConvBlock` achieves an effective `5x5` receptive field with fewer parameters and stronger non-linearity (`BatchNorm2d` + `SiLU`) than a single `5x5` kernel.
   - Using `dilation=2` in `enc4` and `bottleneck` expands the receptive field across the `24x24` feature map without further spatial downsampling, preserving fine spatial localization for dense mask prediction.
   - `1x1` convolutions are used in residual projection shortcuts and the final `mask_head`.
3. **Skip Connections (Intra-Block Residual + U-Net Cross-Scale Concatenation)**:
   - **Intra-block residual skips** (`1x1` projection when channel dimensions change) ensure smooth gradient flow during manual backpropagation.
   - **Cross-scale encoder-to-decoder skip connections** (`torch.cat([up(x), enc_i], dim=1)`) fuse high-resolution edge/trace details from early encoder layers with semantic context from the bottleneck, enabling sharp foreground segmentation (`0.806` validation Mask IoU).
4. **Multi-Task Loss & Optimization**:
   - **Mask**: `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss` to handle foreground/background pixel imbalance.
   - **Bounding Box**: `SmoothL1Loss + (1 - GIoU)` for scale-invariant box alignment (`0.783` validation Box IoU).
   - **Classification**: `CrossEntropyLoss(label_smoothing=0.05)` over dual `AdaptiveAvgPool2d + AdaptiveMaxPool2d` bottleneck features.
   - **Optimization**: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), gradient norm clipping (`max_norm=2.0`), `CosineAnnealingLR`, and `EarlyStopping(patience=4)`.

---

## End-to-End Demo Run (Logged Outputs)

### Phase 1: Collection, Auto-Annotation & COCO Validation
```text
2026-12-04 00:08:05,874 | INFO | Total candidate URLs collected so far: 360
2026-12-04 00:12:28,295 | INFO | Finished downloading 160 high-resolution images.
2026-12-04 00:12:28,297 | INFO | Loading Grounding DINO (IDEA-Research/grounding-dino-tiny) on cpu...
2026-12-04 00:34:09,694 | INFO | Annotated 160 / 160 images (686 total annotations)
2026-12-04 00:34:09,749 | INFO | Saved COCO JSON to data\annotations.json
2026-12-04 00:34:09,970 | INFO | COCO Schema Validation PASSED: 160 images, 686 annotations, 4 categories.
```

### Phase 1.4: OpenCV Affine Geometry Verification
```text
$ python dataset.py
Affine geometry verification PASSED.
```

### Phase 2: Custom PyTorch CNN Training (`CustomMultiTaskPCBNet`)
```text
2026-12-04 00:34:22,723 | INFO | Training CustomMultiTaskPCBNet on device: cpu
2026-12-04 00:34:22,808 | INFO | Model trainable parameters: 3,327,561
2026-12-04 00:34:49,168 | INFO | Epoch 01/08 | train_loss=1.8435 | val_loss=1.6989 | mask_IoU=0.683 | box_IoU=0.590 | cls_acc=0.438 [BEST]
2026-12-04 00:35:12,952 | INFO | Epoch 02/08 | train_loss=1.2255 | val_loss=1.2879 | mask_IoU=0.807 | box_IoU=0.735 | cls_acc=0.562 [BEST]
2026-12-04 00:35:36,954 | INFO | Epoch 03/08 | train_loss=1.0955 | val_loss=1.2424 | mask_IoU=0.800 | box_IoU=0.724 | cls_acc=0.531 [BEST]
2026-12-04 00:35:59,918 | INFO | Epoch 04/08 | train_loss=1.0385 | val_loss=1.1354 | mask_IoU=0.791 | box_IoU=0.754 | cls_acc=0.531 [BEST]
2026-12-04 00:36:25,171 | INFO | Epoch 05/08 | train_loss=0.9986 | val_loss=1.1017 | mask_IoU=0.793 | box_IoU=0.766 | cls_acc=0.594 [BEST]
2026-12-04 00:36:51,357 | INFO | Epoch 06/08 | train_loss=0.9201 | val_loss=1.0887 | mask_IoU=0.808 | box_IoU=0.775 | cls_acc=0.531 [BEST]
2026-12-04 00:37:17,297 | INFO | Epoch 07/08 | train_loss=0.9101 | val_loss=1.0777 | mask_IoU=0.804 | box_IoU=0.780 | cls_acc=0.562 [BEST]
2026-12-04 00:37:42,814 | INFO | Epoch 08/08 | train_loss=0.9204 | val_loss=1.0733 | mask_IoU=0.806 | box_IoU=0.783 | cls_acc=0.562 [BEST]
2026-12-04 00:37:42,816 | INFO | Saved training metrics log to logs\training_metrics.json
```

### Phase 3: Agentic RAG Data Auditor (`llm_auditor.py --demo`)
```text
2026-12-04 00:39:38,477 | INFO | Ingested 26 chunks into ChromaDB collection 'pcb_audit_rag'.
2026-12-04 00:40:14,476 | INFO | Executed tool 'analyze_bbox_areas' with args={'min_area_threshold': 1000.0, 'top_k_smallest': 5}
2026-12-04 00:40:29,856 | INFO | Executed tool 'analyze_class_imbalance' with args={}
================================================================================
SCENARIO 1: Identify any suspiciously small bounding boxes in the COCO dataset. Report the exact area statistics, threshold count, and smallest box examples.
Retrieved Chunks: ['dataset_summary', 'coco_imgs_151_160', 'coco_imgs_91_100', 'coco_imgs_31_40']
Tool Calls Made: ['analyze_bbox_areas']
  -> analyze_bbox_areas({'min_area_threshold': 1000.0, 'top_k_smallest': 5}):
     total_annotations=686, min=1522.8 px^2, median=354868.61 px^2, max=2264632.16 px^2,
     suspiciously_small_count=3 (relative_image_ratio < 0.005), smallest=pcb_0106.jpg (microchip, 1522.8 px^2)

================================================================================
SCENARIO 2: Audit the dataset for class imbalance across component categories and summarize how our custom CNN performed on validation IoU and accuracy.
Retrieved Chunks: ['training_summary', 'epoch_6', 'epoch_7', 'epoch_3']
Tool Calls Made: ['analyze_class_imbalance']
  -> analyze_class_imbalance({}):
     total_images=160, total_annotations=686, imbalance_ratio_max_to_min=3.51 (MODERATE)
     microchip: 239 (34.84%), circuit board: 229 (33.38%), capacitor: 150 (21.87%), connector: 68 (9.91%)
```
