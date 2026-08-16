# Model card — live-water-level

## Overview

`live-water-level` reads a water level from a gauge image/frame. It has two model
components:

1. **Classical CV pipeline (shipped in this repo).** Segmentation + a sub-pixel
   brightness-step edge tracker + two-point calibration. No trained weights, runs on
   CPU. All metrics below for this component are **measured in this repo** on
   synthetic data and are fully reproducible (`python -m scripts.eval_synthetic`).
2. **Neural water segmentation (architecture + recipe only).** A fine-tuned
   **DeepLabV3-MobileNetV3** binary water segmenter, with **SegFormer/ADE20K** as an
   off-the-shelf alternative. The *architecture, training recipe and aggregate
   metrics* are documented here; **the trained weights are NOT distributed** — see
   *Provenance & IP* below.

## Inputs / outputs

- **Input:** a BGR image (or video frame) of a gauge/wall scene + a two-point
  `calibration.json` (`[pixel_row, metre]` × 2).
- **Output:** `{level (m), unit, confidence, method, waterline_row, timestamp}`, an
  annotated image, and an optional `LOW/OK/HIGH` alert via a guarded dispatcher.

## Architecture

| Component | Model | Notes |
|---|---|---|
| Neural segmentation (primary) | DeepLabV3 + MobileNetV3-Large backbone | binary water mask; small enough for CPU/edge after export |
| Neural segmentation (alt) | SegFormer-B1 (ADE20K) | off-the-shelf **public** weights, loaded at runtime — nothing uploaded |
| Waterline (precise) | brightness-step edge tracker | sub-pixel on clean wall; classical, no training |
| Calibration | 2-point linear pixel→metre | reusable per camera |

## Training recipe (neural segmenter)

Generic, published technique — reproducible on **public** data with
`training/train.py` (see `training/README.md`).

| Setting | Value |
|---|---|
| Loss | BCE + soft Dice |
| Optimiser | AdamW |
| LR schedule | cosine annealing with warmup |
| Augmentation | random fl/crop, photometric (brightness/contrast), light geometric |
| Labels | binary water masks (e.g. CVAT-exported) |
| Precision | mixed precision (AMP) when a GPU is present |

## Evaluation

**This repo — classical pipeline, measured on 200 synthetic frames** (reproducible):

| Metric | Value |
|---|---|
| Median absolute waterline error | **1 px** |
| Frames within ±3 px | **99%** |
| Mean absolute level error | **0.085 m** |
| Frames within ±0.1 m | **99%** |

![pred vs true](docs/eval_pred_vs_true.png)
![error histogram](docs/eval_error_hist.png)

**Production results — prior applied work (labelled claims; weights & data NOT distributed):**

- DeepLabV3-MobileNetV3 water segmentation: **validation IoU 0.841**.
- Evaluated on 380+ real frames: **median absolute error 8.3 cm**, **53% within ±10 cm**.
- Calibration-robustness fix: max error **108 cm → 23 cm**, within-10 cm **93% → 97%** (zero regressions).
- Live-video reservoir prototype: **~1 px** waterline error, **correlation 0.9999** vs ground truth.

> These production figures come from applied work on proprietary data and are stated
> as achievements only — no trained weights, source data, or client identifiers are
> included in this repository.

## Intended use / limitations

- **Intended:** reading water level from a static camera on a graduated gauge/wall;
  research, prototyping, and portfolio demonstration.
- **Out of scope:** safety-critical flood decisions without site calibration and
  validation; scenes with no visible gauge; heavy occlusion/whiteout.
- **Known limits:** the edge tracker needs a clean wall (it can lock the horizon in
  open water — that's why segmentation fusion exists); night/glare/fouling need the
  fine-tuned neural path.

## Provenance & IP

Trained weights produced on proprietary data are **deliberately excluded** and
git-ignored. What is shared is generic and reproducible: the classical pipeline, the
model **architecture and training recipe**, aggregate metrics, and a training script
that runs on **public** datasets. The live demo needs **no proprietary model** — it
uses the classical pipeline plus, optionally, public off-the-shelf SegFormer weights.
See `NOTES.md`.
