# Training & tuning showcase

This documents *how* the water segmenter is trained and tuned, and shows the
**reproducible** evaluation of the classical pipeline that ships in this repo. It
does **not** include any trained weights or proprietary data — see `MODEL_CARD.md`.

## The recipe

A DeepLabV3 + MobileNetV3-Large binary water segmenter, trained with a **BCE + soft
Dice** objective (Dice handles class imbalance — water is often a minority of pixels),
**AdamW** with **cosine-annealing** LR + warmup, and photometric/geometric
augmentation for robustness to lighting and camera changes. Full script:
`training/train.py` (runs on **public** image/mask folders — see `training/README.md`).

## Hyperparameters (defaults)

| Hyperparameter | Value |
|---|---|
| Backbone | MobileNetV3-Large (ImageNet-pretrained) |
| Loss | 0.5·BCE + 0.5·softDice |
| Optimiser | AdamW (lr 3e-4, wd 1e-4) |
| Schedule | cosine annealing, 3-epoch warmup |
| Batch / epochs | 8 / 50 (early-stop on val IoU) |
| Augmentation | h-flip, random resized crop, brightness/contrast jitter |
| Precision | AMP (mixed) on GPU |

## Design evolution (why the current design)

| Stage | Approach | Why it was superseded |
|---|---|---|
| v1 | Flood / no-flood **image classification** (CNN, then CNN+SVM) | a yes/no label can't give a *metre reading* operators can act on |
| v2 | **Classical VML** ruler reading (edge + calibration) | interpretable and gives real metres; but single-method is brittle to scene type |
| v3 | **Fusion** — segmentation + edge, picked per scene | robust across clean-gauge and open-water; the current design |
| +  | Still-image → **live RTSP video** with temporal smoothing | continuous monitoring from existing cameras |

## Evaluation (reproducible, this repo)

Classical pipeline over 200 synthetic frames with known waterlines
(`python -m scripts.eval_synthetic --n 200`):

| Metric | Value |
|---|---|
| Median absolute waterline error | **1 px** |
| Frames within ±3 px | **99%** |
| Mean absolute level error | **0.085 m** |
| Frames within ±0.1 m | **99%** |

![pred vs true](docs/eval_pred_vs_true.png)
![error by level](docs/eval_error_by_level.png)

*(Production neural-model curves are not shown — they were produced on proprietary
data. The numbers achieved there are listed as labelled claims in `MODEL_CARD.md`.)*

## Reproduce

```bash
make eval                     # classical pipeline metrics + charts (this repo)
# neural training on PUBLIC data:
pip install -r requirements-optional.txt
python training/train.py --images data/public/images --masks data/public/masks
```
