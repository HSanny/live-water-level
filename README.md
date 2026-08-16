# live-water-level

**Read a water level off a gauge in an image or video frame — on CPU, no GPU required.**

A neural/edge fusion pipeline that segments the water, finds the graduated ruler,
crosses the two, reads the level in metres against a two-point calibration, and flags
`LOW / OK / HIGH` through a **security-guarded** alert layer.

![demo](docs/demo.png)

> *Generic, from-scratch reimplementation for portfolio purposes. **No employer, client, or PUB data/code** is used anywhere here — see [`NOTES.md`](NOTES.md).*

<!-- badges: add once the repo is on GitHub / HF Spaces
[![ci](https://github.com/<you>/live-water-level/actions/workflows/ci.yml/badge.svg)](…)
[🤗 Live demo](https://huggingface.co/spaces/<you>/live-water-level)
-->

---

## Why this exists

Reservoirs and drains are still often read by a person walking to a staff gauge.
A fixed camera already points at that gauge — so the level can be read **from the
video you already have**, with no extra sensor in the water. The hard part isn't
"detect water"; it's getting a **trustworthy number** out of messy real scenes
(glare, ripple, night, cluttered banks) and knowing when *not* to trust it.

## What it does

1. **Segment the water** — classical OpenCV by default (CPU, zero downloads); optional SegFormer/ADE20K backend.
2. **Track the waterline** — a sub-pixel brightness-step edge tracker for clean gauge walls.
3. **Fuse** — pick the right method per scene and report a confidence.
4. **Locate the gauge & calibrate** — two-point pixel→metre mapping (optional OCR cross-check).
5. **Read & alert** — emit `{level, unit, confidence, method, timestamp}` and evaluate thresholds through an **allow-list-guarded** dispatcher.

## Quickstart

```bash
make install      # pip install -r requirements.txt
make demo         # generate synthetic data + run the pipeline → annotated.png
make test         # run the test suite (engine + alert-guard tests)
make app          # launch the Gradio demo at http://localhost:7860
```

Docker:

```bash
docker build -t live-water-level .
docker run -p 7860:7860 live-water-level      # open http://localhost:7860
```

CLI on your own image:

```bash
python -m engine.pipeline path/to/frame.png --calib data/demo_public/calibration.json --out annotated.png
```

## Architecture

```mermaid
flowchart LR
    A[Image / clip / RTSP] --> S[Water segmentation<br/>classical · optional SegFormer]
    A --> E[Edge tracker<br/>sub-pixel brightness step]
    S --> F[Fuse<br/>pick per scene + confidence]
    E --> F
    A --> G[Locate gauge<br/>ticks + optional OCR]
    F --> X[Cross surface ∩ ruler]
    G --> X
    X --> C[Calibrate<br/>2-point pixel→metre]
    C --> R[Reading<br/>level · conf · timestamp]
    R --> AL[Alert layer<br/>validated thresholds + allow-list guard]
```

## Method — two detectors, matched to the scene

Water looks different in different views, so the pipeline runs two complementary
detectors and fuses them:

| Method | Strength | Clean gauge / wall | Open / cluttered water |
|---|---|---|---|
| **Neural / classical segmentation** | robust *"where is the water"* | good context | **tracks the water ✓** |
| **Brightness-step edge** | precise sub-pixel waterline | **~1 px reading ✓** | can lock the horizon ✗ |

**Rule:** a reservoir gauge is a clean vertical wall → use the **edge** reading with
segmentation for context. Open scenes → trust **segmentation**. When the two agree
within tolerance, the reading is averaged and confidence is high; when they disagree,
the scene-matched method wins and confidence drops.

## Results

On the bundled synthetic gauge (ground-truth waterline = **2.00 m**):

| Metric | Value |
|---|---|
| Read level | **2.02 m** (fused-agree, confidence 0.99) |
| Waterline error | ~1 px (both detectors within tolerance) |

*Measured on this repo's synthetic demo data.* Published staff-gauge CV studies
(SegNet / YOLOv5s) report ~**1–7 cm RMSE** on real reservoir frames after
site fine-tuning — the roadmap below is the path to that on real data.

## Model & training

- **[`MODEL_CARD.md`](MODEL_CARD.md)** — architecture, training recipe, intended use, limitations, and results.
- **[`TRAINING.md`](TRAINING.md)** — the tuning recipe, hyperparameters, design evolution, and reproducible evaluation charts.
- **[`training/train.py`](training/train.py)** — the DeepLabV3-MobileNetV3 recipe, runnable on **public** data.

The neural segmenter's **architecture and recipe are shared; trained weights are not**
(they were produced on proprietary data). The demo needs no proprietary model — it
runs on the classical pipeline plus, optionally, public off-the-shelf SegFormer
weights. Evaluation charts above are produced by `make eval` on synthetic data.

## Secure by design — the alert layer

The alert path is deliberately small and **tested to prove its guarantee**:

- Thresholds are **validated** (`pydantic`) — a malformed config is rejected, not silently mis-fired.
- Dispatch only ever reaches an **allow-listed channel**; any attempt to send elsewhere is **blocked and audited**, never delivered.
- Every decision is written to an append-only **audit log**.

`tests/test_alert.py` asserts that a non-allow-listed channel is blocked *and that the
sender is never called* — the guarantee is demonstrable, not just claimed.

## Optional neural backends

Install `requirements-optional.txt` to enable:

- **SegFormer** water segmentation (`engine/segment.py: segment_segformer`)
- **EasyOCR** gauge-number cross-check (`engine/gauge.py: read_ticks_ocr`)

## Roadmap

- [ ] Live-video (RTSP / clip) mode with temporal smoothing
- [ ] Fine-tune segmentation on public reservoir frames (glare / night / fouling)
- [ ] OCR self-verification of calibration
- [ ] IR / low-light path for 24h coverage
- [ ] Deploy live on HuggingFace Spaces

## License

MIT — see [`LICENSE`](LICENSE).
