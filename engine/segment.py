"""Water-region segmentation.

Two backends:
  - classical (default): pure OpenCV, runs on CPU with zero downloads.
  - segformer (optional): HuggingFace SegFormer/ADE20K, lazy-imported only if requested.

Both return a boolean water mask (True = water) the same H×W as the input.
"""
from __future__ import annotations
import numpy as np
import cv2


def segment_classical(bgr: np.ndarray) -> np.ndarray:
    """Classical water segmentation.

    Heuristic: water in a gauge scene is darker and/or bluer than the dry wall.
    We combine a darkness cue (low L in LAB) with a blue-dominance cue, then clean
    the mask morphologically and keep the largest bottom-anchored component.
    """
    bgr = _ensure_bgr(bgr)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    # local contrast so it survives lighting changes
    L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
    dark = L < np.percentile(L, 45)

    b, g, r = cv2.split(bgr.astype(np.int16))
    blueish = (b - r) > 10  # water often skews blue vs a grey wall

    mask = (dark | blueish).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    mask = _keep_bottom_component(mask)
    return mask > 0


def segment_segformer(bgr: np.ndarray, model_name: str = "nvidia/segformer-b1-finetuned-ade-512-512") -> np.ndarray:
    """Optional neural segmentation. Lazy-imports torch/transformers.

    Returns the water/lake/sea/river classes from ADE20K as a boolean mask.
    """
    import torch  # noqa: WPS433 (optional dependency)
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    bgr = _ensure_bgr(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    proc = SegformerImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name).eval()
    inputs = proc(images=rgb, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    up = torch.nn.functional.interpolate(
        logits, size=rgb.shape[:2], mode="bilinear", align_corners=False
    )
    labels = up.argmax(1)[0].cpu().numpy()
    # ADE20K water-like class ids: water(21), sea(26), river(60), lake(128), waterfall(113)
    water_ids = {21, 26, 60, 113, 128}
    return np.isin(labels, list(water_ids))


def waterline_from_mask(mask: np.ndarray, min_coverage: float = 0.5) -> int | None:
    """Topmost row (scanning down) where water coverage first exceeds min_coverage."""
    if mask is None or mask.size == 0:
        return None
    coverage = mask.mean(axis=1)  # fraction of water per row
    rows = np.where(coverage >= min_coverage)[0]
    if rows.size == 0:
        return None
    return int(rows.min())


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _keep_bottom_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected component that touches the bottom edge."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    h = mask.shape[0]
    best, best_area = 0, 0
    for i in range(1, n):
        top = stats[i, cv2.CC_STAT_TOP]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        touches_bottom = (top + height) >= h - 2
        if touches_bottom and area > best_area:
            best, best_area = i, area
    if best == 0:
        return mask
    return np.where(labels == best, 255, 0).astype(np.uint8)
