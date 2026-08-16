"""Sub-pixel brightness-step waterline tracker.

On a clean gauge/wall the waterline is a strong horizontal brightness step
(bright dry wall above, darker water below). For each column we find the row of
maximum downward gradient, then take a robust (median) estimate across columns.
Good to ~1 px on clean scenes; wrong on open/cluttered water (locks the horizon),
which is why we fuse it with segmentation.
"""
from __future__ import annotations
import numpy as np
import cv2


def waterline_edge(bgr: np.ndarray, roi=None) -> tuple[int | None, float]:
    """Return (waterline_row, confidence 0..1).

    roi: optional (x0, x1) column band to restrict the search to the gauge wall.
    """
    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)

    x0, x1 = (roi if roi else (0, gray.shape[1]))
    band = gray[:, x0:x1]
    # vertical derivative: positive where it gets DARKER going down (dry -> water)
    dy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
    step = -dy  # bright-above/dark-below => large positive step
    per_col_row = np.argmax(step, axis=0)
    per_col_val = step.max(axis=0)

    # keep only columns with a clear step (robust to flat/cluttered columns)
    thresh = np.percentile(per_col_val, 60)
    good = per_col_val >= max(thresh, 1e-3)
    if good.sum() < max(3, 0.1 * band.shape[1]):
        return None, 0.0

    rows = per_col_row[good].astype(np.float32)
    row = float(np.median(rows))
    # confidence: agreement of the good columns (tight distribution => high conf)
    spread = np.std(rows)
    conf = float(np.clip(1.0 - spread / (0.1 * gray.shape[0] + 1e-6), 0.0, 1.0))
    return int(round(row)), conf
