"""Locate the graduated gauge (ruler) column in the frame.

For the classical path we detect the vertical band with the highest density of
short horizontal dark marks (tick graduations). This is used for annotation and to
give the edge tracker a column ROI. OCR of printed numbers is an optional add-on
(EasyOCR) documented in the README; it is not required for a reading because the
pixel->metre mapping comes from calibration.json.
"""
from __future__ import annotations
import numpy as np
import cv2


def locate_gauge(bgr: np.ndarray) -> tuple[int, int] | None:
    """Return (x0, x1) column range of the gauge band, or None if not found."""
    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr
    # dark marks
    dark = (gray < np.percentile(gray, 25)).astype(np.uint8)
    # horizontal tick emphasis
    horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    col_density = horiz.mean(axis=0)
    if col_density.max() <= 0:
        return None
    # smooth and pick the peak band
    k = max(5, gray.shape[1] // 40)
    smooth = np.convolve(col_density, np.ones(k) / k, mode="same")
    peak = int(np.argmax(smooth))
    thr = 0.4 * smooth[peak]
    left = peak
    while left > 0 and smooth[left] > thr:
        left -= 1
    right = peak
    while right < len(smooth) - 1 and smooth[right] > thr:
        right += 1
    if right - left < 3:
        return None
    return int(left), int(right)


def read_ticks_ocr(bgr: np.ndarray, roi=None):  # pragma: no cover - optional dependency
    """Optional: OCR printed gauge numbers with EasyOCR to self-verify calibration.

    Returns a list of (row_pixel, value) it managed to read. Import is lazy so the
    core pipeline never depends on EasyOCR/torch.
    """
    import easyocr  # noqa: WPS433

    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(bgr)
    out = []
    for box, text, conf in results:
        t = text.strip().replace(",", ".")
        try:
            val = float(t)
        except ValueError:
            continue
        ys = [p[1] for p in box]
        out.append((int(sum(ys) / len(ys)), val))
    return out
