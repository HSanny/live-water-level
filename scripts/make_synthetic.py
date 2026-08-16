"""Generate synthetic gauge scenes + calibration, so the demo runs offline.

Deliberately simple, self-generated data — NO employer/client imagery. Exposes
`render_gauge()` so the evaluation harness can create many frames with known
ground-truth waterlines.
"""
from __future__ import annotations
import os
import json
import numpy as np
import cv2

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "demo_public")

# Fixed demo calibration: (pixel_row, metre). Bottom=0 m, near-top=6 m.
CALIB_POINTS = [[400.0, 0.0], [100.0, 6.0]]


def render_gauge(waterline_row: int = 300, w: int = 480, h: int = 480, seed: int | None = None) -> np.ndarray:
    """Return a synthetic BGR gauge image with water up to `waterline_row`."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 205, np.uint8)
    noise = rng.integers(-6, 6, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    gx0, gx1 = 40, 78
    cv2.rectangle(img, (gx0, 0), (gx1, h), (225, 225, 225), -1)
    for y in range(20, h, 40):
        cv2.line(img, (gx0, y), (gx1, y), (30, 30, 30), 2)  # major ticks

    wl = int(np.clip(waterline_row, 5, h - 5))
    water = img[wl:h, :].astype(np.int16)
    water[:, :, 0] = np.clip(water[:, :, 0] + 40, 0, 255)  # bluer
    water[:, :, 1] = np.clip(water[:, :, 1] - 40, 0, 255)
    water[:, :, 2] = np.clip(water[:, :, 2] - 70, 0, 255)  # darker
    img[wl:h, :] = water.astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make(waterline_row: int = 300) -> tuple[str, str]:
    os.makedirs(OUT_DIR, exist_ok=True)
    img = render_gauge(waterline_row, seed=0)
    img_path = os.path.abspath(os.path.join(OUT_DIR, "synthetic_gauge.png"))
    cv2.imwrite(img_path, img)
    calib_path = os.path.abspath(os.path.join(OUT_DIR, "calibration.json"))
    with open(calib_path, "w", encoding="utf-8") as fh:
        json.dump({"points": CALIB_POINTS, "note": "synthetic demo calibration"}, fh, indent=2)
    return img_path, calib_path


if __name__ == "__main__":
    ip, cp = make()
    print("wrote", ip)
    print("wrote", cp)
