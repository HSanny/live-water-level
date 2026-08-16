"""End-to-end: image -> water mask -> waterline (2 methods) -> fuse -> calibrate -> reading.

Also renders an annotated image (waterline + level badge) for the demo.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

from .segment import segment_classical, segment_segformer, waterline_from_mask
from .edge import waterline_edge
from .gauge import locate_gauge
from .fuse import fuse
from .calibrate import Calibration
from .reading import Reading


@dataclass
class PipelineResult:
    reading: Reading
    annotated: np.ndarray
    mask: np.ndarray
    gauge_roi: Optional[tuple]


def process_image(
    bgr: np.ndarray,
    calibration: Calibration,
    backend: str = "classical",
    scene: str = "gauge",
) -> PipelineResult:
    if bgr is None or bgr.size == 0:
        raise ValueError("empty image")

    gauge_roi = locate_gauge(bgr)

    if backend == "segformer":
        mask = segment_segformer(bgr)
    else:
        mask = segment_classical(bgr)
    seg_row = waterline_from_mask(mask)

    # The edge tracker must read the CLEAN WALL, not the graduated ruler (its ticks
    # look like waterlines). Search the wall band to the side of the gauge column.
    wall_roi = _wall_band(bgr.shape[1], gauge_roi)
    edge_row, edge_conf = waterline_edge(bgr, roi=wall_roi)

    fused = fuse(seg_row, edge_row, edge_conf, scene=scene)
    level = calibration.pixel_to_metre(fused.row)
    reading = Reading.make(level, fused.confidence, fused.method, fused.row)

    annotated = _annotate(bgr, fused.row, reading, gauge_roi)
    return PipelineResult(reading=reading, annotated=annotated, mask=mask, gauge_roi=gauge_roi)


def _wall_band(width: int, gauge_roi) -> tuple:
    """Pick a clean wall column band away from the ruler for the edge tracker."""
    if not gauge_roi:
        return (0, width)
    gx0, gx1 = gauge_roi
    right = width - (gx1 + 5)
    left = gx0 - 5
    if right >= left and right > 20:          # prefer the wall to the right of the ruler
        return (min(gx1 + 5, width - 1), width)
    if left > 20:                              # else the wall to the left
        return (0, max(1, gx0 - 5))
    return (0, width)


def _annotate(bgr, row, reading: Reading, gauge_roi) -> np.ndarray:
    out = bgr.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    if gauge_roi:
        cv2.rectangle(out, (gauge_roi[0], 0), (gauge_roi[1], h - 1), (0, 200, 255), 1)
    if row == row:  # not NaN
        y = int(round(row))
        cv2.line(out, (0, y), (w, y), (0, 0, 255), 2)
        cv2.putText(out, f"{reading.level:.2f} m", (10, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    badge = f"level={reading.level:.2f}m  conf={reading.confidence:.2f}  [{reading.method}]"
    cv2.rectangle(out, (0, h - 24), (w, h), (32, 32, 32), -1)
    cv2.putText(out, badge, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _cli():  # pragma: no cover
    import argparse, json, os
    ap = argparse.ArgumentParser(description="Read a water level from a gauge image.")
    ap.add_argument("image")
    ap.add_argument("--calib", default="data/demo_public/calibration.json")
    ap.add_argument("--backend", default="classical", choices=["classical", "segformer"])
    ap.add_argument("--scene", default="gauge", choices=["gauge", "open"])
    ap.add_argument("--out", default="annotated.png")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.image}")
    calib = Calibration.from_json(args.calib)
    res = process_image(bgr, calib, backend=args.backend, scene=args.scene)
    cv2.imwrite(args.out, res.annotated)
    print(json.dumps(res.reading.as_dict(), indent=2))
    print(f"annotated -> {os.path.abspath(args.out)}")


if __name__ == "__main__":  # pragma: no cover
    _cli()
