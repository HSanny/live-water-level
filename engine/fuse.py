"""Fuse the two waterline estimates into one, with a confidence.

Rule of thumb from the field:
  - A reservoir gauge is a clean vertical wall -> the edge tracker gives the precise
    reading; segmentation supplies robust context.
  - Open / cluttered water -> segmentation is trustworthy; the edge tracker may lock
    the horizon, so we down-weight it.

If the two agree (within tol), we average and report high confidence. If they
disagree, we prefer the method matched to the scene and lower the confidence.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class FusedWaterline:
    row: float
    confidence: float
    method: str


def fuse(seg_row, edge_row, edge_conf, scene: str = "gauge", tol_px: int = 12) -> FusedWaterline:
    if seg_row is None and edge_row is None:
        return FusedWaterline(row=float("nan"), confidence=0.0, method="none")
    if seg_row is None:
        return FusedWaterline(float(edge_row), 0.5 * edge_conf, "edge-only")
    if edge_row is None:
        return FusedWaterline(float(seg_row), 0.5, "segmentation-only")

    agree = abs(seg_row - edge_row) <= tol_px
    if agree:
        return FusedWaterline((seg_row + edge_row) / 2.0, min(1.0, 0.6 + 0.4 * edge_conf), "fused-agree")

    # disagreement: pick per scene
    if scene == "gauge":
        return FusedWaterline(float(edge_row), 0.5 * edge_conf, "edge (gauge scene)")
    return FusedWaterline(float(seg_row), 0.5, "segmentation (open scene)")
