"""Two-point pixel->metre calibration.

A gauge is calibrated once per camera by marking two reference graduations
(pixel row, physical metre value). We fit a linear map and interpolate any
waterline pixel to a metre reading. Calibration lives in a small JSON file so it
is reusable and auditable.
"""
from __future__ import annotations
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Calibration:
    p1_row: float
    p1_metre: float
    p2_row: float
    p2_metre: float

    def pixel_to_metre(self, row: float) -> float:
        dr = (self.p2_row - self.p1_row)
        if abs(dr) < 1e-9:
            raise ValueError("calibration points share a row; cannot interpolate")
        slope = (self.p2_metre - self.p1_metre) / dr
        return self.p1_metre + (row - self.p1_row) * slope

    @staticmethod
    def from_json(path: str) -> "Calibration":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        pts = d["points"]
        if len(pts) < 2:
            raise ValueError("calibration needs two points")
        (r1, m1), (r2, m2) = pts[0], pts[1]
        return Calibration(float(r1), float(m1), float(r2), float(m2))

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {"points": [[self.p1_row, self.p1_metre], [self.p2_row, self.p2_metre]]},
                fh,
                indent=2,
            )
