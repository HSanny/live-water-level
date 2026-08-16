"""The structured reading emitted per frame."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone


@dataclass
class Reading:
    level: float          # metres
    unit: str
    confidence: float     # 0..1
    method: str
    waterline_row: float  # pixel
    timestamp: str

    @staticmethod
    def make(level: float, confidence: float, method: str, waterline_row: float) -> "Reading":
        return Reading(
            level=round(float(level), 3),
            unit="m",
            confidence=round(float(confidence), 3),
            method=method,
            waterline_row=round(float(waterline_row), 1),
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def as_dict(self) -> dict:
        return asdict(self)
