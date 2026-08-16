"""Threshold rules — validated, not free-form.

Thresholds are validated with pydantic so a malformed config is rejected at the
boundary instead of silently mis-firing alerts.
"""
from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, model_validator


class AlertStatus(str, Enum):
    LOW = "LOW"
    OK = "OK"
    HIGH = "HIGH"


class AlertThresholds(BaseModel):
    low_m: float
    high_m: float

    @model_validator(mode="after")
    def _check(self):
        if self.high_m <= self.low_m:
            raise ValueError("high_m must be greater than low_m")
        return self


def evaluate(level_m: float, thr: AlertThresholds) -> AlertStatus:
    if level_m <= thr.low_m:
        return AlertStatus.LOW
    if level_m >= thr.high_m:
        return AlertStatus.HIGH
    return AlertStatus.OK
