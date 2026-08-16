"""Engine tests: the classical pipeline reads the synthetic gauge within tolerance."""
import numpy as np
import cv2
import pytest

from scripts.make_synthetic import make
from engine.calibrate import Calibration
from engine.pipeline import process_image
from engine.segment import segment_classical, waterline_from_mask
from engine.edge import waterline_edge


@pytest.fixture(scope="module")
def synthetic():
    img_path, calib_path = make(waterline_row=300)
    bgr = cv2.imread(img_path)
    calib = Calibration.from_json(calib_path)
    return bgr, calib


def test_segmentation_finds_waterline(synthetic):
    bgr, _ = synthetic
    mask = segment_classical(bgr)
    row = waterline_from_mask(mask)
    assert row is not None
    assert abs(row - 300) <= 15  # within 15 px of ground truth


def test_edge_finds_waterline(synthetic):
    bgr, _ = synthetic
    row, conf = waterline_edge(bgr)
    assert row is not None
    assert abs(row - 300) <= 15
    assert 0.0 <= conf <= 1.0


def test_pipeline_reading_is_accurate(synthetic):
    bgr, calib = synthetic
    res = process_image(bgr, calib, backend="classical", scene="gauge")
    # true level at row 300 is 2.00 m; allow +/- 0.3 m
    assert 1.7 <= res.reading.level <= 2.3
    assert res.reading.unit == "m"
    assert res.annotated.shape == bgr.shape
    assert 0.0 <= res.reading.confidence <= 1.0
