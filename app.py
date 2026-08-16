"""Gradio demo — the hosted, clickable face of the project (HuggingFace Spaces).

Upload a gauge image (or use the bundled synthetic sample) and watch the pipeline
segment the water, read the level against the calibration, and flag LOW/OK/HIGH.
Runs on CPU with the classical backend and zero model downloads.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
import gradio as gr

from engine.calibrate import Calibration
from engine.pipeline import process_image
from alert.rules import AlertThresholds, evaluate

CALIB = "data/demo_public/calibration.json"


def _ensure_demo():
    if not os.path.exists(CALIB):
        from scripts.make_synthetic import make
        make()


def run(image, scene, low_m, high_m):
    _ensure_demo()
    if image is None:
        return None, {"error": "please upload an image"}
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    calib = Calibration.from_json(CALIB)
    res = process_image(bgr, calib, backend="classical", scene=scene)
    thr = AlertThresholds(low_m=float(low_m), high_m=float(high_m))
    status = evaluate(res.reading.level, thr).value
    out = res.reading.as_dict()
    out["alert_status"] = status
    annotated_rgb = cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, out


def _build():
    _ensure_demo()
    sample = "data/demo_public/synthetic_gauge.png"
    with gr.Blocks(title="live-water-level") as demo:
        gr.Markdown(
            "# live-water-level\n"
            "Read a water level off a gauge in an image. Classical OpenCV pipeline "
            "(CPU, no downloads); optional SegFormer backend in the repo. "
            "*Generic public-data reimplementation — no employer data.*"
        )
        with gr.Row():
            with gr.Column():
                img = gr.Image(label="Gauge image", type="numpy")
                scene = gr.Radio(["gauge", "open"], value="gauge", label="Scene")
                low = gr.Number(value=1.0, label="LOW threshold (m)")
                high = gr.Number(value=4.0, label="HIGH threshold (m)")
                btn = gr.Button("Read water level", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Annotated")
                out_json = gr.JSON(label="Reading")
        if os.path.exists(sample):
            gr.Examples([[sample, "gauge", 1.0, 4.0]], inputs=[img, scene, low, high])
        btn.click(run, [img, scene, low, high], [out_img, out_json])
    return demo


if __name__ == "__main__":
    _build().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
