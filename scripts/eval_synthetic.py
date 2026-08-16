"""Evaluate the classical pipeline over many synthetic frames with known waterlines.

Produces REAL, reproducible metrics + charts (no proprietary data, no trained
weights). This is the honest evaluation of what's actually in this public repo;
production neural-model numbers are cited separately in MODEL_CARD.md as prior-work
achievements.

Run:  python scripts/eval_synthetic.py --n 200
"""
from __future__ import annotations
import os
import json
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.make_synthetic import render_gauge, CALIB_POINTS
from engine.calibrate import Calibration
from engine.pipeline import process_image

NAVY = "#2F5496"
ACCENT = "#e08a1e"
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def _calib() -> Calibration:
    (r1, m1), (r2, m2) = CALIB_POINTS
    return Calibration(r1, m1, r2, m2)


def run(n: int = 200, seed: int = 7) -> dict:
    os.makedirs(DOCS, exist_ok=True)
    rng = np.random.default_rng(seed)
    calib = _calib()
    true_rows, pred_rows, true_m, pred_m = [], [], [], []
    for i in range(n):
        wl = int(rng.integers(120, 401))
        img = render_gauge(wl, seed=int(rng.integers(0, 1_000_000)))
        res = process_image(img, calib, backend="classical", scene="gauge")
        true_rows.append(wl)
        pred_rows.append(res.reading.waterline_row)
        true_m.append(calib.pixel_to_metre(wl))
        pred_m.append(res.reading.level)

    true_rows = np.array(true_rows); pred_rows = np.array(pred_rows)
    true_m = np.array(true_m); pred_m = np.array(pred_m)
    px_err = pred_rows - true_rows
    abs_px = np.abs(px_err)
    m_err = np.abs(pred_m - true_m)

    metrics = {
        "frames": int(n),
        "median_abs_px_error": round(float(np.median(abs_px)), 2),
        "p90_abs_px_error": round(float(np.percentile(abs_px, 90)), 2),
        "within_3px_pct": round(float((abs_px <= 3).mean() * 100), 1),
        "mae_metre": round(float(np.mean(m_err)), 3),
        "within_0_1m_pct": round(float((m_err <= 0.1).mean() * 100), 1),
        "note": "Classical pipeline on synthetic gauge frames. No trained weights, no proprietary data.",
    }
    with open(os.path.join(DOCS, "eval_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    _chart_pred_vs_true(true_m, pred_m)
    _chart_error_hist(px_err)
    _chart_error_by_level(true_m, m_err)
    return metrics


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color="#1a2a4a", fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color="#e6eaf1", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _chart_pred_vs_true(true_m, pred_m):
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=130)
    lo, hi = 0, max(true_m.max(), pred_m.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color="#9aa7bd", ls="--", lw=1, label="ideal (y=x)")
    ax.scatter(true_m, pred_m, s=14, color=NAVY, alpha=0.7, edgecolor="white", linewidth=0.3, label="frames")
    _style(ax, "Predicted vs true water level", "True level (m)", "Predicted level (m)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, "eval_pred_vs_true.png")); plt.close(fig)


def _chart_error_hist(px_err):
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=130)
    ax.hist(px_err, bins=25, color=NAVY, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=ACCENT, lw=1.4, label="zero error")
    _style(ax, "Waterline pixel-error distribution", "Predicted − true (px)", "Frames")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, "eval_error_hist.png")); plt.close(fig)


def _chart_error_by_level(true_m, m_err):
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=130)
    bins = np.linspace(true_m.min(), true_m.max(), 7)
    idx = np.digitize(true_m, bins)
    centers, means = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.any():
            centers.append((bins[b - 1] + bins[b]) / 2)
            means.append(np.mean(m_err[sel]))
    ax.bar(centers, means, width=(bins[1] - bins[0]) * 0.8, color=NAVY, alpha=0.85)
    _style(ax, "Mean abs error by water level", "True level (m)", "Mean abs error (m)")
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, "eval_error_by_level.png")); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    m = run(args.n)
    print(json.dumps(m, indent=2))
