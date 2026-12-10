"""MNIST prior samples from the 2026-10-24 ViT-S/8 query 4x16 sweep (idl_project/artifacts/mnist_query4_det_sweep_20261024).
Both models: Gaussian encoder; VAE = KL, SIGReg = SIGReg on sampled z (256 slices). Same lambda 1e-4, seed 42.
Generation for both: z ~ N(0, I) -> decoder. Usage: python make_pair_vit.py out.png"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/lshDATA/lshCOWORK/Cowork1/jiho/idl_project/artifacts/mnist_query4_det_sweep_20261024/runs")
PANELS = [("VAE (KL)", "query_kl_lambda0.0001_seed42"), ("SIGReg (ours)", "query_sigreg_lambda0.0001_seed42")]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.2))
for ax, (name, run) in zip(axes, PANELS):
    img = np.asarray(Image.open(RUNS / run / "val" / "prior.png").convert("RGB"))
    mse = json.load(open(RUNS / run / "val" / "metrics.json"))["mse_mean"]
    ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{name}\n", fontsize=14, color="#191919", fontweight="bold")
    ax.text(.5, 1.015, f"recon MSE {mse:.4f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5, color="#666666")
fig.suptitle("MNIST samples: z ~ N(0, I) → decoder (same procedure for both)", fontsize=12, color="#191919", y=.995)
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(sys.argv[1], dpi=150, facecolor="white"); print("saved")
