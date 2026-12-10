"""MNIST prior samples, VAE vs SIGReg, cropped from vae_prior.png / sigreg_prior.png (early exploratory runs).
Both panels: z ~ N(0, I), decoded; no post-hoc sampler. Usage: python make_pair.py out.png"""
import sys
from PIL import Image
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [(187, 662), (754, 1229), (1321, 1796), (1888, 2363)]
COLS = [(204, 654), (777, 1227)]
def crop(f, r, c):
    (y0, y1), (x0, x1) = ROWS[r], COLS[c]
    return np.asarray(Image.open(f).convert("RGB").crop((x0, y0 + 24, x1, y1 + 1)))

PANELS = [("VAE (KL)", "recon MSE 0.0094", crop("vae_prior.png", 2, 0)),      # KL weight 3e-05
          ("SIGReg (ours)", "recon MSE 0.0076", crop("sigreg_prior.png", 1, 1))]  # lambda 2e-05
fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.2))
for ax, (name, sub, img) in zip(axes, PANELS):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{name}\n", fontsize=14, color="#191919", fontweight="bold")
    ax.text(.5, 1.015, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5, color="#666666")
fig.suptitle("MNIST samples: z ~ N(0, I) → decoder (same procedure for both)", fontsize=12, color="#191919", y=.995)
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(sys.argv[1], dpi=150, facecolor="white"); print("saved")
