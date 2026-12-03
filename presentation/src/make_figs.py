"""Figures for the 5-minute project video deck.

usage: python make_figs.py   (reads ../data/*.npz exported by viz_export.py, writes ../figs/)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch
import numpy as np
from PIL import Image
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DATA, FIGS = HERE.parent / "data", HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)

INK = "#16213E"
GRAY = "#6B7280"
LIGHT = "#E5E7EB"
VAE = "#C2410C"
MMD = "#7C3AED"
SIG = "#0F9488"
VIS = "#2563EB"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                     "text.color": INK})


def npz(run):
    return np.load(DATA / f"{run}.npz")


def tiles(imgs, rows, cols, scale=4, pad=2):
    """uint8 [N,32,32,3] -> one PIL image grid with white gaps, nearest-neighbour upscaled."""
    h = w = 32 * scale
    canvas = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), "white")
    for i in range(rows * cols):
        im = Image.fromarray(imgs[i]).resize((w, h), Image.NEAREST)
        canvas.paste(im, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    return canvas


# 1) image strips and sample grids ---------------------------------------------------------------
real = np.load(DATA / "real_val16.npy")
tiles(real, 1, 4, scale=4, pad=6).save(FIGS / "strip_real.png")
tiles(real, 2, 8, scale=3, pad=4).save(FIGS / "strip_cifar16.png")
tiles(npz("B_conv_d64_vae_l1_e100_s0")["rec"], 1, 4, scale=4, pad=6).save(FIGS / "strip_recon.png")
tiles(npz("B_conv_d64_vae_l1_e100_s0")["prior"][16:], 1, 4, scale=4, pad=6).save(FIGS / "strip_prior_vae.png")
grids = {
    "grid_ae_d64": "B_conv_d64_ae_e100_s0",
    "grid_vae1_d64": "B_conv_d64_vae_l1_e100_s0",
    "grid_vae_matched_d64": "B_conv_d64_vae_l17.4_e100_s0",
    "grid_mmd_d64": "B_conv_d64_wae_l1020_e100_s0",
    "grid_sigreg_d64": "B_conv_d64_sigreg_l1960_e100_s0",
    "grid_visreg_d64": "B_conv_d64_visreg_l2050_e100_s0",
    "grid_sigreg_d256": "B256_conv_d256_sigreg_l100_e100_s0",
    "grid_vae1_d256": "B256_conv_d256_vae_l1_e100_s0",
}
for name, run in grids.items():
    tiles(npz(run)["prior"], 3, 3, scale=4, pad=4).save(FIGS / f"{name}.png")


# 2) "latents of a plain autoencoder vs N(0,I)" (real AE latents, two random directions) --------------
ae = npz("B_conv_d64_ae_e100_s0")
pr = ae["proj_rand"]
fig, ax = plt.subplots(figsize=(5.2, 5.0))
rng = np.random.default_rng(0)
idx = rng.choice(pr.shape[0], 2500, replace=False)
ax.scatter(pr[idx, 0], pr[idx, 1], s=6, color=GRAY, alpha=0.45, lw=0, label="latents of real images")
g = rng.standard_normal((2500, 2))
ax.scatter(g[:, 0], g[:, 1], s=6, color=SIG, alpha=0.8, lw=0, label="samples from N(0, I)")
lim = np.percentile(np.abs(pr[:, :2]), 99.5) * 1.05
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=12, markerscale=3)
ax.set_title("Plain autoencoder (no regularizer)", fontsize=14, color=INK)
fig.tight_layout(); fig.savefig(FIGS / "ae_cloud.png", dpi=200, transparent=True); plt.close(fig)


# 3) toy picture: per-sample KL prefers erasing information --------------------------------------
def toy_panel(ax, collapsed, title, caption):
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-3.15, 2.35); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0, 0), 2.0, fill=True, color=LIGHT, alpha=0.6, lw=0))
    ax.add_patch(Circle((0, 0), 2.0, fill=False, ls="--", color=GRAY, lw=1.4))
    ax.text(1.5, -1.62, "N(0, I)", ha="left", va="top", color=GRAY, fontsize=12)
    if collapsed:
        # every image's latent distribution is (almost) the whole prior: the rings sit on top of each other
        cols = plt.cm.tab10(np.arange(6))
        ang = np.arange(6) * 1.05 + 0.3
        for c, a in zip(cols, ang):
            ax.add_patch(Circle((0.12 * np.cos(a), 0.12 * np.sin(a)), 1.84, fill=False, ec=c, lw=2.2, alpha=0.9))
    else:
        n = 19
        cols = plt.cm.tab20(np.arange(n) % 20)
        golden = np.pi * (3 - np.sqrt(5))  # sunflower layout: blobs evenly fill the prior disk
        k = np.arange(n)
        rad = 1.62 * np.sqrt((k + 0.5) / n)
        for i, (x, y) in enumerate(zip(rad * np.cos(k * golden), rad * np.sin(k * golden))):
            ax.add_patch(Ellipse((x, y), 0.5, 0.5, color=cols[i], alpha=0.85, lw=0))
    ax.set_title(title, fontsize=15, color=INK, pad=4, fontweight="bold")
    ax.text(0, -2.3, caption, ha="center", va="top", color=INK, fontsize=12.5, linespacing=1.35)


fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9))
toy_panel(axes[0], False, "What we want", "each image keeps its own spot\n(high information)")
toy_panel(axes[1], True, "What the KL pushes toward", "every image covers the whole prior\n(zero information)")
fig.tight_layout(w_pad=3); fig.savefig(FIGS / "kl_toy.png", dpi=200, transparent=True); plt.close(fig)


# 4) evidence: the VAE's latents are too wide along their most-stretched direction (d=64) ----------
xs = np.linspace(-6, 6, 400)
HIST = (("B_conv_d64_vae_l1_e100_s0", "Standard VAE (KL)", VAE),
        ("B_conv_d64_visreg_l2050_e100_s0", "Sketched loss (VISReg)", VIS))


def stretch_panel(ax, run, name, col, key="proj_pc_first", label="most-stretched direction"):
    p = npz(run)[key]
    p = p - p.mean()
    ax.hist(p, bins=70, range=(-6, 6), density=True, color=col, alpha=0.55, lw=0)
    ax.plot(xs, norm.pdf(xs), color=INK, lw=2.2)
    ax.set_title(name, fontsize=15, color=col, fontweight="bold")
    ax.text(0.98, 0.95, f"spread = {p.std():.1f}× the prior", transform=ax.transAxes, ha="right", va="top",
            fontsize=13, color=INK)
    ax.set_yticks([]); ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(f"latents on their {label}")
    ax.spines["left"].set_visible(False)


# 4a) motivation slide: the VAE alone, most-stretched and most-squashed directions
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), sharey=True)
stretch_panel(axes[0], HIST[0][0], "VAE latents: too wide here", VAE)
stretch_panel(axes[1], HIST[0][0], "VAE latents: too narrow here", VAE, key="proj_pc_last", label="most-squashed direction")
axes[0].text(0.02, 0.95, "black curve = N(0, 1)", transform=axes[0].transAxes, ha="left", va="top", fontsize=12,
             color=GRAY)
fig.tight_layout(w_pad=2.5); fig.savefig(FIGS / "stretch_hist_vae.png", dpi=200, transparent=True); plt.close(fig)

# 4b) results slide: VAE vs sketched along each model's own most-stretched direction
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), sharey=True)
for ax, (run, name, col) in zip(axes, HIST):
    stretch_panel(ax, run, name, col)
axes[0].text(0.02, 0.95, "black curve = N(0, 1)", transform=axes[0].transAxes, ha="left", va="top", fontsize=12,
             color=GRAY)
fig.tight_layout(w_pad=2.5); fig.savefig(FIGS / "stretch_hist.png", dpi=200, transparent=True); plt.close(fig)


# 5) MMD (all pairs) vs sketching (1-D shadows) ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3))
r = np.random.default_rng(5)
zc = np.c_[r.standard_normal(9) * 1.5 + 0.3, r.standard_normal(9) * 0.8]
zp = r.standard_normal((9, 2)) * 1.25
ax = axes[0]
pts = np.r_[zc, zp]
for i in range(len(pts)):
    for j in range(i + 1, len(pts)):
        ax.plot(*zip(pts[i], pts[j]), color=GRAY, lw=0.6, alpha=0.45)
ax.scatter(*zc.T, s=70, color=VAE, zorder=3, label="latents")
ax.scatter(*zp.T, s=70, color=GRAY, zorder=3, label="prior samples")
ax.set_title("MMD (InfoVAE): compare every pair", fontsize=15)
ax.text(0.5, -0.06, "cost grows with batch²", transform=ax.transAxes, ha="center", va="top", fontsize=14,
        color=MMD, fontweight="bold")
ax.legend(loc="upper left", frameon=False, fontsize=11)
ax = axes[1]
ax.scatter(*zc.T, s=70, color=VAE, zorder=3)
for k, ang in enumerate((0.25, 1.35, 2.4)):
    w = np.array([np.cos(ang), np.sin(ang)])
    ax.plot([-3.2 * w[0], 3.2 * w[0]], [-3.2 * w[1], 3.2 * w[1]], color=SIG, lw=1.8, alpha=0.9)
    proj = zc @ w
    ax.scatter(proj * w[0], proj * w[1], s=22, color=SIG, zorder=4, marker="o", edgecolor="white", lw=0.5)
    for p_, z_ in zip(proj, zc):
        ax.plot([z_[0], p_ * w[0]], [z_[1], p_ * w[1]], color=SIG, lw=0.5, alpha=0.4, ls=":")
ax.set_title("Sketching: look at 1-D shadows", fontsize=15)
ax.text(0.5, -0.06, "cost grows with batch × #directions", transform=ax.transAxes, ha="center", va="top",
        fontsize=14, color=SIG, fontweight="bold")
for a in axes:
    a.set_xlim(-3.3, 3.3); a.set_ylim(-3.0, 3.0); a.set_aspect("equal"); a.axis("off")
fig.tight_layout(w_pad=3); fig.savefig(FIGS / "mmd_vs_sketch.png", dpi=200, transparent=True); plt.close(fig)


# 6) spectrum: spread along every direction at d=256 (failure case) ------------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.axhspan(0.005, 0.25, color=LIGHT, alpha=0.7, lw=0)
ax.text(4, 0.17, "squashed (variance < 0.25)", color=GRAY, fontsize=10.5, va="top")
for run, name, col in (("B256_conv_d256_vae_l1_e100_s0", "VAE (KL)", VAE),
                       ("B256_conv_d256_sigreg_l100_e100_s0", "Sketched (SIGReg)", SIG)):
    e = np.sort(npz(run)["evals"])[::-1]
    nlow = int((e < 0.25).sum())
    ax.plot(np.arange(1, len(e) + 1), e, color=col, lw=2.4, label=f"{name}: {nlow} squashed")
ref = np.sort(np.linalg.eigvalsh(np.cov(np.random.default_rng(0).standard_normal((10000, 256)), rowvar=False)))[::-1]
ax.plot(np.arange(1, 257), ref, color=INK, lw=1.6, ls="--", label="ideal N(0, I): 0 squashed")
ax.set_yscale("log"); ax.set_xlabel("direction (sorted by spread)"); ax.set_ylabel("spread (variance)")
ax.set_ylim(0.008, 12)
ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10]); ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3", "10"])
ax.legend(frameon=False, fontsize=10.5, loc="upper right")
fig.tight_layout(); fig.savefig(FIGS / "spectrum_d256.png", dpi=200, transparent=True); plt.close(fig)
print("figures written to", FIGS)
