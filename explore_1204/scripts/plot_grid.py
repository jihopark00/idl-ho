"""Generalized objective grid (crop4, d=128): MSE + (2 sg(MSE) beta KL + lam D(q(z)||p)) / D_pix.
beta=0 row = deterministic D only; lam=0 column = sigma-VAE. Cells: prior FID (PSNR)."""
import json, glob, math, sys, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
rows = {}
for f in glob.glob(sys.argv[1] + "/**/*.json", recursive=True):
    d = json.load(open(f))
    if isinstance(d, dict) and "fid_prior" in d: rows[d["id"]] = d
R = [r for r in rows.values() if r["stage"] == "K" and r["d"] == 128 and r.get("crop") == 4]
P = lambda m: -10 * math.log10(m)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (D, kl, lams) in zip(axes, (("sigreg", "klsigreg", (30.0, 100.0, 500.0)), ("mmdrbf", "klmmdrbf", (30.0, 100.0, 300.0)))):
    betas = (0.0, 0.1, 0.3, 1.0, 2.5)
    cols = (0.0,) + lams
    M = np.full((len(betas), len(cols)), np.nan); T = [["" for _ in cols] for _ in betas]
    for i, b in enumerate(betas):
        for j, l in enumerate(cols):
            if b == 0 and l == 0: v = [r for r in R if r["family"] == "ae"]
            elif b == 0: v = [r for r in R if r["family"] == D and r["lam"] == l]
            elif l == 0: v = [r for r in R if r["family"] == "vae" and r["lam"] == b]
            else: v = [r for r in R if r["family"] == kl and r["lam"] == l and float(r.get("beta") or 1.0) == b]
            if v:
                M[i, j] = st.mean(r["fid_prior"] for r in v)
                T[i][j] = f"{M[i, j]:.1f}\n({st.mean(P(r['val_mse']) for r in v):.2f} dB)" + (f"\nn={len(v)}" if len(v) > 1 else "")
    im = ax.imshow(np.clip(M, 105, 130), cmap="viridis_r", vmin=105, vmax=130)
    for i in range(len(betas)):
        for j in range(len(cols)):
            ax.text(j, i, T[i][j] or "-", ha="center", va="center", fontsize=8, color="w" if (not np.isnan(M[i, j]) and M[i, j] >= 118) else "k")
    ax.set_xticks(range(len(cols)), [f"{c:g}" for c in cols]); ax.set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
    ax.set_xlabel(f"lambda (aggregate {D})"); ax.set_ylabel("beta (per-sample KL)")
    ax.set_title(f"D = {'SIGReg K=4096 (ours)' if D == 'sigreg' else 'RBF-MMD (InfoVAE)'}: prior FID (val PSNR)")
fig.colorbar(im, ax=axes, shrink=0.8, label="prior FID (clipped 105-130)")
fig.savefig(sys.argv[2], dpi=110, bbox_inches="tight"); print("saved", sys.argv[2])
