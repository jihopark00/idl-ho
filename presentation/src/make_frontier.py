"""Reconstruction (PSNR) vs generation (prior-sample FID) for the talk: VAE vs the sketched losses only.

Reads ../data/frontier_points.csv (3-seed means from the CIFAR-10 stage-B runs; n_seeds = 1 is drawn hollow).
SIGReg at d=128 is the K = 4096 (= 32d) slice version; at d=64 it is K = 256 (K = 2048 gives the same FID).
and writes ../figs/frontier_talk.png. One panel per latent size. Each line is one method swept over its
prior weight (VAE: KL weight beta; sketched: lambda). The arrow marks the same-PSNR comparison.

usage: python make_frontier.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA, FIGS = HERE.parent / "data", HERE.parent / "figs"
INK, GRAY, LIGHT = "#16213E", "#6B7280", "#E5E7EB"
STYLE = {"vae": ("#C2410C", "o", "VAE (KL)"), "sigreg": ("#0F9488", "s", "SIGReg (ours)"),
         "visreg": ("#2563EB", "D", "VISReg (ours)")}
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                     "text.color": INK, "axes.linewidth": 1.0})

rows = list(csv.DictReader(open(DATA / "frontier_points.csv")))
for r in rows:
    r["d"], r["n_seeds"] = int(r["d"]), int(r["n_seeds"])
    r["psnr"], r["fid"], r["w"] = float(r["psnr"]), float(r["fid"]), float(r["weight"])

# per panel: axis ranges (the PSNR axis is reversed so that lower-left = better on both axes; d=128 is zoomed on
# the range where both methods have runs), the two runs compared at equal PSNR, where the method names, the KL
# weights and the same-PSNR text go (text offsets and ha are in screen terms)
PANELS = {
    64: dict(xlim=(21.95, 18.4), ylim=(78, 180), pair=(("vae", 17.4), ("visreg", 2050)), note=(-0.06, 0, "left"),
             names={"vae": (19.02, 172.5, "right"), "sigreg": (19.75, 81.3, "center"), "visreg": (18.60, 114, "right")},
             beta={1: (-10, 0, "right"), 7.12: (9, -2, "left"), 17.4: (9, 2, "left"), 34.8: (9, 2, "left")}),
    128: dict(xlim=(24.0, 21.95), ylim=(88, 116), pair=(("vae", 7.12), ("visreg", 600)), note=(-0.07, -6.2, "left"),
              names={"vae": (23.45, 103.2, "center"), "sigreg": (22.70, 95.4, "left"),
                     "visreg": (22.47, 103.4, "left")},
              beta={1: (0, 9, "center"), 2.5: (0, -18, "center"), 7.12: (-6, 6, "right"), 17.4: None}),
}

fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.6), dpi=200)
fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.14, wspace=0.17)
for ax, (d, P) in zip(axes, PANELS.items()):
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    for fam in ("vae", "sigreg", "visreg"):
        col, mk, name = STYLE[fam]
        pts = sorted([r for r in rows if r["d"] == d and r["family"] == fam], key=lambda r: r["w"])
        ax.plot([r["psnr"] for r in pts], [r["fid"] for r in pts], color=col, lw=2.2, zorder=2)
        for r in pts:
            ax.scatter(r["psnr"], r["fid"], s=62, marker=mk, zorder=3, linewidths=1.8, edgecolors=col,
                       facecolors=col if r["n_seeds"] > 1 else "white", clip_on=True)
        x, y, ha = P["names"][fam]
        ax.text(x, y, name, color=col, fontsize=14, fontweight="bold", ha=ha, va="center")
        if fam == "vae":  # KL weight next to each VAE point
            for r in pts:
                spec = P["beta"].get(r["w"])
                if not spec:
                    continue
                lab = "β = " + {7.12: "7", 17.4: "17", 34.8: "35"}.get(r["w"], f"{r['w']:g}")
                ax.annotate(lab, (r["psnr"], r["fid"]), xytext=spec[:2], textcoords="offset points", fontsize=12,
                            color=GRAY, ha=spec[2], va="center")
    # same-PSNR comparison
    (fa, wa), (fb, wb) = P["pair"]
    a = next(r for r in rows if r["d"] == d and r["family"] == fa and r["w"] == wa)
    b = next(r for r in rows if r["d"] == d and r["family"] == fb and r["w"] == wb)
    xm = (a["psnr"] + b["psnr"]) / 2
    ax.annotate("", xy=(xm, b["fid"] + 0.9), xytext=(xm, a["fid"] - 0.9),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=16), zorder=4)
    dx, dy, ha = P["note"]
    ax.text(xm + dx, (a["fid"] + b["fid"]) / 2 + dy, f"same PSNR:\nFID {a['fid']:.0f} → {b['fid']:.0f}",
            ha=ha, va="center", fontsize=13, fontweight="bold", color=INK, zorder=5)
    ax.set_xlim(*P["xlim"]); ax.set_ylim(*P["ylim"])
    ax.set_title(f"Latent size {d}", fontsize=16, fontweight="bold", color=INK, loc="left", pad=8)
    ax.set_xlabel("←  Reconstruction: PSNR (dB)", fontsize=13.5)
    # "better" marker in the empty top-left corner, pointing to the lower left
    ax.annotate("better", xy=(0.03, 0.70), xytext=(0.16, 0.92), xycoords="axes fraction", fontsize=13,
                fontweight="bold", color=GRAY, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.6, mutation_scale=14))
# d=128: the strongest-KL VAE run is off the zoomed panel; say where it is
ax = axes[1]
ax.text(22.07, 114.6, "β = 17 (FID 133 at 20.7 dB)  →", fontsize=12, color=GRAY, ha="right", va="center")
axes[0].set_ylabel("←  Generation: prior-sample FID", fontsize=13.5)
out = FIGS / "frontier_talk.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
