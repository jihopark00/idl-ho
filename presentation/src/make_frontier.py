"""Reconstruction (PSNR) vs generation (prior-sample FID) for the talk: VAE vs the sketched losses only.

Reads ../data/frontier_points_mnist.csv (MNIST, d=16, FID from an MNIST classifier) and ../data/frontier_points.csv
(CIFAR-10 stage-B runs, Inception FID); 3-seed means, n_seeds = 1 drawn hollow. Writes ../figs/frontier_talk.png.
One panel per dataset / latent size; each line is one method swept over its prior weight (VAE: KL weight beta;
sketched: lambda). The arrow marks the same-PSNR comparison. On MNIST the VAE is better, on CIFAR-10 it is not.
SIGReg at CIFAR d=128 is the K = 4096 (= 32d) slice version; elsewhere K = 256.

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

def read(name):
    rows = list(csv.DictReader(open(DATA / name)))
    for r in rows:
        r["d"], r["n_seeds"] = int(r["d"]), int(r["n_seeds"])
        r["psnr"], r["fid"], r["w"] = float(r["psnr"]), float(r["fid"]), float(r["weight"])
    return rows


rows = read("frontier_points.csv") + read("frontier_points_mnist.csv")
BETA = {7.12: "7", 17.4: "17", 34.8: "35"}

# per panel: title, axis ranges (CIFAR d=128 zoomed on the range where both methods have runs), the two runs compared
# at equal PSNR and how to word it, where names / KL weights / notes go (offsets and ha in screen terms)
PANELS = [
    dict(d=16, title="MNIST digits, latent 16", xlim=(21.18, 22.5), ylim=(88, 430),
         pair=(("visreg", 300), ("vae", 25)), note=(-0.03, 14, "right"), vae_wins=True,
         names={"vae": (22.33, 412, "right"), "sigreg": (21.40, 241, "left"), "visreg": (22.25, 302, "right")},
         beta={1: (0, 11, "center"), 25: (9, -9, "left")}, better=((0.16, 0.92), (0.3, 0.70)),
         extra=[(21.21, 97, "←  β = 60 (FID 452 at 15.2 dB)", "left")]),
    dict(d=64, title="CIFAR-10, latent 64", xlim=(18.3, 21.95), ylim=(78, 180),
         pair=(("vae", 17.4), ("visreg", 2050)), note=(-0.06, 0, "right"),
         names={"vae": (19.0, 176, "left"), "sigreg": (19.75, 81.3, "center"), "visreg": (18.55, 116, "left")},
         beta={1: (6, -12, "left"), 7.12: (8, -2, "left"), 17.4: (8, 2, "left"), 34.8: (-6, -12, "right")},
         better=((0.84, 0.92), (0.97, 0.70)), extra=[]),
    dict(d=128, title="CIFAR-10, latent 128", xlim=(21.95, 23.95), ylim=(88, 116),
         pair=(("vae", 7.12), ("visreg", 600)), note=(-0.07, -7.3, "right"),
         names={"vae": (23.45, 103.4, "center"), "sigreg": (22.70, 95.8, "right"), "visreg": (22.31, 99.0, "center")},
         beta={1: (0, 9, "center"), 2.5: (0, -16, "center"), 7.12: (6, 6, "left")},
         better=((0.84, 0.92), (0.97, 0.70)), extra=[(22.22, 114.6, "←  β = 17 (FID 133 at 20.7 dB)", "left")]),
]

fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.6), dpi=200, gridspec_kw=dict(width_ratios=[0.86, 1, 1]))
fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.14, wspace=0.2)
for ax, P in zip(axes, PANELS):
    d = P["d"]
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    for fam in ("vae", "sigreg", "visreg"):
        col, mk, name = STYLE[fam]
        pts = sorted([r for r in rows if r["d"] == d and r["family"] == fam], key=lambda r: r["w"])
        ax.plot([r["psnr"] for r in pts], [r["fid"] for r in pts], color=col, lw=2.0, zorder=2)
        for r in pts:
            ax.scatter(r["psnr"], r["fid"], s=48, marker=mk, zorder=3, linewidths=1.6, edgecolors=col,
                       facecolors=col if r["n_seeds"] > 1 else "white", clip_on=True)
        x, y, ha = P["names"][fam]
        ax.text(x, y, name, color=col, fontsize=12.5, fontweight="bold", ha=ha, va="center")
        if fam == "vae":  # KL weight next to some VAE points
            for r in pts:
                spec = P["beta"].get(r["w"])
                if spec:
                    ax.annotate("β = " + BETA.get(r["w"], f"{r['w']:g}"), (r["psnr"], r["fid"]), xytext=spec[:2],
                                textcoords="offset points", fontsize=11, color=GRAY, ha=spec[2], va="center")
    (fa, wa), (fb, wb) = P["pair"]
    a = next(r for r in rows if r["d"] == d and r["family"] == fa and r["w"] == wa)
    b = next(r for r in rows if r["d"] == d and r["family"] == fb and r["w"] == wb)
    xm = (a["psnr"] + b["psnr"]) / 2
    gap = 0.012 * (P["ylim"][1] - P["ylim"][0])
    ax.annotate("", xy=(xm, b["fid"] + gap), xytext=(xm, a["fid"] - gap),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.7, mutation_scale=15), zorder=4)
    dx, dy, ha = P["note"]
    txt = (f"same PSNR:\nVAE {b['fid']:.0f} vs {a['fid']:.0f}" if P.get("vae_wins")
           else f"same PSNR:\nFID {a['fid']:.0f} → {b['fid']:.0f}")
    ax.text(xm + dx, (a["fid"] + b["fid"]) / 2 + dy, txt, ha=ha, va="center", fontsize=12, fontweight="bold",
            color=INK, zorder=5)
    for x, y, t, ha in P["extra"]:
        ax.text(x, y, t, fontsize=10.5, color=GRAY, ha=ha, va="center")
    ax.set_xlim(*P["xlim"]); ax.set_ylim(*P["ylim"])
    ax.set_title(P["title"], fontsize=14.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax.set_xlabel("Reconstruction: PSNR (dB)  →", fontsize=12.5)
    ax.tick_params(labelsize=11)
    (tx, ty), (hx, hy) = P["better"]
    ax.annotate("better", xy=(hx, hy), xytext=(tx, ty), xycoords="axes fraction", fontsize=12, fontweight="bold",
                color=GRAY, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.5, mutation_scale=13))
axes[0].set_ylabel("←  Generation: prior-sample FID", fontsize=12.5)
out = FIGS / "frontier_talk.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
