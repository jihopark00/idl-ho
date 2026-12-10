"""CIFAR-10 recon (val PSNR) vs generation (prior-sample FID), zoomed on the frontier.

Reflect-crop setting (no overfitting), d=128 and d=64. Top row: full range (log FID) with the zoom box.
Bottom row: the corner where the curves turn, linear FID. Seed means with s.d. bars where n >= 2 (marked *).
The thick gray line is the empirical Pareto frontier over every run in the panel (incl. KL+aggregate hybrids).
Usage: python plot_frontier_zoom.py out.png
"""
import collections, glob, json, math, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

P = lambda m: -10 * math.log10(m)
FAM = {  # family -> (label, color, marker, label side); categorical slots 1-4 in fixed order
    "sigreg": ("SIGReg (ours)", "#257de0", "o", "right"),
    "vae": ("VAE (KL)", "#f47230", "s", "left"),
    "mmdrbf": ("InfoVAE (RBF-MMD)", "#00b894", "D", "left"),
    "wae": ("WAE (IMQ-MMD)", "#f2a600", "^", "below"),
}
HYB = ("klsigreg", "klmmdrbf")
# label offsets (points) for points whose default side collides: (d, family, strength) -> (dx, dy, ha, va)
NUDGE = {(128, "wae", 10.0): (6, 7, "left", "bottom"), (128, "sigreg", 30.0): (7, -5, "left", "top"),
         (128, "wae", 50.0): (6, -6, "left", "top"), (64, "vae", 1.0): (-6, -6, "right", "top"),
         (64, "vae", 0.3): (-6, 6, "right", "bottom")}
INK, INK2, GRID, FRONT = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
PANELS = [
    dict(d=128, title="CIFAR-10, latent 128", full=((20.0, 24.3), (100, 400)), zoom=((23.86, 24.14), (110, 125.5))),
    dict(d=64, title="CIFAR-10, latent 64", full=((20.2, 21.85), (110, 420)), zoom=((21.555, 21.735), (118.3, 129))),
]

def load(d):
    g = collections.defaultdict(list)
    for f in glob.glob("results/done/[JK]_conv_*.json"):
        r = json.load(open(f))
        if r["d"] != d or r.get("crop") != 4 or r.get("conv_width"):
            continue
        g[(r["family"], r.get("beta") or 0.0, r["lam"] or 0.0)].append(r)
    pts = {}
    for k, rs in g.items():
        x = [P(r["val_mse"]) for r in rs]; y = [r["fid_prior"] for r in rs]
        pts[k] = dict(x=st.mean(x), y=st.mean(y), sx=st.stdev(x) if len(rs) > 1 else 0,
                      sy=st.stdev(y) if len(rs) > 1 else 0, n=len(rs), gauss=st.mean(r["fid_gauss"] for r in rs))
    return pts

def pareto(pts):
    """Non-dominated points (max PSNR, min FID), sorted by PSNR descending."""
    vals = [(p["x"], p["y"]) for p in pts.values()]
    front = [v for v in vals if not any(o[0] >= v[0] and o[1] <= v[1] and o != v for o in vals)]
    return sorted(front, reverse=True)

def lam_txt(fam, lam):
    return f"β={lam:g}" if fam == "vae" else f"λ={lam:g}"

def style(ax):
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)

def draw(ax, pts, xlim, ylim, zoom, d):
    (x0, x1), (y0, y1) = xlim, ylim
    ae = pts[("ae", 0.0, 0.0)]
    fr = pareto(pts)
    fx = [fr[0][0]] + [p[0] for p in fr] + [x0 - 1]
    fy = [y1 * 10] + [p[1] for p in fr] + [fr[-1][1]]
    ax.plot(fx, fy, "-", color=FRONT, lw=10 if zoom else 6, alpha=.45, solid_capstyle="round", zorder=1,
            label="empirical frontier (all runs)" if zoom else None)
    ax.axhline(ae["gauss"], ls="--", color=INK, lw=1.1, zorder=2, label="AE + fitted Gaussian" if zoom else None)
    if zoom:
        hy = [p for k, p in pts.items() if k[0] in HYB]
        ax.plot([p["x"] for p in hy], [p["y"] for p in hy], "o", ms=4.5, color="#a6a6a6", mfc="none", mew=1,
                zorder=3, label="KL + aggregate (β × λ grid)")
    for fam, (label, color, mk, side) in FAM.items():
        ks = sorted((k for k in pts if k[0] == fam), key=lambda k: k[2])
        seq = [ae] + [pts[k] for k in ks]
        ax.plot([p["x"] for p in seq], [p["y"] for p in seq], "-", color=color, lw=2 if zoom else 1.4, zorder=4)
        for k in ks:
            p = pts[k]
            if not zoom:
                ax.plot(p["x"], p["y"], mk, ms=4.5, color=color, mec="white", mew=.6, zorder=5)
                continue
            ax.errorbar(p["x"], p["y"], xerr=p["sx"] or None, yerr=p["sy"] or None, fmt=mk, ms=8, color=color,
                        mec="white", mew=1.3, ecolor=color, elinewidth=1.2, capsize=2.5, zorder=5)
            if not (x0 < p["x"] < x1 and y0 < p["y"] < y1):
                continue
            off, ha, va = {"right": ((7, 0), "left", "center"), "left": ((-7, 0), "right", "center"),
                           "below": ((0, -9), "center", "top")}[side]
            if (d, fam, k[2]) in NUDGE:
                dx, dy, ha, va = NUDGE[(d, fam, k[2])]; off = (dx, dy)
            ax.annotate(lam_txt(fam, k[2]) + ("*" if p["n"] > 1 else ""), (p["x"], p["y"]), xytext=off,
                        textcoords="offset points", ha=ha, va=va, fontsize=8.5, color=INK2, zorder=6)
        if zoom:
            ax.plot([], [], "-" + mk, color=color, lw=2, ms=7, mec="white", label=label)
    ax.plot(ae["x"], ae["y"], "s", ms=8 if not zoom else 0, color=INK, zorder=6)
    if not zoom:
        ax.annotate(f"AE, N(0,I) samples ({ae['y']:.0f})", (ae["x"], ae["y"]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK)
        ax.annotate(f"AE + fitted Gaussian = {ae['gauss']:.1f}", (x0, ae["gauss"]), xytext=(4, -11),
                    textcoords="offset points", fontsize=8.5, color=INK)
    else:
        ax.annotate(f"AE + fitted Gaussian = {ae['gauss']:.1f}", (x0, ae["gauss"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=9, color=INK)
        ax.annotate(f"↑ AE, N(0,I) samples: FID {ae['y']:.0f}", (ae["x"], y1), xytext=(-4, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), gridspec_kw=dict(height_ratios=[1, 2.1]))
for col, pn in enumerate(PANELS):
    pts = load(pn["d"])
    top, bot = axes[0, col], axes[1, col]
    draw(top, pts, *pn["full"], zoom=False, d=pn["d"])
    top.set_yscale("log"); top.set_yticks([100, 150, 200, 300, 400], ["100", "150", "200", "300", "400"])
    top.minorticks_off()
    (zx0, zx1), (zy0, zy1) = pn["zoom"]
    top.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=INK, lw=1.2, ls="-", zorder=7))
    top.annotate("zoom ↓", (zx0, zy0), xytext=(-4, -2), textcoords="offset points", ha="right", va="top",
                 fontsize=8.5, color=INK)
    top.set_title(f"{pn['title']} (reflect-crop) — full range", fontsize=12, color=INK, loc="left")
    top.set_ylabel("prior-sample FID (log)", fontsize=10, color=INK)
    draw(bot, pts, *pn["zoom"], zoom=True, d=pn["d"])
    bot.set_title(f"{pn['title']} — zoom on the frontier", fontsize=12, color=INK, loc="left")
    bot.set_xlabel("reconstruction: val PSNR (dB, from MSE)  →", fontsize=11, color=INK)
    bot.set_ylabel("←  generation: prior-sample FID", fontsize=11, color=INK)
    for a in (top, bot):
        style(a)
axes[1, 0].legend(fontsize=9, frameon=True, facecolor="white", edgecolor="none", framealpha=.9, loc="upper left")
fig.text(.5, .005, "* = 3-seed mean ± s.d. (others 1 seed). Labels: λ = aggregate weight, β = KL weight. "
         "PSNR from val MSE (per-image mean is ~0.75 dB higher).", ha="center", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .015, 1, 1)); fig.savefig(sys.argv[1], dpi=130); print("saved")
