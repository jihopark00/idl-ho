"""ViT latent layout ablation: prior FID / rFID per layout, seeds as dots, mean as bar tick."""
import glob, json, sys, statistics as st
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAYOUTS = ["q1", "q4", "q16", "q64", "spatial"]
XLAB = {"q1": "query 1×64", "q4": "query 4×16", "q16": "query 16×4", "q64": "query 64×1", "spatial": "spatial 64×1"}
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"

rows = defaultdict(list)
for f in glob.glob("results/done/Q*_vit_*.json"):
    d = json.load(open(f))
    if d.get("lr") or d["lam"] not in (0.0, 100.0):  # skip lr and λ ablations
        continue
    lay = "spatial" if "spatial" in d["id"] else f"q{d['num_queries']}"
    rows[(d["stage"], d["family"], lay)].append(d)

def series(ax, stage, fam, key, color, off, label, marker="o", bar=True):
    first = True
    for i, lay in enumerate(LAYOUTS):
        rs = rows.get((stage, fam, lay), [])
        if not rs:
            continue
        ys = [r[key] for r in rs]
        x = i + off
        ax.plot([x] * len(ys), ys, marker, ms=5 if bar else 7, alpha=.55 if bar else 1, mew=1.5, color=color,
                ls="none", label=None if (bar or not first) else label)
        if bar:
            ax.plot([x - .09, x + .09], [st.mean(ys)] * 2, "-", lw=2.2, color=color,
                    label=label if first else None)
        first = False

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
series(ax, "Q", "sigreg", "fid_prior", GRAY, -.3, "SIGReg λ100, old recipe (seed 0)", marker="x", bar=False)
series(ax, "Q2", "sigreg", "fid_prior", BLUE, -.1, "SIGReg λ100: N(0,I) samples")
series(ax, "Q2", "ae", "fid_prior", ORANGE, .1, "AE: N(0,I) samples")
series(ax, "Q2", "ae", "fid_gauss", AQUA, .3, "AE + fitted Gaussian")
ax.set_ylabel("sample FID (log)"); ax.set_yscale("log")
ax.set_yticks([80, 100, 150, 200, 300], ["80", "100", "150", "200", "300"]); ax.minorticks_off()
ax.set_title("(a) prior sampling — stabilized recipe (β2 0.95, warmup 2000)")
ax2 = axes[1]
series(ax2, "Q2", "sigreg", "val_rfid", BLUE, -.12, "SIGReg λ100")
series(ax2, "Q2", "ae", "val_rfid", ORANGE, .12, "AE")
ax2.set_ylabel("reconstruction FID"); ax2.set_title("(b) reconstruction — stabilized recipe")
for a in axes:
    a.set_xticks(range(len(LAYOUTS)), [XLAB[l] for l in LAYOUTS])
    a.grid(axis="y", alpha=.3); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.legend(fontsize=8, frameon=False, loc="upper left")
fig.text(0.5, 0.005, "ViT-S 12+12, patch 4, d=64, CIFAR-10, 100 epochs. dots = seeds, bar = mean.",
         ha="center", fontsize=8, color="#666666")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(sys.argv[1], dpi=110); print("saved")
