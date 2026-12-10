"""Frontier diagnostics: val-PSNR vs train-PSNR axis, and prior FID split into rFID + gap."""
import json, glob, math, sys, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOTS = sys.argv[1:-1]; OUT = sys.argv[-1]
rows = {}
for root in ROOTS:
    for f in glob.glob(root + "/**/*.json", recursive=True):
        try: d = json.load(open(f))
        except Exception: continue
        if isinstance(d, dict) and "fid_prior" in d: rows[d["id"]] = d
rows = list(rows.values())
K32 = {64: 2048, 128: 4096}
def default_setup(r):  # the existing setup: conv, 100 ep, hflip only, full width
    return (r["arch"] == "conv" and r["epochs"] == 100 and not r.get("crop") and not r.get("shift")
            and r.get("conv_width") in (None, 1, 1.0) and r.get("weight_decay") is None
            and r["stage"] in ("B", "B128", "J"))
FAM = {"ae": ("AE", "k"), "vae": ("VAE (KL)", "#c2410c"), "sigreg": ("SIGReg K=32d (ours)", "#0f766e"),
       "wae": ("IMQ-MMD", "#7c3aed"), "mmdrbf": ("InfoVAE RBF-MMD", "#2563eb")}
def P(m): return -10 * math.log10(m)
def keep(r, d):
    if r["d"] != d or r["family"] not in FAM: return False
    if r["family"] == "sigreg":
        k = r.get("num_slices")
        return k == K32[d] or (d == 64 and k is None and not any(
            o["family"] == "sigreg" and o["d"] == 64 and o.get("lam") == r.get("lam") and o.get("num_slices") == 2048
            for o in rows))
    return True
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for i, d in enumerate((64, 128)):
    R = [r for r in rows if default_setup(r) and keep(r, d)]
    g = collections.defaultdict(list)
    for r in R: g[(r["family"], r.get("lam") or 0.0)].append(r)
    for fam, (label, color) in FAM.items():
        keys = sorted(k for k in g if k[0] == fam)
        if not keys: continue
        agg = []
        for k in keys:
            v = g[k]
            agg.append(dict(lam=k[1], vp=st.mean(P(r["val_mse"]) for r in v), tp=st.mean(P(r["final_train_mse"]) for r in v),
                            prior=st.mean(r["fid_prior"] for r in v), rfid=st.mean(r["val_rfid"] for r in v),
                            new=any(r["stage"] == "J" for r in v)))
        for j, (xk, yk) in enumerate((("vp", "prior"), ("tp", "prior"), ("vp", "gap"))):
            ax = axes[i, j]
            xs = [a[xk] for a in agg]
            ys = [a["prior"] - a["rfid"] if yk == "gap" else a[yk] for a in agg]
            ax.plot(xs, ys, "-", color=color, lw=1.6, label=label if j == 0 else None)
            for a, x, y in zip(agg, xs, ys):
                ax.plot(x, y, "o", color=color, mfc="white" if a["new"] else color, ms=6)
                ax.annotate(f"{a['lam']:g}", (x, y), fontsize=7, color=color, xytext=(3, 3), textcoords="offset points")
    for j, (xl, yl) in enumerate((("val PSNR (dB, from MSE)", "prior-sample FID"),
                                  ("TRAIN PSNR (dB, from MSE)", "prior-sample FID"),
                                  ("val PSNR (dB, from MSE)", "prior FID - recon FID (gap)"))):
        ax = axes[i, j]; ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f"CIFAR-10 conv, d={d}, 100 ep")
        if yl.startswith("prior-sample"): ax.set_yscale("log")
        ax.grid(alpha=.3)
axes[0, 0].legend(fontsize=8)
fig.text(0.5, 0.005, "open markers = new Round J runs; numbers = beta (VAE) or lambda", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(OUT, dpi=110)
print("saved", OUT, len(rows))
