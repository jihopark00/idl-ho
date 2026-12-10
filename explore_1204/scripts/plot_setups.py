"""Frontier per training setup: existing (hflip, overfits) vs crop4 (reflect crop, no overfit).
Columns: existing val-PSNR | crop4 val-PSNR | crop4 gap (prior FID - recon FID). Rows: d=64, d=128."""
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
FAM = {"ae": ("AE", "k"), "vae": ("VAE (KL)", "#c2410c"), "sigreg": ("SIGReg K=32d (ours)", "#0f766e"),
       "wae": ("IMQ-MMD", "#7c3aed"), "mmdrbf": ("InfoVAE RBF-MMD", "#2563eb")}
def setup(r):
    if r["arch"] != "conv" or r["epochs"] != 100 or r.get("conv_width") not in (None, 1, 1.0) or r.get("weight_decay") is not None or r.get("shift"):
        return None
    if r.get("crop") == 4 and r["stage"] in ("K", "J"): return "crop4"
    if not r.get("crop") and r["stage"] in ("B", "B128", "J"): return "existing"
    return None
def keep(r, d):
    if r["d"] != d or r["family"] not in FAM: return False
    if r["family"] == "sigreg":
        k = r.get("num_slices")
        if k == K32[d]: return True
        return d == 64 and k is None and setup(r) == "existing" and r.get("lam") not in (1960.0, 8010.0)
    return True
P = lambda m: -10 * math.log10(m)
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for i, d in enumerate((64, 128)):
    for j, (su, yk) in enumerate((("existing", "prior"), ("crop4", "prior"), ("crop4", "gap"))):
        ax = axes[i, j]
        g = collections.defaultdict(list)
        for r in rows:
            if setup(r) == su and keep(r, d): g[(r["family"], r.get("lam") or 0.0)].append(r)
        ae = g.get(("ae", 0.0))
        for fam, (label, color) in FAM.items():
            keys = sorted(k for k in g if k[0] == fam)
            if not keys: continue
            agg = [dict(lam=k[1], x=st.mean(P(r["val_mse"]) for r in g[k]), prior=st.mean(r["fid_prior"] for r in g[k]),
                        rfid=st.mean(r["val_rfid"] for r in g[k]), n=len(g[k])) for k in keys]
            if fam != "ae" and ae:  # connect each line to the AE end point
                agg = [dict(lam=0.0, x=st.mean(P(r["val_mse"]) for r in ae), prior=st.mean(r["fid_prior"] for r in ae),
                            rfid=st.mean(r["val_rfid"] for r in ae), n=0)] + agg
            xs = [a["x"] for a in agg]; ys = [a["prior"] - a["rfid"] if yk == "gap" else a["prior"] for a in agg]
            ax.plot(xs, ys, "-o", color=color, lw=1.5, ms=5, label=label)
            for a, x, y in zip(agg, xs, ys):
                if a["n"]: ax.annotate(f"{a['lam']:g}", (x, y), fontsize=7, color=color, xytext=(3, 3), textcoords="offset points")
        if ae and yk == "prior":
            gfit = st.mean(r["fid_gauss"] for r in ae)
            ax.axhline(gfit, ls="--", color="gray", lw=1)
            ax.annotate(f"AE + fitted Gaussian = {gfit:.0f}", (ax.get_xlim()[0], gfit), fontsize=8, color="gray",
                        xytext=(4, -11), textcoords="offset points")
        ax.set_title(f"d={d}, {'hflip only (overfits)' if su == 'existing' else 'reflect-crop 4 (no overfit)'}")
        ax.set_xlabel("val PSNR (dB, from MSE)")
        ax.set_ylabel("prior FID - recon FID" if yk == "gap" else "prior-sample FID (log)")
        if yk == "prior": ax.set_yscale("log")
        ax.grid(alpha=.3)
axes[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT, dpi=110); print("saved", OUT)
