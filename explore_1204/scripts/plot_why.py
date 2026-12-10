"""MNIST d=16 vs CIFAR d=128 (crop4): the AE + fitted-Gaussian line shows how much a prior-matching loss can buy."""
import json, glob, math, sys, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = lambda m: -10 * math.log10(m)
FAM = {"vae": ("VAE (KL)", "#c2410c"), "sigreg": ("SIGReg (ours)", "#0f766e"), "wae": ("IMQ-MMD", "#7c3aed"),
       "mmdrbf": ("InfoVAE RBF-MMD", "#2563eb"), "cwae": ("CWAE", "#9ca3af")}
def lines(ax, rows, xkey, ykey, gkey, ae, title):
    g = collections.defaultdict(list)
    for r in rows: g[(r["family"], r.get("lam") or 0.0)].append(r)
    a = g.get(("ae", 0.0))
    ax0 = (st.mean(xkey(r) for r in a), st.mean(r[ykey] for r in a))
    for fam, (label, color) in FAM.items():
        ks = sorted(k for k in g if k[0] == fam)
        if not ks: continue
        xs = [ax0[0]] + [st.mean(xkey(r) for r in g[k]) for k in ks]
        ys = [ax0[1]] + [st.mean(r[ykey] for r in g[k]) for k in ks]
        ax.plot(xs, ys, "-o", color=color, ms=4, lw=1.4, label=label)
        for k, x, y in zip(ks, xs[1:], ys[1:]):
            ax.annotate(f"{k[1]:g}", (x, y), fontsize=7, color=color, xytext=(3, 2), textcoords="offset points")
    ax.plot(*ax0, "ks", ms=7, label="AE (N(0,I) samples)")
    gf = st.mean(r[gkey] for r in a)
    ax.axhline(gf, ls="--", color="k", lw=1.2)
    ax.annotate(f"AE + fitted Gaussian = {gf:.0f}", (0.02, gf), xycoords=("axes fraction", "data"), xytext=(0, 4),
                textcoords="offset points", fontsize=9)
    ax.set_yscale("log"); ax.set_title(title); ax.grid(alpha=.3); ax.set_xlabel("val PSNR (dB, from MSE)")
    ax.set_ylabel("prior-sample FID (log)")
m16 = [json.load(open(f)) for f in glob.glob("mnist_m16/*.json")]
m16 = [r for r in m16 if not (r["family"] == "vae" and r["lam"] == 60.0)]
cif = {}
for f in glob.glob("results/done/K_*.json"):
    r = json.load(open(f))
    if r["d"] == 128 and r.get("crop") == 4 and r["family"] in ("ae", "vae", "sigreg", "wae", "mmdrbf"): cif[r["id"]] = r
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
lines(axes[0], m16, lambda r: P(r["mse28"]), "prior_fid", "gauss_fid", None, "MNIST d=16 (classifier FID, 3 seeds)")
lines(axes[1], list(cif.values()), lambda r: P(r["val_mse"]), "fid_prior", "fid_gauss", None, "CIFAR-10 d=128, reflect-crop (Inception FID)")
axes[0].legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110); print("saved")
