"""Seed-averaged table of ViT latent-layout runs (Q = old recipe, Q2 = stabilized)."""
import glob, json, math, statistics as st
from collections import defaultdict

def layout(d):
    return "spatial" if "spatial" in d["id"] else f"q{d['num_queries']}"

groups = defaultdict(list)
for f in glob.glob("results/done/Q*_vit_*.json"):
    d = json.load(open(f))
    recipe = "stab" if d["stage"] == "Q2" else "old"
    if d.get("lr"):
        recipe += f"_lr{d['lr']}"
    if d["lam"] not in (0.0, 100.0): recipe += f"_lam{d['lam']:g}"
    groups[(recipe, d["family"], layout(d))].append(d)

def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return "-"
    if len(xs) == 1: return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f}±{st.stdev(xs):.1f}"

order = {"q1": 0, "q4": 1, "q16": 2, "q64": 3, "spatial": 4}
print(f"{'recipe':12s} {'fam':7s} {'lay':8s} n  {'psnr':10s} {'rFID':12s} {'prior':12s} {'gauss':12s} {'flow10k':12s} seeds/prior")
for k in sorted(groups, key=lambda k: (k[0], k[1], order[k[2]])):
    rs = sorted(groups[k], key=lambda d: d["seed"])
    per = " ".join(f"s{d['seed']}:{d['fid_prior']:.0f}" for d in rs)
    print(f"{k[0]:12s} {k[1]:7s} {k[2]:8s} {len(rs)}  {ms([-10*math.log10(d["val_mse"]) for d in rs]):10s} {ms([d['val_rfid'] for d in rs]):12s} "
          f"{ms([d['fid_prior'] for d in rs]):12s} {ms([d['fid_gauss'] for d in rs]):12s} {ms([d['fid_flow10k'] for d in rs]):12s} {per}")
