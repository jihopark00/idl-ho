# Detection power of prior-matching statistics at N=256, d=64 (effect size vs the Gaussian null):
# SIGReg-EP, sliced W2 to Gaussian quantiles, Gaussian-moment KL (SACReg), radius QQ vs chi_d.
# numpy only. Usage: python3 power_check.py   (~1 min on a laptop)
# Detection power of candidate prior-matching statistics at the project's regime (N=256 batch, d=64).
# Effect size = (mean_alt - mean_null) / std_null over repeated batches; larger = easier to detect/penalize.
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(0)
N, d, K, R = 256, 64, 256, 60
t = np.linspace(0, 3, 17); w = np.full(17, 2*3/16); w[[0,-1]] *= .5; w *= np.exp(-t**2/2)
q_norm = np.array([NormalDist().inv_cdf((i+.5)/N) for i in range(N)])
chi_q = np.quantile(np.linalg.norm(rng.standard_normal((200000, d)), axis=1), (np.arange(N)+.5)/N)

def dirs():
    a = rng.standard_normal((d, K)); return a / np.linalg.norm(a, axis=0)
def ep(z):            # SIGReg (unscaled), K resampled directions
    u = z @ dirs(); ph = u[..., None] * t
    err = (np.cos(ph).mean(0) - np.exp(-t**2/2))**2 + np.sin(ph).mean(0)**2
    return (err * w).sum(-1).mean()
def swqq(z):          # sliced W2^2 to Gaussian quantiles (SWAE/QQ family, no standardization)
    u = np.sort(z @ dirs(), axis=0); return ((u - q_norm[:, None])**2).mean()
def sac(z, eps=1e-4): # Gaussian-moment KL of the aggregate (SACReg) = KL(N(mu,S)||N(0,I))
    mu = z.mean(0); S = np.cov(z.T); sign, ld = np.linalg.slogdet(S + eps*np.eye(d))
    return .5*(mu@mu + np.trace(S) - ld - d) / d
def radius(z):        # radius QQ vs chi_d (PolarReg radial part)
    return ((np.sort(np.linalg.norm(z, axis=1)) - chi_q)**2).mean()
stats = {"SIGReg-EP": ep, "SW-QQ": swqq, "SACReg(mom-KL)": sac, "radius-QQ": radius}

def gauss():   return rng.standard_normal((N, d))
def rank(r):
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    return lambda: rng.standard_normal((N, r)) @ Q.T * np.sqrt(d / r)   # trace matched
def scale(s):  return lambda: s * rng.standard_normal((N, d))
def shift(m):  return lambda: rng.standard_normal((N, d)) + m / np.sqrt(d)  # ||mean|| = m
def mixture(): # isotropic Gaussian scale mixture: Cov = I exactly, heavy radial tails (s^2 in {0.5,1.5})
    return lambda: rng.standard_normal((N, d)) * np.sqrt(rng.choice([.5, 1.5], size=(N, 1)))
def anis():    # anisotropic spectrum, trace matched: half dims var 1.6, half 0.4
    sd = np.sqrt(np.r_[np.full(d//2, 1.6), np.full(d//2, .4)]); return lambda: rng.standard_normal((N, d)) * sd
alts = {"rank 48": rank(48), "rank 32": rank(32), "anisotropic 1.6/0.4": anis(), "scale x1.2": scale(1.2),
        "mean shift |m|=1": shift(1.0), "radial mixture (Cov=I)": mixture()}

null = {k: np.array([f(gauss()) for _ in range(R)]) for k, f in stats.items()}
print(f"effect size (alt - null)/sd_null, N={N}, d={d}, K={K}, {R} batches")
print(f"{'alternative':26s}" + "".join(f"{k:>16s}" for k in stats))
for name, gen in alts.items():
    row = []
    for k, f in stats.items():
        a = np.array([f(gen()) for _ in range(R)]); row.append((a.mean() - null[k].mean()) / null[k].std())
    print(f"{name:26s}" + "".join(f"{v:16.1f}" for v in row))
