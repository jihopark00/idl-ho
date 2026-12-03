# SIGReg-EP effect size for a half-rank (trace-matched) code distribution vs the Gaussian null, over d and batch B.
import numpy as np, sys
rng = np.random.default_rng(0)
K, R = 256, 40
t = np.linspace(0, 3, 17); w = np.full(17, 2*3/16); w[[0,-1]] *= .5; w *= np.exp(-t**2/2)
def ep(z):
    a = rng.standard_normal((z.shape[1], K)); a /= np.linalg.norm(a, axis=0)
    u = z @ a; ph = u[..., None] * t
    err = (np.cos(ph).mean(0) - np.exp(-t**2/2))**2 + np.sin(ph).mean(0)**2
    return (err * w).sum(-1).mean()
def sac(z, eps=1e-4):
    d = z.shape[1]; mu = z.mean(0); S = np.cov(z.T); _, ld = np.linalg.slogdet(S + eps*np.eye(d))
    return .5*(mu@mu + np.trace(S) - ld - d) / d
print(f"{'d':>4s} {'B':>5s} {'B/d':>5s} {'EP r=d/2':>9s} {'EP r=0.6d':>10s} {'SAC r=d/2':>10s}")
for d in (32, 64, 128, 256):
    for B in (256, 1024):
        null = np.array([ep(rng.standard_normal((B, d))) for _ in range(R)])
        nulls = np.array([sac(rng.standard_normal((B, d))) for _ in range(R)])
        out = []
        for frac in (0.5, 0.6):
            r = int(d*frac); Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
            alt = np.array([ep(rng.standard_normal((B, r)) @ Q.T * np.sqrt(d/r)) for _ in range(R)])
            out.append((alt.mean()-null.mean())/null.std())
        r = d//2; Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
        alts = np.array([sac(rng.standard_normal((B, r)) @ Q.T * np.sqrt(d/r)) for _ in range(R)])
        print(f"{d:4d} {B:5d} {B/d:5.1f} {out[0]:9.1f} {out[1]:10.1f} {(alts.mean()-nulls.mean())/nulls.std():10.0f}", flush=True)
