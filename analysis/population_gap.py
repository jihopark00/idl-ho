# Population (infinite-batch) Epps-Pulley gap of a trace-matched half-rank Gaussian vs d, and its Gaussian-fit KL.
# A rank-r code z = sqrt(d/r) Q g only changes the projected variance s^2(a) = (d/r)|P a|^2, whose spread is O(d^{-1/2}),
# so the sliced gap is O(1/d) (~0.24/d), independent of batch size. numpy only.
import numpy as np
rng = np.random.default_rng(0)
t = np.linspace(0, 3, 17); w = np.full(17, 2*3/16); w[[0, -1]] *= .5; w *= np.exp(-t**2/2)
def ep_pop_scale(s): return ((np.exp(-s**2*t**2/2) - np.exp(-t**2/2))**2 * w).sum()
for d in (32, 64, 128, 256):
    r = d // 2
    a = rng.standard_normal((4000, d)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    gap = np.mean([ep_pop_scale(np.sqrt((d / r) * (x[:r]**2).sum())) for x in a])
    print(f"d={d:3d}  population EP gap {gap:.5f}  (x d = {gap*d:.3f})")
