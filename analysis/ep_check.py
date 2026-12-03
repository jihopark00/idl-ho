# Checks that the repo SIGReg (Epps-Pulley quadrature, t in [0,3], 17 points) equals
# sqrt(2*pi) * MMD^2 with the unit-bandwidth Gaussian kernel against N(0,1), and prints the
# population value/gradient of EP vs scale s, mean shift mu, and the pull on a projected outlier.
# numpy only. Usage: python3 ep_check.py
import numpy as np
rng = np.random.default_rng(0)

def ep_quadrature(u, t_max=3.0, T=17):
    # exactly the repo's SIGReg per-slice statistic (unscaled): trapezoid on [0,t_max], doubled
    t = np.linspace(0, t_max, T)
    w = np.full(T, 2 * t_max / (T - 1)); w[[0, -1]] *= 0.5
    w = w * np.exp(-t**2 / 2)
    ph = u[:, None] * t[None, :]
    re, im = np.cos(ph).mean(0), np.sin(ph).mean(0)
    err = (re - np.exp(-t**2 / 2))**2 + im**2
    return (err * w).sum()

def ep_closed(u):
    # sqrt(2pi) * MMD^2 with k(x,y)=exp(-(x-y)^2/2) between empirical u and N(0,1)  (V-statistic)
    d = u[:, None] - u[None, :]
    kxx = np.exp(-d**2 / 2).mean()
    kxy = (np.exp(-u**2 / 4) / np.sqrt(2)).mean()
    kyy = 1 / np.sqrt(3)
    return np.sqrt(2 * np.pi) * (kxx - 2 * kxy + kyy)

for name, u in [("gauss", rng.standard_normal(2000)),
                ("scale2", 2 * rng.standard_normal(2000)),
                ("shift0.5", rng.standard_normal(2000) + .5),
                ("student3", rng.standard_t(3, 2000)),
                ("bimodal", np.concatenate([rng.normal(-1.5, .5, 1000), rng.normal(1.5, .5, 1000)]))]:
    print(f"{name:9s} quad={ep_quadrature(u):.6f} closed={ep_closed(u):.6f}")

# population EP vs scale s for u~N(0,s^2): integral over t of (exp(-s^2 t^2/2)-exp(-t^2/2))^2 exp(-t^2/2)
t = np.linspace(-12, 12, 200001); dt = t[1] - t[0]
def ep_pop(s, mu=0.0):
    phi = np.exp(1j * mu * t - s**2 * t**2 / 2)
    return (np.abs(phi - np.exp(-t**2 / 2))**2 * np.exp(-t**2 / 2)).sum() * dt
print("\nscale s : EP_pop , dEP/ds   |  SW2^2=(s-1)^2, d/ds  | var-pen (s^2-1)^2, d/ds")
for s in [0.05, 0.2, 0.5, 1.0, 1.5, 2, 4, 8, 16]:
    h = 1e-4
    g = (ep_pop(s + h) - ep_pop(s - h)) / (2 * h)
    print(f"{s:6.2f} : {ep_pop(s):.5f} , {g:+.5f}   |  {(s-1)**2:8.3f}, {2*(s-1):+7.3f} | {(s*s-1)**2:9.2f}, {4*s*(s*s-1):+9.2f}")
print("\nmean shift mu: EP_pop, dEP/dmu")
for mu in [0.1, 0.5, 1, 2, 4, 8]:
    h = 1e-4
    g = (ep_pop(1, mu + h) - ep_pop(1, mu - h)) / (2 * h)
    print(f"{mu:5.1f}: {ep_pop(1, mu):.5f}, {g:+.5f}")
# per-sample gradient of the attraction term for an outlier at position u (closed form, from -sqrt(2)/N * exp(-u^2/4))
print("\noutlier pull |d/du [-sqrt2 exp(-u^2/4)]| = (u/sqrt2) exp(-u^2/4):")
for u in [0.5, 1.41, 2, 3, 4, 6, 8]:
    print(f"u={u:4.2f}: {u/np.sqrt(2)*np.exp(-u**2/4):.2e}")
