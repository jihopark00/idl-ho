"""Animated explainer of a sketched (sliced) prior-matching loss, for the talk.

A 2-D cloud of "latents" (a crescent, clearly not Gaussian) is looked at through 1-D shadows
(projections on a direction). Each shadow is compared with N(0, 1). Then the points themselves are
trained with the sketched loss: every step draws a few random directions, sorts each shadow and
pulls the k-th smallest value toward the k-th Gaussian quantile. The cloud turns into N(0, I).

usage: python make_anim.py   -> ../figs/sketch_anim.gif, sketch_anim_first.png, sketch_anim_last.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
INK, GRAY, LIGHT, SIG = "#16213E", "#6B7280", "#E5E7EB", "#0F9488"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK})

N, K, LR = 1000, 8, 0.22
rng = np.random.default_rng(0)
theta = rng.uniform(0.12 * np.pi, 0.88 * np.pi, N)
X0 = np.c_[2.1 * np.cos(theta), 2.1 * np.sin(theta) - 0.9] + rng.normal(0, 0.25, (N, 2))
Q = norm.ppf((np.arange(N) + 0.5) / N)          # Gaussian quantiles the sorted shadow should match
EVAL = np.linspace(0, np.pi, 36, endpoint=False)  # fixed directions for the "average mismatch" curve
SHOW = rng.choice(N, 36, replace=False)           # points whose shadow is drawn explicitly
BINS = np.linspace(-4.5, 4.5, 46)
XS = np.linspace(-4.5, 4.5, 300)


def unit(a):
    return np.array([np.cos(a), np.sin(a)])


def mismatch(X, w):
    """How far one shadow is from N(0, 1): mean squared gap between sorted values and Gaussian quantiles."""
    return float(np.mean((np.sort(X @ w) - Q) ** 2))


def avg_mismatch(X):
    return float(np.mean([mismatch(X, unit(a)) for a in EVAL]))


def train_step(X, step_rng):
    angles = step_rng.uniform(0, np.pi, K)
    grad = np.zeros_like(X)
    for a in angles:
        w = unit(a)
        p = X @ w
        target = np.empty(N)
        target[np.argsort(p)] = Q
        grad += (p - target)[:, None] * w[None, :]
    return X - LR * grad / K, angles


# ---- precompute every frame's state --------------------------------------------------------------
frames = []
a0 = 0.62 * np.pi
for t in range(44):                       # phase 1: look at shadows, cloud fixed
    frames.append(dict(phase=1, X=X0, view=a0 + np.pi * t / 44, lines=(), hist=()))
X, hist, step_rng, view = X0.copy(), [avg_mismatch(X0)], np.random.default_rng(1), a0
for t in range(72):                       # phase 2: train the points with the sketched loss
    X, angles = train_step(X, step_rng)
    hist.append(avg_mismatch(X))
    view += np.pi / 72
    frames.append(dict(phase=2, X=X.copy(), view=view, lines=angles, hist=list(hist), step=t + 1))
for t in range(22):                       # phase 3: hold the result
    view += np.pi / 72
    frames.append(dict(phase=3, X=X.copy(), view=view, lines=(), hist=list(hist), step=72))

HEAD = {1: "Look at a 1-D shadow of the latents (here: one direction, slowly rotating)",
        2: "Training: pull every shadow toward the bell curve (new random directions each step)",
        3: "Every shadow ≈ N(0, 1)  →  the whole cloud ≈ N(0, I)"}

fig = plt.figure(figsize=(12, 5), dpi=100)
axL = fig.add_axes([0.015, 0.03, 0.37, 0.84])
axR = fig.add_axes([0.45, 0.16, 0.52, 0.66])
axI = fig.add_axes([0.815, 0.55, 0.15, 0.22])


def draw(f):
    for ax in (axL, axR, axI):
        ax.clear()
    fig.texts.clear()
    fig.text(0.5, 0.94, HEAD[f["phase"]], ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    X, w = f["X"], unit(f["view"])
    # left: the latent cloud, the prior, the viewing direction and a few explicit shadows
    axL.set_xlim(-3.5, 3.5); axL.set_ylim(-3.2, 3.2); axL.set_aspect("equal"); axL.axis("off")
    axL.add_patch(Circle((0, 0), 2.45, fill=True, color=LIGHT, alpha=0.55, lw=0))
    axL.add_patch(Circle((0, 0), 2.45, fill=False, ls="--", color=GRAY, lw=1.3))
    axL.text(1.8, -1.85, "N(0, I)\n95% region", color=GRAY, fontsize=11, va="top")
    for a in f["lines"]:
        u = unit(a)
        axL.plot([-3.4 * u[0], 3.4 * u[0]], [-3.4 * u[1], 3.4 * u[1]], color=SIG, lw=1.0, alpha=0.35)
    axL.scatter(X[:, 0], X[:, 1], s=6, color=INK, alpha=0.38, lw=0)
    axL.plot([-3.4 * w[0], 3.4 * w[0]], [-3.4 * w[1], 3.4 * w[1]], color=SIG, lw=2.6)
    if f["phase"] == 1:
        p = X[SHOW] @ w
        for (x, y), s in zip(X[SHOW], p):
            axL.plot([x, s * w[0]], [y, s * w[1]], color=SIG, lw=0.6, alpha=0.45, ls=":")
        axL.scatter(p * w[0], p * w[1], s=14, color=SIG, zorder=4, edgecolor="white", lw=0.4)
    if f["phase"] >= 2:
        axL.text(0, -3.1, f"training step {f['step']}", ha="center", va="bottom", color=GRAY, fontsize=12)
    # right: the shadow on the viewing direction vs N(0, 1)
    proj = X @ w
    axR.hist(proj, bins=BINS, density=True, color=SIG, alpha=0.55, lw=0)
    axR.plot(XS, norm.pdf(XS), color=INK, lw=2.4)
    axR.set_xlim(-4.5, 4.5); axR.set_ylim(0, 1.0); axR.set_yticks([]); axR.set_xticks([-4, -2, 0, 2, 4])
    axR.set_xlabel("shadow = latents projected on the bold teal direction", fontsize=13)
    axR.text(0.0, 1.0, f"mismatch = {mismatch(X, w):.2f}", transform=axR.transAxes, ha="left", va="top",
             fontsize=17, fontweight="bold", color=INK)
    axR.text(0.0, 0.89, "how far this shadow is from the bell", transform=axR.transAxes, ha="left", va="top",
             fontsize=11.5, color=GRAY)
    axR.legend(handles=[Patch(color=SIG, alpha=0.55, label="shadow of the latents"),
                        Line2D([], [], color=INK, lw=2.4, label="N(0, 1)")],
               loc="upper left", bbox_to_anchor=(0.0, 0.8), frameon=False, fontsize=12)
    # inset: average mismatch over 36 fixed directions while training
    if f["hist"]:
        h = f["hist"]
        axI.plot(np.arange(len(h)), h, color=SIG, lw=2)
        axI.set_xlim(0, 72); axI.set_ylim(0, max(hist) * 1.05)
        axI.set_title("average mismatch", fontsize=10.5, color=INK, pad=3)
        axI.set_xlabel("training step", fontsize=9.5, labelpad=1)
        axI.tick_params(labelsize=8.5, length=2)
        axI.set_yticks([]); axI.spines["left"].set_visible(True)
    else:
        axI.axis("off")


writer = PillowWriter(fps=12)
out = FIGS / "sketch_anim.gif"
with writer.saving(fig, str(out), dpi=100):
    for i, f in enumerate(frames):
        draw(f)
        writer.grab_frame()
        if i == 0:
            fig.savefig(FIGS / "sketch_anim_first.png", dpi=150)
draw(frames[-1])
fig.savefig(FIGS / "sketch_anim_last.png", dpi=150)
print(f"{len(frames)} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB); "
      f"avg mismatch {hist[0]:.3f} -> {hist[-1]:.4f}")
