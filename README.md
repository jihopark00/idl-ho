# Variational Autoencoder Done Right? — 11-785 final project

Jiho Park · Sangwon Bae · Taehyeon An · Sanghyun Ahn (Carnegie Mellon University)

This repo has the **report draft** (`neurips_2019.tex`, NeurIPS template) and the **5-minute video slides**
(`presentation/vae_done_right_talk.pptx`). They are handed over so another teammate can keep working on them.

## 1. One-line story (framing)

1. The VAE's goal is for the cloud of all latents, q(z), to equal the prior N(0, I).
2. But the KL loss is **per image**. Its average = I(x; z) + KL(q(z) ‖ N(0, I)) (ELBO surgery, Hoffman & Johnson 2016).
   So it also erases **mutual information**, and the latents don't actually follow N(0, I) (VAE latents: 2.0× too wide / 0.7× too narrow along some directions).
3. InfoVAE spotted the same problem and added MMD, but MMD compares every pair, so its cost grows with batch².
4. Recent **sketched** tests (SIGReg/LeJEPA, VISReg) compare random 1-D shadows to N(0, 1): cost is linear in batch.
   → Train the VAE with reconstruction + λ·sketched mismatch (deterministic encoder, no KL).

Latent flow and GMM samplers are **left out on purpose**. The talk only covers the original VI goal: generating by sampling the prior N(0, I) and decoding.

Wording: the slides say **latent** (not "code") for z.

## 2. Slides (16 slides, about 4:57, limit 5:00)

The narration script and timing for each slide are in the **speaker notes** (English).

| # | slide | time |
|---|---|---|
| 1 | Title (team name, members) | 0:00–0:08 |
| 2 | A VAE = encoder/decoder; generation = decode a random latent z~N(0,I) | 0:08–0:30 |
| 3 | Plain AE latents are ~6× wider than N(0,I) → gray blobs (FID 364) vs VAE (85) | 0:30–0:46 |
| 4 | **Key idea**: the KL is per-image = I(x;z) + KL(q(z)‖p) (no derivation, conclusion only) + toy figure | 0:46–1:28 |
| 5 | Evidence: VAE latents 2.0× / 0.7× of the prior | 1:28–1:40 |
| 6 | "Can we just minimize KL(q(z)‖N(0,I))?" → no closed form; MMD (all pairs, batch²) vs sketching (1-D shadows) | 1:40–2:04 |
| 7 | Our approach: animation (sketch_anim.gif) + 3 steps + loss | 2:04–2:42 |
| 8 | Setup: CIFAR-10, conv AE, d=64/128, matched-reconstruction protocol | 2:42–3:02 |
| 9 | Result 1: prior mismatch (Gaussian-fit KL) 10× smaller | 3:02–3:16 |
| 10 | Result 2: samples at equal reconstruction, VAE vs sketched only (VAE β=17 blurry, FID 122 vs ~86) | 3:16–3:32 |
| 11 | Result 3 "Same reconstruction, better generation": reconstruction PSNR (x) vs prior-sample FID (y), lower-right = better; three panels: MNIST d=16 (the KL is fine there, VAE 124 vs 219 at the same PSNR), CIFAR-10 d=64 (FID 122 → 86) and d=128 (102 → 93); VAE vs sketched only (InfoVAE in the caption); SIGReg = 4096 slices at CIFAR d=128 | 3:32–3:55 |
| 12 | Result 4: linear probe on frozen latents, +5 points vs the VAE at the same PSNR (d=64: 43.4 vs 38.2; d=128: 46.2 vs 40.8); sketched also beat the default VAE | 3:55–4:09 |
| 13 | Result 5: cost (at batch 4096, MMD 283 ms vs SIGReg (256 slices) 22 / VISReg (512) 8.6 ms); SIGReg with 4096 slices costs ~500 ms, but every loss is small next to the network in training (46 vs 45 ms/step) | 4:09–4:23 |
| 14 | Limitations: d=256 collapse, tie at d=64, hybrid gave no gain | 4:23–4:38 |
| 15 | Takeaways | 4:38–4:54 |
| 16 | References | 4:54–4:57 |

> The video must start with the title slide (project title, team name, members). It is rejected if longer than 5:10.

### TODO (presentation)
- [ ] Put the team name in place of `Team [TEAM NAME]` on slide 1 (`TEAM` constant at the top of `presentation/src/build_deck.js`).
- [ ] Record the narration (≤ 5:00). The GIF on slide 7 plays in PowerPoint slideshow mode.
- [ ] Check the Piazza post (grading info) for updates.

## 3. Key numbers (CIFAR-10, conv AE, 100 epochs, 3-seed means unless noted)

**d = 64, matched reconstruction (PSNR ≈ 20.8 dB)**

| method | λ | PSNR | prior mismatch (Gaussian-fit KL) | prior FID |
|---|---|---|---|---|
| VAE (default β=1) | 1 | 21.42 | 0.063 | 85.4 |
| VAE (strong KL) | 17.4 | 20.78 | 0.0059 | 122.0 |
| InfoVAE (MMD) | 1020 | 20.80 | 0.0075 | 86.4 |
| SIGReg | 1960 | 20.87 | 0.0059 | 86.1 |
| VISReg | 2050 | 20.87 | 0.0050 | 85.7 |

**d = 128** (AE − 0.5 dB = 22.92 dB): matched (interpolated) VAE 102.2 / MMD 99.1 / SIGReg (K = 4096 = 32d slices) 93.0 / VISReg 93.9 (all 3 seeds).
SIGReg with the old K = 256 slices: 97.0 (ablation). Slide 11 plots the K = 4096 runs at d = 128 and K = 256 at d = 64 (K = 2048 at d = 64 gives the same FID, 86.3).
Slide 11 uses two real runs at the same PSNR: VAE β=7.12 (22.94 dB, FID 101.9) vs VISReg λ=600 (22.96 dB, FID 92.8).
Best weight (PSNR ≥ 22.92): VAE 95.0 (23.78 dB) / MMD 92.2 / SIGReg (K = 4096) 92.4 / VISReg 92.7 / CWAE 90.8.

**d = 256**: VAE 108–114 vs SIGReg 133, CWAE 123 → the sketched losses lose (42/256 directions squashed).

**Linear probe (slide 12)**: logistic regression on frozen encoder outputs (VAE: posterior mean), standardized,
trained on the 45k CIFAR-10 train split, accuracy on the 10k test set (chance 10%). Mean of 3 seeds.

| | d = 64 (same PSNR ≈ 20.8 dB) | d = 128 (same PSNR ≈ 22.9 dB) |
|---|---|---|
| VAE, default β=1 | 40.2 (21.4 dB) | 42.4 (23.7 dB) |
| VAE, same PSNR | 38.2 (β=17.4) | 40.8 (β=7.12) |
| SIGReg | 43.4 (λ=1960) | 45.4 (4096 slices, interpolated) |
| VISReg | 42.7 (λ=2050) | 46.2 (λ=600) |
| InfoVAE (MMD) | 43.9 | 45.0 (interpolated) |
| plain AE | 41.6 | 41.4 |

kNN (k=20) shows the same order at d=64 (VAE 33.2, SIGReg 47.1, VISReg 51.4) and for VISReg at d=128 (54.6 vs VAE 25.1).
SIGReg at d=128 is weaker on kNN (37.1 interpolated). Within each family, stronger prior weight raises probe accuracy for
the sketched losses and MMD but lowers it for the VAE. All groups: `presentation/data/probe_cifar.csv`.
2-D PCA of CIFAR latents shows no class structure for any method (top-2 PCs hold 4–10% of the variance), so it is not
in the deck.

**MNIST, d = 16 (M16 round, conv AE, 100 epochs, 3 seeds; classifier FID)**: the result goes the other way.
At similar PSNR the VAE is better: VAE β=25 21.79 dB, FID 124, probe 88.6% vs SIGReg λ=300 22.00 dB, FID 216, probe 86.6%
and VISReg λ=300 21.74 dB, FID 219, probe 84.4% (interpolated at AE − 0.5 = 21.93 dB: VAE ≈160 vs SIGReg ≈217 FID).
Sketched samples are sharp but have broken strokes. In PCA the VAE (β=1) and AE latents show digit clusters, the sketched ones less.
The deck shows this as the first panel of slide 11 (Result 3): on simple low-dimensional digits the KL is fine, on CIFAR-10 it costs generation. No MNIST qual slide. All groups: `presentation/data/frontier_points_mnist.csv`.

**Honesty notes**
- At d=64, the default VAE (β=1) has better PSNR and the same FID. The sketched advantage there is the *prior match* (10×), not FID.
  Slide 11 shows this point on purpose (β = 1, lower left), and slide 13 says it out loud. Keep both.
- At d=128 the sketched losses beat the VAE by 2–3 FID at best weight, but the VAE then reconstructs ~0.5 dB better.
- Why VISReg is the lead method: in the rank-collapse probe it detects axis-aligned collapse 2–3× better than SIGReg/MMD, and at d=128 matched reconstruction it was best (93.9). The empirical gap is small, so SIGReg and VISReg are presented as one "sketched" family.
- SIGReg+SACReg was run for reference only and is not part of the method.
- **Cost vs slices.** SIGReg's cost is linear in batch × slices. With K = 4096 (used at d = 128) one loss evaluation takes
  45 / 61 / 145 / 286 / 503 ms at batch 256 / 512 / 1k / 2k / 4k, more than MMD (12 / 11 / 16 / 75 / 362 ms in the same run, Apple MPS).
  VISReg (512 slices) reaches almost the same d = 128 FID (93.9 vs 93.0) at 3–17 ms. Slide 12 says this.

## 4. File map

```
neurips_2019.tex / .pdf, references.bib, neurips_2019.sty   report draft (and current PDF build)
EXPERIMENT_PLAN.md                                          full experiment log (Korean)
figures/, stage_s/, analysis/                               report figures, CSVs, analysis scripts
presentation/
  vae_done_right_talk.pptx    slides (edit this directly in PowerPoint)
  src/build_deck.js           script that generated the deck (pptxgenjs)
  src/make_figs.py            slide figures (reads data/*.npz)
  src/make_anim.py            sketch_anim.gif (projection → match to Gaussian animation)
  src/make_frontier.py        frontier_talk.png (slide 11, reads data/frontier_points.csv + frontier_points_mnist.csv)
  src/viz_export.py           exports npz from trained checkpoints on the cluster node
  src/probe.py, run_probe.sh  linear probe + kNN + PCA of latents, run on a cluster node under vnice
  data/                       prior samples, reconstructions, latent covariance spectra/projections (npz);
                              frontier_points.csv = CIFAR seed means (PSNR, prior FID, Gaussian-fit KL) per method and weight
  figs/                       generated figures
```

## 5. Regenerating

```bash
cd presentation
python src/make_figs.py        # numpy, scipy, matplotlib, pillow
python src/make_anim.py        # ~40 s; writes figs/sketch_anim.gif
python src/make_frontier.py    # writes figs/frontier_talk.png
npm install pptxgenjs@3.12.0
node src/build_deck.js         # overwrites vae_done_right_talk.pptx
```

`build_deck.js` uses theme colors (scheme colors). Without the `PPTX_APPLY_THEME` script, rebuilt colors fall back to Office defaults.
So **editing the pptx directly in PowerPoint is recommended.** If you rebuild with the script, check the colors.

LaTeX: `latexmk -pdf neurips_2019.tex`
