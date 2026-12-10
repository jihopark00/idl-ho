# 2026-12-04 탐구: CIFAR frontier 모양, generalized KL+aggregate, query ViT

발표 자료와 무관하게 진행한 탐구입니다. 모든 run 은 Trinity 3090 (trinity-3-3, 3-8) 에서 vnice 로 돌렸고, 결과 JSON 은 `results/done/` (CIFAR) 와 `mnist_m16/` (MNIST d=16) 에 있습니다.

- **PSNR 정의:** 이 문서의 PSNR 은 val MSE 로 계산한 값 (−10 log10 MSE) 입니다. 논문 그림의 `val_psnr` 은 이미지별 PSNR 평균이라 약 0.75 dB 높습니다. 같은 문서 안에서는 한 가지만 씁니다.
- **seed:** 명시하지 않으면 seed 1개입니다.

## 요약

1. **CIFAR 곡선이 MNIST 처럼 tradeoff 모양이 안 나오는 이유는 hyperparameter 부족이 아닙니다.**
   - CIFAR conv AE 의 latent 는 이미 거의 Gaussian 입니다 (affine 변환만 다름). 그래서 AE latent 에 Gaussian 을 사후에 맞춰 샘플링한 FID ("AE + fitted Gaussian") 가, 어떤 규제 모델의 prior FID 보다도 나쁘지 않습니다.
   - 규제가 하는 일은 latent 의 scale·위치를 N(0, I) 에 맞추는 것뿐입니다. 이건 재구성에 공짜라 곡선이 수직으로 떨어집니다. 그 뒤에는 더 살 것이 없어서 PSNR 과 FID 가 같이 나빠집니다 (L 자).
   - MNIST d=16 은 AE latent 가 숫자별 cluster 라서 Gaussian fit 이 FID 290 에 머뭅니다. 규제가 PSNR 을 내주고 FID 를 124–216 까지 낮추므로, 진짜 tradeoff 곡선이 생깁니다.
   - 기존 CIFAR 설정은 과적합 (train−val 4.4 dB) 이 겹쳐 val PSNR 축도 왜곡됩니다. 하지만 과적합을 없애도 (reflect-crop) 모양은 그대로입니다.
2. **관점 1 (KL + aggregate 일반화):** per-sample KL 과 aggregate 항을 함께 쓰는 grid (β × λ × divergence) 를 돌렸습니다.
   - aggregate 항이 있으면 divergence 종류 (SIGReg / RBF-MMD / IMQ-MMD) 와 무관하게 모두 AE + fitted Gaussian 수준 (≈113) 에 닿습니다.
   - KL 을 더해도 이득이 없습니다. KL 만 쓰는 VAE 는 같은 PSNR 에서 약 4 FID 나쁩니다.
   - 기존 논문의 "InfoVAE (Gaussian MMD) 128.1" 은 λ 를 너무 크게 잡은 결과입니다. λ=100 이면 92.4 로 Ours (92.5) 와 같습니다.
3. **관점 2 (query ViT):** 기존 ViT 결과가 나빴던 주원인은 학습 불안정 (loss spike) 이었습니다.
   - Adam β2 0.95, warmup 2000 step 으로 안정화하면 query 1·4 SIGReg 가 prior FID 98–100 (3 seed) 입니다. 과적합 없는 conv d=64 (119.4) 보다 좋습니다.
   - query 수는 1–4 가 최선이고, 16 은 112, spatial (patch 마다 1차원) 은 304 로 실패합니다.
   - spatial latent 는 λ 를 100 → 10000 으로 올려도 prior FID 260–330 입니다. Gaussian fit·flow 같은 다른 sampler 로도 query 보다 훨씬 나쁩니다.
   - 1차원 projection 통계는 query 수준으로 맞는데 prior 샘플 recall 이 0 입니다. patch code 사이 의존 구조가 남기 때문으로 보입니다. query 가 latent 의 공간 구조를 없앤다는 주장을 지지합니다.

## 1. CIFAR frontier 가 "나오다 만" 이유

### 1.1 약한 규제 쪽을 채워도 수직선이다 (Round J1, 기존 설정)

d=128, conv, hflip, 100 epoch. AE 는 PSNR 22.63 dB, prior FID 376 입니다.

| 방법 | 약한 쪽 (새로 돌림) | PSNR | prior FID |
|---|---|---|---|
| VAE | β = 0.03 / 0.1 / 0.3 | 22.87 / 22.85 / 22.85 | 265 / 130 / 102 |
| SIGReg K=4096 | λ = 3 / 10 / 30 | 22.58 / 22.58 / 22.55 | 99 / 98 / 96 |
| RBF-MMD (InfoVAE) | λ = 10 / 30 / 100 | 22.58 / 22.56 / 22.53 | 98 / 96 / 92 |

- 규제가 아주 약해도 (SIGReg λ=3) FID 가 376 → 99 로 떨어지고 PSNR 은 그대로입니다.
- 그림: `figs/diag_J.png` (가운데 열은 train PSNR 축, 오른쪽 열은 prior FID − recon FID).

### 1.2 과적합은 x 축을 왜곡하지만 원인은 아니다

기존 설정의 conv AE 는 심하게 과적합합니다 (d=128 AE: train 27.04 dB, val 22.63 dB). VAE noise 가 과적합을 줄여 VAE β=1–2.5 의 val PSNR 이 AE 보다 높습니다.

과적합 처치 pilot (d=128 AE, 100 epoch):

| 설정 | val PSNR | train−val | rFID | AE + fitted Gaussian |
|---|---|---|---|---|
| 기존 (hflip) | 22.63 | 4.41 dB | 54.9 | 87.6 |
| reflect-crop ±4 | **24.09** | **0.20 dB** | 73.2 | 112.6 |
| conv 폭 ×0.5 | 23.10 | 2.15 dB | 65.0 | 100.4 |
| conv 폭 ×0.5 + crop | 23.89 | 0.15 dB | 75.0 | 113.6 |
| 30 epoch | 23.45 | 0.77 dB | 74.3 | 107.3 |
| weight decay 0.05 | 22.59 | 4.74 dB | 54.7 | 87.2 |

- reflect-crop 이 과적합을 없애고 val PSNR 을 1.5 dB 올립니다.
- 그런데 rFID 는 55 → 73 으로 나빠집니다. 과적합 decoder 는 외운 질감으로 더 선명하게 복원해서 FID 가 좋고 MSE 는 나쁩니다.
- crop 설정 (2단계, `K_*` run) 에서 d=64·128 frontier 를 다시 돌렸는데, 여전히 L 자입니다 (`figs/setups.png` 가운데 열).

### 1.3 진짜 원인: AE latent 가 이미 Gaussian 에 가깝다

| 데이터 · 설정 | AE prior FID | AE + fitted Gaussian | 규제 모델 최선 prior FID |
|---|---|---|---|
| MNIST d=16 (100 ep, 3 seed) | 2476 | **290** | **124** (VAE β25), 178 (CWAE), 216 (SIGReg) |
| CIFAR d=64, 기존 | 364 | 85.3 | 84.2 (CWAE) / 86.1 (SIGReg) |
| CIFAR d=128, 기존 | 376 | 87.6 | 84.9 (SACReg) / 92.4 (SIGReg) |
| CIFAR d=128, crop | 328 | 112.6 | 111.0 (IMQ) / 112.7 (SIGReg) |
| CIFAR d=256, 기존 | 327 | 102.4 | 91.2 (SACReg) |

- CIFAR d ≤ 128 에서는 모든 규제 모델의 최선이 "AE + fitted Gaussian" 과 1–3 FID 안입니다. N(0, I) 정합으로 살 수 있는 여지가 거의 없습니다.
- MNIST 는 그 여지가 166 FID (290 → 124) 라서, 규제를 키울수록 PSNR 을 내주고 FID 를 사는 곡선이 생깁니다.
- CIFAR 에서는 FID 가 재구성 blur (rFID 55–73) 에 지배됩니다. 규제가 과하면 blur 가 늘어 두 축이 같이 나빠집니다.
- d=256 에서만 규제가 Gaussian fit 보다 11 FID 낫습니다. CIFAR 에서 tradeoff 모양을 보고 싶다면 이쪽이 후보입니다.
- 그림: `figs/why.png` (MNIST d=16 vs CIFAR d=128 crop, 점선 = AE + fitted Gaussian).
- 그림: `figs/frontier_zoom.png` (CIFAR crop 설정 d=128·64). 위는 전체 범위, 아래는 곡선이 꺾이는 경계 부분을 확대한 것입니다.
  - 회색 굵은 선은 모든 run (KL + aggregate grid 포함) 의 경험적 Pareto frontier 입니다.
  - frontier 의 바닥이 점선 (AE + fitted Gaussian) 과 거의 겹칩니다. d=128 은 WAE λ150 (111.0, seed 1개) 과 SIGReg λ100 (112.7) 이고, d=64 는 SIGReg λ100 (119.4) 입니다.

**논문에 주는 시사점**
- CIFAR frontier 그림에 "AE + fitted Gaussian" 기준선을 넣어야 공정합니다. 지금 그림은 이 기준선을 이기는 방법이 없다는 사실을 가립니다.
- matched-PSNR 비교는 CIFAR 에서 불안정합니다. PSNR 이 잘 안 떨어지는 방법은 같은 PSNR 에 맞추려면 과한 λ 로 평가됩니다 (1.4 참고).

### 1.4 InfoVAE (RBF-MMD) 128.1 은 λ 선택 탓이다

기존 설정 d=128:

| | λ | PSNR | prior FID |
|---|---|---|---|
| RBF-MMD | 100 (새로 돌림, 2 seed) | 22.53 | **92.4 ± 0.7** |
| RBF-MMD | 300 (3 seed) | 22.61 | 96.2 ± 0.5 |
| RBF-MMD | 1500 | 22.61 | 121.5 |
| SIGReg K=4096 | 100 (3 seed) | 22.52 | **92.5 ± 0.4** |

- 논문의 128.1 은 T_hi PSNR 에 맞추려고 λ=1500–7500 사이를 보간한 값입니다. RBF-MMD 는 λ 를 키워도 PSNR 이 거의 안 떨어지고 rank 만 무너져서, 같은 PSNR 에 맞추면 과하게 규제된 점이 뽑힙니다.
- 적당한 λ 에서는 InfoVAE 와 Ours 가 같습니다.

## 2. 관점 1: KL + aggregate 일반화 (crop 설정, d=128)

목적함수: MSE + (2·sg(MSE)·β·KL(q(z|x)‖p) + λ·D(q(z)‖p)) / D_pix. β=0 은 aggregate 만, λ=0 은 σ-VAE 입니다. 그림: `figs/grid.png`.

3 seed 로 확인한 핵심 칸 (PSNR 은 모두 약 24.0 dB):

| 목적함수 | prior FID |
|---|---|
| SIGReg λ100 (β=0) | 112.7 ± 1.5 |
| RBF-MMD λ100 (β=0) | 113.7 ± 0.7 |
| KL β0.3 + SIGReg λ100 | 114.1 ± 0.5 |
| VAE β1 / β2.5 (λ=0) | 116.8 ± 0.2 / 116.6 ± 1.0 |
| AE + fitted Gaussian | 112.6 |

나머지 grid (seed 1개) 도 λ=30–300 이면 113–119 사이입니다. λ=500 이상이나 β=2.5 와 큰 λ 를 같이 쓰면 PSNR 이 떨어지며 FID 도 나빠집니다.

**결론**
- aggregate 항 (λ ≈ 100) 이 하나라도 있으면 divergence 종류와 무관하게 floor (≈113) 에 닿습니다.
- per-sample KL 은 aggregate 항 위에 얹어도 이득이 없고, 단독으로는 약 4 FID 손해입니다.
- d ≤ 128 CIFAR 에서는 SIGReg 와 InfoVAE MMD 를 FID 로 구별할 수 없습니다. 차이를 보이려면 비용 (batch 크기 scaling) 이나 d=256 처럼 여지가 있는 곳이어야 합니다.

## 3. 관점 2: query ViT

ViT-S 12+12, patch 4, d=64, CIFAR, 100 epoch, hflip. "이전" = lr 3e-4, warmup 175 step, Adam β2 0.999. "안정화" = 같은 lr, warmup 2000 step, β2 0.95. 그림: `figs/vit.png`.

### 3.1 이전 설정은 불안정했다

10개 run 중 4개에서 loss spike 가 났습니다. query 4 AE 는 step 6000 에서 mse 0.009 → 0.15 로 튀고 끝까지 회복하지 못했습니다 (val PSNR 19.2). 이전 기록의 "ViT seed 편차 최대 52 FID" 도 이것으로 설명될 가능성이 큽니다.

### 3.2 latent 배치 ablation (안정화, 3 seed)

latent 차원은 모두 64 입니다. "query K × m" 은 query token K 개가 각각 m 차원을 내는 것이고, "spatial" 은 patch 64개가 각각 1차원을 내는 것입니다.

| latent | PSNR | AE rFID | AE prior | AE + fitted Gaussian | SIGReg λ100 rFID | SIGReg λ100 prior | 이전 SIGReg prior (seed 0) |
|---|---|---|---|---|---|---|---|
| query 1 × 64 | 21.4 | 88.1 ± 1.8 | 93.9 ± 3.9 | 95.0 ± 2.7 | 95.7 ± 5.1 | **98.1 ± 6.0** | 111.6 |
| query 4 × 16 | 21.5 | 89.3 ± 3.0 | 237.9 ± 10.8 | 97.6 ± 6.1 | 92.5 ± 4.5 | **99.6 ± 6.1** | 113.0 |
| query 16 × 4 | 21.5 | 100.0 ± 1.8 | 259.0 ± 40.6 | 117.7 ± 1.6 | 97.8 ± 4.5 | 111.5 ± 10.7 | 144.2 |
| query 64 × 1 (seed 0) | 21.2 / 19.5 | 112.6 | 252.2 | 132.2 | 148.7 (spike) | 144.0 | 184.2 |
| spatial 64 × 1 | 20.3 / 20.2 | 106.7 (seed 0) | 315.6 (seed 0) | 174.1 (seed 0) | 105.7 ± 2.7 | **304.1 ± 25.0** | 308.2 |

- PSNR 은 val MSE 기준입니다. 두 값이 있으면 AE / SIGReg 순입니다.
- 비교용 conv d=64:
  - crop 설정 (과적합 없음): PSNR 21.69, rFID 104, AE + fitted Gaussian 120, 최선 prior 119.4.
  - 기존 설정 (과적합): rFID 72, prior 84–86.
  - ViT 의 train−val 차이는 0.3–1.1 dB 로, 둘 사이입니다.

### 3.3 해석

**안정화가 가장 큰 차이를 만든다.**
- SIGReg prior 가 query 1 에서 111.6 → 98.1, query 4 에서 113.0 → 99.6, query 16 에서 144.2 → 111.5 로 좋아집니다.
- 안정화한 query ViT 는 과적합 없는 conv d=64 보다 rFID (92 vs 104) 와 prior FID (100 vs 119) 가 모두 좋습니다. PSNR 은 0.2 dB 낮습니다.

**query 수는 적을수록 좋다.**
- query 1 과 4 는 seed 편차 안에서 같습니다 (98 vs 100, ±6).
- query 16 은 약 12 FID 나쁘고, 64 와 spatial 은 크게 나쁩니다. token 당 차원이 클수록 좋습니다.

**query latent 에서도 CIFAR conv 와 같은 L 자 구조입니다.**
- SIGReg prior 는 AE + fitted Gaussian 과 같은 수준입니다 (query 4: 99.6 vs 97.6, query 16: 111.5 vs 117.7).
- query 1 AE 는 규제 없이도 이미 N(0, I) 근처라서 (prior 93.9), SIGReg 가 더할 것이 없습니다.

**spatial 의 실패는 규제 세기가 아니라 latent 구조의 문제다.**
- 어떤 λ 에서도 실패합니다. λ 100–10000 에서 prior 259–329 입니다 (3.4).
- 1차원 projection 통계는 query 수준으로 맞습니다. λ1000 에서 sliced W2 0.057 (query 4: 0.054), effective rank 60/64 입니다.
- 그런데 prior 샘플 recall 이 모든 spatial run 에서 0.001 이하입니다 (query SIGReg 는 0.04–0.15). N(0, I) 샘플을 decode 하면 데이터 분포의 어느 부분도 덮지 못합니다.
- sampler 를 바꿔도 query 보다 훨씬 나쁩니다. spatial latent 는 N(0, I) 뿐 아니라 간단한 분포로는 모델링하기 어렵습니다.
  - Gaussian fit: spatial 174 (AE) / 233–299 (SIGReg), query 95–118.
  - flow: spatial 132–170, query 91–109.
- 해석 (가설): patch 마다 1차원 code 를 두면 이웃 patch code 사이의 비선형 의존 (이미지 전역 구조) 이 latent 에 남습니다.
  - SIGReg 는 1차원 marginal 과 선형 상관만 지우므로 이 의존이 남습니다. 독립 샘플을 decode 하면 patch 끼리 안 맞는 이미지가 나옵니다.
  - 무작위 1차원 projection 은 이런 의존을 거의 드러내지 않습니다 (Diaconis–Freedman). sliced 계열 regularizer 의 약점입니다.
  - λ100 의 MLE intrinsic dimension 이 약 8 (query 27–28) 인 것도 같은 방향의 신호입니다. 다만 λ1000 에서는 21 인데도 실패하므로, intrinsic dimension 하나로 설명되지는 않습니다.
- query 는 latent 를 이미지 위치에서 떼어 내서 이 문제를 피합니다. 관점 2 의 주장 ("query 가 latent 의 공간 구조를 없애서 prior 정합이 의미 있어진다") 을 지지합니다.

**안정화해도 분산이 크다.**
- seed 편차가 ±4–11 FID 이고 (spatial 은 ±25), spike 도 가끔 남습니다. query 64 SIGReg seed 0 은 PSNR 19.5 로 무너졌고, query 4 SIGReg seed 1 은 step 6000·9000 에서 spike 가 났습니다.
- ViT 순위는 3 seed 이상에서만 주장해야 합니다.

### 3.4 spatial 에서 λ 를 키우면?

spatial SIGReg, 안정화 설정, seed 0 (λ100 만 3 seed):

| λ | PSNR | rFID | prior | Gaussian fit | flow | sliced W2 | intrinsic dim | prior recall |
|---|---|---|---|---|---|---|---|---|
| 100 | 20.2 | 105.7 ± 2.7 | 304.1 ± 25.0 | 264.2 ± 30.7 | 142.0 ± 1.9 | 0.118 | 8.1 | ≤ 0.001 |
| 1000 | 20.8 | 103.8 | 259.5 | 232.8 | 140.2 | 0.057 | 20.7 | 0.001 |
| 10000 | 19.0 | 136.5 | 282.2 | 287.4 | 170.2 | 0.053 | 6.4 | 0.000 |
| 참고: query 4, λ100 | 21.5 | 92.5 ± 4.5 | 99.6 ± 6.1 | 98.2 ± 4.9 | 96.2 ± 5.1 | 0.054 | 27.2 | 0.04–0.15 |

- λ 를 10배 올려도 prior 는 260 근처에 머물고, 100배면 재구성까지 무너집니다 (PSNR −1.2 dB, rFID +31).
- spatial 에는 쓸 만한 λ 가 없습니다. 실패는 regularizer 가 약해서가 아닙니다.

## 재현 정보

- 학습 코드 (이 폴더에는 없음): 로컬 `scratchpad/code_x` (Trinity `/dev/shm/jihop2_levae/code`, md5 `8dd4f61c…`). 이번에 추가한 것:
  - `conv_width` (conv 채널 배수)
  - `crop` (reflect-pad random crop)
  - `latent_layout: spatial` (ViT)
  - `beta2`, `warmup_steps` (optimizer)
  - job id 와 summary 필드
- job 생성: `scripts/make_specs.py`, `make_phase2.py`, `make_seeds.py`, `make_q2.py`, `make_q2seeds.py`, `make_q2lam.py`
- 그림: `scripts/plot_diag.py`, `plot_setups.py`, `plot_grid.py`, `plot_why.py`, `plot_vit.py`, `plot_frontier_zoom.py`
- ViT 표: `scripts/vit_table.py`
- 큐: `/home/jihop2/levae_cifar/queueJ` (conv), `queueQ`, `queueQ2` (ViT)
- MNIST 샘플 그림 (`figs/mnist_vae_vs_sigreg*.png`, `figs/mnist_sigreg_samples.png`): `scripts/make_pair.py`, `scripts/make_pair_vit.py`. 원본 sample grid 는 로컬 경로를 읽습니다.
- 표: `frontier_table.md` / `.csv` (그림에 쓴 SIGReg / InfoVAE (MMD) / VAE (KL) 수치), `frontier_points_crop.csv` (설정별 전체 수치).
- 실행: 이 폴더에서 `python scripts/plot_frontier_zoom.py figs/frontier_zoom.png` 처럼 출력 경로를 인자로 줍니다 (`plot_vit.py`, `plot_why.py` 도 같음).
