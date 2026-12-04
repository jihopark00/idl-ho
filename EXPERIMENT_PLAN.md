# Final paper 실험 계획 — "Variational Autoencoder Done Right?"

- 작성: 2026-12-02 · 기준 자료: proposal, midterm report (`../IDL_midterm`), cowork1 `idl_project` 코드, SIGReg 변형 문헌 조사(부록 A)
- 예산 가정: A6000급 GPU 약 8대 (변동 가능), GPU clock 기준 12–24시간
- 이 문서는 **설계안**이다. 시간·성능 수치는 추정치이며, T0 profiling 결과로 확정한다. §3의 수치는 `analysis/`의 numpy 스크립트로 직접 확인한 값이다.

---

## 0. TL;DR

1. **논문의 질문.** per-sample KL에서 `I(X;Z)` 패널티를 빼고 **aggregate posterior q(z)만 N(0,I)에 맞추면** 무엇이 좋아지는가? 세부 질문은 넷이다.
   - (Q1) 어떤 aggregate regularizer가 AE의 prior-matching loss로 좋은가?
   - (Q2) β-VAE 및 기존 aggregate 방법(WAE-MMD, SWAE, CWAE)보다 reconstruction–정합 frontier가 좋은가?
   - (Q3) 그 latent가 생성에 더 쉬운가? prior sampling, ex-post density, latent flow model로 본다.
   - (Q4) latent가 실제로 어떻게 다른가?
2. **이론 뼈대 (새로 정리).** KL을 세 항으로 쪼갤 수 있다.
   `E_x KL(q(z|x)‖p) = I(X;Z) + KL(N(μ̂,Σ̂)‖p) + J(q)`
   - 둘째 항은 2차 moment mismatch, 셋째 항 J(q)는 negentropy(고차 shape)다.
   - β-VAE는 세 항을 모두 벌한다. SACReg(moment-KL)는 둘째 항만 벌한다. SIGReg와 sliced 계열은 둘째·셋째 항을 1D projection으로 근사한다.
3. **SIGReg가 무엇인가.**
   - slice 하나에서는 `√(2π)·MMD²` (unit-bandwidth Gaussian kernel, prior 쪽 항은 해석적)이다.
   - slice 수 K→∞이면 **CWAE의 Cramér–Wold distance(γ=½)**와 같아진다. 즉 "KL 대신 SIGReg를 쓴 VAE"는 본질적으로 Monte-Carlo CWAE다.
   - 따라서 CWAE·WAE·SWAE가 반드시 들어가야 할 선행연구이자 baseline이다. novelty는 regularizer 자체가 아니라 **체계적 분석, AE 환경에서의 blind spot, 생성(2-stage 포함) 평가**에서 나와야 한다.
4. **결정적 관찰 (직접 계산).** N=256, d=64에서 SIGReg와 sliced W2는 scale·shift는 잘 잡는다. 반면 **rank/spectrum 이상(effect size ≈3)과 radial tail(≈5)에는 거의 둔감**하다. moment-KL은 정반대로 rank 이상(effect size 525)과 비등방 spectrum(58)을 강하게 잡지만 shape에는 둔감하다.
   → 핵심 변형 가설은 **SIGReg + moment-KL 조합**이고, 보조 가설은 VISReg/QQ식 W2와 radial 항(PolarReg)이다.
5. **변형 ablation은 먼저 한다.** CIFAR-10 proxy에서 **frontier로**, 사전 등록한 규칙으로 고르고, 원조 SIGReg와 CWAE는 끝까지 남긴다. 이 screening이 그대로 Q1 section이 된다.
6. **Q3는 양방향 가설로 둔다.** 최근 diffusability 문헌(RoAR-VAE, Spectrum Matching 등)은 *isotropic latent가 2-stage diffusion에는 오히려 불리할 수 있다*고 본다. whitening 대조군을 넣어 직접 판정한다. 어느 쪽 결과든 논문이 된다.
7. 주 데이터셋은 **CIFAR-10**이다. latent 차원 d는 Stage S에서 정한다 (후보 64 / 128. 128은 Ghosh et al. 2020 protocol과 같다). 우선순위 queue로 운영하면 12h에 P0, 24h에 P0+P1(+P2 일부)가 가능하다.
8. **본실험 전에 셋업 검증(Stage S)을 먼저 통과시킨다.** midterm MNIST에서는 KL-VAE와 SIGReg **둘 다** prior sampling이 제대로 안 나왔다. 두 방법이 함께 실패하므로 regularizer보다 공통 셋업이 주원인이다 (§5.0).
   - **latent 차원 d=64가 MNIST intrinsic dimension(ID, MLE 7–13)의 5–9배다.** deterministic encoder의 q(z)는 ≤ID 차원 manifold에 갇히므로 N(0,I₆₄)와의 정합이 원리적으로 불가능하다. WAE 원 논문은 바로 이 이유로 MNIST에 d=8을 썼다. KL-VAE는 남는 방향을 posterior noise로 덮지만, σ²=0.05–0.5로 prior 분산 1에 못 미친다.
   - 선행연구의 성공 셋업(conv+BN, d=8–16, 100 epoch)과 비교하면 d, 아키텍처(ViT, patch 8로 token 16개), 학습 길이(~18 epoch)의 세 축이 동시에 달랐다.
   - 약한 λ 상한과 seed 민감도는 부차 요인이다.

   known-good anchor에서 출발해 한 축씩 옮기며 판정하고, gate를 통과한 아키텍처·latent 차원·데이터 셋업으로만 CIFAR 본실험을 시작한다.

---

## 1. Midterm에서 가져갈 것 / 바꿀 것

| 가져감 | 바꿈 |
|---|---|
| 동기: ELBO surgery, aggregate matching, SIGReg | MNIST → **CIFAR-10** 중심 (MNIST는 차이가 포화된다) |
| TiTok식 query ViT AE (1D latent, skip connection 없음, z에 LayerNorm 없음) | 평가에 **생성(FID, 4종 sampler)**과 **latent flow model** 추가. midterm discussion이 스스로 지적한 공백이다 |
| deterministic encoder + flatten(joint) SIGReg | baseline 확장: β-VAE → β-VAE, **CWAE**, WAE-MMD, SWAE, SIGReg 변형들 |
| λ를 방법별로 독립 sweep해 frontier로 비교 | 정합 지표를 학습 loss와 독립적인 **neutral metric**(moment-KL, radius QQ, participation ratio, MMD)으로 보강 |
| | SIGReg의 **×N scaling**을 제거하고 mean-type으로 통일 (midterm의 batch 2048 vs 256 혼란의 원인으로 보임) |
| | novelty framing: "새 regularizer"가 아니라 "SIGReg 계열을 VAE prior 대체물로 쓸 때의 체계적 분석" (CWAE 선행연구 때문) |

---

## 2. 연구 질문 → claim → 필요한 증거

| ID | Claim (논문 문장 형태) | 필요한 증거 | Stage |
|---|---|---|---|
| Q1 | "Sliced Gaussianity test 단독으로는 AE latent의 spectrum과 radial 구조를 놓친다. 2차 항(moment-KL)이나 W2/radial 통계량을 결합한 regularizer가 frontier를 개선한다" (또는 "차이 없음". 그것도 결과다) | 변형별 frontier, matched-PSNR 점수, blind-spot 진단(PR, radius QQ, tail), cost | A |
| Q2 | "같은 reconstruction에서 aggregate matching이 per-sample KL보다 q(z)를 N(0,I)에 가깝게 만든다. 반대로 같은 정합에서는 recon이 더 좋다" | 전 방법 full sweep frontier + matched point 3 seeds | B |
| Q3 | "prior에서 바로 sampling할 때는 aggregate matching이 확실히 유리하다. 2-stage(GMM/flow)에서는 [유지된다 / 사라진다 / 역전된다]" | sampler 4종의 gFID/KID/P&R, flow FID vs step, **whitening 대조군** | C |
| Q4 | "KL은 정보와 사용 차원을 줄이고, deterministic aggregate matching은 정보를 유지하지만 저차원 manifold를 Gaussian처럼 '접는다' (hole)" | linear probe, kNN, 사용 차원(ΔMSE), PR, intrinsic dimension, hole rate, decoder noise robustness | B/C 산출물 재사용 |

---

## 3. 이론 파트 (비용이 거의 없음, 논문 Method 절의 핵심)

### 3.1 KL의 3분해 — regularizer 지도

$$
\mathbb E_x \mathrm{KL}(q(z|x)\,\|\,p)
= \underbrace{I_q(X;Z)}_{\text{information}}
+ \underbrace{\mathrm{KL}(\mathcal N(\hat\mu,\hat\Sigma)\,\|\,p)}_{\text{2nd-order mismatch}}
+ \underbrace{J(q)=\mathrm{KL}(q\,\|\,\mathcal N(\hat\mu,\hat\Sigma))}_{\text{negentropy (shape)}}
$$

- 첫 등호는 ELBO surgery (Hoffman & Johnson)다. 둘째 분해는 p와 Gaussian fit의 log-density가 2차식이고, q와 그 fit의 1·2차 moment가 같아서 성립하는 Pythagorean identity다.
- 각 regularizer가 겨냥하는 항:

| Regularizer | I(X;Z) | 2차 mismatch | Shape J(q) |
|---|---|---|---|
| β-VAE (per-sample KL) | ✓ | ✓ | ✓ |
| SACReg (aggregate moment-KL) | – | ✓ (정확) | – |
| SIGReg / CWAE / SWAE / VISReg | – | ✓ (1D projection으로, 약함 → §3.3) | ✓ (1D projection으로) |

- 평가에서도 둘째 항은 **정확히** 계산하고(Gaussian-fit KL), 셋째 항은 proxy(sliced kurtosis, radius QQ)로 따로 보고한다. 그러면 "어떤 항이 생성 품질을 좌우하는가"를 분해해서 말할 수 있다.

### 3.2 SIGReg = sliced Gaussian-kernel MMD → K→∞이면 CWAE

$$
T_{EP}(u)=\int|\hat\varphi(t)-e^{-t^2/2}|^2e^{-t^2/2}dt
=\sqrt{2\pi}\Big[\tfrac{1}{B^2}\textstyle\sum_{ij}e^{-(u_i-u_j)^2/2}-\tfrac{\sqrt2}{B}\sum_ie^{-u_i^2/4}+\tfrac1{\sqrt3}\Big]
$$

- repo의 17-point quadrature와 closed form은 1e-5 이내로 일치한다 (`analysis/ep_check.py`).
- 방향 a가 sphere에서 uniform이면 `(aᵀΔ)²/‖Δ‖² ~ Beta(½, (d−1)/2)`다. 따라서 slice kernel의 방향 평균은 `₁F₁(½; d/2; −‖Δ‖²/2)`이고, 이는 CWAE의 Cramér–Wold kernel(γ=½)이다 (KerJEPA Thm 1, CWAE Prop 2와 일치).
  - 이 kernel은 IMQ처럼 꼬리가 다항식으로 감쇠한다. WAE가 RBF 대신 IMQ를 택한 이유와 같은 계열이다.
- 위치 짓기:
  - WAE-MMD: d차원 IMQ kernel, O(B²)
  - CWAE: 방향을 해석적으로 적분, O(B²d)
  - **SIGReg: 방향을 Monte-Carlo로 샘플링, O(B·K·T)**
  - SWAE / VISReg: slice별 W2, O(K·B log B)
- B=256에서는 모든 방법의 계산 비용이 무시할 수준이다. SIGReg의 실질적 장점(선형 비용, DDP에서 정확히 분해됨)은 큰 batch에서만 의미가 있다. 이 점을 정직하게 쓴다.

### 3.3 각 통계량이 "보는 것" — 직접 계산한 detection power

**Gradient 포화.** u ~ N(0, s²)일 때 population gradient는 다음과 같다. shift μ에 대해서는 μ≈2에서 최대이고 μ=8이면 0이다. 한 slice 위 outlier가 받는 pull은 `∝|u|e^{−u²/4}`로, |u|=6이면 5e-4다.

| scale s | 0.05 | 0.5 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| dT_EP/ds | −0.16 | −0.62 | 0 | +0.31 | +0.16 | +0.047 | +0.012 |
| d(s−1)²/ds (W2형) | −1.9 | −1.0 | 0 | +2 | +6 | +14 | +30 |

**Detection power.** N=256, d=64, K=256에서 (대안 − null) / sd_null로 잰 effect size다 (`analysis/power_check.py`).

| 대안 분포 | SIGReg-EP | sliced W2-QQ | moment-KL (SACReg) | radius QQ |
|---|---|---|---|---|
| rank 48 (trace 동일) | 3.0 | 3.2 | **525** | 3.8 |
| rank 32 | 9.7 | 9.5 | **1078** | 27.5 |
| 비등방 spectrum (1.6/0.4) | 3.3 | 3.6 | **58** | 4.3 |
| isotropic scale ×1.2 | 43.9 | 51.6 | 20.4 | **756** |
| mean shift ‖m‖=1 | 19.3 | 19.1 | 4.5 | 1.7 |
| radial scale-mixture (Cov=I) | 4.9 | 8.0 | 8.5 | **716** |

- 해석: sliced test(SIGReg, W2)는 1D marginal의 scale·shift에 강하다. 그러나 **b≈d에서는 spectrum/rank와 radial tail을 거의 못 본다.** 이는 PolarReg Prop B.1(rank에 대한 기대 초과량이 K와 무관)과 QQWorld가 관측한 radial tail(0.315 vs Gaussian 0.10)과도 맞는다.
- moment-KL은 spectrum을 정확히 잡지만 shape는 못 본다. **두 계열은 상보적이다.**

### 3.4 Batch scaling

- 공식 SIGReg는 `B·T_EP`(sum-type)이고 reconstruction은 batch-mean이므로, **유효 λ가 B에 비례**한다. SIGMA-VAE는 ×N을 빼고, VISReg는 mean을 쓴다.
- 이 프로젝트에서는 모든 regularizer를 **mean-type**으로 정의한다. 고정 B에서는 원조 SIGReg와 `λ_scaled = λ/B` 관계로 같은 모델이다. batch ablation에서 두 형태의 λ 전이성을 비교한다.

### 3.5 검증 가능한 예측

- **P1.** SIGReg 단독 AE latent는 participation ratio가 Gaussian 기준(d/(1+d/n))보다 낮고(비등방 spectrum), radius 분포가 χ_d보다 넓다. moment-KL을 더하면 PR이 회복되고, W2/radial 항을 더하면 tail이 회복된다.
- **P2.** prior-sample FID는 2차 mismatch와 radial mismatch를 따라간다. 따라서 P1의 blind spot을 고친 변형이 prior-sample FID를 개선한다.
- **P3 (d > ID에서의 support 불일치).** continuous deterministic encoder의 q(z)는 데이터 ID 이하 차원의 manifold에 놓인다. d ≫ ID이면 N(0,I_d)와의 정합은 원리적으로 불가능하다. regularizer는 manifold를 접어(curling) 통계량을 속이는 만큼만 맞추고, batch가 클수록 더 촘촘히 접는다 (Rubenstein et al. 2018). sliced/moment 통계량은 이를 거의 못 본다. 예측은 셋이다.
  - (i) prior-sample 품질은 d/ID가 커질수록 나빠진다.
  - (ii) 같은 d에서 SIGReg λ를 키우면 eff. rank와 SW2는 좋아져도 hole rate는 줄지 않는다.
  - (iii) random encoder + log-variance 패널티, 또는 latent noise aug가 이를 완화한다.

  midterm MNIST 결과는 이미 (ii)와 맞는다 (§5.0).
- **P4 (양방향).** isotropic latent는 1-stage sampling에는 유리하다. 2-stage flow에서는 비등방 latent가 더 나을 수 있다(RoAR-VAE, Spectrum Matching). whitening 대조군으로 판정한다.

→ Figure 후보: gradient profile 그림과 detection-power 표. 둘 다 GPU 없이 만들 수 있다.

---

## 4. 실험 설계

### 4.1 Data

| 용도 | 데이터 | 구성 | 비고 |
|---|---|---|---|
| **Main** | CIFAR-10 32×32 | train 45k / val 5k (stratified, 고정 seed, index 저장) / test 10k | selection은 val만, 최종 표는 test. random h-flip만 사용. latent 차원은 Stage S의 CIFAR proxy 점검(d∈{32, 64, 128})으로 정한다. CIFAR-10 ID는 MLE 13–26 (Pope et al. 2021)이고, 128은 Ghosh et al. 2020 protocol과 같다 |
| Sanity / 시각화 | MNIST | 기존 split 재사용 | 새 pipeline 재현 확인. (선택) 2-D latent 그림 |
| P2 (일반화) | CelebA 64×64 | 표준 split, center-crop 140 → 64 | CWAE/WAE/SWAE/Ghosh와 직접 비교 가능한 벤치마크. torchvision GDrive 대신 HF mirror 권장 |

- 전처리 [−1,1], PSNR은 [0,1] 기준이다.
- 데이터 ID를 실제 전처리 그대로 MLE(k=5, 10, 20)와 TwoNN으로 한 번 측정해 d 선택 근거로 쓴다. CPU로 충분하다.
- gFID reference는 CIFAR-10 train 50k 통계(torch-fidelity `cifar10-train`), rFID는 test 10k recon vs test 10k다.
- CIFAR는 uint8로 GPU에 상주시키고 augmentation도 GPU에서 한다 (dataloader 병목 제거).
- 데이터셋 메모: proposal은 CIFAR-100을 main으로 적었다. 생성 FID의 표준 reference와 비교 문헌 때문에 CIFAR-10으로 바꾸고, report에 이유를 한 줄로 쓴다.

### 4.2 Model

- **AE**: 기존 `ImageVAE`를 재사용한다 (query ViT encoder, output-token ViT decoder). CIFAR는 patch 4 (64 patch token)이다. latent는 **query K=16 × D=d/16** (d=64면 16×4, d=128이면 16×8)이고, d는 Stage S로 정한다. Stage S에서 conv가 확실히 이기면 Ghosh식 conv+BN encoder/decoder로 바꾸고 ViT query는 ablation으로 남긴다.
  - z에는 normalization을 걸지 않는다. LeWM 보고에 따르면 SIGReg 직전 LayerNorm은 최적화를 막는다. 현재 코드도 linear head다.
  - Proxy (Stage A): width 256, depth 6+6, heads 4 (~10M).
  - Main (Stage B–D): width 384, depth 8+8 (~28M), heads 6. run당 ≤45분이면 midterm과 같은 12+12 (43M)로 올린다.
  - VAE만 Gaussian head (μ, logσ²), 나머지는 deterministic head다.
- **Latent generator (Stage C)**: 모든 방법에 동일하게 쓴다.
  - 기본: **MLP-ResNet flow** (flatten d-dim, width 1024, 6 blocks, adaLN time conditioning, ~10M). rectified flow / conditional flow matching (`x_t=(1−t)z+tε`, v-target), logit-normal t. 대안은 6-layer token transformer(DiT식 adaLN-Zero)다.
  - 학습 50k step, batch 512, AdamW 3e-4, EMA 0.999. 샘플링은 Euler 100 step. VAE는 posterior sample로 학습한다.
  - 입력 표준화: 기본은 **차원별 mean/std 표준화**다. VAE에 가장 유리한 처리로, 대각 2차 mismatch를 제거한다.
  - **대조군**:
    - AE·β-VAE latent를 **PCA-whitening**해서 학습 (P4: isotropy의 효과를 분리)
    - SIGReg latent를 표준화 없이 학습

### 4.3 공통 학습 프로토콜

| 항목 | 설정 |
|---|---|
| Recon loss | pixel-mean MSE (모든 방법 동일. LPIPS/GAN 없음 → 통제 실험) |
| Optimizer | AdamW (β=0.9, 0.95), lr 3e-4, warmup 1k step → cosine to 10%, wd 1e-4 (bias/LN/pos-emb 제외), grad clip 1.0 |
| Precision | BF16 autocast, loss와 regularizer는 FP32 (현 코드 `stable_float` 유지) |
| Batch | 256 (= regularizer의 statistics batch). DDP 없음, **run당 GPU 1개** (proxy는 GPU당 2–3 run 동시 실행 검토) |
| 길이 | Proxy 40 epoch (~7k step) · Main 100 epoch (~17.6k step) |
| Seeds | sweep은 1 seed, matched operating point는 3 seeds |
| 저장 | 최종 ckpt + train/val/test latent(fp16) + metrics.jsonl. 이후 분석은 재학습 없이 latent로 수행 |

### 4.4 Regularizer zoo (survey 반영 확정안)

문헌상의 "변형"은 대부분 아래 **구별되는 family**의 재매개화다. family마다 대표 하나만 넣는다 (근거는 부록 A).

| ID | Regularizer | 정의 (mean-type) | Family / 검증하려는 것 | 우선순위 |
|---|---|---|---|---|
| R0 | AE | λ=0 (N(0,I) sampling과 ex-post GMM으로 평가) | 기준 | P0 |
| R1 | β-VAE | β·mean_i KL(N(μ_i,σ_i²)‖N(0,I)) | per-sample KL. 대체 대상 | P0 |
| R2 | **SIGReg** (LeJEPA) | EP, t∈[0,3] 17-pt, K=256 매 step 재샘플 | sliced CF test. 기준 | P0 |
| R3 | **CWAE** (analytic Cramér–Wold) | γ=½ (= R2의 K→∞)와 Silverman γ 두 가지 | slice noise와 bandwidth 분리. 가장 가까운 선행연구 | P0 |
| R4 | VISReg | L_scale=(1/D)Σ(1−σ_j)² + L_center=mean(μ²) + L_shape: stop-grad 표준화 projection의 sorted QQ vs Φ⁻¹(i/(N+1)), K>D | scale/shape 분리, 비포화 W2 | P0 |
| R5 | SWAE | sorted projection vs sorted prior-sample projection (W2) | sliced W2 선행연구 | P0 |
| R6 | SACReg | ½(‖μ̂‖² + tr Σ̂ − log det(Σ̂+εI) − d)/d | aggregate **2차 항만** (§3.1의 둘째 항) | P0 |
| R7 | **SIGReg + SACReg** | R2 + c·R6. c는 init gradient norm이 같아지게 고정하고 λ 하나만 sweep | §3.3의 상보성. **핵심 변형 가설** | P0 |
| R8 | WAE-MMD | IMQ, C=2d·σ², scale {0.1, …, 10} 합 (WAE 공식 구현) | non-sliced kernel MMD 고전 | P1 |
| R9 | PolarReg-naive | radius QQ vs χ_d + pairwise-cosine QQ vs Beta + HSIC(ρ, û). b=256, d=64 튜닝값 λ_û=20, λ_ρ=0.045에서 시작 | radial 구조 (생성 시 반지름이 중요). 공개 코드 미확인 → 구현 리스크 | P1 |

- 넣지 않는 것과 이유:
  - BHEP: unsliced Gaussian MMD로 R3/R8과 중복된다.
  - RDMReg: 비-Gaussian target용이다.
  - Weak-SIGReg: covariance sketch로 R6과 중복된다.
  - sliced moments: LeJEPA Thm 3상 불충분하고 R4/R6과 중복된다.
  - AD/CvM: W2-QQ와 성격이 겹친다.
  - UR-JEPA/sphere target: target이 N(0,I)가 아니다.
  - 고정 방향: LeJEPA에서 이미 재샘플이 압도적이라 axis ablation에서만 확인한다.

**Axis ablation** (R2와 Stage A best 대상, proxy scale, λ 3점)
- [P0 조건부] **encoder 종류**: deterministic vs random. random은 Gaussian encoder이고, regularizer를 샘플 z에 걸며 L1 log-variance 패널티 `λ_p·mean_n Σ_i |log σ²_i(x_n)|`를 더한다 (Rubenstein et al. 2018). 패널티가 없으면 분산이 0으로 붕괴해 deterministic과 같아진다. Stage S에서 d > ID 문제가 확인되면 P0로 올린다.
- [P1] latent 차원 d ∈ {32, 64, 128}: d/ID 비율에 따른 frontier와 prior-sample 품질 변화
- [P1] slices K ∈ {16, 64, 256, 1024} + 고정 256
- [P1] batch B ∈ {64, 256, 1024} × {×N, mean}: λ 전이성
- [P1] joint(flatten) vs tokenwise vs both: cross-token 의존성
- [P2] EP window γ ∈ {½, 0.12} / 적분 범위 [0,1] vs [0,3]
- [P2] z normalization 없음 / BN(no affine) / LN (LN은 실패 예상)
- [P2] small-batch 보강: QQ queue (QQWorld) 또는 detached latent bank

### 4.5 평가 지표 (모든 run 공통, 저장된 latent로 계산)

| 축 | 지표 | 메모 |
|---|---|---|
| Reconstruction | PSNR, SSIM, rFID-10k, (선택) LPIPS | VAE는 posterior mean (sampled도 기록) |
| **Prior 정합: 2차 항** | **Gaussian-fit KL** = ½(tr Σ̂ + ‖μ̂‖² − d − log det Σ̂) (§3.1 둘째 항의 정확한 값), **participation ratio** (기준: d/(1+d/n), n=10k에서 ≈126.4) | held-out 10k latent |
| **Prior 정합: shape 항** | radius QQ-RMSE vs χ_d, radial tail rate, 방향 1k개의 \|skew\|·\|excess kurt\| 평균, P(\|u\|>3) vs 0.0027 | negentropy proxy |
| Prior 정합: 보조 | MMD² (IMQ 고정), SW2 (고정 1k 방향), EP (고정 방향) | SW2와 EP는 일부 방법의 학습 loss와 같아서 편향되므로 보조로만 쓴다. **같은 크기의 진짜 N(0,I) sample로 계산한 null floor**를 모든 지표에 함께 보고 |
| 생성 | gFID-10k (최종 표는 50k), KID, precision/recall (k=3) | sampler 4종: N(0,I) / ex-post full-cov Gaussian / ex-post GMM (10 comp, Ghosh protocol) / latent flow |
| 정보·표현 | linear probe, kNN-20, active units, (VAE) posterior σ와 rate, **사용 차원**: 차원 j를 0으로 바꿨을 때의 ΔMSE | aggregate matching은 모든 차원의 분산을 1로 만들어 active units가 자명하게 꽉 차므로 ΔMSE를 따로 본다. deterministic encoder의 I(X;Z)는 정의상 무한이라 proxy로 측정한다는 점을 명시 |
| Latent 기하 | **intrinsic dimension** (TwoNN), **hole rate** (prior sample 중 최근접 code 거리가 code끼리 NN 거리의 99th percentile을 넘는 비율), decoder robustness: D(z+σε), σ∈{0.1, 0.25, 0.5}의 PSNR 하락, interpolation FID | P3 검증 |
| 기억/과적합 | 생성 latent의 최근접 train 거리 vs held-out latent의 최근접 train 거리 | deterministic latent를 flow가 외울 위험이 있어 반드시 확인 |
| Cost | regularizer 단독 fwd+bwd ms, peak memory (B∈{256, 1k, 4k}, d∈{128, 512}, K∈{256, 1024}) | microbenchmark |

### 4.6 λ calibration과 사전 등록 선택 규칙

- **Calibration (Stage 0)**: regularizer마다 init에서 `‖∇R‖/‖∇L_rec‖` (encoder 파라미터 기준, 여러 batch 평균)를 재고, 이 비율이 {0.01, 0.03, 0.1, 0.3, 1}이 되는 λ로 grid를 잡는다. proxy 10 epoch 짧은 run으로 grid가 "AE 수준 → null floor"를 덮는지 확인하고, 필요하면 grid를 한쪽으로 민다.
- **Stage A → B 승격**:
  - 점수 S: 변형별 λ-curve에서 val PSNR이 T_hi(= AE−0.5 dB)와 T_lo(= AE−1.5 dB)일 때의 **prior-sample FID**를 log λ 보간으로 구해 평균한다.
  - S 상위 2개를 승격하고, **R2(SIGReg)와 R3(CWAE)는 항상 포함**한다.
  - 동률(FID 차이 < ~2)이면 단순한 쪽을 택한다. 보조 기준은 neutral 정합 지표, 안정성, cost다.
  - Fallback: 가장 강한 λ에서도 T_lo에 도달하지 않는 방법은 그 끝점 값을 쓰고 표에 표시한다. "같은 Gaussian-fit KL에서의 PSNR"로도 읽어서 결론이 축 선택에 의존하지 않는지 확인한다.
- **Stage B operating point**: T_hi, T_lo에 가장 가까운 λ를 고른다. ±0.2 dB를 벗어나면 log-보간 λ로 1회 추가 학습한다. T_hi에서 3 seeds를 돌린다.
- 모든 선택은 val로만 하고, test는 최종 표에서 한 번만 쓴다.

---

## 5. Stage별 실행 계획

추정 throughput: proxy run ≈ 6–10분, main run ≈ 30–50분, flow model ≈ 10–20분 (A6000, BF16). **T0에 15분 profiling 후 epoch 수를 확정한다.**

### 5.0 midterm MNIST prior sampling 실패 진단 (artifacts 재분석, 2026-12-02)

대상: 32×32 (28×28 zero pad), patch 8 (token 16개), query 4×16 = 64-d, ViT-S 12+12, batch 256, 4,280 step (~18 epoch). loss는 pixel-mean MSE + λ·(regularizer). SIGReg λ 8점(≤1e-4), VAE β 8점, seed 42 하나.

> **수정 (같은 날, KL 실험 재검토 후).** 처음 분석에서는 "VAE는 sampling이 된다 → SIGReg 쪽 문제"로 읽었다. 이는 과했다. VAE의 숫자형 sample은 표준 β의 4–8배에서 blur를 대가로만 나왔다. 두 방법이 함께 실패하므로 아래처럼 공통 원인 중심으로 다시 정리한다.

| 관찰 | 근거 | 해석 |
|---|---|---|
| **SIGReg latent가 강하게 비등방** | effective rank 12.7–42.8 (N(0,I₆₄) 기준 63.6). SW2 0.10–0.60 (null floor 0.037) | 계산해 보면 trace만 맞춘 순수 rank-26 / rank-43 Gaussian이 SW2 0.112 / 0.071을 낸다. 측정된 불일치의 대부분은 **spectrum 집중(§3.3의 blind spot)**으로 설명된다. prior sample은 data가 거의 쓰지 않는 방향까지 분산 1로 채우므로 off-manifold로 떨어진다. 이 비등방의 근원은 아래의 d ≫ ID다 |
| **정규화가 약했음** | λ 상한 1e-4. weighted SIGReg는 학습 후반 1e-4–3e-4로 MSE(~4e-3)의 수 %에 불과하고, step 1,500 이후 거의 안 줄어든다 | 정합이 "싼 만큼만" 이루어졌다. null floor 근처까지 가는 λ 구간을 한 번도 보지 않았다 |
| **recon이 좋은 SIGReg run일수록 sample이 깨짐** | 깨끗한 숫자형 sample은 λ=2e-5, 7e-5 두 run에서만 나왔다. 이 둘은 MSE가 더 나쁘고(0.0076–0.0078) eff. rank도 낮다(14–16). recon이 좋은 run(MSE 0.0044, rank 26–43)은 획만 뒤섞인 sample을 낸다 | Rubenstein et al. (2018)의 **curling**과 같은 그림이다. λ가 커질수록 ≤ID 차원의 code manifold를 더 접어 eff. rank와 SW2는 좋아진다. 하지만 support는 여전히 저차원이라 prior sample은 접힌 면 사이의 빈 공간(hole)에 떨어진다 (§3.5 P3-ii) |
| **KL-VAE도 prior sampling 실패** | pixel-mean MSE + β·KL(합)은 Gaussian decoder σ² = βD/2 = 512β (D=1024)와 같다. σ²를 MSE에 맞춘 표준 ELBO VAE는 β* = 2·MSE/D ≈ 1–2e-5다. 실제 β=1e-5와 2e-5 run은 β/β* = 0.91, 1.16이고, 각각 형태가 깨진 숫자와 8/9/3 위주로 섞인 숫자를 낸다. β를 표준의 4–8배(1e-4, 3e-4)로 올려야 다양해지지만 blur가 심하고 MSE가 2–3배 나빠진다. β≤3e-6은 AE처럼 획이 뒤섞인다 | recon과 sample을 동시에 만족하는 β가 이 셋업에는 없다. KL 쪽 aggregate 불일치 자체는 알려진 현상이다 (Hoffman & Johnson; Dai & Wipf; Ghosh App. A의 β trade-off). 다만 같은 MNIST에서 선행연구 VAE는 N(0,I) sampling FID 19 수준이 나온다 (Ghosh Table 1, d=16) → **셋업도 원인**이다 |
| **사용 차원이 β와 무관하게 ~15** | β≥2e-5 다섯 run의 μ effective rank가 14.4–15.4로 거의 일정하다 (64-d 중). 나머지 ~49 방향은 posterior noise(σ² 0.05–0.5)만 채운다. MNIST ID 추정치는 MLE 7–13 (Pope et al. 2021) | 사용 차원은 regularizer가 아니라 **데이터 ID**에 묶여 있다. N(0,I) sample은 그 ~49 방향에서 decoder가 학습 중 본 noise 폭의 1.4–4.5배(=1/σ) 밖에 떨어진다. β를 키울수록 σ²가 커져 이 간격이 줄어드는 것이 β에 따른 sample 개선과 맞는다 |
| VAE sample의 클래스 편향 (8/9/3/0 위주) | 육안으로 1, 4, 7이 드묾 | prior mass의 상당 부분이 code manifold 바깥이라 "평균적 획"으로 decoding된다. Rubenstein et al.이 지적한 **잘못된 생성 비율**과 같은 현상이다. ex-post GMM이나 flow로 고쳐지는지 봐야 한다 |
| **선행연구의 성공 셋업과 세 축이 동시에 다름** | WAE (Tolstikhin et al.): conv+BN, d=8, 100 epoch. RAE (Ghosh et al.): conv+BN, d=16, 32×32 pad, 100 epoch. midterm: ViT-S patch 8, d=64, ~18 epoch | 지금 데이터로는 어느 축이 원인인지 분리할 수 없다 → known-good anchor에서 한 축씩 옮긴다 |
| **최적화 민감도** | 학습 곡선에 spike는 없다. 다만 4,280 step 시점에도 MSE가 계속 내려가고(미수렴), 같은 init·data 순서인데도 run이 λ와 무관하게 두 MSE 그룹(≈0.0033 vs ≈0.0055)으로 갈린다 | single-seed λ sweep은 신뢰하기 어렵다. LR/schedule 민감도와 seed 분산을 먼저 재야 한다 |

**결론 (수정).** KL-VAE와 SIGReg가 함께 실패하므로 regularizer보다 공통 셋업이 주원인이다.
- (1) **d ≫ ID (주원인 후보).** d=64 vs MNIST ID 7–13이다. deterministic encoder로는 정합이 원리적으로 불가능하고, KL-VAE는 noise로 일부만 메운다. 두 방법의 실패 양상 차이(SIGReg: 획 뒤섞임 / VAE: blur·혼합·클래스 편향)는 encoder noise 유무로 설명된다.
- (2) **아키텍처와 학습 길이.** ViT-S에 patch 8이라 token이 16개뿐이고, ~18 epoch로 선행연구 100 epoch의 1/5 수준이다. 배제하지 못했다.
- (3) 부차 요인: 약한 λ 상한, seed 민감도.

단서가 하나 있다. Rubenstein et al.의 CelebA 실험에서는 d가 ID의 ~5배(128)여도 FID가 크게 나빠지지 않았고(76.8 vs 최적 71.6), ~10배(256)에서 무너졌다(147.6). 우리 비율(64/7–13 ≈ 5–9배)은 경계라서 (1)만으로 다 설명된다고 단정할 수 없다. 그래서 Stage S는 d와 아키텍처를 교차로 본다.

### Stage S — 셋업 검증 (Stage A 전에, P0, ~3h wall)

원칙: **known-good anchor에서 출발해 한 축씩 옮긴다.** 선행연구에서 N(0,I) sampling이 되는 셋업을 우리 pipeline으로 먼저 재현하고, 거기서 d와 아키텍처를 하나씩 우리가 원하는 쪽으로 바꾼다. checkpoint가 artifacts에 남아 있지 않으므로(probe만 있음) 모두 새로 학습한다. 모든 run은 latent와 checkpoint를 저장한다.

| 단계 | 내용 | 판정 |
|---|---|---|
| **S0 known-good anchor** | Ghosh식 conv+BN (32×32 pad), d=16, KL-VAE (β=β*) / WAE-MMD (IMQ) / det. SIGReg. 50 epoch와 100 epoch 둘 다 | 셋 모두 숫자형이고 클래스가 고른 N(0,I) sample을 내야 한다 (문헌: MNIST N(0,I) FID VAE 19, WAE 20). 안 나오면 pipeline 버그(전처리, loss scale, eval)부터 고친다. 50 epoch로 충분한지도 여기서 정한다 |
| S1 sampler 분해 | 같은 모델에서 다섯 가지를 decoding한다: N(0,I) / ex-post full-cov Gaussian / GMM-10 / 실제 code + σε (σ∈{0.1, 0.3, 0.5}) / 실제 code 사이 interpolation. S0·S2 모델 전부에 적용 | Gaussian/GMM은 좋은데 N(0,I)만 나쁨 → 정합 부족. code+작은 σ부터 깨짐 → decoder hole. recon은 좋은데 모든 off-data가 깨지고 conv는 괜찮음 → 아키텍처 |
| **S2 d × 아키텍처 교차** | d∈{8, 16, 32, 64} × {conv (S0와 동일), ViT query} × {KL-VAE (β≈β*), det. SIGReg, random-encoder SIGReg} × 2 seeds = 48 run (실제 실행: WAE를 추가하고 seed 1개, family당 λ 2단계로 56 run. 아래 결과 참고). epoch는 S0에서 정한 값으로 통일. latent ID(MLE, TwoNN)와 hole rate도 측정 | **사전 예측**: d가 주원인이면 모든 조합이 d≤16에서 통과하고 d가 커질수록 나빠지며, random-encoder가 가장 덜 나빠진다. 아키텍처가 주원인이면 conv가 모든 d에서 ViT보다 확실히 낫다. 둘 다면 둘 다 보인다. query/spatial layout 대조는 ViT가 통과할 때만 추가 |
| S3 정합 강도와 종류 | d=64에서 SIGReg λ를 상한 위로 확장해 SW2가 floor의 ~2배 이내가 될 때까지 올린다. + SACReg(log det) 추가 | P3-ii 검증: eff. rank·SW2는 좋아지는데 hole rate·sample은 그대로인지 |
| S4 hole 처치 | d=64에서 random encoder + L1 log-variance 패널티 λ_p∈{0.01, 0.1, 1} (Rubenstein et al. 2018) / det. + latent noise aug (z+σε, σ∈{0.1, 0.3}) | hole rate와 sample 지표가 d=16 수준으로 회복되는지 |
| S5 최적화 | 최종 후보 2개 × 3 seeds, LR {1e-4, 3e-4}, 학습 2배 | seed 간 MSE 분산이 방법 간 차이보다 작은지, midterm의 두 그룹 분기가 사라지는지 |

- **MNIST sample 평가 지표**: Inception FID는 MNIST에서 의미가 없으므로, MNIST CNN classifier(~99%)를 하나 학습해 쓴다.
  - 품질: sample의 평균 max-softmax confidence
  - 다양성: 예측 클래스 histogram의 entropy (최대 log 10)
  - 분포 거리: classifier feature로 계산한 FID
- **CIFAR로 넘어가기 위한 gate**:
  - **G0 (anchor)**: S0에서 세 방법 모두 G2 기준을 통과한다. 통과 전에는 다른 결론을 내지 않는다.
  - **G1 (정합)**: aggregate 방법 중 하나 이상이 recon 손실이 작은 상태에서 eff. rank ≥ 0.9×기준, SW2 ≤ 2×floor를 달성한다.
  - **G2 (샘플)**: 기준 VAE와 최소 한 aggregate 방법이 confidence ≥ 0.9, class entropy ≥ 0.9·log 10을 달성한다.
  - **G3 (안정성)**: seed 분산이 방법 간 차이보다 작다.
  - **G4 (셋업 확정)**: S2로 (아키텍처, d/ID 비율, encoder 종류)를 정한다.
- **G4 권고**:
  - 아키텍처: ViT query가 G2를 통과하면 midterm과의 연속성을 위해 유지한다. 통과하지 못하는데 conv가 통과하면 **main을 표준 conv 아키텍처로 바꾼다** (Ghosh/CWAE의 CIFAR·CelebA 수치와 직접 비교할 수 있다는 장점도 있다). 이 경우 ViT query는 ablation으로 남긴다.
  - latent 차원: d가 주원인으로 확인되면 CIFAR main d를 ID(13–26)의 2–3배인 **64**로 두고, 128은 Ghosh 비교용 보조 점으로 둔다.
  - encoder: random-encoder SIGReg가 d=64에서 회복되면 main 방법 후보로 올린다 (§4.4 encoder axis). 이 경우 논문의 주장이 "aggregate matching은 random encoder와 함께 써야 한다"로 구체화된다.
- **CIFAR proxy 점검**: gate 통과 후 CIFAR proxy에서 축약 재확인한다. d∈{32, 64, 128} × 최종 아키텍처 × {VAE, det. SIGReg, random-encoder SIGReg}, 1 seed로 ~9 run이다. 자연 이미지는 ID가 더 커서 결론이 달라질 수 있다. 데이터 셋업(정규화, flip, 45k/5k split, FID reference)도 이 단계에서 고정한다.

#### Stage S 결과 (S0 + S1 + S2, 2026-12-02, TRINITY 3090 ×16)

실행 규모: 76 run, seed 0. 구성은 다음과 같다.
- S0: 20 run (50 epoch 17개 + 100 epoch 3개).
- S2: 56 run. 설계안(seed 2개 × 48)을 바꿔 seed 1개, family당 λ 2단계로 돌렸다.

GPU 점유는 약 16 GPU-h, wall은 약 65분이다. 3-8은 다른 사용자와 공유해서 step이 약 2.2배 느렸다. 원인이 사양이 아니라 공유라서 제외하지 않았다.

평가 지표 기준값:
- classifier test 정확도 99.4%.
- MNIST 데이터 ID: TwoNN 13.5, MLE 12.2–13.0.
- val vs test classifier-FID 8.1. 이것이 노이즈 바닥이다.
- 모든 run의 recon FID가 7.6–10으로 이 바닥에 있고 recon confidence는 0.99다. 따라서 **eval pipeline 버그는 아니다**.

λ는 사전 등록 규칙(§4.6, S0 50 epoch 기준)으로 정했다.
- det. SIGReg λ=100.
- WAE λ=10. WAE 논문 값과 같다.
- RE-SIGReg λ=100, λ_p=0.1. 기준을 넘는 λ가 없어서 SW2 최소값을 골랐다.

**S0 (conv, d=16).** N(0,I) prior 샘플의 지표는 다음과 같다.
- VAE β×1/×4: confidence 0.80/0.83, classifier-FID 419/322.
- SIGReg λ 3→300: FID 350→242.
- WAE λ 3→300: FID 324→239.
- RE-SIGReg λ_p=0.1: FID 237–251.
- AE: FID 2475.

λ를 키우면 SW2와 FID는 단조롭게 좋아지지만, 모든 방법이 confidence 0.86 아래에 머문다. **G0는 통과하지 못했다.** 100 epoch로 늘리면 FID가 8–35 좋아지는 대신 val MSE가 0.0053→0.0060으로 나빠진다(과적합). 그래서 epoch는 50으로 고정한다.

**S1 (sampler 분해).** d≤16에서 sampler별 결과:
- GMM-10: FID 23–60, confidence 0.91–0.96.
- code+0.3ε: FID 10–20.
- N(0,I): FID 200–400.

decoder는 code 주변에서 매끄럽고 aggregate posterior는 클래스별로 뭉쳐 있다. 실패의 원인은 **N(0,I)와 q(z)의 정합 부족**이다. decoder hole이 아니다.

**S2 (d × 아키텍처).** conv의 N(0,I) classifier-FID (괄호는 confidence):

| 방법 | d=8 | d=16 | d=32 | d=64 |
|---|---|---|---|---|
| σ-VAE β×4 | 201 (0.88) | 319 (0.83) | 536 (0.77) | 659 (0.75) |
| det. SIGReg λ=1000 | **114 (0.92)** | 240 (0.86) | 493 (0.79) | 761 (0.72) |
| WAE λ=10 | 185 (0.89) | 286 (0.84) | 512 (0.78) | 784 (0.73) |
| RE-SIGReg λ=1000, λ_p=0.1 | **116 (0.92)** | 208 (0.87) | 235 (0.86) | 220 (0.87) |

사전 예측과 대조한 결과:
- **(i) d가 주원인: 확인.**
  - conv와 ViT 모두, 모든 family에서 prior FID가 d에 따라 단조 증가한다.
  - μ의 latent ID는 d에 상관없이 6.5–14 정도다. 즉 q(z)는 d보다 훨씬 낮은 차원에 놓인다.
  - d=8에서는 conv의 모든 방법이 G2 경계(confidence 0.88–0.92) 근처까지 온다.
- **(ii) random encoder가 가장 덜 나빠짐: 확인.**
  - RE-SIGReg는 d≥16에서 FID가 거의 평평하다.
  - posterior 분산이 d에 따라 0.008→0.05→0.50→0.77로 커진다. 안 쓰는 방향을 노이즈로 채우는 것이다.
  - 정확히는 VAE식 pruning이다. active unit이 d=32에서 17/32, d=64에서 22/64이고, μ의 effective rank는 약 15다. 그래서 d=64 RE-SIGReg는 d=16 det. SIGReg와 거의 같은 지점에 놓인다(MSE 0.0065 vs 0.0064, FID 220 vs 240). 아래 검토 메모 참고.
- **P3-ii (통계량은 속지만 샘플은 나쁨): 확인.**
  - conv d=64 det. SIGReg λ=1000: SW2는 floor의 1.26배, effective rank는 63.2/63.6. 그런데 hole rate 0.58, FID 761이다.
- **(iii) 아키텍처: conv가 더 견고하다.**
  - ViT에서 det. SIGReg/WAE는 conv가 견디는 λ에서도 recon이 먼저 무너진다. λ=1000이면 MSE 0.025–0.05다.
  - **ViT의 RE-SIGReg는 8 run 중 7 run이 posterior collapse했다.** σ²=1, decoder가 z를 무시하고, FID는 2230이다. d=64 λ=100 한 run만 정상이었고, 그 run은 confidence 0.94, FID 202다.
  - random encoder에 aggregate 정합을 걸면 q(z|x)=N(0,I)라는 자명한 해가 생긴다. recon 신호가 약한 초기에 그 해로 빠진다.
- **VAE baseline: β*에서 σ-VAE는 사실상 deterministic이다.**
  - posterior 분산이 3e-4–2e-3이다.
  - ViT β×4의 FID는 d=8에서 116, d=16에서 91이다. 지금까지 나온 최고 FID다.
  - (검토 후 정정) d=16/32의 ViT β×4는 KL pruning이 아니다. active unit이 16/16, 32/32이고 posterior 분산 중앙값은 0.05/0.03이다. 대신 μ가 비등방적으로 몰리고(effective rank 7–8, cov RMSE 0.26–0.29), MSE가 0.012로 d=8 run 수준까지 나빠졌다. 사실상 d≈8처럼 동작해서 FID가 좋은 것이다. 진짜 pruning(active 16/64, 분산 중앙값 0.97)은 ViT β×4 d=64에서만 나타난다.

Gate 상태:
- G0 ✗ (d=16도 MNIST에는 크다).
- G1 ✓.
- G2: 부분 통과.
  - conv d=8: det. SIGReg와 RE-SIGReg는 통과, VAE는 0.88로 경계.
  - ViT: VAE β×4가 d=8/16/32에서 통과, RE-SIGReg는 d=64 λ=100에서만 통과.
- G3: 미실시. seed 1개만 돌렸다.

**G4 결정안 (팀 확인 필요):**
1. main 아키텍처는 conv로 하고, ViT query는 ablation으로 둔다.
2. main aggregate 방법은 random-encoder SIGReg로 하고, det.는 대조로 둔다. 논문의 주장은 "d>ID에서는 aggregate matching에 random encoder가 필요하다"가 된다.
3. CIFAR d=64를 유지한다. det.는 d=64에서 prior sampling이 실패할 것으로 예상하는데, 이것 자체가 결과가 된다.
4. VAE baseline은 β*만 쓰지 말고 β ∈ {×4, ×16, ×64}를 포함한다. KL pruning이 효과적인 차원을 줄이는 경로이므로 공정한 비교에 필요하다.

**다음 S3/S4 (수정안):**
- (a) RE-SIGReg collapse 처치. d=64에서 {conv, ViT} × λ_p ∈ {0.01, 0.03, 0.1}을 돌리고, λ_p를 0에서 시작하는 warm-up을 붙인다.
- (b) VAE β ∈ {16, 64}를 conv/ViT d=64에서 돌린다.
- (c) S5 seed는 최종 후보 2개에 대해서만 돌린다.

#### Stage S 검토 메모 (2026-12-02)

그림: `stage_s/s2_fid_vs_mse.png` (run마다 x=val MSE, y=prior FID).

1. **conv에서 prior FID는 대부분 recon MSE로 설명된다.**
   - σ-VAE β×1을 뺀 conv 24 run에서 log FID와 log MSE의 상관은 r=−0.97이다(FID ∝ MSE^−0.87).
   - 방법이 달라도 거의 한 선 위에 놓인다. d를 키우면 MSE가 좋아지는 만큼 FID가 나빠진다.
   - RE-SIGReg 8 run은 모두 이 선보다 3–16% 아래에 있다. σ-VAE β×1은 평균 48% 위에 있다(SW2가 floor의 4.7–8.3배라 aggregate가 prior와 안 맞는다).
2. **RE-SIGReg의 d-견고성은 대부분 "d와 무관하게 MSE≈0.006 지점을 고르는 것"이다.**
   - auto-pruning으로 effective 차원을 약 15–22로 유지한다.
   - 같은 MSE에서의 이득은 약 10%다. seed 분산을 모르는 지금은 확정할 수 없다.
   - 따라서 논문의 주장은 "random encoder가 d를 자동으로 고른다"까지는 지지되고, "같은 recon에서 샘플이 더 좋다"는 아직 지지되지 않는다.
3. **방법 비교는 matched-MSE(또는 FID–MSE 곡선)로 해야 한다.**
   - d=64에서 VAE β×4의 MSE는 0.0016, RE-SIGReg는 0.0065로 VAE가 4배 잘 복원한다. 같은 지점의 비교가 아니다.
   - kl_per_image도 σ-VAE 128–215 nats, RE-SIGReg 약 28 nats로 rate가 크게 다르다.
   - S4(b)의 β sweep은 이 비교를 위해 꼭 필요하다.
4. **seed 분산은 아직 모른다.**
   - S0와 S2의 d=16 중복 run은 seed가 같아서 FID가 소수점까지 같다. 학습이 seed에 대해 결정적이라 분산을 추정할 수 없다.
   - 20% 미만의 차이는 해석을 보류한다.
5. **S2 표의 λ=1000은 사전 등록 λ=100의 10배 단계다.** det. SIGReg는 d≥32에서 λ=100이 더 낫다(480/715 vs 493/761). 결론은 바뀌지 않지만 본문에서는 두 단계를 모두 보여준다.
6. **ViT collapse의 원인이 더 구체적이다.** (MSE가 처음 0.045 아래로 내려가는 step 기준. 처음 쓴 "모든 family가 약 2000 step"은 틀려서 고쳤다.)
   - conv는 모든 run이 200 step 안에 평균 이미지 plateau(MSE≈0.052)를 벗어난다.
   - ViT는 family마다 다르다. VAE 600–1000, WAE 600–800, det. SIGReg λ=100 800–1200, λ=1000 1200–5400 step이다. RE-SIGReg는 8 run 중 7 run이 끝까지 못 벗어났다(d=64 λ=100만 1800 step).
   - det. SIGReg ViT는 plateau 동안 EP 값이 0.40에 머문다. 이는 모든 z가 한 점에 모였을 때의 EP 값 √(2π)(1−√2+1/√3)≈0.41과 같다. 즉 latent가 한 점으로 collapse했고, collapse 근처에서 SIGReg의 복원 gradient가 약하다(§3.3). VISReg가 고치려는 문제와 같다.
   - RE-SIGReg는 posterior가 σ²=1(logvar=0)로 초기화되고, |logvar| 패널티의 최소점도 logvar=0이다. 즉 collapse 해에서 출발하고, decoder가 z를 쓰기 전에 그 해가 굳는다.
   - det. SIGReg λ=1000 ViT는 MSE 0.025–0.05로 끝나 덜 학습됐다.
   - 처치 후보: λ_p warm-up, logvar 음수 초기화, 비포화 scale 항(VISReg), ViT lr/warm-up 점검.
7. 부차적: 선형 보간(interp) FID는 최고 모델도 150–250이다.

#### S3 결과 — SIGReg 변형 MNIST 점검 (2026-12-03, 52 run, 실패 0)

그림 `stage_s/s3_variants_fid_vs_mse.png`, 표 `stage_s/stage_s3.csv`. conv 수치는 S2 conv 선(log FID = 1.107 − 0.869 log MSE)으로부터의 잔차(%)이며, 음수는 같은 MSE에서 FID가 더 낮다는 뜻이다.

| family | conv 잔차 평균 (min / max) | 메모 |
|---|---|---|
| CWAE (det) | **−9.7%** (−23.7 / +14.2) | d=16에서 −15~−24% |
| RE-CWAE | **−13.4%** (−22.4 / +1.0) | |
| RE-SIGReg | −10.0% (−14.8 / −2.9) | S2와 같은 경향 |
| RE-VISReg | −6.8% | |
| VISReg (det) | −0.8% | hole rate 0.23–0.84 |
| SIGReg (det) | +2.8% | |
| SACReg (det) | **+43%** (+4 / +89) | hole rate 0.31–0.96. 2차 항만 맞추면 shape(negentropy)가 남아 prior 표본이 구멍에 떨어진다(§3.1 예측과 일치) |

- seed 분산을 모르므로 20% 미만 차이는 보류한다. 확실한 것은 SACReg 단독의 악화와 CWAE의 d=16 개선뿐이다.
- **ViT: VISReg는 4 run 모두 영구 collapse했다** (MSE 0.0677 = 평균 이미지, AU 0, FID ≈2200). 메모 6의 "비포화 scale 항이 collapse를 고친다"는 가설은 기각한다. collapse 해(z≈0)에서는 center 항이 0이고 stop-grad 표준화된 shape 항은 기울기를 주지 못한다.
- ViT CWAE·SACReg는 400–800 step에 plateau를 벗어난다(S2 SIGReg λ=100은 800–1200). 하지만 d=64 prior FID는 617–885로 conv(≈700)보다 낫지 않다. ViT 문제는 regularizer로 풀리지 않는다 → S4(데이터 스케일링)로 원인을 따로 본다.

#### S4 — ViT 데이터 부족 가설 (완료, 30 run, 실패 0)
- 사용자 지적: ViT는 데이터가 충분해야 유리한 구조라서 그것이 원인일 수 있다.
- 설계(MNIST, d=64, 11.7k step 고정 = full-data 50 epoch): train fraction {0.1, 0.3, 1.0} × {conv, ViT-S 12+12 (43M), small ViT 6+6 w192 (5.4M)} × {AE, SIGReg λ=100} × shift aug {0, ±3px}(conv·ViT-S만).
- 판정: (a) final train MSE와 val MSE의 차이(일반화 gap)가 ViT에서 크고 fraction에 따라 줄어드는가, (b) shift aug가 ViT를 conv보다 더 돕는가, (c) 작은 ViT가 적은 데이터에서 더 나은가. 셋 다 그렇다면 데이터 부족을 지지한다. gap이 없고 train MSE 자체가 높으면 최적화(plateau) 문제다.

- **S4 결과**: 데이터 부족 가설은 일부만 지지된다.
  - (a) aug가 없으면 conv가 오히려 더 과적합한다. f=0.1에서 train/val gap이 conv 370×, ViT-S 40×다. ViT-S는 f=0.1→0.3에서 val이 0.0063→0.0034로 좋아진다.
  - 그러나 full data에서는 ViT-S가 과소적합이다. train MSE가 ViT-S 0.0025, conv 0.0004이고, val은 0.0037 vs 0.0011이다.
  - (b) shift aug는 둘 다의 gap을 없애고(≤1.3×) ViT를 더 돕는다(0.0037→0.0013). 그래도 conv가 낫다(0.0008).
  - (c) 작은 ViT는 덜 과적합하지만 더 나쁘다.
  - SIGReg prior FID는 데이터 비율과 거의 무관하다(conv 706–759, ViT-S 697–1035).
  - 결론: MNIST에서 ViT의 열세는 budget 안의 최적화와 inductive bias 문제이고, 데이터 양 문제는 아니다. CIFAR 확인은 queueV(ViT patch4 ± shift, 9 run)로 한다.

S3/S4에 반영할 점:
- RE-SIGReg vs VAE를 FID–MSE 곡선으로 비교한다. VAE β sweep과 RE λ/λ_p sweep이 곡선의 점들을 채운다.
- ViT는 plateau를 먼저 고친다. λ/λ_p warm-up과 lr을 점검한다.
- S5 seed는 matched-MSE 쌍(conv d=64 RE λ=1000 vs d=16 det. λ=1000)부터 돌려 10% 차이가 seed 노이즈보다 큰지 확인한다.

### Stage 0 — 준비 (GPU clock 전, ~반나절, 팀 병렬)
- §8의 코드 변경, 단위 테스트, `analysis/power_check.py`와 같은 synthetic 검사를 모든 regularizer 구현에 적용한다.
- MNIST로 새 pipeline을 재현한다 (midterm 경향이 재현되는지).
- §4.6 λ calibration.

### Stage A — 변형 screening (P0 ~1.5h, P1 axis 포함 ~2.5h wall)
- P0: R0 ×1 + R1–R7 ×5 λ = **36 run**. P1: R8, R9 ×5 = 10 run. axis ablation ~60 run.
- 산출물:
  - Fig. A1: 변형별 frontier (PSNR vs prior FID, PSNR vs Gaussian-fit KL)
  - Table A1: 점수, cost, 안정성
  - Fig. A2: blind-spot 진단 (PR, radius QQ, tail). §3.5 P1–P2 검증

#### Stage A 결과 (2026-12-03, CIFAR-10, conv d=64, 40 epoch, 55 run, 실패 0)
- 실행: A 46 run(AE, σ-VAE β∈{1,4,16,64}, det {SIGReg, WAE, SACReg, VISReg, CWAE} × 5 λ, RE-{SIGReg, SACReg, VISReg, CWAE} × 4 λ, λ_p=0.1). 여기에 A2 9 run(R7 SIGReg+SACReg det 5 + RE 4)을 더했다. R7은 처음 A 큐에서 빠져 있었다.
- FID 구현 검증: 자체 TF-Inception(pytorch-fid 구조)으로 잰 test10k vs train50k FID가 3.15다.
- 그림 `figures/stageA_frontier.pdf`, 표 `analysis/stage_A.csv`, 논문 Table `tab:stageA`.
- **AE**: PSNR 21.86, rFID 88, prior FID 367 (Gaussian-fit KL 8.1/dim), GMM 98.6, flow 95.6.
- **det aggregate는 가장 약한 λ에서 모두 prior FID 104–107**(PSNR 손실 ≤0.15 dB, gKL 0.004–0.06)에 도달한다. 이 지점에서는 6개가 동률이다. 차이는 λ를 키울 때 얼마나 버티는지에서 난다. SIGReg는 λ 10²→10⁴에서 −1.6 dB, FID +33이고, VISReg와 CWAE는 거의 평평하다.
- **Gaussian encoder(σ-VAE, RE-* 5종)는 FID–PSNR 위에서 한 곡선을 공유한다.** matched PSNR에서 det보다 20–30 FID 나쁘다. divergence 종류가 아니라 z에 넣는 noise가 tradeoff를 정한다.
- 사전 등록 점수 S(T_hi=21.36, T_lo=20.36 prior FID 평균): VISReg 104.6, CWAE 108.1, SIGReg+SACReg 112.4, SACReg 118.0, WAE 120.3, SIGReg 124.0 ≫ RE-*·VAE 143.6–147.7.
  - VISReg, CWAE, R7, SACReg는 grid 안에서 T_lo에 도달하지 못했다. 그래서 그 값은 더 높은 PSNR에서 잰 것이고, 이 방법들에 유리하다.
  - R7은 T_hi에서 106.3으로 두 구성요소(SIGReg 114.6, SACReg 112.7)보다 낫다. 상보성의 약한 증거다.
  - 모두 1 seed다.
- 승격: VISReg와 CWAE(top-2)에 SIGReg(항상)를 더했다. R7과 WAE, SACReg는 P1 기준선으로 B에 1 seed씩 넣었다. σ-VAE β=1(표준 ELBO)과 각 방법의 약한 λ 지점도 B에 추가했다. 약한 λ는 det의 최선 지점이기 때문이다.

#### Stage B/C/D 실행 (2026-12-03 04:10~)
- 새 queue `/home/jihop2/levae_cifar/queueB`. 새 코드 worker가 A가 끝난 GPU부터 자동으로 교대했다.
- B (100 epoch, d=64): AE ×3 seed; {σ-VAE, SIGReg, CWAE, VISReg} × (λ_hi ×3 seed + λ_lo + 3λ_lo); {WAE, SACReg, R7} × (λ_hi, λ_lo); 약한 λ 5개.
  - λ_hi, λ_lo는 A 곡선을 log-λ로 보간했고, 도달하지 못한 경우 외삽했다. VAE β_hi=7.12, β_lo=17.4. SIGReg 1960/8010. CWAE 15900/176000(외삽). VISReg 2050/30000(외삽).
- Stage C는 B 평가에 내장했다. flow FID를 {2k,5k,10k,25k,50k} step에서 재고, 표준화·PCA-whitening·raw 3종을 비교한다. memorization ratio(생성 code와 held-out code의 최근접 train 거리 비)와 hole rate도 잰다.
- D (40 epoch): d∈{32,128,256} × {AE, σ-VAE β_hi/β_lo, SIGReg·VISReg·CWAE × (λ_hi, λ_lo, 3λ_lo)} = 36 run. d=64는 A를 재사용한다.

#### Stage B 결과 (2026-12-03 05:20 기준, 23/34 run; matched-PSNR 표 = 논문 `tab:main`)
- 100 epoch에서 AE가 과적합한다. train MSE 0.0036, val MSE 0.0090이고, val PSNR은 21.86에서 21.19로 내려간다(rFID는 88에서 67로 좋아진다). 기준선은 T_hi=20.69, T_lo=19.69다. seed std는 prior·GMM ≤1.0, flow ≤2.5 FID다.
- **T_hi**: prior FID는 SIGReg 86.3, CWAE 86.6, VISReg 87.3, σ-VAE 124.0이다. **T_lo**: 92.3 / 95.1 / 95.9 / 149.9다. det 3종은 seed 노이즈의 약 3배 이내에서 동률이다.
- **σ-VAE와의 격차는 decoder blur다.** 같은 PSNR에서 test rFID가 σ-VAE 117.6, det 74–76이다. recon에서 prior 샘플까지의 거리는 둘 다 작다(VAE 약 6, det 11–12). per-sample KL이 encoder noise를 넣고, decoder는 평균을 내서 대응한다.
- AE+GMM 78.9와 AE+flow 77.5는 여전히 det prior(약 86)보다 낫다. aggregate matching은 "가장 단순한 sampler를 ex-post Gaussian 수준으로" 만들 뿐이다. prior와 gauss FID 차이는 1 이내다.
- 그림 `figures/stageB_frontier.pdf`. 스크립트는 `stageB_analyze.py`, `paper_figB.py`(scratchpad)다.

#### Stage B 추가 결과 (06:20, 34/34) — **헤드라인 수정**
- **표준 σ-VAE(β=1, 100 epoch)는 det에게 지지 않는다.** val PSNR 21.4로 과적합한 AE(21.2)보다 높다. test rFID 66.2로 전체 최선이고, prior 85.0, GMM 77.2, flow 77.6이다. det 최선(20.8–20.9 dB에서 85.3–86.1)과 같고, AE+ex-post와도 같다. 두 target 위에 있어서 matched 비교에는 잡히지 않았다.
- 따라서 "det가 VAE를 38–58 FID 이긴다"는 **AE−0.5/−1.5 dB까지 재구성을 양보할 때만** 성립한다. VAE는 PSNR을 낮추려면 β를 올려야 하고(β≈17), 그러면 흐려진다. 40 epoch(Stage A)에서는 β=1 VAE가 14 FID 뒤졌으므로 학습 길이 효과도 있다.
- WAE-MMD T_hi 87.0으로 det 3종과 동률이다. d=64에서 SIGReg+SACReg는 92.3, SACReg는 107.5로 나쁘다(hole 29–36%). d≥128에서는 순서가 뒤집힌다(Stage D2).
- 검증용으로 B vae β=1 seed 1·2, β=0.4, β=2.5를 priority 3으로 투입했다.
- 논문 Stage B 섹션·표·Abstract·Q2·Discussion·Conclusion을 수정했다.

#### Stage C 결과 (B 평가에 내장)
- flow FID는 5k step에서 수렴한다. 5k에서 50k까지 변화는 ≤3이다(AE 77.6→77.5, SIGReg 82.0→81.6, CWAE 82.6→81.0). regularizer가 flow 학습을 빠르게 하지 않으므로, d=64에서 "diffusability" 이득은 없다.
- PCA-whitening이나 raw 입력으로 바꿔도 차이는 ≤3이다. memorization ratio는 flow 0.97–1.02, GMM 1.00–1.15로, 기억하지 않는다.
- P/R(GMM, k=3): AE 0.50/0.10, det 0.48–0.50/0.08–0.10. σ-VAE는 matched PSNR에서 P/R 모두 낮다(prior 0.34/0.05).
- VISReg는 prior hole rate가 31%(최강 λ에서 73%)인데 FID는 같다. hole rate는 진단 지표이지 품질 지표가 아니다.
- 그림 `figures/stageC_flow.pdf`.

#### Stage D 중간 결과 (D 35/56, 05:30)
- best prior FID(λ 전체 중 최선): d=32는 144–149, d=64는 104–105, d=128은 114–125, d=256은 122–129다. AE+GMM은 128 / 98.6 / 92.0 / 102.0이다. **d=64가 aggregate matching의 sweet spot이다.** ex-post 대비 격차는 6 → 22 → 20이다.
- **rank 붕괴(이론 예측과 일치)**: SIGReg eff rank/d는 0.96 (d=64), 0.60 (128), 0.30 (256)이고, gKL은 0.02 → 0.6 → 1.4다. CWAE(무한 slice)는 0.89, 0.60으로 덜 붕괴하므로 slice 수가 해법은 아니다. VISReg는 hole rate가 0.7–1.0이다. σ-VAE는 0.95를 유지한다(per-sample KL이 모든 좌표에 작용).
- 검출력 계산(`scratchpad/power/power_scan.py`): half-rank 대안에 대한 EP effect size는 B=256일 때 d=32/64/128/256에서 16.6 / 12.0 / 6.3 / 3.4다. **d=256, B=1024에서는 13.3**이다. 즉 B/d가 결정한다.
- **SACReg의 finite-batch 하한**: N(0,I) code에서도 배치 KL/d의 기댓값은 d=32/64/128/256(B=256)에서 0.036 / 0.072 / 0.158 / 0.50이다(≈d/4B, B≤d에서 폭증). D2 로그에서 d=128 SACReg reg 값이 λ와 무관하게 0.155에 머문다. 이 값은 하한 자체다. 하한은 분포 꼬리와 거의 무관하므로(균등·Laplace도 0.155–0.160) 기대 최소점은 여전히 Σ=I다. 다만 B≈d에서는 penalty 대부분이 상수 offset이고, gradient는 배치 공분산의 최소 고유값(MP 하한 (1−√(d/B))²≈0.09)이 좌우해서 분산이 크다. B≤d에서는 공분산이 singular다.
- 그림 `figures/stageD_dim.pdf`(3패널: best FID, eff rank/d, gKL).

#### Stage D2 결과 (SACReg, SIGReg+SACReg at d=128/256) — 큰 발견
- matched T_hi prior FID:
  - **d=128**: SACReg 94.3, SIGReg+SACReg 98.0, CWAE 106.2, SIGReg 110.6, VISReg 112.2, σ-VAE 125.5 (AE+GMM 92.0, flow 88.5).
  - **d=256**: SACReg 111.5, SIGReg+SACReg 112.5, CWAE 145.4이고 SIGReg, VISReg, σ-VAE는 T_hi에 미도달이다(AE+GMM 102.0). SACReg는 강한 λ에서 91.6이지만 −3.4 dB다.
- eff rank/d at T_hi: SACReg 0.99/0.99/0.97, SIGReg+SACReg 0.99/0.98/0.97(d=64/128/256)이다. SIGReg는 0.97/0.79/0.30, CWAE 0.99/0.88/0.68이다. gKL은 SACReg 0.004–0.016, SIGReg 0.02→0.20→1.4다.
- **2차 항이 sliced test의 rank blind spot을 정확히 메운다(§3 예측과 일치).** d=64에서는 sliced가 앞서고(SACReg 4위), d≥128에서는 SACReg가 1위다. 이 연구 전체에서 최고 prior FID는 d=128 SACReg 94.3이다.
- 그림 `figures/stageD_dim.pdf`는 matched T_hi 3패널로 다시 만들었다.

#### B128 (05:55 투입, priority 5, 7 run): d=128에서 100 epoch
- AE, SACReg λ 25/965, SIGReg+SACReg 50/1710, CWAE 400/15900을 돌린다. 질문은 본 예산에서도 SACReg d=128이 AE+GMM/flow를 따라잡는지다.

#### Stage V 결과 (ViT vs conv on CIFAR, 40 epoch; 7/9, ViT AE no-aug는 OOM 재실행 중)
- ViT-S(patch4, 64 token)를 aug 없이 돌리면 train MSE 0.0081–0.0085, val 0.0083–0.0086이다. **일반화 gap이 없으므로 과소적합이다.**
  - conv 대비 PSNR이 −0.3~−0.5 dB이고, rFID는 149–151 vs 89–90, prior FID는 147–156 vs 104–105다.
- shift aug(±4px)를 넣으면 ViT는 더 나빠진다(20.1–20.9 dB). conv는 PSNR 그대로인데 rFID 117–121, prior FID 193–194로 나빠진다. zero-fill 테두리를 학습하기 때문으로 추정한다.
- 결론: CIFAR에서도 ViT는 데이터 부족이 아니라 budget 안의 최적화와 inductive bias 문제다. step당 약 4배 느리다. 논문 부록 `sec:vit_cifar`.

#### Stage E 결과 (batch 1024, 같은 7k step; 4/6) — 예측 기각
- SIGReg λ=1960의 eff rank/d는 d=128에서 0.60→0.74, d=256에서 0.30→0.37로 조금 회복된다. prior FID는 오히려 나빠진다(122.9→126.4, 128.8→141.1). ex-post(GMM/flow)는 모든 모델에서 좋아진다(AE d=128 GMM 92.0→84.4).
- **원인 수정**: 검출력(effect size)은 B/d를 따르지만, 복원력은 모집단 gap이 정한다. trace-matched half-rank의 모집단 EP gap은 ≈0.24/d이고 B와 무관하다(`analysis/population_gap.py`). 투영 분산의 흩어짐이 O(d^{-1/2})이기 때문이다. Gaussian-fit KL의 gap은 차원당 O(1)이다. 그래서 d가 커지면 recon 쪽 저rank 선호를 이기지 못하고, 배치를 키워도 noise만 준다.
- 논문 §3.4, Stage D 항목, Abstract, Discussion을 이에 맞게 고쳤다.

#### ViT KL-VAE·SACReg on CIFAR (06:00 투입, queueV 5 run)
- 사용자 질문: ViT에서 KL-VAE vs SIGReg/SACReg. MNIST(S2/S3)에서는 matched MSE에서 ViT-VAE가 det보다 15–35% 낫고 학습도 안정적이었다(det는 붕괴). CIFAR 확인용으로 ViT σ-VAE β∈{1,4,16}, ViT SACReg λ∈{25,250}을 돌린다.

#### Stage A seed 복제 (16/16, 40 epoch, seed 0/1/2)
- prior FID의 seed sd는 0.7–3.1이다.
- 약한 λ: SIGReg 100은 105.2±1.4, CWAE 400은 105.3±0.7, VISReg 90은 107.9±1.7로 동률이다.
- SIGReg-equiv 10³: CWAE 4000은 106.3±1.1, SIGReg 1000은 109.6±1.1, VISReg 900은 108.8±3.1이다. VISReg seed0(105.8)은 운이 좋은 seed였다. Stage A 순위(VISReg 1위)는 seed로 보면 CWAE ≳ VISReg ≈ SIGReg이고 차이는 작다.
- σ-VAE β=1은 117.9±1.4다. 40 epoch에서는 det보다 12.7 FID 뒤지는 것이 견고하다(100 epoch에서는 따라잡음, 위 참고).
- Stage E CWAE d=256(B=1024): eff rank 0.60→0.74, prior 140.6→136.5로 부분 회복이다.

#### σ-VAE β=1 seed 복제와 β 스캔 (100 epoch, d=64, 07:00)
- β=1 세 seed의 결과다. prior 85.0 / 85.8 / 85.4 (85.4±0.4), val PSNR 21.43±0.01, test rFID 66.1±0.3, GMM 77.4, flow 77.8이다. 헤드라인이 확인됐다.
- β 스캔(val PSNR / prior FID): 0.4는 21.39 / 90.8, 1은 21.43 / 85.4, 2.5는 21.49 / 85.4, 7.12는 21.63 / 94.7(3 seed)이다.
  - **100 epoch에서 KL은 AE 과적합(21.19)을 막는 regularizer로 작용한다.** β≈7까지는 PSNR이 오히려 오른다.
  - det 약한 λ(SIGReg 100, CWAE 400, VISReg 90, SIGReg+SACReg 50)는 21.1 dB, prior 87–89로 AE PSNR 아래다.
- 따라서 (val PSNR, prior FID) 평면에서 β=1–2.5 VAE를 지배하는 det 점은 없다. det의 이점은 AE보다 낮은 PSNR 영역(T_hi/T_lo)에서만 나타난다.
- 논문 Stage B bullet, 표 `tab:main`, Q2를 3-seed 평균으로 고쳤다.

#### B128 결과 (d=128, 100 epoch, 7/7)
- AE는 val 23.42 dB, test rFID 49.2, GMM 80.5, flow50k 75.5이고 train MSE는 0.0019다(여기서도 과적합). T_hi=22.92다.
- 약한 λ 결과:
  - SACReg 25: 23.18 dB, prior 84.9, GMM 76.4, flow 74.1(연구 전체 최선 flow), eff rank/d 0.99.
  - SIGReg+SACReg 50: 23.17 dB, prior 86.1.
  - CWAE 400: 23.29 dB, prior 91.0, eff rank/d 0.93.
- T_hi 보간: SACReg 88.5, SIGReg+SACReg 89.6, CWAE 93.3.
- SACReg d=128은 d=64 최선(85–86)과 같은 prior FID를 1.8 dB 높은 PSNR에서 낸다. 논문 Stage D 마지막 bullet에 반영했다.

#### Stage V 최종 (ViT KL-VAE vs SIGReg/CWAE/SACReg, 40 epoch, d=64, aug 없음)
| | PSNR | test rFID | eff rank/d | prior | GMM | flow10k |
|---|---|---|---|---|---|---|
| conv AE (s1,s2) | 21.84 | 85.5 | 0.61 | 344 | 100.4 | 100.1 |
| conv VAE β=1 | 21.96 | 95.1 | 0.79 | 117.9 | 109.1 | 106.6 |
| conv SIGReg 100 | 21.77 | 85.3 | 0.94 | 105.7 | 99.8 | 100.7 |
| conv CWAE 400 | 21.75 | 84.8 | 0.95 | 105.3 | 99.5 | 100.7 |
| ViT AE | 21.30 | 159.5 | 0.26 | 254 | 179.2 | 181.2 |
| **ViT VAE β=1** | **21.52** | **130.0** | 0.66 | **128.7** | 149.6 | 149.8 |
| ViT SIGReg 100 | 21.25 | 145.6 | 0.84 | 146.7 | 147.3 | 161.3 |
| ViT CWAE 400 | 21.43 | 146.3 | 0.85 | 156.2 | 166.9 | 168.3 |
| ViT SACReg 250 | 19.07 | 189.3 | 0.99 | 204.4 | 161.0 | 159.8 |
| ViT VAE β=16 | 18.82 | 214.0 | 0.95 | 212.2 | 213.7 | 211.1 |
- **ViT에서는 KL-VAE와 aggregate matching의 순위가 뒤집힌다.** conv에서는 det가 12 FID 앞서고, ViT에서는 VAE가 18–28 FID 앞선다.
- 차이는 재구성 단계에서 이미 생긴다(rFID 130 vs 146). prior−rFID는 VAE −1, SIGReg +1, CWAE +10이다. 즉 encoder noise가 prior 정합보다 ViT autoencoder 학습 자체를 돕는다. MNIST에서 det ViT가 붕괴하고 VAE ViT는 안정적이었던 것과 일치한다.
- ViT AE code의 eff rank는 0.26d로 매우 낮다. 논문 부록 `sec:vit_cifar`에 표 `tab:vit_cifar`로 넣었다. ViT SACReg λ=25와 VAE β=4는 실행 중이다(β=4는 OOM 재큐 1회).

#### Round 2 (06:44 투입, queueB, 16 run, 100 epoch)
- d=128: σ-VAE β 1/2.5/7.12, SIGReg 100, VISReg 90. 질문은 d=128 SACReg 84.9가 VAE β=1을 이기는지다.
- d=256: AE, SACReg 25/965, VAE β=1, SIGReg+SACReg 50, CWAE 400.
- d=64 SACReg 25(flow 3 variant), B128 SACReg 25·AE seed 1·2(priority 3).

#### Round 2–3 결과: d=128/256, 100 epoch (07:25) — **d=128에서 SACReg가 VAE를 이긴다**
- d=128 unmatched 결과:
  - AE(3 seed): 23.42 dB, GMM 79.7, flow 74.9.
  - **SACReg 25(2 seed): 23.19 dB, prior 85.3±0.7**, GMM 77.1, flow 74.6, rFID 49.1.
  - **VAE β=1(3 seed): 23.67 dB, prior 98.3±0.7**, GMM 82.9, flow 80.1, rFID 53.3.
  - VAE β=2.5: 23.80 dB, prior 94.7. β=7.12: 22.96 dB, prior 100.1.
- d=128 T_hi(22.92) 보간: SACReg 88.9, SIGReg+SACReg 89.6, CWAE 93.3, SIGReg 96.6(rank 0.87), VISReg 98.0, VAE 100.7(rFID 75).
- 원인: VAE의 aggregate가 N(0,I)에서 벗어난다. gKL은 VAE 0.070, SACReg 0.007이다. fitted Gaussian으로 샘플하면 VAE는 8.4 FID 좋아지고 SACReg는 0.3이다.
  - 주의: "per-sample KL 대부분이 정보항"이라는 문장은 쓰지 않는다. 학습 집합이 유한하면 I(X;Z) ≤ log N ≈ 10.7 nats이기 때문이다.
- d=256: AE 26.27 dB, GMM 95.6, flow 86.1로 d=128보다 모든 sampler가 나쁘다. T_hi 25.77 근처 prior FID는 SACReg 25가 106.4(25.71 dB), SIGReg+SACReg 50이 106.9, VAE β=1이 113.1(25.68), CWAE 400이 122.9(25.94)다.
- 논문에 새 절 `sec:b128`과 표 `tab:b128`을 추가했고, Abstract, Q2, Q4, 새 Architecture 기여, Discussion, Conclusion을 수정했다.
- 추가 투입:
  - round 4(중간 λ, T_hi 보간 개선): d=128 sacreg 150, sigsac 300, cwae 2500, visreg 600. d=256 sacreg 100/300, sigsac 10/300, cwae 4000, vae 4, sigreg 100.
  - round 5(seed): d=128 vae 2.5 s1/s2, sigsac 50 s1/s2, d=256 vae 1 s1, sigsac 50 s1.
  - round 6: d=256 vae 0.4, sacreg 5, sigreg 20.

#### ViT 마무리 (07:40): β=4와 SACReg 25 — **"순위 역전"은 β=1에서만**
- ViT VAE β=4는 21.12 dB, rFID 145, prior 160.9다. 비슷한 PSNR의 SIGReg 100(21.25 dB, 146.7)보다 14 FID 나쁘다. matched-PSNR에서는 conv와 같은 그림(det 우위)으로 돌아간다.
- ViT SACReg 25는 20.42 dB, prior 158(hole 67%)이지만 GMM 135, flow 133으로 ViT ex-post 최선이다.
- 결론: ViT에서 β=1 VAE가 최선인 이유는 encoder noise가 ViT 재구성을 좋게 하기 때문이다(21.52 dB, rFID 130으로 AE보다 좋음). KL의 prior 정합이 나아서가 아니다. 논문 Abstract, 기여, Limitations, Conclusion, 부록을 이 표현으로 고쳤다.
- d=128 SACReg 25 3 seed는 86.0±1.2, VAE β=2.5 2 seed는 94.4, SIGReg+SACReg 50 3 seed는 87.0±0.9다.

#### ViT seed 1 (07:42) — **seed 편차가 크다**
- VAE β=1 s1은 20.71 dB(s0 21.52), rFID 139, prior 118.9(s0 128.7)다.
- SIGReg 100 s1은 21.05 dB, rFID 141, prior 178.3(s0 146.7), flow 136(s0 161)이다.
- prior FID 부호(VAE < SIGReg)는 두 seed 모두 유지된다. 평균은 123.8 vs 162.5다.
- 원인 설명은 seed마다 다르다. s0에서는 재구성 차이(rFID 130 vs 146), s1에서는 prior 정합 차이(rFID 139 vs 141)다. 그래서 논문에서 "encoder noise가 재구성을 돕는다"는 기전 주장을 뺐다.
- VAE β=4(160.9)는 SIGReg seed 범위(147–178) 안이므로, "matched-PSNR에서 det 우위"도 뺐다.
- ViT s2(VAE 1, SIGReg 100)와 s1(CWAE 400, VAE 4)을 07:41에 추가 투입했다. worker는 trinity-3-3 GPU 2에 1개를 추가했다.

#### Round 4–6 결과 (07:52): T_hi 보간 갱신과 새 신호
- d=128 T_hi 보간(중간 λ 포함): SIGReg+SACReg 87.3, SACReg 88.4, CWAE 92.5, VISReg 94.3, SIGReg 96.6, VAE 100.7이다. VAE β=2.5는 3 seed로 95.0이다.
- **새 신호(1 seed)**: d=128에서 SIGReg+SACReg 300(23.00 dB)은 flow 70.5, SACReg 150(23.06 dB)은 71.3이다. AE flow 74.9(3 seed)보다 4 FID 좋다. d=64에서는 regularizer가 flow를 돕지 않았는데 d=128에서는 도울 수 있다. seed 1·2를 투입했다(round 7, priority 3).
- d=256 T_hi(25.77) 결과:
  - SACReg 107.0, SIGReg+SACReg 107.5, SIGReg 132.7(rank 0.74d). VAE β=1은 25.72 dB에서 113.6(2 seed)이다.
  - 24.3–24.5 dB에서는 SACReg 300이 96.7, VAE β=4가 107.5다.
- 그림 `figures/stageB128_frontier.pdf`(`fig:b128`)를 추가했고 표 `tab:b128`을 갱신했다.

#### Round 7 (08:12): flow 신호는 약하다
- d=128 flow50k 결과: SACReg 150은 71.3 / 72.6 / 75.4(73.1±2.1), SIGReg+SACReg 300은 70.5 / 73.9(s1 실행 중)다. AE는 74.9±0.5다.
- 차이 2–3 FID는 flow seed sd 수준이므로 논문에는 주장으로 쓰지 않는다.
- seed 반영 후 d=128 T_hi는 SIGReg+SACReg 88.4, SACReg 89.7, CWAE 92.5, VISReg 94.3, SIGReg 96.6, VAE 100.7이다.
- d=256 T_hi는 SACReg 107.0, SIGReg+SACReg 107.5, VAE 118.0(β=0.4가 정확히 25.77 dB에서 118.4), CWAE 123.4, SIGReg 132.7이다.
- ViT VAE β=4 s1은 20.50 dB, prior 181.6이다(s0 160.9). ViT seed 편차가 다시 확인된다.
- round 8 투입: d=128 T_hi 양쪽 점(vae 7.12, sigreg 100/1960, visreg 600, cwae 2500, sacreg 965, sigsac 1710)의 seed 1·2, 14 run. 목표는 표 `tab:b128` 전 행 3-seed다.

#### ViT 3 seed (08:25) — **결론 정정: ViT에서 KL vs aggregate 순위는 판정 불가**
- VAE β=1 prior는 128.7 / 118.9 / 139.9로 129±11이고 PSNR은 21.2±0.4다.
- SIGReg 100은 146.7 / 178.3 / **126.2**로 150±26이다. CWAE 400은 156.2 / 171.5, VAE β=4는 160.9 / 181.6이다.
- VAE와 SIGReg 차이는 21 FID이지만 Welch t=1.3으로 유의하지 않다. SIGReg s2(126.2)가 VAE s0·s2보다 좋다. VAE는 CWAE보다는 모든 seed에서 좋다.
- 정정한 결론: conv에서는 sliced가 VAE를 12 FID 이기고 seed sd는 ~1.4다. ViT에서는 그 이점이 사라진다. seed 편차(최대 52 FID)가 커서 ViT 내 순위는 매길 수 없다.
- 앞서 쓴 "ViT에서 순위 역전" → "두 seed 모두 VAE 우위" → 현재 표현으로 두 번 고쳤다. **교훈: ViT는 seed 3개 전에는 주장하지 않는다.**
- 논문 Abstract, 기여, Limitations, Conclusion, 부록, 표 `tab:vit_cifar`(3 seed 평균)를 수정했다.

#### ViT 100 epoch (seed 0, 08:42) — **ViT 병목은 학습 길이**
| ViT 100ep | val PSNR | train/val MSE | rFID | prior | GMM | flow10k |
|---|---|---|---|---|---|---|
| AE | 22.05 | 0.0070/0.0073 | 106.5 | 295 | 121.8 | 124.6 |
| VAE β=1 | 21.90 | 0.0072/0.0075 | 112.3 | 137.9 | 129.8 | 128.5 |
| SIGReg 100 | 22.07 | 0.0069/0.0072 | 100.5 | **121.7** | 111.6 | 115.0 |
| CWAE 400 | 22.01 | 0.0070/0.0073 | 105.3 | 130.0 | 121.6 | 124.0 |
- 100 epoch에서도 ViT는 과적합하지 않는다. conv 100ep는 train 0.0035 vs val 0.0090으로 과적합한다.
- 그 결과 ViT val PSNR(22.0)이 conv(100ep 21.2, 40ep 21.8)를 넘는다. rFID는 159 → 100–112로 좋아지지만 conv(67)보다는 나쁘다.
- 사용자 힌트("ViT는 데이터가 많아야 유리")와 연결하면, 데이터 양보다 **학습량(iteration)**이 ViT의 병목이다. 데이터를 줄여도(S4) 나빠지지 않고, 학습을 늘리면 크게 좋아진다.
- 100 epoch prior 순서는 SIGReg < CWAE < VAE로 conv와 같다. seed 1개라 잠정적이다. seed 1(AE, VAE, CWAE, SIGReg)을 08:33에 투입했고 ~10:00–10:20에 끝난다.
- 논문 부록 문단, 표 `tab:vit_cifar` 100ep 블록, 기여(Architecture)를 반영했다. Abstract는 "ViT에서는 seed 편차로 순위 판정 불가"로 정리했다.

#### Round 9 (09:25): d=64 moment 계열·d=256 seed — 표 확정
- d=64 `tab:main`이 3-seed 보간 기준으로 바뀌었다.
  - T_hi: SIGReg 86.4, CWAE 86.6, WAE 87.0, VISReg 87.2, SIGReg+SACReg 91.7(이전 92.3), SACReg 103.9(이전 107.5), VAE 124.5.
  - T_lo: SIGReg 92.5, CWAE 94.7, VISReg 95.3, SIGReg+SACReg 99.0, SACReg 108.0, VAE 150.1.
  - SACReg T_hi seed sd는 2.6이다. Stage C 문장(GMM 이득 3.6–5.2, flow 이득 3.4–5.7, P/R)도 고쳤다. 기존 "flow 이득 ≤4"는 WAE(5.7)를 빠뜨린 오기였다.
- d=256 T_hi(2–3 seed): SIGReg+SACReg 107.7, SACReg 107.9, VAE 116.8, CWAE 123.6, SIGReg 133.5(rank 0.74d).
  - 참고: d=256에서는 VAE의 ex-post(GMM 91.8, flow 84.1)가 SACReg(94.5, 87.7)보다 좋다.
- B 큐 225/225 완료, 실패 0. 남은 것은 ViT 100ep seed 1 4 run(~10:00–10:20)이다.

#### ViT 100 epoch seed 1 (11:40 확인) — 최종
| ViT 100ep (2 seed) | val PSNR | rFID | prior (s0/s1) | GMM | flow10k |
|---|---|---|---|---|---|
| AE | 22.06 | 105.3 | 295 / 273 | 119.7 | 121.0 |
| VAE β=1 | 21.91 | 112.2 | 137.9 / 129.8 | 129.4 | 128.0 |
| SIGReg 100 | 21.82 | 112.9 | 121.7 / 131.0 | 119.3 | 122.2 |
| CWAE 400 | 22.00 | 107.1 | 130.0 / 138.9 | 123.7 | 124.4 |
- 100ep에서 seed 편차(≤9 FID)는 40ep(≤52)보다 작지만 방법 간 차이와 비슷하다. **순위 판정 불가**이고, "SIGReg < CWAE < VAE" 잠정 서술은 삭제했다.
- 확실한 결과: ViT는 100ep에서도 과적합하지 않고(train 0.0069–0.0078 / val 0.0072–0.0081) PSNR이 conv 100ep(21.2)를 넘는다. ViT의 병목은 학습량이다.
- 운영: 모든 worker가 종료됐다(queueB STOP 파일, queueV는 idle-exit). trinity-3-3·3-8 모두 GPU를 반납했다. `queueB/STOP` 파일은 남겨 두었으므로 재사용하려면 삭제해야 한다.

#### 운영 메모
- Inception FID 평가(배치 500, 2.6 GB)가 같은 GPU의 다른 worker와 겹치면 OOM이 난다(V 2건, B 1건). 대응은 두 가지다.
  - `qb_status.sh`가 OOM 실패를 최대 2회 자동 재큐한다.
  - 새 worker는 FEATURE_BATCH 100에 OOM이면 반으로 줄여 재시도하고, expandable_segments를 켠다(05:55 배포, 이미 떠 있는 worker는 기존 코드).

#### Stage E — batch 크기 검증 (05:40 투입, queueB priority 5, 6 run)
- 가설: rank 붕괴는 B/d 때문이다. 같은 7k step에서 B=1024로 학습한다. 대상은 d=256 SIGReg λ 1960/8010, d=128 SIGReg 1960, d=256 CWAE 15900, AE d=128/256이다.
- 예측: SIGReg d=256 eff rank/d가 0.30에서 크게 회복한다(effect size 3.4 → 13.3, d=64 B=256 수준).

### Stage B — 본 비교 (~5h wall)
- [P0] AE, β-VAE, **SIGReg**, **CWAE**, Stage A best 1–2
- [P1] WAE-MMD, SWAE, **SIGReg-best + latent noise augmentation** (z+σ_nε, σ_n 고정; P3 검증)
- λ 6점씩 + bisection + T_hi 3 seeds → **약 70 run × ~40분 ≈ 45–50 GPU-h** (P1 포함)
- 산출물: Fig. B1 main frontier, Table 1 (test, 3 seeds, matched PSNR)

### Stage C — 생성 (~1.5h wall, Stage B와 겹쳐 진행)
- T_hi/T_lo 지점 AE 약 13개 × sampler 4종 (GMM은 CPU에서 fit)
- flow model 약 27개: T_hi seeds 포함, whitening 대조군 포함. FID는 flow step {5k, 10k, 25k, 50k}에서 측정한다 (**diffusability = FID vs step 곡선**). → 약 10 GPU-h
- 산출물: Table 1 오른쪽 열, Fig. C1 FID-vs-step, Fig. C2 P&R, whitening 대조 결과(P4), 샘플 grid

### Stage D — 일반화·scaling (P1/P2)
- [P1] latent 차원 d ∈ {64, 256} × {β-VAE, best} × λ 4 = 16 run. d/N이 커질 때 sliced test의 power가 떨어지는지, KL의 차원당 비용이 커지는지 본다.
- [P2] CelebA-64: {AE, β-VAE, SIGReg, best, CWAE} × λ 4 = 20 run + flow 5개. CWAE 논문 수치(CelebA FID: CWAE 49.7, WAE-MMD 51.5, SWAE 53.9, VAE 60.9)와 맥락 비교.
- [P2] InfoVAE hybrid (small β·KL + λ·best), spatial latent 비교.

---

## 6. 시간표와 GPU 예산

| Stage | GPU-h (추정) | 24h 시나리오 (8 GPU = 192 GPU-h) | 12h 시나리오 (96 GPU-h) |
|---|---|---|---|
| T0 profiling + calibration | 3 | 0–1h | 0–0.5h |
| **S 셋업 검증 (MNIST + CIFAR proxy 축약)** | ~10 (S0 0.5, S2 ~5.5, S3–S5 ~2, CIFAR 점검 ~1.5) | 1–4h (A의 baseline run과 일부 병행) | 0.5–2.5h (S0·S1 + S2 축약: d∈{16, 64}, 1 seed) |
| A screening (+axis) | 6 (P0) / 14 (+P1) | 1–3.5h | 0.5–1.5h (P0만) |
| B main | 30 (P0) / 48 (+P1) | 3–9h (A와 무관한 AE/VAE/SIGReg/CWAE는 A 도중 먼저 투입) | 1.5–5h (P0 방법 × λ 5, seeds는 T_hi만) |
| C generation | 10 | 6–11h (B와 병행) | 4–6h |
| D scaling / CelebA | ~33 | 10–17h | 생략 |
| 분석·그림·글 | – | 17–24h (buffer 포함) | 6–12h |
| **합계** | **~120** (24h) / **~60** (12h) | 여유 ~35% | 여유 ~35% |

- **Queue 운영 원칙**: 모든 job은 독립 single-GPU job이고, `priority`(P0 > P1 > P2) 순으로 빈 GPU에 투입한다. GPU 수가 바뀌어도 계획이 깨지지 않는다.
- GPU가 줄면 P2 → P1 순으로 자른다. 늘면 T_lo까지 seeds를 확대하고 CelebA를 추가한다.
- 체크포인트: **12h 시점에 P0 완료** (Table 1 초안 작성 가능).

---

## 7. "SIGReg 변형 ablation을 먼저 할까?" — 결론

**한다.** survey와 계산 결과 덕분에 무엇을 볼지가 분명해졌다.

1. **변형은 family 단위로 본다.** 이름이 다른 10여 개 변형은 대부분 다음 몇 가지로 환원된다.
   - 통계량: CF/kernel vs W2-QQ vs moment-KL
   - 해석적 vs Monte-Carlo slice
   - 2차 항 분리 여부
   - radial 분해
   - batch scaling

   그래서 R2–R9만 보면 된다 (§4.4).
2. **SSL 결과를 그대로 믿지 않는다.** SSL에서는 reconstruction이 없고 collapse 방지가 목표라 bounded influence가 장점이 된다. AE에서는 reconstruction이 latent를 바깥으로 밀고 manifold를 접으므로 **blind spot(spectrum/rank, radial tail)이 직접 생성 품질로 이어진다** (§3.3). 이것이 AE에서 따로 ablation해야 하는 이유이자 논문의 Q1 메시지다.
3. **Proxy는 CIFAR-10 + 작은 ViT**로 하고, λ 하나가 아니라 **frontier와 사전 등록 점수**로 비교한다.
4. **SIGReg(R2)와 CWAE(R3)는 결과와 무관하게 끝까지 남긴다.** SIGReg는 논문 서사의 중심이고, CWAE는 "Monte-Carlo slice가 analytic보다 나은가/같은가"라는 reviewer 질문에 답한다. top-2를 승격하는 것은 proxy→main 전이 실패에 대한 보험이다.
5. **예상 시나리오별 서사**:
   - (a) R7(SIGReg+SACReg)이나 R4(VISReg)가 이긴다 → "sliced test만으로는 부족하고, 2차 항이나 W2 보강이 필요하다".
   - (b) 모두 비슷하다 → "통계량보다 aggregate vs per-sample이 핵심이다". 원조 SIGReg로 진행한다.
   - (c) CWAE나 SWAE가 이긴다 → "SIGReg의 이점은 계산 비용뿐"이라는 정직한 결론. proposal에서도 open question으로 적어 둔 부분이다.

---

## 8. 코드 준비 사항 (cowork1 `idl_project` 기준)

| 파일 | 할 일 |
|---|---|
| `experiments/mnist_sweep/launch.py` | `gpu_preflight`가 **정확히 8 GPU, 이름에 "6000"이 들어간 GPU 거부** → A6000에서 실행 불가. GPU 개수를 동적으로 받고 제외 조건을 제거한다. priority queue와 GPU당 다중 job 지원 |
| `tests/conftest.py` | 같은 "6000-series excluded" 조건 제거 |
| `src/vae_done_right/losses.py` → `regularizers.py` | R1–R9 registry (모두 mean-type, `scale_by_batch` 옵션 유지) + direction sampler. 테스트: Gaussian 입력에서 null 수준, `power_check.py`의 대안 분포에 대한 반응, EP quadrature ≈ closed form, CWAE(γ=½) ≈ SIGReg(K 큼), gradient finite |
| `experiments/cifar/` (신규) | GPU 상주 CIFAR loader + 고정 split · train (config JSON → run dir, latent dump) · eval (recon, 정합 panel, probe, torch-fidelity FID/KID/PR, sampler 4종, hole/ID/PR) · flow matching · aggregator (frontier, matched-PSNR 보간, 표) |
| Stage S용 (신규) | Ghosh식 conv+BN encoder/decoder (d 가변) · random-encoder 경로 (DiagonalGaussian 샘플에 aggregate regularizer + L1 log-variance 패널티) · MNIST classifier와 sample 지표 (confidence, class entropy, classifier-feature FID) · sampler 분해 스크립트 · MLE/TwoNN ID 측정 (데이터와 latent) |
| 기타 | Inception weight와 CIFAR-10 FID 통계를 미리 다운로드. 과도한 provenance/audit 기록은 sprint 중에는 최소화 |
| 보안 | `SKILL.md`에 SCS 비밀번호가 평문으로 들어 있다. 삭제하고 비밀번호를 교체하며, 코드 push 시 절대 포함하지 않는다. midterm에 적은 GitHub repo(`pilltong/IDL_2026_FALL_Project`)는 현재 비어 있으므로 final 전에 코드를 push해야 한다 |

---

## 9. 리스크와 대응

| 리스크 | 대응 |
|---|---|
| **Novelty**: SIGReg-AE ≈ Monte-Carlo CWAE | 주장을 "regularizer 제안"에서 "3분해 기반 분석 + blind spot + 2-stage 생성 평가"로 옮긴다. CWAE를 baseline으로 직접 비교한다 |
| Proxy 순위가 main으로 전이되지 않음 | top-2 + R2 + R3를 승격하고 B에서 frontier로 재확인 |
| λ 범위가 빗나감 | init gradient-ratio calibration + 짧은 확인 run. frontier 끝점에 도달하지 않으면 queue에 λ 자동 추가 |
| MSE-only라 FID가 blur에 지배됨 | 모든 방법이 같은 조건이라 상대 비교는 유효. 한계로 명시. (P2) best vs VAE만 LPIPS 추가 |
| **d > ID support 불일치 (P3, MNIST에서 이미 관찰)** | d를 데이터 ID 기준으로 고른다 (Stage S). random encoder + log-variance 패널티나 noise aug로 완화하고, ex-post GMM·flow sampler로 우회 경로도 함께 보고한다. hole rate, latent ID(MLE/TwoNN), decoder robustness로 측정 |
| KL-VAE baseline이 약하게 나옴 (셋업 탓) | S0 anchor로 문헌 수준 재현을 먼저 확인한다. β는 β* = 2·MSE/D 주변을 반드시 포함한다 |
| Isotropy가 2-stage에 불리 (P4) | whitening 대조군으로 원인을 분리. 결과가 그렇게 나오면 그대로 서사로 쓴다 |
| Flow가 deterministic latent를 암기 | 동일 step budget, NN-distance 암기 검사, FID-vs-step 곡선 |
| GPU 수 변동 / 시간 초과 | 독립 job + priority queue, 12h 시점 P0 완료 체크포인트 |
| Single-seed sweep의 noise | frontier의 연속성으로 보완, matched point는 3 seeds |

---

## 10. 논문 Figure/Table 목록 (계획)

| ID | 내용 | Stage |
|---|---|---|
| Fig. 1 | 개념도: per-sample KL vs aggregate matching, 3분해 | – |
| Fig. 2 | 통계량별 gradient profile (s, μ, outlier) | 이론 (`ep_check.py`) |
| Table 2 | **각 regularizer가 보는 것**: detection power | 이론 (`power_check.py`) |
| Fig. 3 | Stage A 변형 frontier + blind-spot 진단 | A |
| Fig. 4 | Main frontier (PSNR vs Gaussian-fit KL, PSNR vs prior FID) | B |
| Table 1 | CIFAR-10 test, matched PSNR, 3 seeds: recon / 정합(2차·shape) / gFID ×4 sampler | B/C |
| Fig. 5 | Flow FID vs training step (+ whitening 대조) | C |
| Fig. 6 | 기하: PR, ID, hole rate, decoder noise robustness | B/C |
| Table 3 | Ablation (K, B×scaling, tokenwise, d) | A/D |
| App. | 샘플·recon grid, hyperparameter, CelebA, cost | – |

---

## 부록 A. 최근 SIGReg 변형 survey (2026-12-02 기준)

alphaXiv로 본문을 읽은 문헌 조사(sub-agent) 결과를 요약했다. "확인"은 본문이나 공식 코드를 읽은 것이고, 수식 동치 중 일부는 §3에서 직접 수치 검증했다.

| 변형 | 링크 | 통계량 / 방향 | 고치려는 문제 | 이 프로젝트에서 |
|---|---|---|---|---|
| SIGReg (LeJEPA) | [2511.08544](https://arxiv.org/abs/2511.08544), [code](https://github.com/rbalestr-lab/lejepa) (CC BY-NC) | EP, 17-pt, ×N, K=256–1024 매 step 재샘플 | – | R2 |
| KerJEPA | [2512.19605](https://arxiv.org/abs/2512.19605) | analytic sliced MMD (₁F₁≈IMQ kernel, = SIGReg K→∞), IMQ KSD | slice MC noise, 고차원 불안정 | R3 (CWAE와 같은 kernel) |
| CWAE | [JMLR 2020](https://www.jmlr.org/papers/v21/19-560.html) | Cramér–Wold distance, Silverman γ | (AE 선행연구) | R3 |
| VISReg | [2606.02572](https://arxiv.org/abs/2606.02572) | 표준화(stop-grad) QQ + scale + center, K>D | collapse 근처 gradient 소실, scale/shape 결합 | R4 |
| QQWorld | [2607.28415](https://arxiv.org/abs/2607.28415) | sorted QQ ≈ N·W2², FIFO queue로 rank 계산 | tail에서 restoring force 소실, 작은 N | R4/R5 계열, queue는 P2 axis |
| PolarReg | [2611.31216](https://arxiv.org/abs/2611.31216) | radius QQ vs χ_d + cosine QQ vs Beta (+HSIC) | b≈d에서 low-rank에 둔감 | R9 (P1) |
| SACReg / λ-JEPA | [2609.35288](https://arxiv.org/abs/2609.35288), [code](https://github.com/berkerdemirel/lambda-jepa) | Gaussian-moment KL (log det) | SIGReg가 남기는 집중된 spectrum | R6, R7 |
| Weak-SIGReg | [2603.05924](https://arxiv.org/abs/2603.05924), [code](https://github.com/kreasof-ai/sigreg) | ‖Cov(ZSᵀ) − I‖_F sketch | 저비용 covariance 제어 | R6과 중복 → 제외 |
| Rectified LpJEPA (RDMReg) | [2602.01456](https://arxiv.org/abs/2602.01456) | two-sample sliced W2, eigen-direction | 비-Gaussian target | 제외 |
| Heat-kernel MMD | [2609.21656](https://arxiv.org/abs/2609.21656) | Mehler kernel MMD | target 기하 | 제외 (참고) |
| DB-SIGReg | [GitHub](https://github.com/Aurel-C/DB-SIGReg) (비심사) | 누적 CF 통계 double buffer | batch 의존성 | P2 axis 참고 |
| LeWorldModel | [2603.19312](https://arxiv.org/abs/2603.19312) | SIGReg 실전 노트: λ 0.01–0.2 안정, 0.5 실패, LN이 SIGReg를 막음 | – | 구현 주의사항 |
| SIGMA-VAE | [MICCAI 2026](https://papers.miccai.org/miccai-2026/0960-Paper3072.html), [code](https://github.com/mariam186/SIGMA-VAE) | ×N 없는 SIGReg on reparameterized sample, K=max(8D, 64) + L0 gate | per-sample KL의 과정규화 | **유일하게 확인된 VAE 적용** (뇌 MRI normative modeling) |

**Diffusability 관련 (Q3/P4의 근거)**:
- Skorokhodov et al. ([2502.14831](https://arxiv.org/abs/2502.14831)): KL은 recon을 diffusability와 맞바꾼다. scale-equivariance가 더 효과적이다.
- EQ-VAE ([2502.09509](https://arxiv.org/abs/2502.09509)): latent intrinsic dimension 감소가 gFID를 개선한다.
- VA-VAE ([2501.01423](https://arxiv.org/abs/2501.01423)): KL만으로는 latent 차원이 커질수록 gFID가 악화된다.
- MAETok ([2502.03444](https://arxiv.org/abs/2502.03444)): KL 없이 mask modeling이 더 낫다. GMM mode 수가 적을수록 좋다.
- l-DeTok ([2507.15856](https://arxiv.org/abs/2507.15856)): decoder noise robustness가 중요하다.
- RAE ([2510.11690](https://arxiv.org/abs/2510.11690)): 차원 의존 noise shift와 noise-augmented decoder.
- Spectrum Matching ([2603.14645](https://arxiv.org/abs/2603.14645)): white latent는 "over-noisy"하고, 평평한 power-law spectrum이 좋다.
- RoAR-VAE ([2610.26216](https://arxiv.org/abs/2610.26216)): 비등방성이 diffusion에 도움이 된다.
- Ghosh et al. ([1903.12436](https://arxiv.org/abs/1903.12436)): ex-post GMM이 prior sampling을 크게 개선한다. **CIFAR 128-d, FID-10k, 10-comp GMM protocol**을 그대로 차용한다.

**latent 차원과 intrinsic dimension (Stage S의 근거)**:
- WAE (Tolstikhin et al., [1711.01558](https://arxiv.org/abs/1711.01558)): deterministic encoder에서 d를 ID보다 크게 잡으면 Gaussian prior와 정합이 불가능하다고 명시하고, MNIST d=8 / CelebA d=64를 쓴다. MNIST는 100 epoch.
- Rubenstein et al. ([1802.03761](https://arxiv.org/abs/1802.03761)): d > ID이면 deterministic WAE가 manifold를 접어(curling) 통계량을 속이고, prior sample은 hole에 떨어지며 생성 비율도 틀어진다. CelebA det. WAE FID는 d=32/64/128/256에서 75.0/71.6/76.8/147.6이다. random encoder는 분산이 0으로 붕괴하므로 L1 log-variance 패널티가 필요하다.
- Pope et al. ([2104.08894](https://arxiv.org/abs/2104.08894)): MLE ID (k=3/5/10/20). MNIST 7/11/12/13, CIFAR-10 13/21/25/26, CelebA 9/17/24/26.
- Ghosh et al. Table 1 (위 링크): MNIST d=16에서 N(0,I) FID는 VAE 19.2, WAE 20.4다. App. A는 VAE의 KL weight에 따른 recon–sample trade-off를 보여 준다.
- Dai & Wipf ([1903.05789](https://arxiv.org/abs/1903.05789)): manifold 차원 < latent 차원일 때 VAE의 aggregate posterior 불일치를 분석하고 two-stage VAE로 고친다.

**미확인 / 주의**:
- Part 2 수치 일부는 sub-agent가 읽은 것이다.
- KerJEPA, QQWorld, PolarReg의 공개 코드는 확인되지 않았다.
- LeJEPA 논문과 코드는 EP window와 적분 범위가 다르다 (논문: [−5,5], 코드: [0,3] 대칭).
- "SIGReg K→∞ = CW(γ=½)"와 batch-scaling 분석은 직접 유도·수치 검증한 것이다. 논문에 그대로 쓰려면 짧은 증명을 Appendix에 둔다.

## 부록 B. 재현 스크립트

- `analysis/ep_check.py`: EP quadrature = √(2π)·MMD² 검증, scale/shift/outlier에 대한 gradient profile (§3.2–3.3).
- `analysis/power_check.py`: N=256, d=64 detection-power 표 (§3.3). numpy만 필요하고 노트북에서 ~1분 걸린다.

## InfoVAE 재구성 라운드 (2026-12-03 오후)

**새 프레이밍 (사용자 결정):** 표준 VAE의 per-sample KL은 q(z)에 대한 loss가 아니다 → InfoVAE는 MMD로 aggregate를 직접 맞춤 → MMD 대신 sketched loss. 최종 비교는 VAE (KL) / InfoVAE (MMD) / Ours (sketched)이다. **Ours는 SIGReg**(사용자가 한때 VISReg를 제안했다가 같은 날 SIGReg로 되돌림). SIGReg+SACReg는 너무 복잡해서 논문 메소드로 쓰지 않고 참고용 결과로만 둔다. VISReg/CWAE/SWAE는 sketched ablation이다. 메인은 d ≤ 128이고, d=256은 탐색용이다.

**InfoVAE 원문 확인 (arXiv 1706.02262):**
- Eq.(6): 재구성 − (1−α)·E KL(q(z|x)‖p) − (α+λ−1)·D(q(z)‖p).
- 단순한 디코더에는 α=0(KL 유지), 표현력이 큰 디코더에는 α=1을 권장한다. PixelCNN 실험은 MMD, α=1, λ=1000이고, MNIST/toy는 α=0, λ=1000/500이다.
- 커널은 논문에 명시되어 있지 않다.

**per-sample KL 항등식:** E_x KL(N(μ_x,Σ_x)‖N(0,I)) = ½(E_q‖z‖² − d) − ½E_x log det Σ_x.
- KL이 q(z)의 모양을 보는 통로는 E‖z‖² 스칼라 하나뿐이다.
- β=1 σ-VAE의 KL은 195/348/538 nats(d=64/128/256)이다. 이 중 posterior 분산 항(Jensen 하한)이 최소 185/324/389, 즉 95/93/72%를 차지한다.
- 학습셋에서는 I ≤ log N = 10.7 nats이므로, MI 해석은 population 수준에서만 쓴다.

**새 코드 (`experiments/stage_s/objectives.py`):**
- `mmdrbf`: Gaussian 커널, 2σ²=2d.
- `swae`: sliced W2와 새 prior 샘플, K=max(256,4d).
- `kl<name>`: InfoVAE α=0. MSE + (2·MSE.detach()·β·KL + λ·R(z_sampled))/D이므로 λ=0이면 σ-VAE이고(grad cosine 1.0000으로 확인), β=0이면 결정론적 <name>과 같다.
- spec `num_slices`: sigreg/visreg/swae의 K.
- job id에 `beta{β}`(β≠1일 때)와 `k{K}`를 붙인다.

**rank 결손 검출력 probe (`scratchpad/rank_probe.py`):** B=256, trace를 보존하는 half-rank Gaussian. 신호를 null 표준편차 단위로 나타낸 값이다 (axis = 좌표축 정렬, rot = 무작위 회전).

| d | MMD-IMQ | MMD-RBF | SIGReg | SWAE | CWAE | VISReg axis/rot | SACReg |
|---|---|---|---|---|---|---|---|
| 64 | 4.9 | 5.6 | 9.7 | 4.3 | 12.8 | 869 / 20.3 | 905 |
| 128 | 4.5 | 3.5 | 4.1 | 2.3 | 11.8 | 964 / 12.1 | 1037 |
| 256 | 3.5 | 3.6 | 3.6 | 2.2 | 7.0 | 1333 / 7.9 | 303 |

- 1차 검정(MMD, SIGReg, SWAE)은 d가 커지면 서로 비슷하게 둔해진다.
- VISReg는 좌표별 scale 항 때문에 축 정렬 결손을 크게 잡고, 회전된 결손에서도 SIGReg/MMD의 2–3배를 잡는다.

**파일럿 Round I1 (40 jobs, `cifar_results/plan/stageI_round1.json`, queueB, 16×3090 on 3-3/3-8):**
- (P0) `wae` α=1 d=64 seeds(1020, 3480 ×s1,s2) + λ300; `wae` d=128 λ50/150/500/1500
- (P0) `klwae` d=64 λ300/1000/3500, d=128 λ50/300/1500
- (P0) `klvisreg` d=64 λ300/2000/10000, d=128 λ100/600/2000
- (P1) `visreg` d=128 seeds (λ90, 2050 ×s1,s2); `mmdrbf` d=128 λ300/1500/7500; `swae` d=128 λ300/3000/30000; `visreg` d=128 λ600, K=64/128/2048
- (P2) d=256 탐색: `visreg` λ20/100/500, `wae` λ10/50/250
- 분석: `scratchpad/info_table.py <done> <stage> <d>`
- 다음 단계: T_hi를 사이에 두는 λ에 seed 2개를 추가한다.

**Round I1b (SIGReg로 복귀, 14:30):**
- `klsigreg`를 추가했다: d=64 λ100/500/2000, d=128 λ30/100/300.
- `sigreg` d=128 λ500 ×3 seeds를 추가했다 (23.29→22.25 dB 구간을 채움).
- SIGReg 슬라이스 수 K=16/64/1024/4096을 λ1960(K=256에서 rank 0.79) 조건으로 추가했다.
- VISReg 전용 job 10개 중 9개는 이미 실행 중이어서 그대로 두고 (ablation용), d=256 visreg λ500 하나는 `queueB/jobs_held`로 뺐다.

**중간 결과 (14:29, 신규 run은 seed 1개):**
- d=128 InfoVAE-MMD(α=1):
  - λ50/150/500/1500 → prior 92.3/95.8/101.9/104.1, rank 0.93/0.93/0.85/0.82.
  - T_hi에서 99.4 (SIGReg 96.2, VAE 102.3). best point는 92.3으로 SIGReg 92.4와 같다.
  - MMD도 λ를 키우면 SIGReg처럼 rank를 잃는다.
- KL 혼합(α=0)은 λ에 아주 민감하다. 노이즈가 커지면서 PSNR이 무너진다 (d=128 klwae λ300: 21.5 dB, λ1500: 15.3 dB). 작은 λ에서는 결정론적 버전과 비슷하다 (klwae λ50 93.4, klvisreg λ100 93.2).
- d=64 WAE seed 3개: λ1020 86.4±1.2, T_hi 86.9 (SIGReg 86.4).

**Round I1 최종 (15:24, 43/43 완료, 실패 0) — prior FID, 신규 run은 seed 1개:**
- **SIGReg 슬라이스 수 K (d=128, λ1960):**

  | K | val PSNR | prior FID | gKL | rank/d |
  |---|---|---|---|---|
  | 16 | 20.25 | 122.0 | 1.348 | 0.35 |
  | 64 | 21.68 | 104.8 | 0.558 | 0.61 |
  | 256 (3 seeds) | 22.25 | 103.0 | 0.226 | 0.79 |
  | 1024 | 22.63 | 99.7 | 0.085 | 0.89 |
  | 4096 | 22.73 | 93.8 | 0.043 | 0.94 |

  → d=128에서 SIGReg가 rank를 잃는 원인은 대부분 sketch 크기 부족이다. K를 키우면 PSNR과 FID가 함께 좋아지고, CWAE(K→∞, rank 0.97)에 가까워진다. 이전 메모의 "K와 무관한 맹점" 예측은 틀렸다.
- **VISReg K (λ600):** 64/128/512/2048 → 95.8/93.4/92.8/92.8. 4d 근처에서 포화된다.
- **MMD 커널:**
  - Gaussian RBF(2σ²=2d)는 d=128에서 크게 실패했다. rank 0.75→0.38, gKL 최대 2.4, best 95.6.
  - IMQ(wae)는 λ를 키우면 rank가 0.93→0.82로 떨어진다. T_hi 99.4, best 92.3.
- **SWAE(K=512) d=128:** T_hi 104.5, rank 0.84→0.63. 나쁘다.
- **KL 혼합:**
  - d=64에서는 이득이 없다 (klsigreg λ100 88.0, klwae λ300 98.3).
  - d=128 T_hi에서는 klsigreg 94.4 / klwae 94.6으로 결정론적 버전(97.0/99.4)보다 낫다. best point는 비슷하다 (92.6/93.4).
- **d=256 (seed 1개):** wae T_hi 128.9(gap 26), visreg 133.7, sigreg K=256 133.5, cwae 123.6, VAE 116.8. 1차 검정은 전부 VAE보다 나쁘다.
- **d=128 VISReg (seed 3개):** λ90 92.7±0.6, λ600 92.8±0.4, λ2050 103.4±1.0. T_hi 94.0.

**Round I2 (15:25 제출, 47 jobs): SIGReg K=32d 중심.**
- (P0) sigreg K=4096 d=128 λ100/500/1960 ×3 seeds
- (P0) sigreg K=8192 d=256 λ20/100/500 ×2 seeds
- (P0) sigreg K=2048 d=64 λ1960/8010 ×3 seeds
- (P0) d=128 seed 추가: wae λ50/150/500 s1,s2 + λ20; klwae λ50 s1,s2 + λ150 ×3; klsigreg λ100 s1,s2 + λ200 ×3
- (P1) d=256 wae λ50 s1,s2; d=64 klsigreg λ100 s1,s2, klwae λ100 ×3; K=16/64/1024 s1
- 3-8에서 idle-exit된 worker 4개는 다시 띄웠다 (GPU 1,2,5,7).

**Round I2 최종 (16:41, 47/47 완료, 실패 0) — 표: `scratchpad/out/infoI2_d{64,128,256}.txt`:**
- **d=128 (Ours = SIGReg, K=4096=32d, 3 seeds):**
  - λ100/500/1960 → prior 92.5±0.4 / 92.4±0.7 / 93.5±0.4, rank 0.92/0.96/0.94, gKL 0.041/0.023/0.044.
  - λ를 20배 바꿔도 prior가 1 FID 안에서 움직인다. K=256은 92.4→103.0, IMQ-MMD는 92.2→104.1, VAE는 95→191로 변한다.
  - T_hi(22.92 dB): SIGReg-K4096 93.0 (gap 3.5, flow 75.3), VAE 102.3 (flow 93.8), InfoVAE-RBF 128.1, IMQ-MMD 99.1, CWAE 92.3, SIGReg-K256 97.0.
  - best (PSNR≥T_hi): SIGReg-K4096 92.4 (23.15 dB), VAE 95.0 (23.78 dB), IMQ-MMD 92.2 (23.27 dB), CWAE 90.8.
  - 같은 PSNR 23.3 dB에서 VAE frontier 보간값은 ~98.9이고 SIGReg λ100은 92.5다.
  - **K 표 (λ1960, 2 seeds):**

    | K | PSNR | prior | rank |
    |---|---|---|---|
    | 16 | 20.35 | 120.2 | 0.36 |
    | 64 | 21.56 | 105.0 | 0.61 |
    | 256 | 22.25 | 103.0 | 0.79 |
    | 1024 | 22.66 | 98.1 | 0.90 |
    | 4096 | 22.75 | 93.5 | 0.94 |

    seed가 추가돼도 단조 경향은 그대로다.
  - KL 혼합 (3 seeds): klsigreg(K=256) λ200 91.8±0.4 (22.96 dB), T_hi 92.2. klwae λ150 91.9±1.0 (22.29 dB), T_hi 92.5. 순수 SIGReg-K4096과 같은 수준이라 혼합의 추가 이득은 없다.
  - SACReg/SIGSAC(참고용)는 86–88로 가장 좋다.
- **d=64 (SIGReg K=2048, 3 seeds):** λ1960 86.3±0.5, λ8010 87.1±1.1, T_hi 86.7. K=256(86.4)과 같아서 d=64에서는 K가 병목이 아니다. VAE best는 85.4 (λ1/2.5, 21.4–21.5 dB)다. **d=64에서는 VAE, IMQ-MMD, SIGReg, CWAE가 85–86으로 동률이다.**
- **d=256 (SIGReg K=8192, 2 seeds):** λ20/100/500 → 136.5/126.5/134.0, rank 0.71/0.80/0.76. K=256(133.4)보다 나아졌지만 VAE(T_hi 116.8, λ1 113.6 at 25.72 dB)와 CWAE(122.7)보다 여전히 나쁘다. **d=256은 K로 구제되지 않는다.** λ를 키우면 PSNR만 잃고 rank는 다시 떨어진다. fitted-Gaussian FID는 모두 ~102다 (gap 26–33). 공분산 구조(2차) 불일치가 남아 있다는 뜻이다. SACReg 107.9.
  - ~~가설: batch N≈d가 원인~~ → **정정:** Stage E(batch 1024, K=256)에서 이미 batch를 키워도 d=256 rank가 0.30→0.37로 거의 안 바뀌었다. 게다가 K→∞인 CWAE(rank 0.82, 122.7)와 비슬라이스 IMQ-MMD(129.4)도 d=256에서 VAE보다 나쁘다. 따라서 d=256의 한계는 batch 잡음이 아니라, 1차/커널 통계량이 공분산 스펙트럼 결함을 보는 population gap이 O(1/d)로 줄어드는 것이다. d=128에서 K로 고쳐진 부분은 유한 K의 추가 손실이다 (CWAE는 d=128에서 rank 0.97). batch 1024 실험은 돌리지 않는다.
- **정리 (Ours=SIGReg):** d=64 동률, d=128 우위 (matched-PSNR −6~−9 FID, λ 강건성, flow FID 75 vs 81–94), d=256 열세. 본문 비교 범위는 d≤128로 하고, d=256은 한계/분석(N≈d)으로 돌리는 안이 자연스럽다.
- 실행 종료: 16:4x에 queueB/STOP 생성. 두 노드 모두 python 0개를 확인했고, GPU를 fork 세션(MNIST M16)에 넘겼다. **queueB/STOP은 남겨둠** (재사용 시 삭제).
- **비용 (16:5x, fork 세션 지적 반영):**
  - fork 세션의 MPS microbench(d=128, fwd+bwd) 기준: SIGReg K=4096은 batch 256–4096 전 구간에서 IMQ-MMD보다 느리다 (45→503 ms vs 12→362 ms). VISReg K=512는 그 1/30 수준이다.
  - 실제 3090 학습(batch 256)의 sec_per_step(median/min)은 다르다. d=128에서 AE 45/44, VAE 45/43, IMQ-MMD 45/43, SIGReg K=256 47/44, K=4096 46/45, VISReg 44/43 ms. d=256에서 K=256 46/45, K=8192 49/48 ms. **학습 step에서 K=32d가 추가하는 비용은 ≤1–3 ms(≤5%)이고, 네트워크가 지배적이다.**
  - 점근적으로는 SIGReg 비용이 O(B·K·(d+T)) ≈ O(32Bd²)이고 MMD는 O(B²d)다. 따라서 SIGReg가 더 싼 구간은 B > ~32d뿐이다 (d=128이면 4096). 논문 재작성 시 "batch 크기에 선형, K=32d에서는 d에 2차, B=256에서는 무시 가능"으로 쓴다. 현재 tex 188행은 투영 비용 O(BMd)를 빠뜨렸으니 함께 고친다.

**Round I3 (17:11–18:40, 11 jobs, 공유 GPU 6장, 실패 0) — InfoVAE 칸 채우기:**
- d=64 Gaussian MMD(α=1): λ300/1500/7500 → 87.0/96.7/120.3 (21.21/21.32/21.23 dB), rank 0.86/0.59/0.50. PSNR이 T_hi(20.69)까지 내려오지 않는다.
- d=64 KL+Gaussian MMD(α=0): λ300 87.0 (21.18 dB), λ1500 117.6 (20.01 dB). T_hi 보간값은 100.0.
- d=128 KL+Gaussian MMD: λ300 92.5 (23.21 dB), λ1500 102.9 (20.89 dB). T_hi 보간값은 93.9 (rank 0.93).
- d=128 Gaussian MMD λ300 (3 seeds): 96.2±0.5, rank 0.75.
- d=64 SWAE: λ300 86.6 (21.01 dB), λ3000 89.0. T_hi 보간값은 87.4.
- **논문 재작성 완료 (18:5x):** neurips_2019.tex를 KL / MMD / SIGReg(K=32d) framing으로 다시 썼다. 백업은 `scratchpad/neurips_2019.tex.bak_preReframe`.
  - 새 그림: `figures/main128.pdf`, `figures/ksweep.pdf` (스크립트 `scratchpad/paper_fig_info.py`).
  - 표 행 생성: `scratchpad/make_info_tables.py`.
  - 기존 Stage A/B/D/E, MNIST, ViT 내용은 appendix로 옮겼다.
  - linear probe 숫자는 fork 세션의 `presentation/data/probe_cifar.csv`에서 가져왔다.
