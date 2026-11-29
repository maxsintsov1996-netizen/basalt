# Predictors of MoE expert activations: plan

Research plan, next stage after the v2 trace dataset
(`moe-expert-traces-v2.md`). Three predictor families — history-only,
MTP-only, and their combination — evaluated both as probability estimators
and inside an offline cache simulator. All experiments run offline on the
collected traces; the stand is needed only if the dataset must grow.

## Task formalization

- Target: for each token position t and MoE layer l (40 layers, 384
  experts, top-6 routing), the activated set A_{t,l} — multi-label
  classification over 384 classes per layer. Windows from `.routes` are
  expanded to per-token targets.
- Prediction point: at the boundary of verify window k, predict the
  activations of window k+h for every layer. Primary horizon h=1 (one
  window ahead, matching the prefetch lead time); also h ∈ {2, 4}.
- Causality: features at boundary k may use routing history of windows
  ≤ k and the drafter block of window k+h (`.states` is written before the
  verify window runs). A leakage unit test asserts no feature touches
  route records of windows > k.
- Output is a probability matrix p_{l,e}, not a hard set. Selection rules
  (per layer, per horizon):
  - budget: top-B_l experts by probability;
  - mass: smallest set with cumulative probability ≥ τ (the primary rule);
  - conformal: split-conformal sets with marginal coverage 1−α (a
    distribution-free version of the mass rule).

## Metrics and evaluation protocol

Statistical (per layer and pooled):
- recall@k curves, average precision, NDCG;
- log-loss and Brier score on the probability matrix, ECE + reliability
  diagrams after per-layer calibration (temperature/isotonic);
- coverage-vs-set-size curves (risk-coverage) for the mass and conformal
  rules.

System-level (the decision metric):
- Offline cache simulator replaying the demand stream (uniform and
  per-layer-rebalanced capacities). Policy under test keeps experts with
  the highest predicted probability; prefetch fetches experts with p > θ
  that are not cached. Metrics: demand misses vs LRU (the shipped
  baseline), total I/O amplification, sensitivity to θ, τ and horizon.
- Anchors: LRU, static-profile top-k, and a Belady oracle for headroom.

Splits:
- By prompt, stratified by domain: train/val/test 15/5/5.
- Leave-one-domain-out to test cross-workload generalization (the
  low-confidence domains are the hard regime — 33–58% of windows there
  are T=1 rejections).
- All claims as paired bootstrap over prompts, mean ± 95% CI. Decision
  rule: a predictor is adopted for the engine A/B only if its demand-miss
  reduction vs LRU has a CI excluding 0.

## Predictor families

### H — history only

- H1: LFU and EWMA per-expert scores (half-lives 4/16/64 windows).
  Baseline; also the strongest v1 signal.
- H2: Markov transitions from the current window's activated set
  (smoothed, per layer).
- H3: per-layer linear probes (logistic) on history features: EWMA at
  several half-lives, recency gaps per expert, last-window multi-hot,
  position in window, last generated token id (hashed interactions).
- H4: one pooled model across layers (layer embedding instead of 40
  separate models): small MLP or GRU over the per-window activation-set
  sequence. Guards against per-layer data scarcity (~3.4k windows total).

### M — MTP only

- M1: direct drafter stage picks as predictions. Expected weak: measured
  overlap of a stage's picks with any main layer's top-6 is 0.12–0.17
  (random: 0.047), diffuse across layers — the picks carry no clean
  stage→layer map.
- M2: probes from the drafter's post-norm hidden states (5120-dim,
  per draft token) to per-layer expert probabilities — ridge and
  multinomial variants, pooled across layers with a layer embedding.
- M3: conf-gated M2 — trust the probe only where the drafter confidence
  exceeds a threshold, fall back to the profile prior below it.
- M4: draft-token conditioning — P(e | next token id) learned from
  history, mixed per draft token weighted by conf (acceptance estimate).

### HM — combined

- HM1: score fusion — a learned logistic combiner over per-expert scores
  of the best H and M variants, with the drafter conf as an input so the
  MTP weight can decay on low-confidence windows.
- HM2: single pooled model (gradient boosting or small MLP) over the
  union of H and M features; ablations remove conf, hidden, and history
  blocks separately.
- HM3: conf-adaptive gating — explicit switch: high-conf windows use the
  M-probe scores, low-conf windows use history scores, blend in between.
  Targets the observed domain contrast directly.

## Experiment stages

- E0: baselines and anchors (random, profile, prev-window, H1) — recall@k
  curves and cache-sim numbers; reproduces the v1 baseline sanity checks
  on the v2 dataset.
- E1: family bake-off — best variant per family on the statistical
  metrics, per-layer and pooled.
- E2: combinations — HM1/2/3 against the E1 winners with feature
  ablations.
- E3: cache simulator — the E2 winner(s) as eviction score and as
  θ-prefetch; demand misses and total I/O vs LRU across capacities and
  horizons; check the v1 failure mode (speculative candidates mostly
  already cached) is gone.
- E4: robustness — leave-one-domain-out; low-conf windows scored
  separately; long-context prompts scored separately.
- E5: calibration and selection rules — mass-τ vs conformal vs budget,
  coverage-vs-size curves, reliability after calibration.

## Risks and mitigations

- I/O amplification (v1's negative prefetch result): prefetch only
  high-probability uncached experts and cap the speculative read budget;
  E3 reports amplification explicitly.
- Dataset scale: ~3.4k windows × 40 layers; prefer linear probes and
  pooled models; deep variants are allowed only with strong
  regularization and must beat H3 on the val split to proceed.
- Overfit to greedy text: all traces are greedy; if predictors transfer
  poorly, extend the dataset with sampled generations.
- The drafter's direct picks being weak (measured) makes M2/M4 the real
  MTP bets, not M1.

## Deliverable of the stage

A ranked table of predictors with statistical and system metrics, the
winning variant's calibration behaviour, and a go/no-go recommendation
for an engine A/B behind an `--exp` gate.
