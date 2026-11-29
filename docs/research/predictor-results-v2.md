# Predictor experiments on the v2 MoE activation traces (E0–E5)

Results log, follows `predictor-plan.md`. Offline analysis of the
25-prompt dataset (`moe-expert-traces-v2.md`); the pipeline is
`tools/research/analysis/` (tracelib/dataset/common +
e0_baselines/e1_probes/e2_combine/e3_sim/calibrate).

Setup: targets are per-window union activations (mean 12.7 experts of the
top-6 per token per layer, union over the window's T tokens). Prediction
point is the window boundary: history features from earlier windows, MTP
features from the window's own drafter block (written before verify runs
— causal). Split by prompt stratified by domain: 11 train / 4 val /
10 test. All reported recalls are window-level recall of the union
target; all sim numbers are per test prompt, capacity S=118 slots/layer.

## E0 — baselines (recall@k, val+test)

| predictor    | r@6   | r@24  | r@48  |
|--------------|------:|------:|------:|
| random       | 0.016 | 0.063 | 0.125 |
| profile      | 0.131 | 0.281 | 0.408 |
| prev window  | 0.238 | 0.407 | 0.447 |
| LFU          | 0.267 | 0.532 | 0.683 |
| EWMA hl=4    | 0.303 | 0.581 | 0.709 |
| EWMA hl=16   | 0.290 | 0.567 | 0.715 |
| EWMA hl=64   | 0.276 | 0.549 | 0.699 |

## E1 — probes (val+test)

- **M1 direct drafter picks = random** (r@6 0.016). Measured overlap of a
  drafter stage's picks with any main layer's top-6 is 0.12–0.17 vs
  0.047 random, diffuse across layers — no stage→layer map exists.
- **M2 hidden-state probe** (per-draft-row ridge on PCA-256 of the
  5120-dim post-norm drafter hidden + conf, per-layer readout, window
  score = max over rows): r@6 0.216, r@24 0.423. A real, independent
  signal, weaker than history alone.
- **H3 history probe** (pooled ridge on per-expert
  [ewma4/16/64, recency gap, log-LFU, prev] with layer interactions,
  sigmoid): r@6 0.311, r@24 0.590 — slightly beats raw EWMA(4).

## E2 — combination (test)

| variant                    | r@6   | r@24  | r@48  |
|----------------------------|------:|------:|------:|
| H3 alone                   | 0.311 | 0.590 | 0.718 |
| M2 alone                   | 0.216 | 0.423 | 0.543 |
| **blend 0.6·H3 + 0.4·M2**  | 0.325 | 0.620 | 0.749 |
| conf-gated blend           | 0.312 | 0.602 | 0.733 |
| rank fusion                | 0.262 | 0.514 | 0.651 |

α tuned on val (flat 0.6 beat every gate). MTP hidden features add
+1.4 pts r@6 / +3.0 pts r@24 over history alone. Conf-gating as designed
did not help — the MTP probe's value is not confined to high-conf
windows.

## E3 — cache simulator (S=118/layer, demand = window unions)

Per test prompt; "vs LRU" is demand-miss change; spec = extra reads.

- prob-evict (evict lowest predicted prob): **+0.4…+3.8%** demand misses
  — replicates the v1 thrash finding; instantaneous per-window scores
  are a bad eviction signal.
- hybrid-evict (LRU among the bottom quartile by prob): **−0.1…−1.8%** —
  small, consistent, matches the v1 LFU/Markov-scale gains.
- bounded prefetch of the top-b uncached by predicted prob per
  window/layer: b=2 → **−4.2…−7.5%** misses at ~1.7–1.9× total I/O;
  b=4 → −6…−10.3% at ~2.5–3× I/O; b=8 → −7.7…−12.7% at ~4–5× I/O.
  Speculative-read yield is ~10–15%.
- Belady oracle: −2.0…−25.6% headroom (varies a lot per workload).

Unbounded threshold prefetch (p>0.5) with uncalibrated scores exploded to
~25× I/O for a −9% miss cut — see E5: the raw scores were not
probabilities at all.

## E5 — calibration and the mass rule

- Raw sigmoid-of-ridge blend: ECE 0.476 (badly miscalibrated; the
  [0.5,0.6) bin held 18M cells at 0.025 empirical).
- Per-layer isotonic calibration on the val split: **ECE 0.0006**;
  reliability bins track the diagonal across 0–1.
- Normalized mass rule (per window/layer, take experts until cumulative
  normalized probability ≥ τ): **coverage of the actual union ≈ τ almost
  exactly** (τ=0.5→0.505, 0.7→0.703, 0.8→0.804, 0.9→0.906, 0.95→0.956),
  with adaptive set sizes 21/45/73/144/233 experts. At τ=0.8 the mean
  set (73) fits under the 118-slot capacity; τ=0.9 (144) does not.

## Conclusions

1. The MTP contribution is the drafter's hidden states, not its router
   picks (M1 = random; no stage→layer map). Blended probes beat history
   alone by +1.4/+3.0 recall points.
2. The user's cumulative-mass selection rule is sound *after*
   calibration: coverage tracks τ nearly 1:1 and the set size adapts to
   window difficulty. Without per-layer calibration the raw scores are
   meaningless as probabilities.
3. Prefetch is a real but expensive trade now: −4…−8% demand misses at
   ~1.8× total I/O (b=2). Viability hinges on how much NVMe idle time
   exists during decode — an engine-side measurement, not answerable in
   the sim.
4. Eviction-side, hybrid (LRU among low-prob quartile) is a small safe
   win; pure score eviction thrashes. Second replication of v1.

## Next steps

- Engine A/B of bounded prefetch (b=2..4) + hybrid eviction behind an
  `--exp` gate, measuring NVMe idle overlap and end-to-end t/s.
- E4 robustness: leave-one-domain-out; more prompts per domain if
  transfer is weak.
- Combine with per-layer capacity rebalancing (v1's −3.3…−6.0%).
- Stronger MTP features: per-stage hidden states (only the last stage is
  traced today), draft-token embeddings as inputs to the probe.
