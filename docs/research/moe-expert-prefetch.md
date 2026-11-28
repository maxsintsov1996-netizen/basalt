# Predictive NVMe→RAM caching of MoE experts (DeepSeek-V4.1)

Research log. Hypothesis source: `ChatGPT_conversation.md` — use the MTP/DSpark
drafter as a temporal lookahead to predict future routed experts and prefetch them
from NVMe to RAM ahead of demand. Branch: `research/moe-ram-prefetch`.

## Stand

- `ssh max@10.8.0.3`: 2×RTX 5060 Ti 16 GB (experiments use 1), 61 GiB RAM,
  XPG MARS 980 BLADE NVMe (~2.8 GB/s effective expert-read throughput).
- Model: `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt` (266 GB), 40 MoE layers ×
  384 experts, top-6 routing, ~3.1 MB/expert blob. RAM tier: 118 slots/layer
  (~45 GiB), profile-prefilled from `data/profiles/deepseek41-40x384.prof`.
- Serve baseline (text, 256–320 tokens, greedy): ~13.5 t/s, expert cache hit
  28–49%, ssd 10–16% of routed experts.

## Instrumentation added (this branch, diagnostics only, off by default)

- deepseek41 adapter now parses `--exp NAME=VALUE[,...]` (was qwen4exp-only).
- `--exp route_trace=1` + `--draft-log FILE` → `FILE.routes`: per MoE call
  `(pos:int64, layer:int32, T:int32, K:int32, topk_ids[T*K])`. Both decode paths
  are traced: `routed_shared_window` (T>1) and `routed_run` (T=1) — the T=1 hook
  was added late; traces collected without it miss single-token windows
  (rejection-heavy windows, i.e. exactly the cold-expert cases).
- `--exp dspark_trace=1` → `FILE.states`: per draft block
  `(pos:int64, n:int32, dim:int32, used:int32, tokens[n], conf[n],
  hidden[n][5120] fp32, routes[3][n][used])` — the drafter's post-norm hidden
  states and per-stage router picks, known *before* the verify window runs
  (genuinely causal features).

Reproduce: `bin/basalt serve MODEL --port 18080 --draft-log /tmp/t.log --exp route_trace=1,dspark_trace=1`,
then one greedy `/v1/chat/completions` request per server run (positions restart
per request; several requests in one file collide).

## Traces

- A: "B-tree vs LSM" answer, 256 tok (`/home/max/ds-text-trace`, diag-dump format).
- B: "merge two sorted iterators" code answer, 320 tok (`/tmp/traceB.log.*`).
- C: lighthouse creative story, 320 tok (`/tmp/traceC.log.*`).

## Results (offline cache simulation, 118 slots/layer, profile-prefilled)

Predictor quality (recall of the actual top-6 per layer):

| predictor                        | recall@6 overall | on cache misses |
|----------------------------------|------------------|-----------------|
| random                           | 0.016            | —               |
| static profile top-6             | 0.062            | —               |
| previous position's routes       | 0.33             | —               |
| EWMA (hl=4)                      | 0.36–0.39        | —               |
| ridge: main hidden l → router l+1| 0.41             | 0.126           |
| ridge: DSpark hidden → router    | 0.36–0.39        | r@6 0.26 / r@12 0.38 / r@24 0.49 |

Cache-policy simulation (demand reads = reads a perfect policy would still need;
total I/O = demand + speculative loads):

| policy                                     | demand reads vs LRU | total I/O |
|--------------------------------------------|--------------------:|----------:|
| prefetch EWMA/Markov/prev (trace A)        | −0.3% … −0.0%       | up to 2×  |
| prefetch ridge-on-DSpark top-6/12/24/48    | −0.2% … −0.8%       | 1.4–15×   |
| eviction by instantaneous ridge score      | **+107% (thrash)**  | = demand  |
| eviction: LRU among bottom-25% by score    | −4.7% … +2.5% (with 4-token lookahead aggregation) | = demand |
| eviction by predicted next-use distance (ridge on DSpark hidden, train B → test C) | +41% (thrash); LRU-among-bottom-quartile: +8.5% | = demand |
| eviction by static profile rank            | +129% (catastrophic) | = demand |
| protect profile top-16/32/64 from eviction | +5.4% … +31% (worse) | = demand |
| LFU victim (hl=32–64), trace A             | −1.7–1.8%           | = demand  |
| LFU victim hl=32 (A/B/C)                   | −1.7% / −2.0% / −2.2% | = demand |
| Markov victim (hl=32, α=0.01–0.1), trace A | −2.0–2.2%           | = demand  |
| Markov victim hl=32 α=0.1 (A/B/C)          | −2.2% / −1.6% / −2.6% | = demand |
| per-layer capacity water-filling (fit on one trace, test on another) | −3.3% … −6.0% | = demand |
| water-filling + LFU32 victim (cross-validated) | **−3.9% … −7.4%** | = demand |
| **Belady oracle (upper bound)**            | **−36.6% (A), −54.7% (B)** | = demand |

## Conclusions so far

1. **Predictive prefetch is a confirmed negative** on this hardware/workload:
   every predictor's extra candidates are mostly already cached, saved demand
   reads ≤1%, and the wasted reads cost 1.4–15× total I/O on an NVMe that is
   already the bottleneck during decode (~2.8 GB/s). Latency is not the blocker
   (a verify window is 75–300 ms, an expert read ~1–5 ms) — accuracy-on-misses
   and I/O amplification are.
2. The usable headroom is in **eviction**, not prefetch (Belady: −37…−55%), but
   per-token routing-probability scores are a poor eviction signal: pure score
   eviction thrashes (+107% demand), predicted next-use-distance eviction also
   loses cross-workload (+8.5…41%), and protecting the static profile's top
   ranks is worse still (+5…31%). Recency (LRU) is a strong signal in these
   streams; the signal Belady exploits beyond recency is long-horizon
   ("this burst has ended"), which per-token predictors don't carry.
3. Best directions (both additive, cross-validated on all three traces):
   per-layer capacity rebalancing (+3.3–6.0%; per-layer miss rates range
   5.8–26.9% under uniform 118 slots/layer) and LFU/Markov victim tie-breaks
   (+1.4–2.6%); combined **+3.9–7.4% fewer demand reads**. Estimated at
   ~1–2% t/s on the stand (demand reads ≈ 29/position × 3.1 MB on a saturated
   ~2.8 GB/s link, partially overlapped).
4. Code check: the shipped RAM-tier victim selection **is** plain LRU
   (`policy::pick_victim`, `ExpertTier::read_misses`), so the simulations above
   compare against the real policy. Per-layer weights exist only for **VRAM**
   copies (`ExpertTierSpec::layer_weights`, shipped for hy4flash); the RAM tier
   is sized uniformly (`cap_per_layer_`).

Trace notes: uniform-118 LRU misses per trace (complete data): A 7120/256 pos,
B 9477/322 pos, C 7098/320 pos. An earlier C collection without the T=1 hook
was missing 99/318 scattered positions (rejection windows) and biased C's miss
rate low; discarded.

## Engine A/B (hardware, 2025-11-27)

The two offline wins are implemented behind experiment gates (off by default,
no fast-path impact; `--exp` is now parsed by the deepseek41 adapter):

- `--exp ram_weights=1`: the RAM tier's slots per layer are spread by a shipped
  weight table (`kRamLayerWeights` in model.cpp, the water-filled fit above,
  same total) instead of uniformly. `ExpertTierSpec::ram_layer_weights` +
  per-layer spans in `load_ram`; startup logs the spread ("64..208 of 384").
- `--exp ram_lfu=1`: the file→RAM victim is picked by halved lookup counts
  (`policy::pick_victim_by_use`, counts halved every 32 tokens, ties by LRU)
  instead of pure LRU.

Verified in the engine log that both gates engage. Correctness note: greedy
outputs are NOT bit-identical across runs even at fixed flags (an expert's
compute device — CPU vs GPU — depends on cache state, and the numeric
difference occasionally flips an argmax), so the A/B compares distributions,
not texts.

**Warm sessions** (3 prompts × 2 reps back-to-back per server, unseen prompts):
no effect — ssd 11.57% vs 11.55%, t/s 14.08 vs 14.20 (inside run-to-run
spread). The first prompt of each server (cold cache) improved −6.4% ssd,
the later ones did not.

**Cold starts** (fresh server per run, 3 more unseen prompts, 1 rep each):
all three improved — ssd 11.3→10.8, 12.1→11.7, 7.2→6.2 (−3…−14% relative),
t/s 14.03→14.53 (+3.6%). Single reps: direction consistent, magnitude noisy.

**Discrepancy to resolve**: the warm-start *simulation* (chain trace A→B in one
cache) still predicts +5–8% fewer misses warm, but the live warm A/B is flat.
The sim lacks the VRAM promotion path (a repeat-misser within 64 tokens leaves
the RAM stream for a VRAM home) — the prime suspect for the gap. Live text
divergence between runs (see above) also makes the live demand stream differ
per run, inflating measurement noise (±1.5 ssd-points vs a ~0.8-point expected
effect warm).

## Eviction quality: the reverse task (what predictor would eviction need?)

Synthetic-victim sweep on the complete B/C traces (victim = argmax of true
log next-use distance + σ·noise, or a uniform pick from the true top-q
distance fraction):

- The task is **forgiving**: a uniform pick from the true far 50% of
  candidates already beats LRU by +17–20%; top-30% → +32%; Belady +40–41%.
  LRU beats random eviction by ~30–38%.
- **Kendall tau is the wrong quality metric**: LRU-2 scores tau=0.52 (better
  than a σ=5 noisy oracle) yet loses to LRU (−10…−13%) — global rank
  correlation rewards bulk ordering while eviction quality lives in the
  extreme pick.
- The aligned metric is the **picked victim's true distance percentile among
  candidates**: LRU ≈ 0.50 (5% of picks land in the soonest 10%), LRU-2
  ≈ 0.45 (7–9% in soonest 10%), the DSpark-hidden ridge ≈ 0.31–0.32 (**24% of
  picks in the soonest 10%** — actively anti-predictive: tau −0.08…−0.12).
  The ridge was trained on instantaneous routing probability; among cached
  candidates that signal inverts — the lowest-scoring cached experts are often
  the soonest reused.
- Practical bar: a learned eviction policy must lift the mean pick percentile
  from LRU's ~0.50 to ≳0.60 without a fat near tail. None of the tried
  predictors (frequency, Markov, hidden-state ridge, LRU-2, phase/gap) clears
  it; LFU32 stays at LRU's percentile and wins its +2% elsewhere (tie-breaks).

## Next steps

- Model the VRAM promotion path in the sim and re-check the warm prediction.
- If pursued further: an overpowered cold-start A/B (5+ reps/cell) for a solid
  t/s number, then per CONTRIBUTING.md either default-on (with the weights
  derived from a broader trace set) or remove the gates.

## Working notes / gotchas

- `pkill -f "basalt serve"` matches the invoking shell's own cmdline — kill by
  PID (`pgrep -x basalt`, wrapper `serve.server` separately). Engine teardown
  after kill takes seconds (pinned RAM); wait for `nvidia-smi` to drain before
  relaunching or the new engine OOMs at `blk.10.attn_*`.
- The serve wrapper respawns a killed engine; kill the wrapper first.
- Trace analysis scripts so far are throwaway Python (numpy only on the stand);
  not committed.
