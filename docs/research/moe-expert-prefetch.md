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
| LFU victim (hl=32–64), trace A             | −1.7–1.8%           | = demand  |
| Markov victim (hl=32, α=0.01–0.1), trace A | −2.0–2.2%           | = demand  |
| per-layer capacity water-filling (fit on one trace, test on another) | −3.2% … −5.6% | = demand |
| per-layer capacity water-filling (fit on all three) | −5.3% … −8.0% (in-sample) | = demand |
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
   eviction thrashes (−107%), and even draft-block lookahead aggregation
   (max over the block's 5 future-position predictions) gives only +2.5%.
   The signal Belady exploits is long-horizon ("this burst has ended"), which
   per-token predictors don't carry.
3. Best cheap directions so far: per-layer capacity rebalancing (+3.2–5.6%
   cross-validated on complete traces; per-layer miss rates range 5.8–26.9%
   under uniform 118 slots/layer), LFU/Markov victim tie-breaks (~+2%).

Trace notes: uniform-118 LRU misses per trace (complete data): A 7120/256 pos,
B 9477/322 pos, C 7098/320 pos. An earlier C collection without the T=1 hook
was missing 99/318 scattered positions (rejection windows) and biased C's miss
rate low; discarded.

## Next steps

- Recollect trace C with the fixed T=1 hook; redo cross-validation on complete
  traces (done: off-diagonal +3.2–5.6%); add 1–2 more workloads.
- Simulate the **shipped** policy (LRU + use-count promotion,
  `include/basalt/core/tier_policy.hpp`) as the true baseline — all numbers
  above are vs plain LRU.
- Try next-use-distance regression (Belady-aligned target) for eviction.
- If a policy beats the shipped one robustly: implement behind default,
  A/B on hardware per CONTRIBUTING.md (one fast path, benchmark evidence).

## Working notes / gotchas

- `pkill -f "basalt serve"` matches the invoking shell's own cmdline — kill by
  PID (`pgrep -x basalt`, wrapper `serve.server` separately). Engine teardown
  after kill takes seconds (pinned RAM); wait for `nvidia-smi` to drain before
  relaunching or the new engine OOMs at `blk.10.attn_*`.
- The serve wrapper respawns a killed engine; kill the wrapper first.
- Trace analysis scripts so far are throwaway Python (numpy only on the stand);
  not committed.
