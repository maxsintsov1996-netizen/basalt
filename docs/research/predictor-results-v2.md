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

## E6 — round 2: cross-layer prediction and combinations

Motivation: layer l's experts can be predicted *during* the window's
execution, once layers < l have run — more information than the window
boundary, and better matched to prefetch timing (a layer takes ~2–7.5 ms
of compute; an expert read is ~1–5 ms).

Findings (`e6_combined.py`, `e6_sim.py`):

- Same-expert-id at layer l−Δ is random (0.015 r@6): expert spaces are
  per-layer, the signal must be learned.
- **Learned transition matrices** (ridge, multi-hot → multi-hot, per layer
  pair) from same-window activations: l−1→l alone gives r@6 0.285 /
  r@24 0.526 — a signal as strong as the whole history branch, and
  orthogonal to it. Decay with distance is graceful: l−2 0.273/0.509,
  l−3 0.263/0.491, l−5 0.239/0.452.
- Feature-level fusion of history+cross-layer into one ridge is
  **worse than either alone** (0.574 r@24); score-level convex blending
  works. Best blend (val-tuned): **0.5·H3 + 0.5·XL** — M2's weight went
  to 0: once same-window earlier layers are known, the drafter's hidden
  states add nothing (MTP still matters at the window boundary, e.g. for
  layers 0–1 and cross-window prefetch).
  Test: r@6 **0.383**, r@12 0.556, r@24 **0.712**, r@48 0.827
  (previous best 0.325/0.620/0.749 — +6/+9/+8 pts).
- Logistic fusion (score features + layer one-hot, subsampled negatives):
  much worse (r@24 0.561). Logit-space blend: identical to prob-space
  (0.712). Per-prompt oracle α gives 0.714 — fixed α=0.5 is near-optimal;
  the blend weight is not where the remaining headroom is.
- E4 leave-one-domain-out for the winning blend: creative r@24 0.737,
  code 0.652 (pooled test 0.712) — transfers across domains.
- Prefetch-distance robustness (xl transitions restricted to distance
  ≥ D): D≥1 0.712, D≥2 0.704, D≥4 0.687, D≥6 0.675 — a 4–6 layer lead
  (≈8–45 ms) keeps nearly all of the gain.

E6 sim, per-layer prefetch (Δ=2, S=118, causal — predictions for layer
l+Δ use only layers ≤ l), pooled test set, LRU baseline miss 15.50%:

| policy                    | vs LRU | total I/O |
|---------------------------|-------:|----------:|
| prefetch top-2 (b=2)      | −2.7%  | 2.23×     |
| prefetch top-4 (b=4)      | −3.8%  | 3.48×     |
| b=2 + hybrid eviction     | −3.1%  | 2.23×     |

The window-level b=2 sim (−4…−8%) was optimistic: it scored with
same-window information for all layers at once, which is not causal for
early layers. Under strict per-layer causality the prefetch trade is
−2.7% misses at ~2.2× I/O.

Not run: GRU sequence model (the cross-layer branch already dominates
the sequence-history signal a GRU would refine; poor expected marginal
value), M2 compression (M2 left the winning blend entirely).

## Updated conclusions

1. The strongest predictor is **history + learned cross-layer
   transitions** (r@24 0.712 test, domain-robust), and its cross-layer
   half is inherently execution-time causal — prefetch can be decided
   per layer during the window with a 4–6 layer lead at almost no recall
   cost.
2. MTP's role shrinks to the window boundary (first layers and
   cross-window lookahead); inside the window the actual earlier layers
   beat the drafter's approximation of them.
3. Prefetch economics are still the bottleneck: the best causal prefetch
   saves 2.7–3.8% of demand misses at 2.2–3.5× total I/O. Whether that
   trade wins depends on NVMe idle capacity during decode — measurable
   only in the engine.
4. The eviction side is unchanged: score-based eviction thrashes,
   LRU-among-low-prob is a small safe gain, capacity rebalancing (v1)
   remains untested in v2's sim.

## E7 — engine A/B of per-layer prefetch (hardware)

Implementation (this branch, off by default): `--exp xl_prefetch=1` +
`--xl-model FILE` load a predictor pack (the E6 blend: history probes +
cross-layer transitions, D>=2). At each MoE layer's routing the engine
scores layer l+2 and prefetches its top-2 non-resident experts via
`ExpertTier::prefetch` (RAM-tier reads without use-stamping). Pack export:
`tools/research/analysis` (xl_pack.bin, 65 MiB).

Protocol: ABBA sessions (off/on/on/off), 6 unseen test prompts per
session, greedy, peer mode; per-request t/s and ssd% from the server
log, reads from the engine log's TIER final.

| | t/s | ssd% of routed | reads/session |
|---|---:|---:|---:|
| off (2 sessions) | 16.9, 17.0 | 7.9, 8.1 | 34k |
| **on (2 sessions)** | **11.7, 11.8** | 7.3, 7.05 | **74k (60% speculative)** |

Per prompt the t/s drop is consistent (27–38%).

**Verdict: confirmed negative on hardware.** The prefetch works as
designed (ssd share −10% relative) but its reads nearly double the NVMe
traffic, and the link is the decode bottleneck: −31% t/s for −10% ssd.
The sim's 2.2x I/O prediction matched the live 2.18x. Prefetch of MoE
experts on this stand is bandwidth-bound, not latency-bound, so no
predictor accuracy can make it win here: each avoided demand miss saves
one read, each speculation costs one. The usable headroom remains where
v1 and the v2 sims pointed: eviction policy and per-layer capacity, plus
MTP-side improvements (draft acceptance), not extra reads.

The `--exp xl_prefetch` gate stays on this branch as the experiment's
record; per the gate convention it resolves here and should not ship
upstream.

## E8 — engine A/B of the eviction variants (hardware)

Implementation (this branch, off by default):
- `--exp ram_lfu=1,ram_weights=1` ("v1"): the RAM-tier victim by halved
  lookup counts + per-layer slot spread by the water-filled weights
  (cherry-picked from the v1 branch, conflict-resolved onto the new main).
- `--exp xl_evict=1` ("xl"): the E6 predictor scores (no reads — the
  xl_prefetch reads stay off) feed `policy::pick_victim_scored`: the RAM
  victim is the LRU among the residents scoring in the bottom quartile.
- "v1xl": both.

Protocol: 8 sessions ABBA (off, v1, xl, v1xl, v1xl, xl, v1, off), 6
unseen prompts each, greedy, peer mode. t/s and ssd% per request from
the server log; total RAM-tier reads per session from the engine log.

| mode | t/s | ssd% | reads/session |
|------|----:|-----:|--------------:|
| off  | 17.12 ± 1.61 | 7.84 ± 1.88 | 33592, 34474 |
| v1   | 17.00 ± 1.41 | 7.44 ± 2.28 | 31938, 32167 |
| xl   | 16.92 ± 1.34 | 7.74 ± 2.06 | 32839, 33667 |
| v1xl | 16.82 ± 1.39 | 7.39 ± 2.05 | 30959, 31254 |

**Reads are the clean metric** (tight within mode pairs): v1 −5.8%,
xl −2.3%, v1xl **−8.6%** vs off — matching the sim scale (v1 sim:
−3.9…−7.4%; v2 sim hybrid: −1…−2%). t/s is flat within noise
(±0.15 against a 0.2–0.3 effect size): at ~34k reads of ~3.1 MB on a
~2.8 GB/s link an 8.6% read cut is worth ~1 s over a ~7 min session,
below the run-to-run spread of a single request. Cold starts show no
separate effect in this configuration (ssd 11.2–12.0 across modes).

Verdict: eviction wins are real, additive and free (no extra I/O, no
measurable t/s cost) but small on this stand — worth shipping as
defaults only with a broader trace base for the weights, per the
gate-resolution convention.

## E9 — why the effective NVMe rate is 2.8 GB/s on a 13 GB/s disk

Measured on the stand (XPG MARS 980 BLADE, PCIe Gen5):

| pattern | rate |
|---|---:|
| fio seq read, bs=1M, qd16, direct | 13.0 GB/s |
| fio rand read, bs=3172k (expert blob), qd16, direct | 13.6 GB/s |
| engine startup bulk read (FileExpertSource, "unbuffered") | 4.92 GB/s |
| engine decode demand+prefetch path (inferred from the E7 A/B) | ~2.8 GB/s |

The disk and the access pattern are not the bottleneck; the engine's
read pipeline is. Three stacked causes in `FileReads`
(src/core/file_reads.cpp) / `ExpertTier::read_misses`:

1. **Staging memcpy per piece.** Every 1 MiB piece lands in a staging
   buffer and is memcpy'd into the RAM slot on the single io thread.
   At ~8-10 GB/s single-thread memcpy this caps the burst near 5 GB/s
   (the startup's 4.92). The blobs are 3,174,400 B = 775×4096, so the
   O_DIRECT contract (4096 alignment of offset/length/buffer) is
   already satisfied for slots in a 4096-aligned RAM span: reading
   directly into the slot would remove the copy entirely.
2. **Batch serialization per MoE layer.** `read_misses` opens with
   `await_reads()`: the previous layer's batch must fully land before
   the next submits. GPU compute fills the gaps, so the duty cycle is
   ~50-60% → the decode-time average of ~2.8 GB/s.
3. **In-flight limit.** kDepth=16 pieces × 1 MiB = 16 MiB in flight;
   fio shows the disk wants qd16+ just to reach 13 GB/s, so deeper
   submission would help once the memcpy is gone.

Implication: the read-path has ~2-5x headroom that is pure engine
mechanics. Fixes (direct-to-slot reads, batch overlap with a
victim-safe rule, deeper submission) would both lower demand-miss
latency and reopen the prefetch question — E7's negative verdict is
valid for the pipeline as it stands, not for the disk.

## E10 — direct-to-slot reads: +3.9% t/s (hardware A/B)

`--exp io_direct_slot=1` (src/core/file_reads.cpp): a read piece whose
file offset, length and destination satisfy the O_DIRECT alignment
contract (4096) is submitted straight into its RAM-tier slot instead of
landing in a staging buffer and being memcpy'd; the in-flight depth
rises 16 -> 32 pieces (32 MiB) since no staging buffer gates it. The
expert blobs are 775x4096 B and the RAM spans are page-aligned, so in
practice every piece takes the direct path; the staged fallback covers
any future misaligned blob. Off by default, fast path unchanged.

A/B: ABBA (off/io/io/off), 6 unseen prompts per session, greedy, peer
mode, fresh server each session.

| mode | t/s | ssd% |
|------|----:|-----:|
| off  | 16.73 +- 1.44 | 8.05 |
| io   | **17.38 +- 1.58 (+3.9%)** | 8.01 |

Per-prompt delta +2.8... +5.4%, direction consistent in every pair;
reads and ssd unchanged (same misses, faster service). The demand-read
stall was worth ~4% of decode even at an 8% ssd share. Per the
gate-resolution convention this gate is a pure-win candidate for
becoming the default path (after review and a soak).

Remaining read-path headroom: batches still serialize per MoE layer
(`read_misses` opens with `await_reads`); overlapping consecutive
batches needs a victim-safe rule (never evict a slot whose read is in
flight) and is the next candidate. The startup bulk path
(FileExpertSource, 4.92 GB/s) uses the same staging shape and would
gain from the same treatment.

## E11 — overlapping read batches: +4.6% t/s (hardware A/B)

`--exp io_overlap=1`: FileReads becomes a queue (up to 4 batches) with a
single rolling piece stream — consecutive layers' batches stay submitted
behind each other, so the disk never drains between them. The demand
side (`ExpertTier::read_misses`) stops awaiting the previous batch
before submitting; the consuming side still awaits everything before
the CPU computes the freshly read experts, so correctness is unchanged.
Victim safety: slots a read is filling are tracked (`in_read_`) and stay
out of the victim's reach; an expert already on its way in is marked
`reading` instead of being read twice. Includes the E10 direct-to-slot
mode (depth 32, no staging).

A/B: ABBA (off/olap/olap/off), 6 unseen prompts, greedy, peer mode.

| mode | t/s | ssd% |
|------|----:|-----:|
| off  | 16.65 +- 1.63 | 8.20 |
| olap | **17.42 +- 1.57 (+4.6%)** | 8.07 |

Per prompt +2.3... +8.0%, all pairs consistent. Against E10's
direct-slot alone (17.38), overlap adds nothing measurable on the pure
demand path — the batch-boundary stall was already small there — but it
removes the only wait left on the submit path, which is what a future
prefetch stream would have to fight through. Candidate for default with
E10 after review and a soak.

## E12 — prefetch re-test on the new read path (E7 revisited)

E7's negative prefetch verdict was re-checked on the E10+E11 pipeline
(io_overlap on both sides; xl_prefetch adds its speculative reads).

| mode | t/s | ssd% | reads/session |
|------|----:|-----:|--------------:|
| olap | 17.34 +- 1.55 | 7.97 | 33k |
| olap + prefetch | **14.84 +- 1.63 (-14.4%)** | 6.92 | **70k (59% speculative)** |

The faster pipeline halves prefetch's cost (-31% -> -14% t/s) and the
speculative stream itself now overlaps cleanly (2.1x I/O, as E7), but
the verdict stands: the reads still cost more than the -13% ssd share
saves. Bandwidth-bound remains bandwidth-bound; prefetch of MoE experts
on this stand stays a closed negative.
