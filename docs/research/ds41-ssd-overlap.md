# Avoiding and overlapping DS4.1 expert reads

These experiments use the same Windows IQ2_XXS pack, two RTX 5070 Ti cards
at 300 W each, 62.9 GiB of system RAM and Samsung 970 EVO Plus as the
[first SSD prefetch study](ds41-ssd-prefetch-windows.md). The engine starts
each layer with 35 peer homes, 53 RAM slots, 296 file homes and seven
additional copies on the main GPU. A routed expert averages 10.21 MB.

Reclaiming RAM copies of GPU-resident experts, ranking the remaining victims
by aged frequency, and computing the first requested expert while the SSD
reads the rest of its batch cut verification time by **9.35% on fixed prose with
adaptive promotion**. The combined reduction was **4.75% on the 49
identically routed windows** shared by eight stock runs. Speculative token
prediction still covered only a small fraction of file demand.

## Can we predict substantially more reads?

The conversation, prose and fixed-input teacher traces contain 33,331,
35,663 and 10,121 decode reads, respectively. Each policy can propose at most
one file-only expert per layer per verification window. Prompt steps train
the predictor. Their reads are excluded from the figures.

| Policy | Conversation matches / proposals | Reads covered | Extra bytes | Prose matches / proposals | Reads covered | Extra bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two prior occurrences agree (previous study) | 1,244 / 1,892 | 3.73% | 1.97% | 1,767 / 2,320 | 4.95% | 1.54% |
| Same-token frequency, threshold 0.60 | 1,343 / 1,900 | 4.03% | 1.70% | 1,755 / 2,176 | 4.92% | 1.16% |
| Same-token frequency, threshold 0.75 | 901 / 1,041 | 2.70% | 0.42% | 1,207 / 1,335 | 3.38% | 0.36% |
| Route neighbours two layers earlier, threshold 0.60 | 663 / 1,343 | 1.99% | 2.08% | 659 / 1,161 | 1.85% | 1.40% |

For each token row, same-token frequency counts how often an expert appeared
in the last 16 distinct completed windows containing that token. The score
is its count divided by one plus the number of observations. When a prior
window repeats the token, keep its last row. Combine scores from current
rows as `1 - product(1 - score)` and break ties on expert ID. At 0.75,
87–90% of the proposals matched on the two long traces. On the shorter
teacher input, 50 of 75 proposals matched, covering 0.49% of reads.

The cross-layer predictor uses each input row's top six at layer L−2 to
search prior rows for the largest route-set intersection. It requires at
least three shared experts and scores the actual target-layer picks from the
eight most recent tied neighbours with the same smoothing. At a threshold
of 0.40 it covered 5.14% and 5.18% of long-trace reads, at the cost of
11.95% and 14.49% extra bytes. Both methods update their history only after
the current window ends. Extra bytes count incorrect hints at their actual
layer size. These are logical read predictions before any I/O scheduling.

We also seeded the 0.75 frequency predictor with the other long prompt's
history. In the first 32 target windows, conversation went from one correct
hint to 92 of 257 (3.00% of its reads), and prose from zero to 65 of 190
(2.64%). The incorrect hints added 5.82% and 5.41% in bytes. Across full
requests, coverage increased to 3.69% and 4.35% at 2.63% and 1.58% extra
bytes. Requiring a 0.90 donor score for a token unseen in the target and
using target-only history once seen brought first-32 coverage to 1.21%
and 0.93%, with 1.07% and 0.60% extra bytes. Each donor was a different
prompt. Target history was updated after each completed window.

## Which experts should give up a RAM slot?

A popular expert can have both a published main-GPU copy and a RAM slot.
Its GPU hits keep refreshing the same recency stamp used to choose a RAM
victim. A file miss can therefore displace another expert's only fast copy.
The experimental `ram_covered=1` policy first chooses among RAM experts
already on the main card, protecting every expert required by the current
batch. It falls back to the ordinary victim rule when no such copy exists.
With the existing `ram_lfu=1` experiment, it uses the aged count and then
recency within each group.

Replay initialized all tiers from the shipped profile, reproduced main
promotions and peer exchanges on the adaptive traces, and reproduced every
baseline submitted expert set in every layer. The alternative policies kept
the observed routes and verifier windows fixed and recalculated tier changes.

| RAM victim policy | Conversation reads | Change in bytes | Prose reads | Change in bytes | Fixed teacher reads | Change in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing LRU | 33,331 | baseline | 35,663 | baseline | 10,121 | baseline |
| Evict main-GPU duplicates first | 31,891 | −4.37% | 34,043 | −4.61% | 10,079 | −0.40% |
| Duplicates first, then aged frequency | 31,385 | −5.85% | 33,326 | −6.51% | 9,965 | −1.41% |

Aged frequency alone changed bytes by +0.17%, −0.06% and −0.96%, respectively.
A separate replay with exponentially decayed frequencies and a 128-window
half-life saved 17.85% on prose and increased reads by 9.42% in bytes on the
fixed teacher input. The working-set history matters to the result.

Another replay let the previous study's two-occurrence predictor load
directly into a pinned RAM slot, replacing an eligible victim at window
start. On top of duplicate-first LRU, subsequent demand bytes fell a further
3.36% on conversation and 4.55% on prose. Including the speculative reads,
total logical bytes increased by 2.05% and 1.59%. This assumes every
speculative read finishes on time. Restricting speculation to GPU-duplicated
slots covered only another 0.17% and 0.07% of demand after ordinary eviction
had already reclaimed those slots.

## How much can accurate read-ahead save in a live run?

We repeated the [fixed-input teacher workload](ds41-ssd-prefetch-windows.md#fixed-input)
with a second process that had a recording of its exact future expert demand.
This measures what advance knowledge can buy on the actual drive. It uses
future information unavailable during ordinary generation.

The helper opens the pack for buffered reads and monitors the size of the
live `.ssd` trace, which flushes complete windows. The unmodified engine
executes in a fresh process for each run. When N complete records are
visible, the engine is starting window N (zero-based). The helper reads the
recorded experts for N+1 in layer order, reusing a single buffer sized to
the largest expert. It skips ahead when behind and drops the unread tail
of a target window once its record is complete. Control runs use the same
observer with speculative reads disabled. The Windows file cache persists
between processes. A completed helper read can warm this cache for the
engine's later demand read into pinned RAM.

| Fixed input, 128 verifier windows | A1 off | B1 future reads | B2 future reads | A2 off |
| --- | ---: | ---: | ---: | ---: |
| ms/window | 320.48 | 303.85 | 294.92 | 309.86 |
| Exposed wait, ms/window | 96.30 | 64.29 | 65.00 | 94.36 |
| Helper reads completed | 0 | 7,419 | 7,578 | 0 |
| Completed before the layer entered lookup | 0 | 5,974 | 5,833 | 0 |

All four runs emitted the same IDs, routed identically and submitted the
same 10,121 expert reads in the same order (102.71 GB per run). Read-ahead
reduced mean verification time from 315.17 to 299.39 ms/window (5.01%).
The engine spent 30.68 fewer ms/window waiting, of which 15.79 ms/window
carried through to elapsed time. The helper read 75.26 and 76.85 GB, and
on average finished 58.33% of demand reads before lookup. These are logical
bytes from a buffered handle. The effect on physical bytes was not measured
for this comparison.

## Starting CPU work before the whole read batch lands

Once routing completes, a layer can request several expert blobs at once.
The engine already overlaps these reads with resident CPU and GPU work. Its
usual path then waits for the entire read batch before computing any of the
newly loaded experts. In the `ssd_pipeline=1` experiment, the reader signals
when every piece of the first blob has arrived successfully. If the rest of
the batch is still outstanding, the CPU runs that expert for all of its
rows, joins the remaining reads, and computes the remaining experts. A
batch already complete at the first wait takes the usual grouped path.
The order of submitted reads and the output row of each expert are preserved.

The fixed-input ABBA used the same teacher command as the earlier study
with `route_trace=1,ssd_trace=1` in both arms and `ssd_pipeline=1` added in
the two middle runs. Prompt work precedes the 128 timed windows.

| Fixed teacher | A1 off | B1 overlap | B2 overlap | A2 off |
| --- | ---: | ---: | ---: | ---: |
| ms/window | 304.03 | 296.42 | 294.77 | 305.62 |
| Exposed wait, ms/window | 93.42 | 82.36 | 84.24 | 93.51 |

Verification time fell from 304.83 to 295.60 ms/window (3.03%), with the
same ordered 10,121 reads, route bytes and generated IDs. Each run had
1,298 single-read and 2,771 multi-read layer calls during verification.
Multi-read groups alone accounted for 93.14 ms/window of control wait.
Including prompt work, the experimental runs scheduled the first expert
before joining the full batch in 2,464 and 2,487 of 2,921 multi-read groups.
This counts scheduling opportunities. It does not measure how long CPU
computation and physical reads ran concurrently.

A separate fixed-input run enabled `ram_covered=1,ram_lfu=1`. The engine
submitted exactly the replay's 9,965 experts (101.26 GB), with identical
routes and emitted token IDs. That single run checks the predicted read
reduction. The elapsed-time comparison for RAM eviction uses the mirrored
stock runs below.

With all three experiment flags enabled, the separate 24-token greedy check
matched the parent binary byte for byte for generated IDs, 74,560 route
bytes and 12,410,880 bytes of FP32 logits. It used one RTX 5070 Ti at 300 W,
three-row windows, frozen placement, seven GPU copies and 32 RAM slots per
layer. The number of expert loads on this short check rose from 4,191 to
4,195 despite identical model output.

## Stock decode with adaptive GPU promotion

The stock `basalt-bench` prose fixture uses DSpark drafting, seed 41 and the
normal promotion and eviction paths. Each arm starts a fresh engine. The
Windows filesystem cache persists between arms. Run the command below with
a fresh log directory and the indicated experiment flags. The chronological
order brackets each experimental condition with controls and reverses the
order in the second half.

```sh
bin/basalt-bench --model MODEL.basalt --gpu 0,1 --gpu-mode peer -t prose --seed 41 --spec 6 --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --draft-experts 32 --pool-workers 7 --kv fp16 --fixtures data/bench/deepseek41 --logs LOGDIR --exp route_trace=1,ssd_trace=1 -o json
```

The I/O-overlap condition adds `ssd_pipeline=1`. The RAM eviction condition
adds `ram_covered=1,ram_lfu=1`. The combined condition adds all three.

| Arm, in run order | Generated tokens | Windows | ms/window | Passes/s | File reads | Host wait ms/window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 1 | 1,200 | 935 | 154.55 | 6.47 | 37,596 | 83.98 |
| I/O overlap 1 | 1,200 | 922 | 150.57 | 6.64 | 37,527 | 79.13 |
| RAM eviction 1 | 1,200 | 950 | 141.88 | 7.05 | 34,501 | 73.83 |
| Combined 1 | 1,200 | 929 | 142.65 | 7.01 | 35,168 | 72.34 |
| Combined 2 | 1,200 | 995 | 134.48 | 7.44 | 34,924 | 67.72 |
| RAM eviction 2 | 1,200 | 965 | 143.62 | 6.96 | 35,310 | 75.74 |
| I/O overlap 2 | 1,200 | 1,006 | 136.57 | 7.32 | 36,294 | 71.77 |
| Control 2 | 1,200 | 1,012 | 144.33 | 6.93 | 38,125 | 79.15 |

Equal-weight mean times were 149.44 ms/window for control, 143.57 for
overlap, 142.75 for RAM eviction and 138.56 for both. The combined runs
averaged 7.28% less time per window. All generated 1,200 tokens, but the
seeded continuations diverged and needed different numbers of verifier
windows. The controls alone differed by 10.22 ms/window.

For each of these eight traces, replay exactly reproduced the observed
file-read IDs per layer using that run's actual eviction policy. Applying
both eviction rules to each trace in turn, with its routes held fixed,
showed a 6.16–6.57% reduction in logical bytes from duplicate-first
eviction with aged frequency.

The first 49 windows had identical inputs and ordered top-six routes in
all eight runs. Elapsed times below use the start of window 50 as their
endpoint. Eviction is intended to change which expert IDs require I/O.
Within each eviction policy those ordered submissions matched across runs.

| Identical-route prefix, mean of two runs | ms/window | Host wait ms/window | File reads | Logical GB | Whole-drive GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 258.69 | 145.62 | 3,229 | 32.60 | 28.54 |
| I/O overlap | 249.47 | 136.62 | 3,229 | 32.60 | 28.60 |
| RAM eviction | 253.09 | 142.35 | 3,170 | 31.99 | 27.99 |
| Combined | 246.40 | 133.02 | 3,170 | 31.99 | 27.93 |

The combined reduction was 4.75% on this common prefix. Control runs took
260.62 and 256.77 ms/window, and combined runs took 245.81 and 246.99.
Whole-drive GB interpolate the device's read-byte counter sampled about
every 0.5 seconds. The endpoint brackets for control and combined overlap,
so the small difference in physical bytes is unresolved on this prefix.

### Fixed prose with adaptive promotion

For a longer comparison on identical text, the first 513 generated token
IDs from an earlier normal prose run are preserved in the
[teacher fixture](../../data/bench/deepseek41/prose-teacher-513.ids).
A fresh engine in each arm verifies the same 256 two-row windows. GPU
promotion and RAM eviction operate throughout. Teacher forcing removes
the drafter and the 2,468 MiB main-card reserve preserves the measured
placement. Use the control command below, adding
`,ssd_pipeline=1,ram_covered=1,ram_lfu=1` to the experiment list for the
middle two runs and using a fresh log path each time.

```sh
bin/basalt --model MODEL.basalt --gpu 0,1 --gpu-mode peer --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --vram-reserve-mib 2468 --kv fp16 --pool-workers 7 --max-context 8192 --greedy --spec 2 --tokens 0,128803,21750,411,15795,377,270,89233,16,128804,128822 --spec-oracle data/bench/deepseek41/prose-teacher-513.ids --max-new 513 --diag-teacher --draft-log RUN.log --exp route_trace=1,ssd_trace=1
```

| 256 fixed prose windows | A1 control | B1 combined | B2 combined | A2 control |
| --- | ---: | ---: | ---: | ---: |
| ms/window | 241.96 | 219.73 | 218.99 | 242.00 |
| Exposed host wait, ms/window | 130.56 | 106.47 | 106.17 | 130.27 |
| Expert reads | 18,167 | 16,732 | 16,732 | 18,167 |
| Logical GB | 182.22 | 167.84 | 167.84 | 182.22 |
| Whole-drive GB over first 255 windows | 132.53 | 120.40 | 120.78 | 132.71 |

All four runs had identical input rows, full route files and emitted token
IDs. All reported 855 promotions including prompt processing. Mean time
fell from 241.98 to 219.36 ms/window (9.35%), or 4.13 to 4.56 passes/s.
RAM eviction avoided 1,435 demand reads and 14.38 GB per run. Host wait
fell from 130.42 to 106.32 ms/window. The two controls' whole-drive
endpoint brackets spanned 130.76–133.57 GB and the combined arms'
119.38–121.80 GB. The counter covers all reads on the pack's drive.
These timings describe this pack, memory placement, SSD and workload.
