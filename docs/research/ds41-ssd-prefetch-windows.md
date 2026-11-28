# Can a DS4.1 token predict an SSD expert read?

The engine knows the anchor token and any DSpark draft tokens before verifying
the window. DS4.1 computes its router scores from each layer's hidden state.
The question is whether the experts previously selected for the same token
predict a file read far enough ahead to fetch that expert into RAM.

On the Windows IQ2_XXS system, agreement across two earlier observations
identified 3.7–5.0% of decode file reads. Warming those ranges in the Windows
file cache produced no repeatable decode speedup. The policy is an opt-in
experiment on the research branch.

The [follow-up experiments](ds41-ssd-overlap.md) test stronger predictors,
RAM eviction, known future reads and computing the first expert while the
remaining reads are in flight.

## Pack and placement

`DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt` is 285,468,901,981 bytes.
Its `experts.layout` describes 40 layers of 384 experts, with six routes per
token. Expert blobs range from
7,649,280 to 12,072,960 bytes. The 156,881,387,520-byte routed section averages
10,213,632 bytes per expert (9.74 MiB). Gate/up and down weights are read together.

The Windows x64 machine has a Ryzen 7 7800X3D, 62.9 GiB RAM, a Samsung 970 EVO
Plus 1 TB NVMe and two RTX 5070 Ti 16 GB cards at 300 W each. Each layer
started with 35 expert homes on the peer, 53 in RAM and 296 in the file. The main card held seven
copies. This matches a placement previously observed on this machine. The RAM
tier held 20.2 GiB. The stock benchmarks used normal promotion and eviction.

## Measurement

Run each fixture in a fresh engine and use a fresh log directory. This command
uses the repository's DS4.1 conversation fixture. Substitute `prose` for
`conv` in both places for the Odyssey fixture.

```sh
bin/basalt-bench --model MODEL.basalt --gpu 0,1 --gpu-mode peer -t conv --seed 41 --spec 6 --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --draft-experts 32 --pool-workers 7 --kv fp16 --fixtures data/bench/deepseek41 --logs logs/conv --exp route_trace=1,ssd_trace=1 -o json
```

The trace records every target window in execution order, including the prompt's
last token and work on rejected drafts. For a given layer, a file submission is
one distinct expert blob that the engine requested for a RAM slot. Windows reads
the mapped pack through the filesystem cache. Logical bytes equal submissions
times the layer's blob size. Residual wait measures the host's blocking
`await_reads` call after it has joined the resident CPU work. It excludes later
CPU computation on the newly loaded experts. GPU and peer work can still
overlap that host wait, so eliminating it would save at most its duration.

## Decode demand and prediction

| Decode measurement | Conversation | Prose |
| --- | ---: | ---: |
| Generated tokens / verification windows | 914 / 552 | 1,200 / 976 |
| Distinct expert lookups | 197,154 | 272,321 |
| Expert blobs read into the RAM tier | 33,331 | 35,663 |
| Logical expert payload (decimal GB) | 332.77 | 357.20 |
| Exposed file wait / total decode time | 59.67 / 118.35 s | 74.45 / 140.50 s |
| Share of exposed wait in groups missing two or more experts | 80% | 64% |
| Median / p95 wait for a group with a file submission | 3.08 / 11.33 ms | 2.98 / 8.94 ms |
| ms per decode window / passes per second | 214.4 / 4.66 | 144.0 / 6.95 |

The ten single-token steps that read the prose prompt prefix trained the
predictor and are excluded from the scores and timings. They add 1,017
submissions, reconciling the count with the engine's final 36,680. The
conversation prefix used batched prefill. Its first traced input at position
27 produced the first generated token. The conversation's buffered draft log
ended mid-record after 459 window entries. The complete binary trace supplies
the 552-window denominator above. For the subsequent live comparison, the
engine flushed its draft log before reporting each completed request.

In the interval covered by the physical drive counter, conversation requested
295.90 GB of expert payload and the drive read 216.56–218.39 GB. For prose
the corresponding figures were 356.64 GB and 261.68–263.37 GB. The ranges
bracket the endpoints of 0.5 s samples on the volume's physical device. They
include other reads on that drive. Conversation coverage starts at window 38
(zero based) and both intervals end at the start of the final window.

At window start, each policy could propose one file-only expert per layer.
For a given input token, take its last observed top-six at that layer. The
agreement policy keeps experts that also appeared in the token's preceding
observation in a different window. Each current token row votes for its
eligible experts. Ties use the lowest summed rank, then the lowest expert ID.
For a token repeated within an earlier window, retain its last row.
Updates use completed windows only.

| Policy | Conversation matches / proposals | Demand covered | Extra logical bytes | Prose matches / proposals | Demand covered | Extra logical bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most recently routed file-only expert | 520 / 21,287 | 1.56% | 63.71% | 538 / 38,517 | 1.51% | 108.64% |
| Last occurrence of the same token | 2,186 / 5,814 | 6.56% | 11.14% | 2,911 / 7,591 | 8.16% | 13.35% |
| Agreement across two occurrences | 1,244 / 1,892 | 3.73% | 1.97% | 1,767 / 2,320 | 4.95% | 1.54% |

Replay assumes every match arrives on time and keeps the observed tier
placements fixed. The extra bytes are the sum of the unrequested candidates'
blob sizes divided by baseline demand bytes. Late matches, duplicated reads or
displaced OS cache pages can increase live costs. Of the agreement matches,
1,078 on conversation and 1,527 on prose had at least 4 ms of lead.

A separate unbuffered test read 180 distinct, layer-stratified experts from the
same pack. At one outstanding read, median submit-to-reap latency was 3.95 ms
(p95 7.34 ms). Median batch throughput at queue depths 1, 2 and 4 was 2.42,
2.52 and 2.55 GB/s, respectively. All 1.84 GB of payload matched independent
buffered reads. Three 20-expert batches at each depth used the same layer mix
and different offsets in rotating order. One depth-two batch reached 3.39 GB/s
during a concurrent build. Repeating the same nine batches after the build and
inference stopped gave medians of 2.62, 2.80 and 2.77 GB/s. Single-read latency
was 3.68 ms (p95 5.89 ms). Depth two captured the throughput gain in this
repeat, and the earlier 3.39 GB/s result did not recur.

## Live prefetch experiment

`--exp ssd_prefetch=1` enables the agreement policy for a single session with
file-backed experts and a cached demand reader. The window-start lookup excludes
experts held in main VRAM, peer VRAM or the RAM tier. One background worker
asks the OS to bring selected ranges of the mapped pack into the file cache.
It drops an unsent hint when its target layer starts lookup. Demand still uses
the normal reader to fill the engine's RAM slot and follows the same eviction
and compute-placement rules. The predictor retains up to 4,096 input token
histories and can run independently of tracing.

The shutdown counts distinguish proposals, hints claimed by the worker before
lookup, and claimed hints that matched a demand submission. Requested bytes
measure the hinted address ranges. The OS decides how many bytes to fetch
from the SSD and when they arrive.

Four fresh processes ran the stock prose fixture in ABBA order with the
placement and seed above, the `.ssd` trace on in both arms, and normal VRAM
promotion. The Windows filesystem cache persisted between processes.

| Run | Tokens | Decode windows | ms/window | Passes/s | Host file wait (ms/window) | Started hints matching demand |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1, off | 1,200 | 983 | 143.96 | 6.95 | 76.10 | — |
| B1, on | 1,090 | 894 | 150.69 | 6.64 | 79.58 | 1,669 / 2,231 |
| B2, on | 1,200 | 1,020 | 136.33 | 7.34 | 71.41 | 1,714 / 2,216 |
| A2, off | 1,200 | 1,000 | 144.56 | 6.92 | 76.61 | — |

Equal-weight run means were 144.26 ms/window off and 143.51 on. The 0.52%
difference was smaller than the spread between enabled runs. Despite the
fixed seed, the outputs diverged after 90 shared token IDs. The first 49
verification windows had identical input rows and identical ordered demand
for 32.60 GB of expert blobs in all four runs. On that common prefix, elapsed
time averaged 261.26 ms/window off and 261.43 on. Host file wait averaged
145.30 and 145.31 ms/window, respectively. Over the intervals covered in all
four runs (excluding the first 16 and the last decode window per run), the
whole drive read an average 0.729 bytes per logical expert byte off and
0.737 on.

### Fixed input

To compare identical work for longer than the common prefix, take the first
257 IDs on line two of `data/bench/deepseek41/prefill.ids` as `teacher.ids`.
Line one supplies the four prompt IDs. Run fresh processes in the same ABBA
order, appending `,ssd_prefetch=1` to `--exp` for the B runs and using a fresh
log path each time.

```sh
bin/basalt --model MODEL.basalt --gpu 0,1 --gpu-mode peer --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --vram-reserve-mib 2468 --kv fp16 --pool-workers 7 --max-context 8192 --greedy --spec 2 --tokens 5265,201,28318,1137 --spec-oracle teacher.ids --max-new 257 --diag-teacher --diag-tier-frozen --draft-log fixed-A1.log --exp route_trace=1,ssd_trace=1
```

Teacher forcing fixes the two-row verifier inputs and removes DSpark drafting
from this measurement. The main card reserve offsets the freed drafter memory.
Freezing GPU promotion keeps expert compute placement fixed while the RAM tier
continues to evict and load on demand.

All four runs verified the same 128 pairs, emitted the same 257 token IDs and
submitted the same 10,121 expert blobs (102.71 GB) in the same order during
verification. The full route files had identical SHA-256 hashes. Each B run
started 128 hints covering 1.23 GB, of which 78 hints matched subsequent
demand. This shorter fixture offered fewer repeated tokens and covered 0.77%
of submitted reads.

| Fixed verification | A1 off | B1 on | B2 on | A2 off |
| --- | ---: | ---: | ---: | ---: |
| ms/window | 316.01 | 317.45 | 317.27 | 315.52 |

Mean verification time increased from 315.77 to 317.36 ms/window (+0.51%),
or 3.167 to 3.151 passes/s. Exposed read wait fell from 98.51 to 97.90
ms/window. The 0.61 ms reduction in host wait yielded no end-to-end gain.

### Greedy identity

With fixed expert placement and promotion frozen, the parent engine and the
experimental build emitted identical 24 greedy tokens on the prose prompt.
All 12,410,880 bytes of saved FP32 logits and all 74,560 bytes of routes matched
byte for byte (one RTX 5070 Ti, 300 W, three-row verification, 32 RAM slots
and seven GPU slots per layer). The live policy started all 41 proposed hints
and matched 29 demands, exactly reproducing replay on that sequence.

## Trace format

With `--exp ssd_trace=1 --draft-log FILE`, a single session writes `FILE.ssd`.
Fields are consecutive little-endian integers. The header is the eight bytes
`BSSD0002`, then two u32 counts (layers and experts per layer).

| Record | Fields in file order |
| --- | --- |
| Window | i64 position, i32 row count T, u64 start time in steady-clock ns, T i32 input token IDs, then one file-only mask per layer |
| Layer, repeated in order | i32 layer, u32 submitted count, u64 lookup entry time in the same clock, u64 residual wait in ns, file-only mask after pending copies land, submitted i32 expert IDs |

Each mask contains ceil(experts / 8) bytes. Bit `e % 8` in byte `e / 8` marks
expert `e`. The window snapshot reads published placement before any target
layer executes. Enabling `route_trace=1` alongside this writes the actual top-k
IDs to the existing `.routes` format. Pair records in file order because
rejected drafts can revisit positions.
