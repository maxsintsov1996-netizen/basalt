# DS4.1 expert reads on a Windows NVMe system

The repaired reader retained the proposed branch's speed on fixed prose. Both took slightly longer than the parent on this SSD. The original measurements used a PCIe Gen5 drive and reported gains of 3.9% and 4.6% in tokens/s on six prompts. The drives, expert blob sizes and workloads differ between the two studies. [Original measurements, E9–E11](https://github.com/maxsintsov1996-netizen/basalt/blob/db1e68ba36bc4ab8e02e2e4eab5f6bd68df8bda7/docs/research/predictor-results-v2.md#e9--why-the-effective-nvme-rate-is-28-gbs-on-a-13-gbs-disk)

## Controlled decode

Each of six consecutive blocks ran the parent, the proposed direct-to-slot reader, and the repaired direct-to-slot reader. Each of their six possible orders was used once. Each process verified 128 two-row windows. All 18 produced identical output, with 124 of 128 drafts accepted and nine picks differing from the teacher. Each made 53,335 expert lookups, read 11,665 experts including the prompt, promoted 472 and dropped two.

| Build | Mean ms/window | Mean passes/s | Per-block ms/window, in block order |
| --- | ---: | ---: | --- |
| Parent | 282.83 | 3.536 | 282.50, 282.80, 284.64, 282.11, 282.60, 282.31 |
| Proposed, direct-to-slot at depth 32 | 285.88 | 3.498 | 284.89, 285.33, 286.93, 284.68, 287.82, 285.60 |
| Repaired, direct-to-slot at depth 32 | 285.30 | 3.505 | 284.12, 287.87, 284.81, 284.22, 284.65, 286.13 |

The proposed reader took **1.08% more time** than the parent (95% paired interval +0.66% to +1.50%). The repaired reader took **0.88% more time** than the parent (+0.23% to +1.52%) and **0.20% less time** than the proposed reader (−0.93% to +0.53% change in time). Intervals use the six per-block percentage changes and a Student t interval with five degrees of freedom. They measure repeatability on this prompt and machine. During decode, the model drive recorded 80.94–81.92 GB of physical reads per run. The drive-wide counters were sampled at the end of batched prefill and the end of decode, at 0.1 s resolution.

### Queue depth and staging

A separate scan ran the six builds or settings below in forward and reverse order. The two diagnostic binaries changed one condition at a time in the proposed reader. They used the same compiler, pack and workload.

| Build or setting | Depth | Mean ms/window | Individual runs |
| --- | ---: | ---: | --- |
| Parent | 16 | 287.46 | 293.41, 281.50 |
| Proposed, staged | 16 | 283.64 | 284.10, 283.17 |
| Proposed, staged | 32 | 290.92 | 297.08, 284.75 |
| Proposed, aligned direct-to-slot | 16 | 288.96 | 293.42, 284.50 |
| Proposed, aligned direct-to-slot | 32 | 290.09 | 292.54, 287.63 |
| Proposed, batch overlap enabled | 32 | 289.07 | 290.32, 287.82 |

All six settings were faster on the reverse pass. The 11.91 ms difference between the two parent runs exceeded the mean differences between the switches. The attribution scan supports no independent end-to-end speedup for either a deeper queue or copy avoidance on this workload.

A separate instrumented run of the proposed overlap path counted 57.86 GB landing directly (57,234 pieces) and 59.83 GB staged (61,432 pieces), including prefill. **49.16%** of requested bytes qualified for the fast path. The peak was **one outstanding batch**. DS4.1 waits for the missing experts before consuming the layer, so enabling a four-batch queue added no inter-layer concurrency in this run. With the repairs, a separate staged/overlap/overlap/staged comparison averaged 285.40 and 287.34 ms/window respectively.

### File reader in isolation

Each host-only pass read 92 real expert blobs in 40 layer batches, totaling 925.01 MB. Destinations reproduced the RAM slots' 4 KiB alignment offsets. The timer covered submission and wait. An independent read verified every byte and checked buffer guards after timing. Each setting ran twice in opposite ordering. First-touch panels had disjoint experts with matched sizes and alignment. Warm runs all reused the same panel. Rates use decimal GB.

| Reader | First-touch logical GB/s | Physical GB per logical GB | Warm logical GB/s |
| --- | ---: | ---: | ---: |
| Parent | 3.76 | 0.802 | 14.94 |
| Proposed, staged 16 | 3.78 | 0.797 | 14.82 |
| Proposed, staged 32 | 3.98 | 0.710 | 14.13 |
| Proposed, aligned direct 16 | 3.92 | 0.762 | 12.60 |
| Proposed, aligned direct 32 | 3.76 | 0.791 | 13.79 |
| Repaired, aligned direct 32 | 3.69 | 0.802 | 14.65 |

The first-touch rate includes cache hits. For example, the staged-32 panels read the fewest physical bytes per logical GB. The physical drive recorded less than 0.04% of logical bytes on every warm run. The warm throughput figures describe filling host buffers from the Windows cache.

One additional prototype allowed exact unaligned reads straight into RAM on explicitly buffered handles. It preserved the alignment checks on unbuffered handles. A separate byte-checked ABBA on identical warm data raised throughput from 14.47 to 15.66 GB/s (+8.2%) with zero physical reads. On disjoint first-touch panels, logical throughput was 3.92 vs 3.83 GB/s and physical throughput was 2.95 vs 2.97 GB/s. A full-engine ABBA on the fixed workload measured 287.22, 285.34, 285.47 and 287.68 ms/window. The prototype used 0.71% less verifier time on average. These two runs per arm show a small benefit on one prompt. The published reader keeps the alignment contract tested in the six-block comparison.

## Standard prose generation

Four fresh `basalt-bench` processes ran in parent, repaired, repaired, parent order. Each used the standard sampled prose fixture, seed 41, speculative width up to six and a 1,200-token limit. All four reached the limit.

| Run | Expert reads | Completed windows | Decode ms/window | Passes/s | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent 1 | 37,702 | 981 | 144.87 | 6.903 | 8.444 |
| Repaired 1 | 37,684 | 997 | 143.12 | 6.987 | 8.410 |
| Repaired 2 | 36,724 | 974 | 142.14 | 7.035 | 8.668 |
| Parent 2 | 37,233 | 971 | 145.25 | 6.885 | 8.508 |

The repaired reader averaged **142.63 vs 145.06 ms/window** (1.68% less time) and **8.54 vs 8.48 tokens/s** (0.74% higher). The adaptive drafter accepted different numbers of tokens and the engine made different numbers of expert reads even within the same build. Two runs per build support a descriptive result for this fixture. The fixed-input comparison above isolates the read path more closely.

The original benchmark lost the tail of the draft log on the last two runs. It counted 879 of 974 and 878 of 971 windows and reported 157.50 and 160.63 ms/window respectively. For these four length-limited requests, the number generated minus the number of accepted drafts agreed exactly with the engine's completed drafter blocks plus one. The table divides reported decode time by that cross-checked count. Per-width statistics from the truncated logs were discarded.

One follow-up on the final benchmark and engine verified that all 995 reported windows had complete log rows. It took 147.80 ms/window (6.766 passes/s, 8.160 tokens/s) and read 38,754 experts. That exceeds both the timing and the read volume of the four earlier runs and illustrates the variability of sampled generation. Timing this single follow-up served to validate the reporting repair. It is outside the balanced comparison.

## Workload

The comparison uses `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt` (285,468,901,981 bytes) on Windows x64, with a Ryzen 7 7800X3D, 62.9 GiB RAM, a Samsung 970 EVO Plus 1 TB and two RTX 5070 Ti cards at **300 W each**. The driver was 621.24. Each of the 40 layers had 35 peer homes, 53 RAM homes, 296 file homes and seven additional main-GPU copies. Windows uses cached asynchronous file reads for this mapped pack. Each measurement started a fresh engine process and retained the system file cache between runs.

The three builds were the parent (`d8198520`), the proposed optimization (`14e6c419`) and the repaired reader (`b122ea1c`). Both experiments are opt-in. Direct-to-slot reads skip a staging copy when the file offset, length and RAM destination meet the 4 KiB alignment contract. The same switch raises the maximum number of outstanding 1 MiB pieces from 16 to 32. The overlap experiment also permits multiple submitted batches.

## Reproducing the workloads

Use the checked-in 11-token `data/bench/deepseek41/prose.ids` prompt. For the controlled run, take the first 257 comma-separated IDs of the [fixed prose continuation](https://github.com/maxsintsov1996-netizen/basalt/blob/88f2cb2e7c2d230e5e3279373ab6412c8e8b5d2b/data/bench/deepseek41/prose-teacher-513.ids) and save them as `prose-257.ids`. Pass the prompt as a comma-separated string. The continuation fixes the route history while the engine still computes and emits its own picks. Tier promotion is active during timing.

```text
basalt --model PACK --gpu 0,1 --gpu-mode peer --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --pool-workers 7 --kv fp16 --vram-reserve-mib 2468 --max-context 8192 --greedy --spec 2 --tokens PROMPT_IDS --spec-oracle prose-257.ids --max-new 257 --diag-teacher

basalt-bench --engine ENGINE --model PACK --gpu 0,1 --gpu-mode peer --expert-cache 280 --diag-tier-ram 53 --peer-reserve-mib 1024 --pool-workers 7 --kv fp16 -t prose --seed 41 --spec 6 --draft-experts 32 --fixtures data/bench/deepseek41 --logs RUN_DIR -o json
```

Append `--exp io_direct_slot=1` or `--exp io_overlap=1` when testing that experiment on a build that implements it. The controlled run reports verifier time per two-row window. The standard prose benchmark includes the drafter and the serving loop.

## Correctness checks

The reader now publishes completion and errors under the same lock. An empty batch completes, a failed group reports its error once, and the caller can submit another group immediately. Four reusable batch slots bound both queued and active work. The RAM tier keeps pending slot assignments separate from resident experts. A duplicate joins an existing read, a successful wait publishes the new resident, and a failed wait returns the reserved slots for reuse.

The Windows `file_reads_test` covers both experiment gates and the default, guarded aligned and unaligned buffers, more submissions than queue slots, empty batches, short reads and recovery. `expert_tier_test` exercises pending-slot visibility, duplicate lookups, slot pressure and recovery after an actual EOF with both overlap settings. Both tests passed. A separate stress test alternated a known out-of-range read with a valid read 100,000 times on each of the asynchronous and fallback paths. The repaired reader reported every failure and every subsequent success correctly.

For the greedy check, freeze the expert tiers with `--diag-tier-frozen`, use `--spec 3 --draft-experts 32 --max-new 24 --diag-logits FILE`, and omit the oracle and teacher options. The parent, proposed direct reader, repaired direct reader and repaired overlap reader produced the same 24 tokens. All 3,102,720 corresponding FP32 logits matched bit for bit. Each row was finite and its argmax equaled the emitted ID. The SHA-256 of these 24 rows was `c66de1b8bd5aa9b335c437b6e4d029b7a1b3ade244a188ef28622619b5e63e45`.

The last speculative window computed two extra rows beyond the output limit. The parent dump lost the last 2,048 bytes of the unused tail. The final CLI closes the diagnostic file before model teardown and checks for write errors. Its full 13,445,120-byte dump matched the proposed reader's complete dump, including the unused rows (SHA-256 `6cc2a290e9fe01daa4a45d37ce09d1fa5e031446f462645a9d0ee02ef33ab51f`).

The benchmark now reads the completed-window count from the engine's `DONE` reply and the server flushes the optional draft log at request completion, outside the decode timer. The Windows `engine_session_test` passed. Eight additional mock-engine CLI cases checked complete, missing and truncated logs, exact zero windows, legacy engine replies and `--no-windows`. On a truncated log the benchmark retained the exact aggregate timing and omitted the per-width breakdown.
