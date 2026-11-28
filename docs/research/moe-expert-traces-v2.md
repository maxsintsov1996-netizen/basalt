# MoE expert-activation traces (DeepSeek-V4.1), v2 dataset

Research log. Goal of the dataset: train and evaluate predictors of future
expert activations (MTP drafter lookahead and small models on historical
activations, and their combination) for a predictive NVMe→RAM expert tier.
The dataset supersedes the earlier 3-trace set with a broader workload mix
and a one-command collection harness.

## Instrumentation

Branch `research/moe-expert-traces-v2` carries the diagnostics commit
(diagnostics only, off by default, fast path unchanged):

- `--exp route_trace=1` + `--draft-log FILE` → `FILE.routes`: per MoE call
  `(pos:int64, layer:int32, T:int32, K:int32, ids:int32[T*K])`. Both decode
  paths are traced: `routed_shared_window` (T>1 verify windows) and the T=1
  `routed_run` (single-token windows, i.e. rejection tails).
- `--exp dspark_trace=1` → `FILE.states`: per draft block
  `(pos:int64, n:int32, dim:int32, used:int32, tokens[n], conf[n],
  hidden[n*dim] fp32, routes[3*n*used])` — the drafter's post-norm hidden
  states and per-stage router picks, known before the verify window runs
  (genuinely causal predictor features).

`pos` is the window's first position; a record covers positions pos..pos+T-1.

## Collection harness

`tools/research/collect_traces.py` (with `gen_prompts.py` to build the
prompt set and `validate_traces.py` to check integrity) runs one greedy
chat completion per fresh `basalt serve` and writes:

- `traces/<name>.routes`, `traces/<name>.states` — the binary formats above
- `responses/<name>.json` — prompt plus full response (usage and timings)
- `logs/<name>.server.log` — engine log of the run

One prompt per server because trace positions restart per request.

## Dataset

25 prompts, greedy (temperature 0), 256–320 max tokens, peer GPU mode,
context 8192 (the two long-context prompts prefill ~2.5k and ~3.2k tokens
before answering). Domains: code (5), creative (3), math/logic (3), QA (3),
translation (2), summarization/extraction (2), long context (2),
dialogue (2), reasoning (2), formatting (1).

All 25 traces pass validation (`validate_traces.py`): every window has all
40 MoE layers, expert ids within [0,384), drafter confidences within
[0,1], hidden states finite, no truncated records. Sizes: ~4–8k route
records and ~36–213 draft blocks per prompt, 162 MiB total.

Per-prompt signal (route windows / drafter blocks, mean window length T,
share of T=1 single-token windows, mean drafter confidence):

| name             | windows | blocks | mean T | T=1 | conf  |
|------------------|--------:|-------:|-------:|----:|------:|
| py_algo          |     128 |    124 |   2.80 |  3% | 0.787 |
| cpp_queue        |     133 |    129 |   2.55 |  8% | 0.734 |
| js_debounce      |     122 |    118 |   2.59 |  4% | 0.757 |
| sql_opt          |     130 |    126 |   2.23 |  5% | 0.653 |
| py_debug         |     123 |    119 |   2.51 |  3% | 0.748 |
| story_lighthouse |     217 |    213 |   1.60 | 58% | 0.520 |
| poem_autumn      |     138 |    134 |   2.14 | 33% | 0.542 |
| essay_remote     |     195 |    191 |   1.72 | 43% | 0.473 |
| math_prob        |     166 |    162 |   2.31 |  8% | 0.702 |
| math_geom        |     144 |    140 |   2.35 |  6% | 0.704 |
| logic_knights    |     141 |    137 |   2.25 |  3% | 0.713 |
| qa_dns           |     141 |    137 |   2.06 | 12% | 0.648 |
| qa_photo         |     149 |    145 |   2.06 |  6% | 0.716 |
| qa_btree         |     147 |    143 |   2.07 | 26% | 0.570 |
| tr_en_ru         |     113 |    109 |   2.78 |  9% | 0.662 |
| tr_ru_en         |      93 |     89 |   2.43 |  5% | 0.809 |
| summarize        |     123 |    119 |   2.02 |  6% | 0.622 |
| extract_json     |      37 |     36 |   3.03 |  3% | 0.716 |
| longctx_bug      |     108 |    104 |   2.13 |  4% | 0.748 |
| longctx_doc      |      93 |     89 |   2.24 |  5% | 0.699 |
| dialogue         |     171 |    167 |   1.80 | 33% | 0.569 |
| roleplay         |     109 |    107 |   2.26 |  3% | 0.620 |
| cot_physics      |     142 |    138 |   2.61 |  4% | 0.754 |
| plan_trip        |     189 |    185 |   1.77 | 34% | 0.604 |
| json_recipe      |     120 |    116 |   2.82 |  6% | 0.749 |

## First observations

- Domain contrast is large and shows up in both signals: creative,
  dialogue and planning prompts have low drafter confidence (0.47–0.60)
  and many T=1 rejection windows (33–58%), while code and math sit at
  0.65–0.81 confidence with 3–9% T=1. A predictor of expert activations
  gets harder exactly where the drafter is weak — the regime a prefetcher
  would most need to cover, and where the `states` conf flags it.
- Drafter confidence varies within a prompt as much as across prompts,
  so a per-window threshold on conf is a natural gate for trusting the
  drafter's route picks.
- T=1 windows are common in low-confidence domains, so traces that skip
  the T=1 decode path miss exactly the cold-expert cases; both decode
  paths are traced here.

## Next steps

- Fit the small activation-prediction models (and the MTP-lookahead
  baselines) against these traces; join `states` blocks to subsequent
  `routes` windows by position to score causal predictors.
- Extend the set if a domain shows predictor behaviour that differs from
  the pooled fit.
