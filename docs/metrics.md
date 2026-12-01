# Evaluation protocol and metrics

This document gives the TAE-Bench evaluation setup, the definitions of the headline metrics and the official scoring procedure. For how to run, see [running_parallel.md](running_parallel.md);
for run-outcome classification, see [run_outcomes.md](run_outcomes.md); for the step-labelling rules, see [evidence_protocol.md](evidence_protocol.md);
for the official results, see [../results/README.md](../results/README.md).

## Evaluation setup

- **harness**: opencode 1.18.31, a fixed version, with all built-in tools disabled; the model can call only TAE-Bench's MCP tools (tool names carry the `teb_` prefix).
  Protocol version 4; `web_search` / `image_search` are not provided ([`runner/policy.py`](../runner/policy.py),
  [`runner/harness/opencode.py`](../runner/harness/opencode.py)).
- **Model parameters**: the opencode override configuration that TAE-Bench writes for each run contains only the MCP tools, the agent and the system prompt; it sets no temperature, reasoning effort or similar parameters;
  the provider endpoint and parameters are determined by the runner's own opencode configuration. In the official evaluation all models run with the provider's default settings, no
  `reasoning_effort` is sent, and no model is adjusted individually.
- **One run per task**: each "model × task" counts as one run. A new attempt is opened only for environment, infrastructure and temporary provider failures, and old attempts are kept, not deleted.
- **Step budget**: `budget.max_steps` in `task.yaml`, counted over the calls that reach the tool service (including `teb_submit_answer`). Once it is used up, the tool service returns `BUDGET_EXCEEDED` to
  later calls and the run ends. In teb191, 128 tasks have 100 steps and the rest are between 40 and 600 steps.
- **Time budget**: `budget.max_minutes` (default 60), timed by the wall clock of the opencode process; when it is used up, opencode is terminated and the outcome is recorded as
  `timeout`. In teb191, 150 tasks have 60 minutes and the rest are between 20 and 480 minutes.
- Neither budget is written into the system prompt or the task prompt; the model learns of it only from the tool error when the steps run out. Once the answer has been submitted or the steps are used up, and no call is in progress,
  opencode ends by itself within a further 60 seconds, after which it is stopped.
- **Per-reply limit**: opencode allows at most 32000 output tokens per reply (reasoning included). A run that hits the limit without submitting an answer is recorded as a failure,
  and the report lists the truncation rate separately (see "Failures and truncation" below).

## Headline metrics

One row per model, four items:

| Metric | Definition | Scope |
|---|---|---|
| **Accuracy** | number of tasks the checker judges successful ÷ number of tasks in the suite | all tasks; timeouts, 32k truncation, context overflow and no submission all count as wrong and stay in the denominator |
| **Effective interaction rate (EIR)** | effective steps ÷ total steps (= 1 − redundancy rate) | only runs with a correct answer; one ratio per task, then the arithmetic mean over tasks |
| **Relative steps** | model steps ÷ reference-solution steps | only runs with a correct answer; geometric mean over tasks |
| **Total tokens** | new input + cache read + cache write + output + reasoning | summed over all counted runs (wrong ones included) |

The published results tables (README and `results/`) report accuracy, EIR, mean steps per task and mean tokens per task (averaged over all counted runs); relative steps and total tokens are also output by `utils/score_official.py`.

The results tables additionally list **Tools/turn** and **Size**. Tools/turn = the total number of tool calls of the same model on that suite ÷ the sum of conversation turns, including wrong runs; it is not a simple mean of per-task ratios and does not mean the tools were actually executed concurrently; the number of tool calls still follows the step definition below. The number of turns comes from `usage.turns` in the run record `run.json`, or from the per-task `turns` exported by the partner. The local scoring output keeps `turns` and `tools_per_turn` for each run. The published `summary.csv` keeps `mean_turns`, `tools_per_turn` computed from totals, and the turn coverage `turns_available`.

Size is the model's parameter count, not the context window, weight file size or token usage. An MoE is usually written as "total parameters / parameters activated per token" and a dense model only as total parameters; vendors may count vision encoders, external memory and auxiliary modules differently. DeepSeek-V4.1-Flash lists the backbone and Engram separately and distinguishes prefill / decode activation scales; a model for which no reliable disclosure was obtained or whose API model name cannot be confirmed to correspond is recorded as `unknown`. For the specific sources, verification records and notes, see [`results/model_sizes.csv`](../results/model_sizes.csv).

The results tables also list **Mean cost ($/task)**: for 25 models it is converted from OpenRouter's non-Batch base prices of 2026-11-17, and Doubao Pro/Lite are filled in with the official regular online-series prices of Volcengine queried on the same day. Mean cost = estimated total cost of the corresponding suite ÷ the number of tasks of that model, including wrong runs; when no matching price is available, `—` is shown. The cost summary covers the 27 models in the results tables; the price snapshot of 24 of them and the prices of the other three were queried in two passes on that day. The **estimated total cost of a suite** is in US dollars: the sum of the token costs of all runs of the same model counted in the results of that suite (wrong ones included), not a per-task mean. For each run it is computed from the five components of the raw record:

```text
cost = tok_input × input rate
     + tok_cache_read × cache-read rate
     + tok_cache_write × cache-write rate
     + tok_output × output rate
     + tok_reasoning × reasoning rate
```

The rates use the non-Batch base prices queried from the [OpenRouter model catalog API](https://openrouter.ai/api/v1/models) on 2026-11-17 (the exact UTC query time is in `checked_at_utc`). The raw pricing snapshots (two catalog queries on that day) and the alias verification records are saved in [`results/openrouter_catalog.json`](../results/openrouter_catalog.json). Per-model rates are in [`results/openrouter_prices.csv`](../results/openrouter_prices.csv). The formula unit is US dollars/token; cache read and write use the corresponding unit prices, falling back to the input price when none is listed; reasoning uses `internal_reasoning`, otherwise the output price. Currently every non-zero cache component has a dedicated rate, so the fallback was never actually triggered. The normalised output does not contain reasoning, so each of the five components is counted once.

**Doubao official prices and exchange rate**: [`results/official_prices.csv`](../results/official_prices.csv) holds the reproducible US-dollar conversion rates; the original RMB prices, versions, source hashes and exchange-rate evidence are in [`results/official_prices.json`](../results/official_prices.json). Volcengine regular online prices (RMB per million tokens): Pro input 6, non-audio cache hit 1.2, output 30; Lite input 0.8, non-audio cache hit 0.16, output 2.7. The original run versions Pro-260628 and Lite-260915 are kept and estimated at the current series prices. The Lite audio tasks receive transcribed text through the ASR tool and no native audio is passed to the model, so the non-audio input price is used. Output and reasoning are recorded separately and both counted once at the output price. Cache-write tokens are 0 for both models; the official 0.017 RMB per million tokens per hour is a cache storage fee that needs token-hours, which cannot be reconstructed from the current records, so it is not included. The US-dollar conversion uses the [latest available ECB reference rate](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml) of 2026-11-16: 1.1014 US dollars and 7.3425 RMB per euro, i.e. RMB cost × 1.1014 ÷ 7.3425.

Each run keeps the five token categories and `openrouter_estimated_token_cost_usd`; [`results/cost_estimates.csv`](../results/cost_estimates.csv) lists, for each suite, the five usage categories, the itemised costs and the total; in `summary.csv`, `openrouter_estimated_total_cost_usd` is the unrounded total, `openrouter_estimated_mean_cost_usd` is the per-task mean, and `cost_runs_available` is the number of runs with an estimate. `cost_estimates.csv` includes the 27 models in the results tables; [`results/cost_totals.csv`](../results/cost_totals.csv) records, for each suite, the coverage of priced / unpriced models, the known total and the list of unpriced models. The 27 displayed models on the full 191 tasks have 5157 runs in total, with an estimated total cost of $3,209.71, of which Doubao Pro is $139.75 and Lite is $24.02. `cost_price_source` marks the source as OpenRouter or Volcengine official, and `cost_price_source_url` gives the source address; the historical `openrouter_estimated_*` field names are kept, but the Doubao values come from official prices, not OpenRouter. Amounts are computed exactly in decimal and then summed. The recomputation command (provide a compatible local per-run token table as `results/runs.csv`; the utility does not run a model or checker):

```bash
python3 -I -B utils/estimate_token_costs.py --root .
```

This is a token-cost estimate computed from the recorded components and a uniform price snapshot, not a historical actual bill: per-request long-context thresholds, cache TTL, time-of-day or specific provider tiers are not reconstructed; extra image/tool request fees, reruns not counted, and service and deployment costs are excluded. The official undated alias of Qwen3.8-Max was verified to resolve to model 0902; OpenRouter prices for Doubao Seed-2.1-Pro/Lite still do not exist, so they were filled in with official prices with the pricing source explicitly recorded. Prices serve only as a cost reference and do not change the ranking of results.

The results tables contain, for each of the 27 models, the full 191 tasks, 5157 counted runs in total; the cognitive-demand grouping is 148 routine tasks and 43 strategy tasks, and the suite membership is fixed in `results/task_sets.json`. For runs provided by partners, the attempt with a clearly identified source is used. All tokens are summed over the five components input, cache read, cache write, output and reasoning; the native counting conventions of different providers still differ, so they serve only as a rough comparison, and unreported usage is not extrapolated.

- **Accuracy**: success is a boolean (1 point for success, 0 otherwise), with no partial credit; the sub-scores `checker_score` given by the checker
  serve only as a reference in the supplementary tables. The whole-suite summary of `utils/score_official.py` uses the number of tasks of the selected suite as the denominator (191 for teb191), "model × task" entries not yet counted are scored 0 and listed in the coverage; the published common-suite tables and group tables use their own explicitly listed suites and denominators.
- **Steps**: the number of tool calls initiated by the model, excluding `submit_answer`, based on the session record the model actually saw (`session.json`); a failed call also counts as a step.
- **Effective steps and redundancy**: each step is labelled by the task's evidence graph (`gold/evidence.yaml`) as one of `有效` (effective) / `冗余` (redundant) / `重复` (repeat) / `错误` (error), and redundancy rate =
  (redundant + repeat + error) ÷ total steps ([`runner/evaluate/__init__.py`](../runner/evaluate/__init__.py),
  [`runner/efficiency/match_steps.py`](../runner/efficiency/match_steps.py)). A run for which the evidence rules raise an error during judgement
  (`labels_unavailable`) is counted in accuracy, and its efficiency metrics are recorded as missing.
- **Reference-solution steps**: the number of calls other than `submit_answer` in the task's `gold/gold_calls.yaml`.
- **Why only correct runs**: a run that gives up early or answers at random has few steps and low redundancy, and must not count as "efficient".
- **Why average per task**: summing over steps would let a few tasks with hundreds of steps dominate the result.
- **Why relative steps**: tasks differ greatly in length and different models answer different tasks correctly, so raw step counts would make a model that completes more long tasks look like it uses "many steps";
  the geometric mean treats scaling up and down symmetrically and is not skewed by an individual runaway run.
- **Tokens do not enter the efficiency ranking**: the values come from the per-turn token statistics in the opencode session. Most of them are cache reads produced by resending the whole conversation at every step
  (opencode does no context compaction); providers differ in tokenisation and image accounting (the same small image can differ by about 10 times), and the convention for reasoning tokens is also inconsistent
  (some providers do not return them separately), so comparison across providers can only be rough.
- **Labelling error**: EIR depends on the evidence-graph annotation, and there are two kinds of error, judging a necessary step redundant (misjudgement) and judging a redundant step effective (over-crediting),
  and these depend on the model under test; for the task-selection threshold see [release.md](release.md).

## Failures and truncation

Apart from environment and provider failures, every run without a correct answer is the model's own result and counts in the results:

| Outcome class | Meaning |
|---|---|
| `truncated_32k` | the last reply hit the 32k output limit (output ≥ 30000 tokens or opencode reported over-long output) and nothing was submitted |
| `truncated_32k_nosteps` | the first reply already hit the 32k limit, ending with 0 steps |
| `truncated_other` | the last reply ended because of length but far below 32k (the provider's own limit), and nothing was submitted |
| `context_overflow` | the provider reported the context as too long |
| `timeout` | the time budget was used up |
| `model_stopped` | opencode judged an infinite loop and stopped the model, or content filtering |

The truncation rate is listed separately: the number of runs of `truncated_32k` and `truncated_32k_nosteps` (the "32k truncation" column in `summary.md`) divided by the number of tasks gives the truncation rate.
Environment failures (`env_tool_timeout`, `env_error`) are rerun once, and if they occur a second time they are counted with a mark; temporary provider failures (429 / 5xx / disconnection) are
rerun; authentication and quota problems block that model, and the configuration must be fixed first. For the complete classification and rerun rules, see [run_outcomes.md](run_outcomes.md).

## Supplementary tables

The supplementary part of `summary.json` includes: EIR over all counted runs; the mean checker score; the median and mean steps of correct runs and the median steps of all runs;
the five-way token breakdown and the median tokens per run; the failure breakdown (the classes in the table above); the number of runs whose runtime result differs from the official scoring; EIR and relative steps on the "common-correct subset", i.e. the tasks that all
models in the same batch answered correctly; and group statistics: long / short tasks (required steps < 6), reworked tasks, original / adapted, routine execution / strategy reasoning (cognitive-demand grouping, see [release.md](release.md#cognitive-demand-grouping)).

## Official scoring

The official results are generated by [`utils/score_official.py`](../utils/score_official.py):

```bash
.venv/bin/python -B utils/score_official.py results/<batch> --frozen <frozen release directory> --suite teb191 [--jobs 3] [--summary-only]
```

- `--frozen` points to the frozen release directory (containing `runner/` and `benchmark/`; the group fields part / length / kind / cognitive_demand are read from
  `docs/selection.csv` in that directory). Every counted run executes `python -m runner evaluate <run directory> --out <run directory>/official_frozen_eval.json` in that directory:
  runs whose task hash does not match this task package are rejected, the checker rescores, and the evidence graph relabels step by step. The official result is stored separately as `official_frozen_eval.json`
  and does not overwrite the runtime `evaluation.json`; existing ones are not recomputed; a scoring failure writes `official_frozen_eval.error.txt`.
- Runs of the same task are scored one by one by default (`--within` allows parallelism); the 4 tbs tasks (i.e. `checker_serial` in `utils/run_parallel_lanes.yaml`)
  are always strictly serial (see [known_issues.md](known_issues.md)).
  A single scoring that exceeds `--eval-timeout` (default 3600 seconds) is stopped and recorded as an error.
- `--summary-only` skips rescoring and only summarises from existing results. `--suite` defaults to `teb191`.

The output is in `results/<batch>/official/`:

| File | Content |
|---|---|
| `runs.jsonl` / `runs.csv` | one row per "model × task": outcome class, official and runtime scores, steps, counts of each label (jsonl only), EIR, relative steps, the five token items, turns, elapsed time, run directory |
| `summary.json` | each model's headline metrics, coverage, supplementary tables, groups |
| `summary.md` | the headline-metrics table and a summary of the supplementary tables |

All metrics can be recomputed from these local output files. In a locally generated batch, each attempt is recorded in `results/<batch>/<model>/<group__task>/a<k>/`: `launcher.json`,
`launcher.log` and the runner's run directory (`run.json` holds the budget, end reason, token usage and elapsed time; `session.json` is everything the model saw;
there are also `steps.jsonl`, the per-step snapshots `snapshots/`, the deliverables `final/`, and the runtime scoring `evaluation.json`).

The parameter size of Qwen4-Max is provisionally recorded as `unknown`; on 2026-11-17 the OpenRouter base price under the same name was obtained and the cost estimated from it. Gemini-3.8-Flash likewise uses the base price under the same name obtained that day.
