# Results

The 27 models in the paper each completed all 191 tasks, for a total of 5157 runs counted toward the results. For the results tables see the [home page](../README.md#results); for metric definitions see [`../docs/metrics.md`](../docs/metrics.md).

| Metric | Definition |
| --- | --- |
| Accuracy | Tasks solved correctly / number of tasks (each task is only right or wrong) |
| EIR | Among correctly answered runs, the mean proportion of tool calls that the evidence graph marks as effective (higher is better) |
| Steps | Mean number of tool calls per task (all runs) |
| Tokens | Mean token usage per task (input + cache read/write + output + reasoning; all runs) |

When accuracy is equal, the model with the higher EIR ranks first.

## Files

| File | Content |
| --- | --- |
| `summary.csv` | Per-model summary on `teb191` (191 tasks), `routine` (148 routine tasks), and `strategic` (43 strategic tasks) |
| `task_sets.json` | Members of the three task sets |
| `per_task.csv` | The result of every model on every task: 27 × 191 = 5157 rows |
| `model_sizes.csv` | Model parameter sizes and sources |
| `cost_estimates.csv`, `cost_totals.csv` | Token usage, itemized costs, and totals per task set |
| `openrouter_prices.csv`, `openrouter_catalog.json`, `official_prices.{csv,json}` | Price snapshots used for cost estimation (2026-11-17) |

The published tables contain aggregate results, per-task results and cost estimates. For locally collected data, provide a compatible per-run token table as `results/runs.csv` before running `python3 -I -B utils/estimate_token_costs.py --root .`. See the [metric definitions](../docs/metrics.md).

## Per-task results

`per_task.csv` has one row per model and task, for the 5157 runs counted toward the results; the per-model numbers of `summary.csv` (correct, accuracy, EIR, mean steps) follow from it.

| Column | Content |
| --- | --- |
| `model` | Model name, as in `summary.csv` |
| `task` | Task name, as in `task_sets.json` |
| `task_type` | `routine` or `strategic` (cognitive-demand grouping) |
| `domain`, `subdomain` | Task domain and subdomain, as in the domain figure of the paper; each task is counted once, by its primary requested judgment or deliverable |
| `solved` | 1 if the final answer is correct, otherwise 0 |
| `steps` | Number of tool calls initiated by the model, excluding `submit_answer` |
| `effective_rate` | Effective steps ÷ total steps of the run; empty for the two runs whose labels could not be computed and for runs without a tool call |

EIR in `summary.csv` is the mean `effective_rate` over the correctly answered runs of a model; see [`../docs/metrics.md`](../docs/metrics.md).

## Notes

- For tasks sensitive to machine load, scoring is done when the machine is idle, one run at a time.
- EIR is computed only over correctly answered runs; for a model with very few correct tasks, this number comes from only a few tasks and should not be compared. Two runs have no EIR because a labeling rule could not finish on them; they are excluded from the average (see [`../docs/known_issues.md`](../docs/known_issues.md)).
- A run in which a single reply hit the 32000-token limit without submitting is recorded as a failure; the number of truncations per model is in the `truncated_32k` column of `summary.csv`.
- For the criteria of the cognitive-demand grouping, see [`../docs/release.md`](../docs/release.md#cognitive-demand-grouping); per-task labels and rationales are in [`../docs/cognitive_demand.csv`](../docs/cognitive_demand.csv); the labels were assigned while the reviewers knew no model scores.
