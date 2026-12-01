# End reasons, scoring classes and rerun rules

A run must answer three separate questions: why it ended, whether the answer can be scored, and whether the process can be assigned a redundancy rate.

- The runner (`python -m runner run`) writes `run.json` (`schema_version=3`) and `evaluation.json` for each run,
  and the batch report `batch-*.json` has `schema_version=2`. For end reasons see
  [`runner/outcomes.py`](../runner/outcomes.py), and for scoring see [`runner/evaluate/__init__.py`](../runner/evaluate/__init__.py).
- The parallel launcher [`utils/run_parallel.py`](../utils/run_parallel.py) puts each attempt into one outcome class
  (`OUTCOMES`), which decides whether it counts in the results, is rerun automatically, or is left for a human to inspect.
- The official results are produced by [`utils/score_official.py`](../utils/score_official.py), which rescores and summarises only the counted runs;
  for the metric definitions see [metrics.md](metrics.md).

## 1. End reason `end_reason`

Take the first condition that holds, from top to bottom in the table below:

| `end_reason` | Condition |
| --- | --- |
| `submitted` / `budget` | The tool service reports that the run has ended (answer submitted / step budget used up) and no call is executing, and opencode has still not exited after 60 s, so the runner stops it |
| `timeout` | The task's time budget `max_minutes` was used up |
| `provider_error` | The structured errors contain `APIError` or `ProviderAuthError` |
| `harness_error` | opencode exited non-zero or the harness raised an exception, and there is no provider error above |
| `session_export_error` | The session `session.json` could not be exported |
| `submitted` / `budget` / `closed` | In all other cases, take the state reported when the tool service closed; `closed` means the model ended by itself without submitting |
| `stopped` | The tool service returned no end state |
| `infrastructure_error` | The runner raised an exception before scoring (initialisation, environment build, etc.): `status=error`, `error_stage` is recorded, and there is no `evaluation.json` |

When an exception is raised in the scoring stage, the original end reason is kept, with `status=error` and `error_stage=scoring` recorded, and there is likewise no `evaluation.json`.

Attempts in a batch report that have not yet ended are temporarily recorded as `in_progress`.

- `termination.structured_errors` keeps only the names and HTTP status codes of opencode's structured errors (names not in the known-name table are recorded as
  `UnrecognisedError`), and does not copy the provider's message body, response headers or keys. The raw `events.jsonl` and `stderr.log`
  stay in the run directory for local troubleshooting.
- `termination.server_finished` separately stores the end state of the tool service; `harness_exit`, `timed_out` and `session_export_error`
  are also recorded separately. The exit code alone cannot distinguish content filtering, rate limiting and model reasoning failure; the finer breakdown is done in the launcher's outcome classes (Section 3).

## 2. Archiving and scorability

When a run ends, the runner exports items one by one without affecting each other (if an earlier item fails, it still salvages the later ones), and `run.json.archive` records for each whether it succeeded:

- `run_closed`: the tool service stops accepting new calls and waits at most 30 s for calls in execution to finish their snapshots and logs; only a reply with
  `settled=true` counts as a successful close, otherwise `closure.close_error` records `in_flight_timeout` or `dispatch_failed`.
  This covers only the calls the tool service is handling, and does not prove that every background process started by the task itself has exited.
- `final_snapshot`, `final` (workspace), `snapshots` (per-step snapshots), `container_removed`, `session`, `steps`
  (the tool service's `steps.jsonl`).

A directory existing does not mean the export is complete. A failure of `run_closed`, `final_snapshot`, `final`, `snapshots` or `container_removed` is recorded in
`archive_errors`; when there are `archive_errors` or `steps` is missing, `infrastructure_error=true`, but this does not overwrite an existing end reason.
A missing session is not an infrastructure error and is shown by the `archive.session=false` and `session_export_error` fields.

| Archive state | Answer (`success` / `score`) | Redundancy rate |
| --- | --- | --- |
| All complete | Scored by the checker | Labelled by the evidence graph |
| Missing session, final snapshot or per-step snapshots | Scored if `final` and `run_closed` are complete (a custom checker also needs `steps`) | null; `efficiency.source` states whether the steps come from `session.json` or `steps.jsonl` |
| `final=false` or `run_closed=false` | null (not scored, which is not the same as judged wrong) | null |
| `steps=false` | Default field comparison is scored as usual; tasks with a custom `gold/checker.py` are not scored (the checker may read steps) | null |
| Initialisation failure (`infrastructure_error`) | There is no `evaluation.json` | — |

In addition, the redundancy rate is also null when the evidence graph is missing, labelling raised an error, a rule result is unknown, or there are 0 tool calls (no denominator). A comparable redundancy rate
is given only when both session and state are complete, because the tool-service log may miss calls that the harness rejected and that never reached the service. For the labelling rules see
[evidence_protocol.md](evidence_protocol.md).

- `evaluation.json.scoring_status`: `complete` (both answer and redundancy rate are available), `partial` (only the answer), `unavailable` (not even the answer).
- `run.json.status=complete` only means the answer has been scored; it does not guarantee a normal end or a usable redundancy rate; when the answer is not scored, `status=error`.
- When the session was not exported, `usage` is null and is not recorded as zero consumption.
- Offline rescoring: `python -B -m runner evaluate <run directory> [--out <file>] [--allow-changed]`. It requires the run directory to contain
  `final/`, `snapshots/`, `steps.jsonl` and `session.json`; it refuses when the task file hash (`task_hashes`) does not match the archive,
  unless `--allow-changed` is explicitly added; the result is written to `reevaluation.json` by default, and an existing file is not overwritten.

## 3. Launcher outcome classes

The directory of each launcher attempt is `<out>/<model>/<group__task>/a<k>/`, and the class is written, together with `counts` and `rerun`, to
`launcher.json` in that directory. For each "model × task", the last attempt is what counts.

Order of judgement (`classify_run`): not ended → `stale`; authentication or quota problem → blocking classes; runtime scoring failed → `scoring_error`;
**a run that has submitted an answer and been scored (`scoring_status=complete`) is always `complete`**, and later provider/harness errors or
environment flags are only written into `note`; the rest are judged in turn by provider error, infrastructure, environment, timeout, truncation. Environment flags take effect only when the run did not
answer correctly.

| Class | Criterion | Counted in results | Automatic rerun |
| --- | --- | --- | --- |
| `complete` | Ended normally: correct, wrong, not submitted, or step budget used up | Yes | No |
| `timeout` | Used up the task's time budget | Yes | No |
| `truncated_32k` | Not submitted, and the last reply has finish=length with output (reasoning included) ≥ 30000 tokens, or reports `MessageOutputLengthError` (opencode's per-reply limit is 32000) | Yes | No |
| `truncated_other` | Not submitted, and the last reply has finish=length but is below the above threshold (the provider's own limit) | Yes | No |
| `context_overflow` | `ContextOverflowError`, or 400/413 whose body is a context/length overflow | Yes | No |
| `model_stopped` | Not submitted, and stopped by content filtering (`ContentFilterError`), or opencode stopped the model because of a doom loop | Yes | No |
| `provider_retryable` | 408/409/425/429 (rate limiting), 5xx, gateway upstream 5xx, 400 whose body says the connection was interrupted, or `provider_error` without a status code | No | Yes; the model is paused for `--cooldown` (default 120 s) |
| `env_tool_timeout` | Not answered correctly, and a non-shell/python tool call was aborted by opencode (the session reports a timeout/abort or the call took ≥ 240 s; `[step N]` / `[错误码]` (error code) errors returned by the tool service itself do not count), or such a call in `steps.jsonl` took ≥ 290 s | Counted from the 2nd time on (with a flag) | Rerun only 1 time |
| `env_error` | Not answered correctly, and a tool returned an error with `blame=env` (`TOOL_FAILED`, `ENV_UNAVAILABLE`, `REPLAY_MISS`) | Counted from the 2nd time on (with a flag) | Rerun only 1 time |
| `infra_error` | `run.json` missing, `status=error`, `infrastructure_error=true`, or the end reason is `infrastructure_error` / `harness_error` / `session_export_error` | No | Yes |
| `launch_failed` | The attempt ended but no run directory was produced; when preparing the task image fails 2 times in a row, this launch also stops scheduling that task | No | Yes |
| `stale` | The runner or launcher exited midway (`run.json` stuck at initializing/running/evaluating) | No | Yes |
| `scoring_error` | The run itself is complete, only the runtime scoring failed or the redundancy rate is missing | No | No (left to offline scoring, see Section 4) |
| `auth_error` | `ProviderAuthError` or 401/403 | No | No; scheduling of the model stops |
| `quota_exhausted` | 429 whose body is about quota/overdue payment rather than rate limiting | No | No; scheduling of the model stops |
| `provider_bad_request` | Other 4xx | No | No, needs manual inspection (mostly configuration problems) |
| `replay_fail` | Only in reference-solution replay mode (`--mode reference`): environment acceptance did not pass | No | No |
| `running` | The corresponding process on this machine is still running | No | No |

`env_tool_timeout` / `env_error` belong to `ENV_CLASSES`: slow or failing tools are often a property of the task itself, so the 1st attempt is
rerun, and if it is still so on the 2nd (`ENV_RETRY_CAP=2`), it is counted as the model's result with a flag, and the pair does not disappear from the denominator.
`auth_error` / `quota_exhausted` belong to `BLOCKING`: the remaining pairs of that model are no longer started.

Rerun rules:

- Only classes with `rerun=true` schedule new attempts, and the total number of attempts per pair does not exceed `--max-attempts` (default 3). Attempts interrupted because the launcher stopped are not counted; the first time an orphan attempt is taken over it is not counted, and afterwards it is. A pair that reaches the limit and is still not counted stays not counted.
- A counted result is never rerun or replaced. For repeated measurements use a new `--out`; restarting with the same `--out` only fills in unfinished pairs.
- An attempt that has not ended after the task time budget + `--grace-minutes` (default 60) is forcibly terminated; if the runner did not finish writing `run.json`, it is classed as `stale`.
- `--only-failed` queues only pairs that already have an attempt and whose last attempt is not counted: rerunnable classes are queued once more even if they have reached the limit, final states such as `scoring_error` and
  `provider_bad_request` are also rerun, `BLOCKING` classes are not rerun; pairs that were never started are skipped.
- Blocking is based on the class of the last attempt on disk: when restarting with the same `--out` (without `--only-failed`), as long as the last attempt of some pair
  is still `auth_error` / `quota_exhausted`, that model is blocked again.

For how the launcher runs, see [running_parallel.md](running_parallel.md).

## 4. How the official scoring uses these classes

`utils/score_official.py` reads the batch with the same classification (`classify_attempt` and `effective`), and adds two rules:

- A `scoring_error` for which the runtime checker has already given a result is reclassified and counted: when the last reply has finish=length, nothing was submitted and there were 0 steps, it is recorded as
  `truncated_32k_nosteps`; the others are recorded as `labels_unavailable` (redundancy rate NA).
- The other `scoring_error` runs are rescored with this repository's runner, and once an answer result is obtained they are counted as `complete`.

All counted runs are rescored and relabelled with this repository's runner, and the rescoring result is authoritative. The accuracy denominator is all planned pairs of the suite,
and pairs not counted or missing are taken as 0 and listed in `coverage` (`counted` / `planned`, `not_counted` by class,
`missing_pairs`). The appendix lists the failure classes separately (`timeout`, `truncated_32k`, `truncated_32k_nosteps`, `truncated_other`,
`context_overflow`, `model_stopped`, `labels_unavailable`) and the number of counted runs with environment flags, `env_flagged_counted`.

## 5. Fixed rules and comparability

- The runner does not automatically rerun a whole task (`retry_policy.automatic_whole_task_retries=0`), and no end reason triggers an extra attempt;
  API retries inside the harness/provider fall within the original task time budget and are controlled by their implementation. Manual diagnostic reruns go into a separate batch and do not replace the main results.
- `python -m runner run --runs N` is N independent repetitions arranged in advance, not at most N retries after a failure. Before launch, the batch report already saves
  the task selection, budget, protocol and model; before each attempt starts, its run_id and running state are written first, so an interrupted attempt stays in the denominator.
- Batch report: `pass_rate=passed/attempted`, with unscored and infrastructure failures staying in the denominator; it also reports `planned`,
  `coverage=attempted/planned`, `pending`, `complete` and `passed_per_planned`. `errors` (answer scoring not completed),
  `infrastructure_errors`, `end_reasons` and `efficiency_available` can overlap. When a batch is interrupted, `pass_rate` alone
  has selection bias and must be read together with `planned` and `coverage`.
- `strata` aggregates by protocol version, name, network, the tool list actually allowed, and budget. The current protocol is version 4: `local-only`
  uses an internal bridge network, `online` can reach the internet, and neither provides `web_search` / `image_search`. When comparing models, the tasks, model configuration, task hash, harness, device and dependencies must also match.
- Each `run.json` records `checkpoint_image_id` (the immutable image ID actually used), `task_hashes`, and
  `tools_health_before` / `tools_health_after`: the tool-service source digest `source_sha256`, the instance identity
  `service_identity`, dependency versions, the model manifest, the network mode `net_mode`, the date of the ECB exchange-rate snapshot and the device state. They are observations of the shared service
  before and after, not device proof for each tool call; when the instance identity or source digest changes during a run, that run should be flagged separately in comparisons.
