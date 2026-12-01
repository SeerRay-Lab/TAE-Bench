# Parallel evaluation and official scoring

This document covers two things: how to run the `teb191` suite (191 tasks) in parallel on one or more machines with [`utils/run_parallel.py`](../utils/run_parallel.py), and how to obtain the official results with [`utils/score_official.py`](../utils/score_official.py). For environment installation and single-task runs, see [quickstart.md](quickstart.md) and [environment.md](environment.md). All commands below are run from the repository root.

## 1. Planning concurrency

**Concurrency must be set according to the actual CPU quota, not `nproc`.** Task containers, verifier containers and tool-service replicas are all started by the same dockerd, and in a pod or restricted container they share a single CPU quota. When the quota is insufficient, single-threaded steps become several times slower, showing up as tool-call timeouts, calculator timeouts and a slower `/health`.

**Tool-service replicas.** Within each tool-service process, PDF parsing (pdfium), LibreOffice conversion, OCR and Whisper ASR all run serially, so the number of replicas is the parallelism of these tool types. The number of replicas and threads is set in `.env` and read by [`docker-compose.yml`](../docker-compose.yml):

| Variable | compose default | Effect |
|---|---|---|
| `TEB_TOOLS_REPLICAS` | 1 | Number of tool-service replicas |
| `TEB_TOOLS_PORT` / `TEB_TOOLS_PORT_LAST` | 8765 / same as `TEB_TOOLS_PORT` | Host port range; must satisfy `TEB_TOOLS_PORT_LAST ≥ TEB_TOOLS_PORT + number of replicas − 1` |
| `TEB_TOOL_THREADS` | 64 | Number of worker threads per replica that dispatch tool calls |
| `TEB_TOOLS_CPU_THREADS` | 8 | Number of torch / OpenBLAS / MKL threads of each replica itself |
| `TEB_OCR_THREADS` | 0 (threads according to the host core count) | Number of threads of the OCR engine (onnxruntime) |
| `TEB_CALC_WORKERS` | 2 | Number of worker processes of the calculator |

```bash
docker compose up -d teb-tools
# When running a single task by hand, use this command to find the port of a replica (ports change after a replica is rebuilt)
docker compose port --index 1 teb-tools 8080
```

Do not add replicas ad hoc with `docker compose up --scale`. When the runner finds that its tool address is unreachable, it runs `docker compose up -d teb-tools`, which pulls the replica count back to the configured value, and runs in progress on the removed replicas are interrupted.

**Thread limit.** The execution service in a task container sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` according to the container's CPU quota (`--cpus`). If the image has already set a value, the smaller of the two is taken (see [`services/exec_docker/exec_server.py`](../services/exec_docker/exec_server.py)). The calculator has a 5 s limit that covers only the evaluation itself; time spent queueing for a process and process warm-up is not counted. The process pool is warmed up in advance; if the pool is reset by another run, the calculation is automatically redone once.

**Reference setting (machine with a CPU quota of 20):** run 4 tool-service replicas, each with `TEB_TOOLS_CPU_THREADS=4`, `TEB_OCR_THREADS=4`, `TEB_CALC_WORKERS=4`, `TEB_TOOL_THREADS=128`. Use 16 concurrent runs when replaying reference solutions. Model runs spend most of their time waiting for the API, so you can start from `--jobs 24`, then check whether `launcher_events.jsonl` contains `replica_slow` and whether the results contain `env_*` classes, and adjust accordingly.

## 2. Launcher configuration

The configuration is a YAML file; start from the template with `cp utils/run_parallel.example.yaml my_eval.yaml` (the [template](../utils/run_parallel.example.yaml) lists only one model), for example:

```yaml
suite: teb191                               # can also be overridden with --suite
lanes_file: utils/run_parallel_lanes.yaml   # searched in the config file's directory, the repository root and utils/, in that order
tools: auto                                 # or give a URL list: [http://127.0.0.1:8765, http://127.0.0.1:8766]
models:
  - {model: myprovider/my-model, concurrency: 4}
  - {model: other/model-b, concurrency: 8, priority: 1}
```

- `model` is the opencode `--model` value (`provider/model-id`), which must first be configured in `~/.config/opencode/opencode.json`. The launcher passes its own environment variables unchanged to every runner.
- `concurrency`: the upper limit of simultaneous runs of this model on this machine; the rate limits differ between providers' endpoints. `priority`: when slots on this machine are scarce, models with higher priority start first; the default is 0. `global_concurrency`: takes effect only under `--pool`, and is the combined limit over all machines.
- `tools: auto`: finds all `teb-tools` replicas under this repository's compose project (`COMPOSE_PROJECT_NAME`, default `teb`); if none is found, `TEB_TOOLS_URL` is used. If no replica is healthy, the launcher exits immediately.

**Lanes.** Lanes are defined in the `teb191` section of [`utils/run_parallel_lanes.yaml`](../utils/run_parallel_lanes.yaml), and the launcher selects the section by `suite`. A `lanes:` of the same name written in the config file itself takes precedence.

| Lane | Tasks | Limit |
|---|---|---|
| `asr` | `adapted/toolathlon_arrange_workspace` and 6 original audio tasks (`expense_audit_v1`, `original/orig_button_contrast_overlay`, `orig_paint_white_balance`, `orig_owners_vote_pie`, `orig_cpr_pause_rate`, `orig_radar_storm_claim`) | `per_replica: 1`: each replica runs only 1 of them at a time. Whisper runs on the CPU and each replica has only one lock, so running several audio tasks at the same time would queue and slow everything down |
| `heavy` | 40 heavy-computation tasks: the reference steps involve a large amount of numerical computation, or the verifier requires more than 2 CPUs, more than 4 GB of memory or more than 900 s | `capacity: 16`: at most 16 of them run at the same time on this machine |
| `checker_serial` | the 4 tasks of `checker_serial` (see Section 4) | the verifier's `docker run` is serialised across the whole machine |

## 3. Running and resuming

```bash
# Preview: only list the attempts to be run; start no runs and call no docker
.venv/bin/python -B utils/run_parallel.py --config my_eval.yaml --out results/<batch name> --dry-run
# Official run
.venv/bin/python -B utils/run_parallel.py --config my_eval.yaml --out results/<batch name> --jobs 24
# Run only some models or tasks (comma-separated; models must be in the config, tasks must be in the suite)
.venv/bin/python -B utils/run_parallel.py --config my_eval.yaml --out results/<batch name> \
    --models myprovider/my-model --tasks adapted/finch_five_year,expense_audit_v1
```

Output directory:

```
results/<batch name>/
  launcher_events.jsonl          launcher events (start / end / requeue / replica_slow / orphan …)
  launcher_status.json           updated every 30 s: running / pending / per-outcome-class counts for each model
  <model slug>/<group__task>/a<k>/
    launcher.json                start and end time, replica, exit code, outcome classification
    launcher.log                 runner output
    <run_id>/                    run directory written by the runner (run.json, session.json, steps.jsonl, evaluation.json …)
```

The model slug is the model name with every character outside `[A-Za-z0-9._-]` replaced by `_`; the task directory name is the task key with `/` replaced by `__`.

- **Each attempt starts its own runner process** (`python -m runner run --model M --task K --runs 1 --out <attempt directory>`). If one attempt is killed midway, only that attempt is lost.
- **Resuming from a breakpoint**: just restart with the same `--out`. The launcher goes by the run directories, reclassifies every existing attempt, and queues only those that are not finished. Processes and containers left by the previous launcher are cleaned up by the run id of the corresponding attempt.
- **`--max-attempts`** (default 3): the maximum number of attempts per "model × task", automatic reruns included. Attempts stopped by the launcher itself are not counted.
- **`--only-failed`**: queue only the "model × task" pairs that already have attempts and whose last attempt is not counted in the results, including the classes that need manual inspection, but not `auth_error` and `quota_exhausted`. Pairs that have never been run are not queued; pairs that have used up `--max-attempts` are queued once more.
- **Repeated measurements**: to run the same model on the same task several more times, use a new `--out` instead of stacking them in the same directory.
- **Scheduling order**: tasks in lanes come first, and within a group they are ordered from the longest to the shortest task time budget; models go from highest to lowest `priority`.

## 4. How the launcher controls concurrency and cleanup

- **Three layers of limits**: `--jobs` (total on this machine, default 16), each model's `concurrency`, and lanes.
- **Image preparation**: before the first run of each task, its checkpoint image is built first, so several attempts of the same task do not build the same image at the same time. The number of tasks prepared at the same time is limited by `--max-prepares` (default 4). If preparing a task fails twice, all its remaining attempts are recorded as `launch_failed`. Some machines keep the image of each task outside dockerd; in that case you can add `--image-hook "<command>"`: for tasks with an environment image or a verifier, `<command> ensure <task key>` is called before the run starts to load the image, and `<command> release <task key>` is called after all runs of that task finish. The number of tasks whose images are loaded at the same time is limited by `--max-image-tasks` (default 12).
- **Replica assignment and health checks**: each attempt is assigned to the healthy replica with the lightest current load, and the replica address is passed to the runner and opencode through `TEB_TOOLS_URL`. The launcher probes the `/health` of each replica every 15 s; a replica that responds more slowly than `--slow-health` (default 4 s) is temporarily not assigned new attempts, and a `replica_slow` entry is recorded. This is because the runner gives `/health` only 10 s when it starts a run.
- **Deadline and cleanup**: the deadline of each attempt is the task time budget plus `--grace-minutes` (default 60). When the deadline is exceeded, or on Ctrl-C / SIGTERM, the launcher cleans up in the following order:
  1. send SIGINT to the runner so that it closes the containers itself;
  2. stop the opencode of this attempt (it is in a separate session, so signals received by the runner do not reach it);
  3. forcibly kill processes that have not exited after 60 s;
  4. delete containers labelled `teb.run=<run id>`.

  The launcher never calls `python -m runner cleanup`, because that command would delete all task containers on the machine.
- **Model-level handling**: after `provider_retryable` occurs, the model is paused for `--cooldown` seconds (default 120). After `auth_error` or `quota_exhausted`, scheduling of the model stops; fix the configuration and restart the launcher.
- **The 4 `checker_serial` tasks**: `adapted/tbs_baseline_free_localization`, `adapted/tbs_guided_wave_localization`, `adapted/tbs_virtual_baseline_localizat`, `adapted/tbs_genomic_model_ranking`. The verifier sandbox uid of these tasks has a limit on the number of processes, and the limit is counted over the whole host. When several verifiers run at the same time, the checker cannot start workers and wrongly marks an honest submission as incorrect (see [known_issues.md](known_issues.md)). For this reason the launcher puts a `docker` wrapper at the very front of the child processes' `PATH`: only the verifier `docker run` of these tasks has to queue for a machine-wide lock (`<out>/.checker_serial.lock`), and the model runs themselves are concurrent as usual. The queueing time counts into the checker's own timeout, so the scores given by these tasks at run time are for reference only, and the official results are those of the offline rescoring in Section 8.
- **`PYTHONDONTWRITEBYTECODE=1`**: the launcher sets this variable for all child processes. The tag of the environment image is determined by the entire content of the directory containing `env_dockerfile`; once `__pycache__` is generated, the tag changes and the runner rebuilds the environment image over the network.

## 5. Sharing one batch across machines (`--pool`)

Every machine uses the same repository and its own tool-service replicas, puts the same `--out` on a shared disk, and starts with `--pool`:

```bash
.venv/bin/python -B utils/run_parallel.py --config /shared/my_eval.yaml --out /shared/results/<batch name> --jobs 24 --pool
```

- **Claiming**: before the first attempt of each "model × task", a claim file `<out>/<model slug>/<group__task>/.claim` is created atomically on the shared disk (write a temporary file first, then hard-link it), so the same pair does not run on two machines at the same time. Machines can join or leave at any time; when one leaves, the pairs it has not finished are returned to the pool immediately. A claim that has not started running 900 s after being made (for example because this machine temporarily has no healthy replica) is also returned. The shared disk must support hard links, atomic rename and cross-machine flock.
- **Heartbeat and takeover**: the machine holding a claim refreshes it every 60 s. A claim not refreshed for more than `--claim-stale-minutes` (default 10) can be taken over by other machines. An unfinished attempt left by another machine is cleaned up and requeued only when all of the following conditions hold: its claim has expired; the deadline has passed (start time + task budget + grace); and nothing has been written in the directory within `--orphan-silence-minutes` (default 90) minutes. Pairs held by other machines are rechecked every `--pool-recheck` seconds (default 120).
- **Shared configuration**: in pool mode, the launcher rereads `concurrency`, `global_concurrency` and `priority` in the config every 60 s. When all machines use the same config on the shared disk, modifying it takes effect on all machines within a minute, with no restart. Each machine writes its own `launcher_status.<hostname>.json` and `launcher_events.<hostname>.jsonl`, and the status files of the other machines are also counted when `global_concurrency` is computed.
- **Restrictions**: the same `--out` cannot have a pool launcher and a non-pool launcher at the same time (guaranteed by `<out>/.launcher.lock`); only one pool launcher can run per hostname; `--only-failed` cannot be used together with `--pool`, and attempts that need rerunning must first be moved elsewhere.

## 6. Outcome classification

For each "model × task", the last attempt is what counts, judged by `classify_attempt`. The order of judgement is the key: **as long as the run has submitted an answer and been scored, it always counts as the model's result**, and errors appearing after submission have no effect. Environment-related flags trigger a rerun only when the run did not succeed. For the exact criteria of each class, see [run_outcomes.md](run_outcomes.md).

| Class | Meaning | Counted in results | Automatic rerun |
|---|---|---|---|
| `complete` | Ended normally (whether or not an answer was submitted). If there was a tool abort or error, it is noted in `note` | Yes | No |
| `timeout` | Used up the task's time budget | Yes | No |
| `truncated_32k` | **The last** reply hit opencode's 32k output limit and nothing was submitted | Yes (counted as a failure; the truncation rate is reported separately) | No |
| `truncated_other` | The last reply has finish=length, but the output is far below 32k (the provider's own limit) and nothing was submitted | Yes (counted as a failure) | No |
| `context_overflow` | Context limit exceeded (400 / 413) | Yes (counted as a failure, reported separately) | No |
| `model_stopped` | opencode stopped because the model repeatedly issued the same call (doom loop), or it was stopped by content filtering | Yes (counted as a failure) | No |
| `provider_retryable` | Still 429 or 5xx after opencode's own retries, or the gateway returned 400 whose body says the connection was interrupted | No | Yes, and the model is paused for `--cooldown` seconds |
| `env_tool_timeout` | The run did not succeed, and a tool call other than shell/python was aborted by opencode (about 300 s) | Counted from the 2nd time on (with a flag) | Rerun only 1 time |
| `env_error` | The run did not succeed, and a tool returned an error attributed to the environment (`TOOL_FAILED`, `ENV_UNAVAILABLE`, `REPLAY_MISS`) | Counted from the 2nd time on (with a flag) | Rerun only 1 time |
| `infra_error` | The runner status is error, the archive is incomplete (for example tool calls had not finished at wrap-up), or opencode crashed | No | Yes |
| `launch_failed` / `stale` | No run directory was created / the process died midway | No | Yes |
| `scoring_error` | The model run is complete, only the runtime scoring failed | No | No (just rescore offline) |
| `auth_error` / `quota_exhausted` | 401/403; or 429 whose body talks about quota or overdue payment | No | No, scheduling of the model stops |
| `provider_bad_request` | Other 4xx | No | No, needs manual inspection |

`env_tool_timeout` and `env_error` are rerun only once, because slow tools are often a property of the task itself: the same task's tool calls are equally slow with another model. If it still occurs after one rerun, it is counted as the model's result with a flag, so that this "model × task" does not disappear from the denominator.

## 7. Environment acceptance: replaying reference solutions

Replay all reference solutions at the target concurrency without calling a model:

```bash
.venv/bin/python -B utils/run_parallel.py --config my_eval.yaml --mode reference \
    --out results/reference_<date> --jobs <target concurrency> --max-attempts 1
```

For each task, [`utils/replay_reference.py`](../utils/replay_reference.py) calls the tools one by one according to `gold/gold_calls.yaml`. The container, tool service, environment image, verifier and checker are exactly the same as in a model run; only the calls come from the reference solution, so it costs no API fees. A task passes only if all of the following hold:

- all calls succeed, the run wraps up normally, and the archive is complete;
- the checker judges success with a score of 1.0;
- all calls with `necessity: must` are labelled effective (by default with this repository's labeller; `--label-root <directory>` can switch to another tree for labelling);
- no single call exceeds 290 s.

Results are under `<out>/reference-replay/`, the details of each attempt are in `<run_id>/replay.json`, and the summary counts are in `launcher_status.json` (those that did not pass are recorded as `replay_fail` or `env_error`). Only after all pass should model calls begin.

## 8. Official results: `utils/score_official.py`

The scores given by the checker at run time are for reference only. The official results require rescoring and relabelling every counted run with a frozen task tree. Here **the repository itself, with the task package extracted to `benchmark/`, is the frozen tree**, so `--frozen` is simply given the repository root:

```bash
# Rescore and summarise (teb191 batch)
.venv/bin/python -B utils/score_official.py results/<batch name> --frozen . --suite teb191 --jobs 3 [--image-hook "<command>"]
# Only resummarise, no scoring
.venv/bin/python -B utils/score_official.py results/<batch name> --frozen . --suite teb191 --summary-only
```

- **Step 1 (rescoring)**: for every counted run, and for runs with `scoring_error`, execute `python -m runner evaluate <run directory> --out <run directory>/official_frozen_eval.json` in the `--frozen` directory, with both the working directory and `TEB_ROOT` pointing to that directory. If the task hash recorded in the run does not match the current task files, the runner refuses to score; if it matches, the checker is rerun and every step is relabelled by the evidence graph. Therefore do not modify files under `benchmark/` from the start of the evaluation until scoring ends.
  - An existing `official_frozen_eval.json` is not overwritten; delete it first if you want to rescore; a run whose scoring fails writes `official_frozen_eval.error.txt`.
  - Runs are grouped by task. `--jobs` (default 3) is the number of tasks scored at the same time; `--within` (default 1) is the number of runs scored at the same time within one task; `--eval-timeout` (default 3600 s) is the scoring limit for a single run, after which the whole process group is stopped and recorded as an error.
  - The labelling rules of some tasks need to `docker run` the task image (for example `benchmark/adapted/tb4_batched_eval_parity/gold/rules/_be_run.py`), so machines that keep images outside dockerd must add `--image-hook`, and the script calls `ensure` and `release` before and after scoring each task.
  - For the 4 `checker_serial` tasks, runs within the same task are always scored one by one (`--within` has no effect on them). Different tasks are still parallel according to `--jobs`; to also keep these 4 tasks from being scored at the same time as each other, first delete their `official_frozen_eval.json` and then score them again with `--jobs 1`.
- **Reclassification**: a `scoring_error` run that obtains an official scoring result is counted as the model's result. A run for which the checker gave a score but the evidence rules raised an error during labelling is recorded as `labels_unavailable` (counted in the results, efficiency left empty); a run whose first reply already hit the 32k limit without taking a single step is recorded as `truncated_32k_nosteps` (counted in the results).
- **Step 2 (summary)**: the output is written under `results/<batch name>/official/` as `runs.jsonl`, `runs.csv` (one row per run), `summary.json` and `summary.md` (one row per model). The main metrics are as follows (for definitions see [metrics.md](metrics.md)):
  - `accuracy`: number of tasks answered correctly ÷ number of tasks in the suite. All planned "model × task" pairs are in the denominator, and those not yet counted in the results are taken as 0;
  - `effective_rate`: among correct runs, the mean of effective steps ÷ total steps;
  - `relative_steps`: among correct runs, the geometric mean of steps ÷ reference-solution steps;
  - `tokens_total`: the sum of tokens over all runs counted in the results (input + cache_read + cache_write + output + reasoning).

  The supplementary metrics include the effective rate over all counted runs, the median steps, the token breakdown, the failure classes, slices (long / short / original / adapted), and the common subset that all models answered correctly.

`--suite` determines the denominator and the task range; the default is `teb191`.
