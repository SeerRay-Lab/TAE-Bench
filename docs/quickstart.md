# Quick start: from clone to a complete teb191 run

[Back to home](../README.md)

This page covers, in order: browsing the tasks, preparing the run environment, running one task, running the whole `teb191`, and reading the results. Browsing tasks needs only Python; having a model answer them also needs a Linux x86_64 host, Docker, and Node.js. All commands are run from the repository root.

## 1. Get the repository and browse the tasks

Requires Python 3.10+ (with venv):

```bash
git clone https://github.com/SeerRay-Lab/TAE-Bench.git
cd TAE-Bench
bash scripts/setup.sh
.venv/bin/python -m runner doctor --profile data --offline
.venv/bin/python -m runner list
.venv/bin/python -m runner list --suite teb191
```

`setup.sh` creates `.venv` and installs the host dependencies in [requirements-host.txt](../requirements-host.txt) (used by the runner, checkers, and evidence rules); if `.env` does not exist it copies one from [.env.example](../.env.example), and an existing `.env` is left untouched. To specify the interpreter, use `TEB_SETUP_PYTHON=python3.12 bash scripts/setup.sh`. This script does not install system software, start Docker, or download models.

The tasks (task prompts, materials, reference answers, checkers, and evidence graphs) are not in the Git repository but on [Hugging Face](https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench). Download and extract them in the repository root (requires the `hf` command from `huggingface_hub` and a `tar` that supports `--zstd`):

```bash
hf download SeerRay-Lab/TAE-Bench tasks/teb191_tasks.tar.zst SHA256SUMS --repo-type dataset --local-dir hf
(cd hf && sha256sum --ignore-missing -c SHA256SUMS)
tar --zstd -xf hf/tasks/teb191_tasks.tar.zst          # extracts benchmark/, about 1.2 GB
```

`benchmark/` is ignored by Git. The task package includes reference call instructions in `gold/gold_calls.yaml`. A local reference replay can generate its execution log and summary.

`runner list` lists the task-set manifests (only `teb191`, 191 tasks).

In `list --suite teb191`, the first column of each row is the task key, for example `adapted/finch_basis_spread_pnl`, which corresponds to the directory `benchmark/adapted/finch_basis_spread_pnl/`. Every task has `task.yaml` (task prompt, budget, network declaration), `materials/` (the materials the model can see), and `gold/` (answer, checker, evidence graph); for notes see benchmark/README.md (`benchmark/README.md`), and for a complete example see [task_example.md](task_example.md). For a machine-readable list, use `list --suite teb191 --json`.

## 2. Prepare the run environment

### Host

- Linux x86_64. Some tasks ship Python 3.12 / x86_64 wheels, so ARM is not supported.
- Python 3.10+, Docker Engine, and Compose v2.
- Node.js and `npx`: the runner starts opencode through `npx -y opencode-ai@1.18.31`, which is downloaded from npm on the first run.
- A GPU is optional. The default is `TEB_DEVICE=cpu`.

First fill in `.env` as needed: `TEB_BUILD_PROXY` (host-side proxy, used to build images) and `TEB_UPSTREAM_PROXY` (a proxy reachable from the containers), both left empty if you can connect to the internet directly; and `TEB_USER_AGENT` (the User-Agent used when `web_fetch`/`poi_search` send requests; Wikimedia and Nominatim require it to contain a real contact URL or email). For the other variables and the GPU configuration see the [environment notes](environment.md).

### Configure the model provider

The model's endpoint and key are not kept in this repository but written in your own opencode configuration. The default path is `~/.config/opencode/opencode.json`. When `TEB_OPENCODE_CONFIG_HOME` is set, the runner reads `$TEB_OPENCODE_CONFIG_HOME/opencode/opencode.json`; this variable is the configuration root directory, not a file path. Below is a minimal example for an OpenAI-compatible endpoint:

```json
{
  "provider": {
    "myprovider": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "My provider",
      "options": {
        "baseURL": "https://your-endpoint.example/v1",
        "apiKey": "YOUR_API_KEY"
      },
      "models": {
        "your-model-id": {
          "name": "your-model-id",
          "tool_call": true
        }
      }
    }
  }
}
```

In commands, write the model name as `myprovider/your-model-id`. Image tasks require the model and the provider themselves to support image input; changing configuration fields alone does not help.

```bash
.venv/bin/python -m runner doctor --profile run --offline
```

This step checks the host dependencies, whether `docker`/`node`/`npx` are available, and whether `opencode.json` exists. It does not validate the key and does not call the model.

### Network cache, build, and starting the services

```bash
sha256sum release_assets/net_cache/net_cache.tar.gz   # compare against the value in manifest.json
mkdir -p cache && tar -xzf release_assets/net_cache/net_cache.tar.gz -C cache
docker compose build teb-tools
docker compose --profile build build teb-task
docker compose up -d
.venv/bin/python -m runner doctor --profile run --live
```

- The network cache must be extracted before the tool service is started. It records the responses of `poi_search` and `web_fetch`. The default is `TEB_NET_MODE=record`: a cache hit is replayed directly, and only a miss goes to the live network and is recorded. With `replay`, no network is used at all, and a miss reports `REPLAY_MISS`. See the [network cache notes](../release_assets/net_cache/README.md) for details.
- The build needs network access to download base images, system packages, and Python packages. The tool image always installs the CUDA 12.8 build of PyTorch, and CPU mode uses this same image. Using a GPU requires the NVIDIA Container Toolkit, and the startup command becomes `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`.
- `doctor --live` makes read-only queries only: Docker, Compose, the `teb-task:0.3` image, GPU visibility, and the local `/health` (including the protocol capabilities the runner requires). It does not create containers and does not call tools or models. Right after startup `/health` may not be ready yet; check with `docker compose logs --tail=50 teb-tools` and retry once the service is ready.

## 3. Preview first, then run one task

```bash
.venv/bin/python -m runner run --model myprovider/your-model-id \
  --task adapted/finch_basis_spread_pnl --dry-run

.venv/bin/python -m runner run --model myprovider/your-model-id \
  --task adapted/finch_basis_spread_pnl --runs 1 --out results/my-first-run/
```

`--dry-run` only prints the selected tasks, task hashes, budgets (`max_steps`/`max_minutes`), and the resolved protocol (including `allowed_tools`); it does not start Docker or call the model. `adapted/finch_basis_spread_pnl` belongs to `teb191`, needs to read only one Excel file, has network declaration `none` (run as `local-only`), and its reference solution uses only `document`, `calculator`, `datetime_calc`, and `python`, with no dependence on tool model weights, so it is suitable for verifying the whole pipeline. If the tool service does not respond, the runner first runs `docker compose up -d teb-tools` itself.

### Prepare the tool model weights

Once the first task runs through, download the model weights needed by the whole task set:

```bash
docker compose exec teb-tools python -m teb_tools.scripts.download_models
```

Model-based tools such as `asr`, `object_detect`, `chart_extract`, `rag_search`, and `audio_beat` depend on these weights. The download script downloads the revisions pinned in the repository's own [services/models/manifest.json](../services/models/manifest.json), and the files are stored in `services/models/` (mounted as `/models` inside the container). The download needs access to Hugging Face. When weights are missing, calls to these tools fail (with an error of the form `model ... is not downloaded`). Note: the doctor's `tool-weights` only checks that this manifest exists and does not check the weight files, and the manifest ships with the repository, so a PASS on this item does not mean the weights have been downloaded.

## 4. Run the whole set

```bash
.venv/bin/python -m runner run --model myprovider/your-model-id --suite teb191 --dry-run

.venv/bin/python -m runner run --model myprovider/your-model-id \
  --suite teb191 --runs 1 --out results/my-teb191/
```


- **Protocol**: the default is `--protocol task`, determined by the `network` declaration in each task's `task.yaml`. In `teb191`, 112 tasks run as `local-only`; 79 run as `online`, with the task container attached to a network that can reach the internet and with `web_fetch` and `poi_search` additionally enabled. The protocol version is 4, which does not provide `web_search`/`image_search`. `utils/run_parallel.py` likewise does not pass `--protocol`. `--protocol local-only` and `--protocol online` force all tasks to the same protocol, and the results so obtained cannot be compared directly with results under the default protocol. For a formal comparison, fix the manifest, commit, model configuration, and protocol, and check the dry-run output first.
- **First build**: 44 tasks declare `env_dockerfile` in `task.yaml`; on the first run, the environment layer of such a task is built over the host network (using `TEB_BUILD_PROXY`) and may download additional system packages, Python packages, or data. Each task's initial-state image `teb-ckpt-*` is built only once and reused afterwards.
- **Duration**: `runner run` runs tasks one after another. Each task's time limit is 20–480 minutes, most being 60 minutes. When you need concurrency, multiple tool-service replicas, or multiple machines, use `utils/run_parallel.py` instead; see [parallel running](running_parallel.md).
- **Batch file**: `batch-<id>.json` under the `--out` directory is written with the planned task selection before the services start, and is updated each time an attempt starts or ends; interrupted attempts also count in the denominator. If any attempt errors, the command exits with a non-zero status.
- After an interrupted run, leftover task containers can be removed with `.venv/bin/python -m runner cleanup`. This command deletes all task containers and may be used only when no evaluation is running.

## 5. Read the results

Each run produces a directory `<run_id>/` under `--out`:

| File | Content |
|---|---|
| `run.json` | Task identity and hashes, model, protocol, budget, end reason (`end_reason`), image ID, health snapshots of the tool service before and after |
| `evaluation.json` | `success` (whether the answer is correct), `steps`, `redundant_rate`, `scoring_status` |
| `session.json`, `events.jsonl`, `stderr.log` | opencode session export and event stream |
| `steps.jsonl`, `snapshots/` | Record of each tool-call step and per-step snapshots |
| `final/` | Contents of `/workspace` in the task container at the end |

- Whether the answer is correct is given by `success` in `evaluation.json`. A successful submission is merely one way of ending and does not mean the answer is correct. When the session or snapshots are missing, `redundant_rate` is null.
- Keep the records of failures, timeouts, exhausted budgets, and infrastructure errors, and count them separately. Do not compute accuracy only from runs that submitted successfully. For the meaning of end reasons and the counting rules see [run_outcomes.md](run_outcomes.md); for the definitions of metrics such as accuracy and EIR and for the official scoring script `utils/score_official.py` see [metrics.md](metrics.md); for known issues see [known_issues.md](known_issues.md).
- It is recommended to save the host dependencies together with the results using `.venv/bin/python -m pip freeze > results/my-teb191/host-requirements.txt`, because `requirements-host.txt` only gives compatible version ranges.
- Re-scoring: `.venv/bin/python -m runner evaluate results/my-first-run/<run_id>`. The archive must contain `final/`, `snapshots/`, `steps.jsonl`, and `session.json`. The result is written to `reevaluation.json` and does not overwrite the existing result; if the target file already exists, the command refuses to run (a new path can be given with `--out`). If the hash of the task or checker does not match the archive, it refuses by default; add `--allow-changed` only when you explicitly accept the change in task content, in which case the result is a re-scoring against the current content.
