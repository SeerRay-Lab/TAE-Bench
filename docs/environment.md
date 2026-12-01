# Environment, tool service, and run protocol

This page describes the host environment, Docker services, tool service, tool model weights, and opencode configuration needed to run TAE-Bench. For step-by-step installation and running the first task see [Quick start](quickstart.md); for multi-replica concurrency see [concurrent running](running_parallel.md).

## Host requirements

| Purpose | Python dependencies | Other prerequisites | Needs Docker / network / models |
| --- | --- | --- | --- |
| Browsing and listing task sets | Python 3.10+, PyYAML | This repository | None needed |
| Running models and scoring | `requirements-host.txt` | Linux x86_64, Docker (with Compose v2), Node.js and `npx`, opencode provider configuration, tool model weights | Needed; whether the task container has network access is determined by the protocol |

```bash
bash scripts/setup.sh                        # create .venv, install requirements-host.txt; copy from .env.example if there is no .env
.venv/bin/python -m runner list --suite teb191
```

`TEB_SETUP_PYTHON=python3.12` specifies the interpreter used to create the venv. `requirements-host.txt` gives compatible version ranges and is not a lock file; for formal experiments, save the output of `.venv/bin/python -m pip freeze` together with the results. The runner, the checkers, and the evidence rules all run on the host, so the scoring dependencies (python-docx, pypdf, pydantic, pypdfium2, etc.) are installed in the host venv. The dependencies of the tool service and the task container are installed by their own Dockerfiles, and the host venv cannot substitute for them.

Only x86_64 is supported: `adapted/gdpval_po_audit` installs, offline during setup, the Python 3.12 manylinux x86_64 wheels shipped with the task, which cannot be used on ARM.

## Docker services

[`docker-compose.yml`](../docker-compose.yml) (Compose project name `teb`) defines three services:

| Service | Image | Purpose |
| --- | --- | --- |
| `teb-tools` | `teb-tools:0.2.0`, built from `services/tools_docker/Dockerfile` | Tool service (MCP). Host port `127.0.0.1:${TEB_TOOLS_PORT:-8765}` is mapped to container port 8080 |
| `searxng` | `searxng/searxng` (pinned by digest) | Backend of `web_search` and `image_search`. Protocol 4 does not offer these two tools to the model; `searxng` is started only as a dependency of `teb-tools` |
| `teb-task` | `teb-task:0.3`, built from `services/exec_docker/Dockerfile` | Base image of the task container for each run. It belongs to the `build` profile: Compose only builds it, and the containers are created and destroyed by the runner |

```bash
docker compose build teb-tools
docker compose --profile build build teb-task
docker compose up -d                         # start searxng and teb-tools
```

When `python -m runner run` finds that `TEB_TOOLS_URL` does not respond, it runs `docker compose up -d teb-tools` itself. The tool code is packaged in the image: after changing `services/tools_docker/src`, rebuild the image and recreate the container; updating only the runner on the host does not change the running service.

`teb-tools` mounts four host directories: `./workspace` (run workspace), `./cache` (networked-tool cache, see below), `./logs` (per-step logs and snapshots, under `logs/runs/<run_id>/`), and `./services/models` (tool model weights, mounted as `/models`).

### Network

| Network | Created by | Purpose |
| --- | --- | --- |
| Compose default network | Compose | Communication between `teb-tools` and `searxng` |
| `teb-exec` | Compose, `internal: true`, subnet `TEB_EXEC_SUBNET` (default `172.29.254.0/24`) | Internal control network between `teb-tools` and the task containers, with no external access. `teb-tools` returns 403 for every request from this subnet, so code inside the task container cannot call the tool service directly |
| `teb-egress` | Created by the runner on the first online run (bridge, inter-container communication disabled), named by `TEB_TASK_EGRESS_NETWORK` | External-network egress of the task container under the online protocol; the container joins it first, then `teb-exec` |

When the subnet conflicts with another network on the machine, change `TEB_EXEC_SUBNET` in `.env`.

### Task container and environment images

For each run, the runner creates a new container from the task's checkpoint image `teb-ckpt-<task>:<hash>`. Checkpoint = base image + the task materials (`materials/`) copied to `/workspace` + the `setup` command executed as the task user; it is built under `--network none` and reused as long as the content does not change. `gold/` does not enter the container, and the reference answer stays on the host only.

- The task user `task` (uid 1001) has passwordless sudo, and files and system state inside the container may be changed by the run.
- Resource limits are controlled by `TEB_TASK_CPUS` (default 2), `TEB_TASK_MEMORY` (default `4g`), and `TEB_TASK_PIDS` (default 256), and the container is started with `--init`.
- In teb191, 44 tasks declare `env_dockerfile` (all `FROM teb-task:0.3`). The first time the runner runs these tasks, it builds this layer over the host network with internet access, cached by the content of the build directory. The build may download system packages, Python packages, or data from upstream (for example Hugging Face datasets, rustup, NASA NAIF ephemeris files), and the time and disk usage are not counted in the base image.
- In teb191, the checkers of 25 tasks build `gold/verifier/Dockerfile` with `docker build --network host` at scoring time (the base images are public Python / Ubuntu images).
- `python -m runner cleanup` deletes **all** task containers and may be used only when no evaluation task is running.

`services/tools_docker/requirements.lock` and `services/exec_docker/requirements.lock` are the `pip freeze` of the two images used in the frozen evaluation, and the file headers record the image sha256. The Dockerfiles install exactly these versions, so a fresh build has the Python packages of the evaluation. At build time, each image also gets its own freeze written inside it (`/app/requirements.lock`, `/opt/requirements.lock`). `currency_convert` uses the ECB historical exchange rates downloaded at build time; the download date is in `ecb_snapshot_date` of `/health`. The ONNX weights of RapidOCR are baked into the image at build time.

## CPU, GPU, and threads

The default is CPU, with no NVIDIA device requested. The tool image installs the CUDA 12.8 build of PyTorch, so the image is no smaller in CPU mode; model-based tools are slower on CPU.

GPU runs require the NVIDIA Container Toolkit on the host and an explicit GPU overlay:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

[`docker-compose.gpu.yml`](../docker-compose.gpu.yml) requests 1 GPU for `teb-tools` and sets `TEB_DEVICE=cuda`. All later compose commands must carry the same set of `-f` arguments. `TEB_DEVICE` can be `cpu`, `cuda`, or `cuda:N`; with `cuda`, each model is loaded onto the card with the most free memory, and it falls back to CPU when CUDA is unavailable or memory is insufficient. If you only write `TEB_DEVICE=cuda` in `.env` without the overlay, the container gets no GPU and the PyTorch tools fall back to CPU. On which device a model actually sits, the record of loaded models in `/health` is authoritative.

Thread and process counts of the tool service (set in `.env` and passed into the container by `docker-compose.yml`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `TEB_TOOLS_CPU_THREADS` | 8 | Thread limit of torch, OpenBLAS, and MKL |
| `TEB_TOOL_THREADS` | 64 | Number of worker threads handling tool calls; determines the upper limit on in-flight calls across all concurrent runs |
| `TEB_OCR_THREADS` | 0 | Number of OCR (onnxruntime) threads; 0 means follow the host core count |
| `TEB_CALC_WORKERS` | 2 | Number of worker processes of `calculator` |
| `TEB_TOOLS_REPLICAS`, `TEB_TOOLS_PORT_LAST` | 1, same as `TEB_TOOLS_PORT` | Number of tool-service replicas and host port range; see [concurrent running](running_parallel.md) |

For multiple replicas use `TEB_TOOLS_REPLICAS` and not `--scale`: the `docker compose up -d teb-tools` that the runner executes automatically resets a temporary `--scale` to 1.

## Configuration and proxies

On its first run, `scripts/setup.sh` copies [`.env.example`](../.env.example) to `.env`. Both the runner and Compose read `.env` in the repository root, and a variable of the same name already in the process environment takes precedence. The template contains no keys or machine-specific proxies.

| Variable | Default | Meaning |
| --- | --- | --- |
| `TEB_BUILD_PROXY` | empty | Proxy for building, reachable from the **host** (builds use the host network). Used for Compose builds and for the `env_dockerfile` environment layers built by the runner |
| `TEB_UPSTREAM_PROXY` | empty | Runtime proxy, reachable from the **container**, for example `http://host.docker.internal:7897`. Compose sets it as `HTTP_PROXY`/`HTTPS_PROXY` of the `teb-tools` container, and the networked tools use it too |
| `TEB_NET_MODE` | `record` | Networked-tool cache mode: `record` or `replay`, see below |
| `TEB_DEVICE` | `cpu` | Device of the tool models; the GPU overlay sets it to `cuda` |
| `AMAP_KEY` | empty | Amap key used by `poi_search`; when empty, OpenStreetMap is used |
| `TEB_USER_AGENT` | empty | User-Agent of `web_fetch` and `poi_search`; Wikimedia and Nominatim require it to contain a real contact URL or email |
| `TEB_TOOLS_PORT` | 8765 | Host port of the tool service, bound to 127.0.0.1 only |
| `TEB_TOOLS_URL` | `http://127.0.0.1:8765` | Address the runner uses to reach the tool service; change it together with the port |
| `TEB_OPENCODE_CONFIG_HOME` | `~/.config` | The **root directory** of the opencode configuration; the file actually read is `opencode/opencode.json` under it |
| `HF_HUB_OFFLINE` | 0 | May be set to 1 once the weights are ready; it cannot make up for missing weights |
| `TEB_EXEC_SUBNET` | `172.29.254.0/24` | Subnet of the `teb-exec` network |
| `TEB_RESULTS_DIR` | `results/` | Default root directory of run archives; can also be specified with `runner run --out` |

At build time `127.0.0.1` means the host, while inside a running container `127.0.0.1` means the container itself, so the two proxy addresses often differ. On machines that need no proxy, leave both empty.

The verifier image is built by the checker itself and only forwards the standard proxy variables in the host environment (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, and their lowercase forms); it does not read `TEB_BUILD_PROXY`. On machines that need a proxy, set the standard proxy variables in the host environment to an address reachable from the host during running and scoring; do not use the proxy address meant for inside containers for host builds.

## Tool service

The tool service registers 31 interfaces (30 working tools plus `submit_answer`). Protocol 4 does not offer `web_search` or `image_search` to the model, so 29 are available to the model under the online protocol, and local-only further removes `web_fetch` and `poi_search`, leaving 27. When presented to the model through opencode, tool names carry a `teb_` prefix (such as `teb_submit_answer`). Parameters and return values follow the tool schema of the running service.

| Category | Interfaces |
| --- | --- |
| Files and execution | `shell`, `python`, `read`, `write`, `edit`, `glob`, `grep` |
| Documents and text | `document`, `text_stats`, `ocr`, `rag_search` |
| Image measurement and analysis | `ruler`, `barcode_decode`, `exif`, `pixel_stats`, `object_detect`, `chart_extract`, `zoom`, `color_picker` |
| Audio | `asr`, `audio_beat` |
| Computation and conversion | `calculator`, `datetime_calc`, `unit_convert`, `currency_convert`, `hash_codec` |
| Networked | `web_fetch`, `poi_search` |
| Submission | `submit_answer` |

The general file, shell, and Python tools operate directly on the task container exclusive to the run; the domain tools execute in the tool service shared by multiple runs.

### Run protocol

The protocol version is 4, and the allowed-tool list is defined in [`runner/policy.py`](../runner/policy.py).

| Parameter | Available tools | Task-container network |
| --- | --- | --- |
| `--protocol local-only` | 27 | Joins only `teb-exec`, no external network; the server rejects `web_fetch` and `poi_search` |
| `--protocol online` | 29 | Joins `teb-egress` and `teb-exec`; `web_fetch` and `poi_search` can reach upstream |
| `--protocol task` (default) | Resolved to one of the two above by the `network` field of each task's `task.yaml` | In teb191 it resolves to 112 local-only and 79 online |

`local-only` restricts only the task container and the two networked tools; the model API on the host, weight downloads by the tool service, and image builds still use the network. Results are tallied in strata by protocol version, protocol name, allowed-tool list, and budget; do not compare results from different strata together.

### Service capability check

Before creating the task container, the runner reads `/health` and requires the service to declare three capabilities, `allowed_tools_v1`, `run_close_settled_v1`, and `snapshot_pull_v1`; it refuses to run if any is missing (rebuild and recreate `teb-tools`). When registering a run, the service must confirm the allowed-tool list for this run verbatim.

- **`allowed_tools_v1`**: the server filters the tool list by this run's allowed list and rejects all other calls.
- **`run_close_settled_v1`**: after a run is closed, new calls are rejected, and the service waits up to 30 seconds so that in-flight calls, together with their snapshots and logs, finish, then returns `settled`. On a wait timeout or a dispatch error it returns `settled: false`, and such an archive is not complete. For the counting of end reasons see [end reasons and counting rules](run_outcomes.md).
- **`snapshot_pull_v1`**: the task user has passwordless sudo, so the model can read any historical snapshot left in the container. Therefore, for every recorded step (step_0 at registration, step_N after each tool call), the tool service packs the step and moves it to `logs/runs/<run_id>/snapshots/` **before** returning the result to the model, and deletes the copy in the container only after verifying size and sha256. Unpacking accepts only regular files and directories under the step's directory, keeps permission bits, strips the setuid / setgid / sticky bits, sets no owner, and limits the total size and file count. When archiving, the runner treats the moved-out steps as authoritative and fetches from the container only the final snapshot and the steps whose move-out failed; copies of already-moved steps that appear in the container are always ignored. The archive status `snapshot_pull` records `failed_steps`, `missing_steps`, and `container_copies_ignored`, and each item is logged in `logs/runs/<run_id>/snapshot_pull.jsonl`. For how per-step snapshots are used in scoring see the [evidence protocol](evidence_protocol.md).

Limitations of snapshot move-out: the move-out is done by running commands such as `sudo -n tar` in the container, and the model has root in the container. If the model replaces sudo or tar or changes sudoers, it can make the move-out fail, and the failed steps remain in the container; this is recorded in `failed_steps` but cannot be prevented. Each step stays in the container for tens of milliseconds to a few seconds before it is moved out. When a single step changes a great deal, the move-out may exceed the 30-second wait at close, and that run is marked not settled.

### `/health`

`GET /health` does not load any model. Main fields:

- `protocol_features`, `tool_count`, `net_mode`, `ecb_snapshot_date`;
- `models`: the local weight manifest (i.e. `services/models/manifest.json`); `packages`: versions of key dependencies;
- `service_identity`: the SHA-256 of the paths and contents of `teb_tools/**/*.py` at service startup (`source_sha256`), the file count, the start time, and the instance UUID. It is not an image hash and does not cover weights or dependencies;
- `device`: `requested` is the configured device; `visible_gpus` is what `nvidia-smi` observes inside the container and does not prove that CUDA is usable; `model_slots` records each model's `state`, `backend`, and the `device` actually loaded. For a model not loaded, `state` is `unloaded` and `device` is `null`. OCR runs through RapidOCR / onnxruntime, whose execution device cannot be confirmed, so it is recorded as `null` and `TEB_DEVICE` is not applied to it.

The runner records `/health` once at the start and once at the end of each run, writing them into `tools_health_before` and `tools_health_after` of the archived `run.json`.

### Networked-tool cache

The responses of `web_fetch` and `poi_search` are cached in `cache/net/`. With `TEB_NET_MODE=record` (the default), a cache hit is replayed directly, a miss makes a live request, and only responses with status code 200 that are not verification pages (CAPTCHA, JavaScript wall) are recorded; with `replay`, no network is used at all, and a miss returns `REPLAY_MISS`.

This repository includes the cache snapshot from the evaluation; for the installation method and entry counts see [release_assets/net_cache/README.md](../release_assets/net_cache/README.md):

```bash
mkdir -p cache && tar -xzf release_assets/net_cache/net_cache.tar.gz -C cache
```

In teb191, the reference solutions of 5 tasks need network access (4 use `poi_search`, 1 uses `web_fetch`). Without this cache, these requests and any network requests the model issues itself will access the external network live, and the results vary with machine and time.

## Tool model weights

Git does not contain weights. The weights needed by the following tools have their versions pinned in [`services/models/manifest.json`](../services/models/manifest.json):

| Tool | Model |
| --- | --- |
| `asr` | `openai/whisper-large-v3-turbo` |
| `rag_search` | `BAAI/bge-m3` |
| `chart_extract` | `google/deplot` |
| `object_detect` | `IDEA-Research/grounding-dino-base` |
| `text_stats` (Chinese typo check of `op=typos`) | `shibing624/macbert4csc-base-chinese` |
| `audio_beat` | The torch.hub checkpoint `final0` of Beat This! |

Download explicitly after the tool service has started:

```bash
docker compose exec teb-tools python -m teb_tools.scripts.download_models
```

The script downloads the Hugging Face commits pinned in the manifest to `services/models/hf/` and writes the results back to the manifest; the Beat This! checkpoint is downloaded through torch.hub to `services/models/torch/` and is pinned only by checkpoint name, with no commit-level version. The OCR weights are already in the image and need no such step.

You can also download the packaged weights directly (about 5.2 GB, consistent with the manifest); after extracting them to `services/models/`, the download script above need not be run:

```bash
hf download SeerRay-Lab/TAE-Bench environment/tool_weights.tar.zst SHA256SUMS --repo-type dataset --local-dir hf
(cd hf && sha256sum --ignore-missing -c SHA256SUMS)
mkdir -p services/models && tar --zstd -xf hf/environment/tool_weights.tar.zst -C services/models
```

- The package holds the model weights only. DePlot's image processor (`chart_extract`) also needs `Arial.TTF` from the [`ybelkada/fonts`](https://huggingface.co/ybelkada/fonts) repository: transformers downloads it on the first `chart_extract` call, and the download script above fetches it as well. Keep `HF_HUB_OFFLINE=0` until it is in place.
- When the weights of the Hugging Face models in the table above are missing, the corresponding tool returns `TOOL_FAILED` (indicating the model is not downloaded) and does not download automatically.
- Numbers of teb191 tasks whose reference solutions use these tools: `asr` 7, `rag_search` 5, `chart_extract` 2, `object_detect` 1, `audio_beat` 1. A model may call any available tool, so download all weights before formal evaluation.
- The `tool-weights` check of `doctor` only looks at whether the manifest file exists. The package ships with the manifest, so this item is PASS even when no weights have been downloaded.

## opencode and provider configuration

The model under test runs through opencode 1.18.31: the runner executes `npx -y opencode-ai@1.18.31` on the host each time, so the host needs Node.js and `npx`, and the first run downloads the package from npm.

**The provider configuration is supplied by the user.** opencode reads `~/.config/opencode/opencode.json`; once `TEB_OPENCODE_CONFIG_HOME` is set, it reads `$TEB_OPENCODE_CONFIG_HOME/opencode/opencode.json` instead (the variable's value is the root directory, not a file path). The endpoint and key are written only in this file and never enter the repository. `--model <provider>/<model-id>` in the command is passed as is to `opencode run -m`. For a minimal configuration example see [Quick start](quickstart.md). Image tasks require the model and the provider to genuinely support image input.

**TAE-Bench writes only one overlay for each run** (`<archive directory>/harness/opencode.json`, passed in through `OPENCODE_CONFIG`), which opencode merges on top of the user configuration:

- The remote MCP service `teb` points to `$TEB_TOOLS_URL/mcp`, with this run's `X-TEB-Run-Id` in the request header;
- All of opencode's built-in tools are turned off (for the list see [reference/opencode-1.18.31-builtin-tools.json](reference/opencode-1.18.31-builtin-tools.json)), and only the `teb_*` tools allowed by this protocol are enabled;
- The main agent is `teb`, with the system prompt [`runner/harness/system_prompt.md`](../runner/harness/system_prompt.md); automatic updates and sharing are turned off.

The opencode data and state directories of each run are placed under `<archive directory>/harness/` and are not written into the user's own opencode sessions; the npm and provider caches share `.cache/opencode-harness/` under the repository. The runner also uses environment variables to turn off project-level configuration, default plugins, external skills, model-list fetching, LSP downloads, automatic updates, sharing, and automatic context compaction.

## Doctor

```bash
.venv/bin/python -m runner doctor --offline                 # default data profile: Python, PyYAML, the task paths of teb191
.venv/bin/python -m runner doctor --profile run --offline   # adds checks of host dependencies, platform and architecture, docker/node/npx, the provider config file, the weight manifest
.venv/bin/python -m runner doctor --profile run --live      # adds checks of Docker, Compose, the task image, /health, service capabilities, GPU, and devices
```

Add `--json` for machine-readable output. With any FAIL the exit code is 1; WARN means a limitation or an optional item that is not ready.

- `--offline` only reads files, module versions, and executable paths; it does not run Docker or send HTTP requests.
- `--live` (valid only for the `run` profile) runs the read-only `docker info`, `docker compose version`, and `docker image inspect` (the task image defaults to `teb-task:0.3`), and queries the host `nvidia-smi` and `/health` on loopback; it does not start or delete containers and does not call models.
- The device check looks at three things separately: whether the host has an NVIDIA GPU, the device the service requests, and the actual device of the loaded models. When the host has a GPU but the service requests CPU, it gives WARN; when CUDA is explicitly requested but no GPU is exposed to the container, or a loaded PyTorch model has fallen back to CPU, it gives FAIL. While no model has been loaded, whether CUDA is usable is recorded as unverified.
- Doctor only checks whether the provider configuration file exists; it neither reads nor prints keys, and does not test whether the account and model are usable; it also does not verify weight integrity and does not prove that the tools or tasks will run.

## What to record for reproduction

- **Tasks**: the repository commit, the suite manifest (`benchmark/suites/teb191.json`), and the task paths and content hashes. The same `task_id` / `version` does not guarantee identical files.
- **Run conditions**: the model and provider configuration, harness version (`opencode-1.18.31`), protocol version and allowed tools, budget, image IDs, and host dependencies. `run.json` records among these the harness, repository commit, protocol, budget, checkpoint image ID, and the two `/health` snapshots before and after.
- **Tool dependencies**: `services/models/manifest.json` and the actual weights, the network cache, the ECB exchange-rate snapshot date, and the `pip freeze` of the two images. The Dockerfiles contain unpinned installs and downloads, the first build reads upstream, and images built on different machines are not guaranteed to be identical. `record` / `replay` only pin the responses of the networked tools and cannot pin the model API or the execution environment.
- **Scoring evidence**: the checker, the evidence graph and rule versions, the session the model actually saw, the step records, the final materials, and the per-step snapshots.
