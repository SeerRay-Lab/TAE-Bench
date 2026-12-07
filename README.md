<h1 align="center">TAE-Bench: Beyond Task Success — A Tool-Use Agent Efficiency Benchmark</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.38972"><img src="https://img.shields.io/badge/arXiv-2611.38972-b31b1b?logo=arxiv&logoColor=white" alt="arXiv paper"></a>
  <a href="https://huggingface.co/spaces/SeerRay-Lab/TAE-Bench"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f6feb" alt="Project page"></a>
  <a href="https://seerray-lab.github.io/TAE-Bench/"><img src="https://img.shields.io/badge/%F0%9F%8F%86%20Leaderboard-f59e0b" alt="Leaderboard"></a>
  <a href="https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffd21e" alt="Hugging Face dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache--2.0-2ea44f" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.38972"><b>Paper</b></a> ·
  <a href="https://huggingface.co/spaces/SeerRay-Lab/TAE-Bench"><b>Project page</b></a> ·
  <a href="https://seerray-lab.github.io/TAE-Bench/"><b>Leaderboard</b></a> ·
  <a href="https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench"><b>Tasks and tool weights</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

**Give a model a real problem, a set of files, and a set of tools, and let it complete the task on its own; check whether the final answer is correct, and label the tool calls using the task's evidence graph and rules.**

TAE-Bench evaluates LLM agents on 191 long-horizon multimodal tool-use tasks with real materials (receipts, charts, documents, spreadsheets, audio, code). Each task has an automatic checker for the final answer and an evidence graph whose rules label every tool call, so that the same correct answer can be compared by how the agent obtained it.

## Overview

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of TAE-Bench">
</p>

> **How TAE-Bench is built and scored.** (1) Tasks are composed, checked deterministically, and replayed. (2) Independent human solutions are merged and adjudicated into an evidence graph whose nodes pair a claim with a check. (3) Models run under a unified harness with a shared tool catalog, and each run is archived. (4) Every call receives one label from the recorded evidence: `Effective`, `Redundant`, `Repeat`, or `Error`. (5) We report accuracy, the effective interaction rate (EIR), and call scale and resources.

This repository contains the toolkit source code, the programs for running and scoring, the build configuration of the tool service and the task container, and aggregate and per-task results for the 27 models in the paper. The tasks (task prompts, materials, reference answers, checkers, and evidence graphs) and the tool model weights are on Hugging Face: [huggingface.co/datasets/SeerRay-Lab/TAE-Bench](https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench); download them after requesting access, as described in [Quick start](docs/quickstart.md).

## Tasks

| Source | Tasks |
| --- | ---: |
| Original (`benchmark/final/`, `benchmark/original/`, and 2 early tasks) | 106 |
| Adapted from public benchmarks (`benchmark/adapted/` and 9 early tasks) | 85 |
| **Total** | **191** |

Extracting the task package yields `benchmark/`: the task suite is at `benchmark/suites/teb191.json`, and the directory structure is described in `benchmark/README.md`. For the selection criteria see [`docs/release.md`](docs/release.md); for a complete example of one task see [`docs/task_example.md`](docs/task_example.md).

## Metrics

| Metric | Meaning |
| --- | --- |
| Accuracy | Tasks solved correctly / number of tasks in the reported task set; each task is judged only by whether the final answer is right or wrong |
| EIR | Among correctly answered runs, the proportion of tool calls that the evidence graph marks as effective |
| Steps | Number of tool calls per task |
| Tokens | Token usage per task |

For definitions see [`docs/metrics.md`](docs/metrics.md); for the evidence-graph rules see [`docs/evidence_protocol.md`](docs/evidence_protocol.md).

## Results

The 27 models each completed all 191 tasks, for a total of 5157 runs counted toward the results. The overall table on this page covers the full 191 tasks; there are 148 routine execution tasks and 43 strategy reasoning tasks. All models use the same harness (opencode 1.18.31), tool protocol, budget, and per-reply limit (32,000 tokens); some models' runs were carried out by partners.

**Tools/turn** = total tool calls in the same task set ÷ total number of conversation turns (including incorrectly answered runs), kept to two decimals; it expresses the number of calls per turn and does not mean the tools actually executed concurrently. **Size** is the officially disclosed parameter size, and MoE models are shown as "total parameters / parameters activated per token"; B = billion, T = trillion. Models whose size could not be verified or whose exact version could not be confirmed are recorded as `unknown`. DeepSeek is shown on the official 552B backbone basis; the source also discloses a 196B Engram, and figures of different modules are not merged; the active 8B·16B correspond to prefill and decode respectively. For the sources of the sizes and notes on versions, see [`model_sizes.csv`](results/model_sizes.csv).

Tokens are the sum of five components: input, cache read, cache write, output, and reasoning. Providers differ in tokenization, image accounting, and reasoning returns, so token figures are only for rough comparison.

**Cost estimate (2026-11-17, USD)**: **the 27 models total $3,209.71** (full 191 tasks, 5157 runs). Average cost = the model's total estimated cost on this task set ÷ number of tasks, including incorrectly answered runs. 25 models use the OpenRouter non-Batch base prices of that day. Doubao Pro/Lite use the [Volcano Engine official standard online prices](https://docs.volcengine.com/docs/ark/model-pricing?lang=zh), converted to USD at the latest available ECB rate, of **2026-11-16** (1 EUR = 1.1014 USD = 7.3425 CNY). Doubao is estimated at the current series' non-audio input and cache-hit prices for the original model version, with reasoning billed at the output price. Cache storage fees, long-context tiers, time-of-day discounts, and consumption of unselected requests are not counted, so this does not represent historical actual bills. For per-model total and average costs see the [cost details](results/cost_estimates.csv); for ranges and totals see the [cost totals](results/cost_totals.csv).

<p align="center">
  <img src="assets/accuracy_vs_eir.png" width="80%" alt="Accuracy vs. effective interaction rate">
</p>

> **Accuracy vs. effective interaction rate on all 191 tasks.** Each marker is one model; the dashed line is the Pareto frontier. Interactive version: [leaderboard](https://seerray-lab.github.io/TAE-Bench/).

### All 191 tasks

| Rank | Model | Size (total / active) | Accuracy | EIR | Steps | Tools/turn | Tokens | Avg. cost ($/task) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT-6 Astra | unknown | 86.9% (166/191) | 76.9% | 17.3 | 0.93 | 466K | 1.0405 |
| 2 | GPT-6.1 Terra | unknown | 85.9% (164/191) | 68.7% | 20.0 | 1.70 | 351K | 0.0802 |
| 3 | Kimi-K3.1-Pro | 2.8T / 104B | 84.8% (162/191) | 47.8% | 39.5 | 1.65 | 1.73M | 0.5112 |
| 4 | GPT-6.1 Sol | unknown | 83.8% (160/191) | 77.3% | 16.9 | 1.03 | 402K | 0.1491 |
| 5 | Claude Opus 5.5 | unknown | 81.7% (156/191) | 70.7% | 21.5 | 1.18 | 1.13M | 0.7336 |
| 6 | Claude Opus 5 | unknown | 79.6% (152/191) | 60.4% | 30.1 | 1.12 | 1.97M | 1.9859 |
| 7 | Qwen4-Max | 2.4T / 71B | 78.5% (150/191) | 55.5% | 35.6 | 1.26 | 2.25M | 0.4474 |
| 8 | Gemini-4-Argon | unknown | 73.8% (141/191) | 64.7% | 21.1 | 0.92 | 977K | 0.4743 |
| 9 | DeepSeek-V4.1-Flash | 552B / 8B·16B | 72.3% (138/191) | 35.2% | 60.2 | 1.20 | 5.05M | 0.0653 |
| 10 | Qwen3.8-Max | 2.4T / 95B | 71.2% (136/191) | 51.5% | 38.1 | 1.18 | 3.55M | 1.4485 |
| 11 | Hunyuan hy4 | unknown | 71.2% (136/191) | 42.8% | 45.1 | 1.18 | 3.61M | 0.2598 |
| 12 | Qwen3.8-Flash | unknown | 70.7% (135/191) | 49.9% | 49.1 | 1.09 | 5.75M | 0.1379 |
| 13 | MiMo-V2.6-Pro | 1.02T / 42B | 70.7% (135/191) | 48.8% | 44.6 | 1.29 | 4.32M | 0.1590 |
| 14 | Kimi-K3 | 2.8T / 104B | 68.6% (131/191) | 52.6% | 49.9 | 1.21 | 4.92M | 1.7661 |
| 15 | GPT-6 Sol | unknown | 66.0% (126/191) | 70.0% | 21.8 | 1.45 | 444K | 0.2172 |
| 16 | Claude Haiku 5.5 | unknown | 66.0% (126/191) | 61.2% | 26.7 | 1.26 | 1.56M | 0.0365 |
| 17 | GLM-5.3-Flash | 320B / 18B | 66.0% (126/191) | 51.1% | 45.8 | 1.21 | 4.60M | 0.1424 |
| 18 | Claude Sonnet 5.5 | unknown | 61.3% (117/191) | 71.1% | 17.3 | 1.28 | 665K | 0.2492 |
| 19 | Gemini-3.8-Flash | unknown | 58.6% (112/191) | 39.0% | 57.2 | 0.97 | 2.72M | 0.5340 |
| 20 | MiniMax-M3 | 428B / 23B | 58.6% (112/191) | 36.9% | 62.0 | 1.18 | 7.47M | 0.5899 |
| 21 | MiMo-V2.6-Flash | 309B / 15B | 55.5% (106/191) | 46.4% | 41.8 | 1.37 | 3.01M | 0.0716 |
| 22 | MiniMax-M3.1-Flash | 428B / 23B | 55.5% (106/191) | 41.2% | 55.3 | 1.20 | 5.25M | 0.1385 |
| 23 | Claude Sonnet 5 | unknown | 55.0% (105/191) | 59.1% | 41.8 | 1.33 | 2.40M | 0.9513 |
| 24 | GPT-6 Luna | unknown | 46.1% (88/191) | 59.4% | 27.9 | 1.57 | 719K | 0.0192 |
| 25 | Doubao-Seed-2.1-Lite | unknown | 42.4% (81/191) | 59.3% | 42.7 | 1.10 | 2.53M | 0.1258 |
| 26 | Gemini3.1 Pro | unknown | 42.4% (81/191) | 49.3% | 47.7 | 0.96 | 2.14M | 3.7387 |
| 27 | Doubao-Seed-2.1-Pro | unknown | 38.7% (74/191) | 55.9% | 40.6 | 0.96 | 2.37M | 0.7317 |

<p align="center">
  <img src="assets/efficiency.png" width="100%" alt="Similar accuracy, different cost">
</p>

> **Similar accuracy, different cost.** Accuracy of the 27 models against mean calls, rounds, and recorded tokens per task, for (a) routine and (b) strategy tasks. Means include failed runs; token accounting differs across providers.

### By cognitive-demand grouping

Tasks are grouped by the cognitive operations they require; for the criteria and annotation process see [Cognitive-demand grouping](docs/release.md#cognitive-demand-grouping), and for per-task labels and rationales see [`docs/cognitive_demand.csv`](docs/cognitive_demand.csv).

**Routine execution (148 tasks)**: all core deliverables can be completed with given rules, standard methods, computation in a known model, routine measurement, or file handling.

| Rank | Model | Size (total / active) | Accuracy | EIR | Steps | Tools/turn | Tokens | Avg. cost ($/task) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT-6 Astra | unknown | 93.2% (138/148) | 81.8% | 14.7 | 0.93 | 331K | 0.7551 |
| 2 | GPT-6.1 Sol | unknown | 93.2% (138/148) | 79.9% | 14.9 | 1.09 | 282K | 0.1112 |
| 3 | GPT-6.1 Terra | unknown | 93.2% (138/148) | 72.1% | 18.6 | 2.07 | 224K | 0.0608 |
| 4 | Kimi-K3.1-Pro | 2.8T / 104B | 90.5% (134/148) | 50.7% | 32.9 | 2.04 | 827K | 0.2716 |
| 5 | Claude Opus 5.5 | unknown | 87.8% (130/148) | 75.6% | 17.8 | 1.27 | 743K | 0.4846 |
| 6 | Qwen4-Max | 2.4T / 71B | 87.8% (130/148) | 57.2% | 29.4 | 1.40 | 1.15M | 0.2924 |
| 7 | Claude Opus 5 | unknown | 87.2% (129/148) | 64.6% | 23.8 | 1.18 | 1.07M | 1.1275 |
| 8 | Gemini-4-Argon | unknown | 83.8% (124/148) | 66.1% | 21.1 | 0.92 | 893K | 0.4121 |
| 9 | MiMo-V2.6-Pro | 1.02T / 42B | 83.8% (124/148) | 49.7% | 38.0 | 1.40 | 2.44M | 0.1193 |
| 10 | Qwen3.8-Flash | unknown | 81.8% (121/148) | 51.9% | 36.5 | 1.15 | 2.13M | 0.0634 |
| 11 | DeepSeek-V4.1-Flash | 552B / 8B·16B | 81.1% (120/148) | 37.1% | 50.8 | 1.30 | 2.86M | 0.0440 |
| 12 | Hunyuan hy4 | unknown | 80.4% (119/148) | 44.5% | 40.8 | 1.26 | 2.37M | 0.1936 |
| 13 | Qwen3.8-Max | 2.4T / 95B | 79.7% (118/148) | 53.8% | 30.5 | 1.26 | 1.51M | 0.7541 |
| 14 | Kimi-K3 | 2.8T / 104B | 78.4% (116/148) | 54.3% | 36.6 | 1.36 | 1.55M | 0.7210 |
| 15 | Claude Haiku 5.5 | unknown | 77.7% (115/148) | 63.2% | 23.7 | 1.41 | 1.09M | 0.0274 |
| 16 | GLM-5.3-Flash | 320B / 18B | 76.4% (113/148) | 52.9% | 37.1 | 1.32 | 1.98M | 0.0627 |
| 17 | GPT-6 Sol | unknown | 75.0% (111/148) | 72.2% | 19.9 | 1.72 | 296K | 0.1621 |
| 18 | Gemini-3.8-Flash | unknown | 68.9% (102/148) | 40.0% | 48.9 | 0.96 | 2.09M | 0.4539 |
| 19 | Claude Sonnet 5.5 | unknown | 66.9% (99/148) | 74.1% | 15.7 | 1.41 | 481K | 0.1898 |
| 20 | MiMo-V2.6-Flash | 309B / 15B | 66.2% (98/148) | 47.0% | 39.6 | 1.46 | 1.95M | 0.0654 |
| 21 | MiniMax-M3 | 428B / 23B | 66.2% (98/148) | 38.8% | 49.3 | 1.25 | 3.43M | 0.3038 |
| 22 | MiniMax-M3.1-Flash | 428B / 23B | 65.5% (97/148) | 42.4% | 46.6 | 1.29 | 3.01M | 0.0898 |
| 23 | Claude Sonnet 5 | unknown | 64.9% (96/148) | 61.2% | 37.4 | 1.49 | 1.67M | 0.6951 |
| 24 | GPT-6 Luna | unknown | 53.4% (79/148) | 61.3% | 24.6 | 1.92 | 380K | 0.0124 |
| 25 | Doubao-Seed-2.1-Lite | unknown | 51.4% (76/148) | 60.6% | 34.0 | 1.18 | 1.50M | 0.0863 |
| 26 | Gemini3.1 Pro | unknown | 50.0% (74/148) | 50.4% | 40.0 | 0.95 | 1.54M | 2.8616 |
| 27 | Doubao-Seed-2.1-Pro | unknown | 48.0% (71/148) | 56.9% | 33.2 | 0.96 | 1.62M | 0.5528 |

**Strategy reasoning (43 tasks)**: at least one core deliverable requires inferring a structure or cause that is not given, judging among competing explanations on the evidence, or constructing and verifying a plan.

| Rank | Model | Size (total / active) | Accuracy | EIR | Steps | Tools/turn | Tokens | Avg. cost ($/task) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT-6 Astra | unknown | 65.1% (28/43) | 52.4% | 26.2 | 0.93 | 934K | 2.0229 |
| 2 | Kimi-K3.1-Pro | 2.8T / 104B | 65.1% (28/43) | 33.9% | 62.4 | 1.22 | 4.85M | 1.3359 |
| 3 | GPT-6.1 Terra | unknown | 60.5% (26/43) | 50.2% | 24.8 | 1.16 | 785K | 0.1469 |
| 4 | Claude Opus 5.5 | unknown | 60.5% (26/43) | 46.2% | 34.2 | 1.04 | 2.46M | 1.5907 |
| 5 | Claude Opus 5 | unknown | 53.5% (23/43) | 36.9% | 51.6 | 1.03 | 5.08M | 4.9405 |
| 6 | GPT-6.1 Sol | unknown | 51.2% (22/43) | 60.6% | 23.9 | 0.92 | 813K | 0.2797 |
| 7 | Qwen4-Max | 2.4T / 71B | 46.5% (20/43) | 44.6% | 57.1 | 1.06 | 6.04M | 0.9809 |
| 8 | Claude Sonnet 5.5 | unknown | 41.9% (18/43) | 54.6% | 22.6 | 1.05 | 1.30M | 0.4537 |
| 9 | Qwen3.8-Max | 2.4T / 95B | 41.9% (18/43) | 36.1% | 64.3 | 1.07 | 10.57M | 3.8387 |
| 10 | DeepSeek-V4.1-Flash | 552B / 8B·16B | 41.9% (18/43) | 22.3% | 92.7 | 1.06 | 12.58M | 0.1386 |
| 11 | Gemini-4-Argon | unknown | 39.5% (17/43) | 54.9% | 21.2 | 0.93 | 1.27M | 0.6882 |
| 12 | Hunyuan hy4 | unknown | 39.5% (17/43) | 30.6% | 59.8 | 1.03 | 7.90M | 0.4879 |
| 13 | GPT-6 Sol | unknown | 34.9% (15/43) | 53.5% | 28.4 | 1.05 | 954K | 0.4070 |
| 14 | Kimi-K3 | 2.8T / 104B | 34.9% (15/43) | 39.6% | 95.8 | 1.06 | 16.50M | 5.3631 |
| 15 | Qwen3.8-Flash | unknown | 32.6% (14/43) | 32.7% | 92.4 | 1.03 | 18.19M | 0.3943 |
| 16 | MiniMax-M3 | 428B / 23B | 32.6% (14/43) | 23.4% | 105.6 | 1.08 | 21.39M | 1.5744 |
| 17 | GLM-5.3-Flash | 320B / 18B | 30.2% (13/43) | 34.8% | 75.7 | 1.07 | 13.58M | 0.4169 |
| 18 | Claude Haiku 5.5 | unknown | 25.6% (11/43) | 41.2% | 36.9 | 1.01 | 3.21M | 0.0678 |
| 19 | MiMo-V2.6-Pro | 1.02T / 42B | 25.6% (11/43) | 39.4% | 67.5 | 1.12 | 10.79M | 0.2953 |
| 20 | Gemini-3.8-Flash | unknown | 23.3% (10/43) | 28.7% | 85.7 | 0.98 | 4.86M | 0.8095 |
| 21 | GPT-6 Luna | unknown | 20.9% (9/43) | 42.2% | 39.6 | 1.13 | 1.89M | 0.0427 |
| 22 | Claude Sonnet 5 | unknown | 20.9% (9/43) | 37.1% | 57.0 | 1.08 | 4.91M | 1.8332 |
| 23 | MiniMax-M3.1-Flash | 428B / 23B | 20.9% (9/43) | 28.2% | 85.3 | 1.06 | 12.93M | 0.3060 |
| 24 | MiMo-V2.6-Flash | 309B / 15B | 18.6% (8/43) | 39.4% | 49.1 | 1.17 | 6.66M | 0.0932 |
| 25 | Gemini3.1 Pro | unknown | 16.3% (7/43) | 37.8% | 74.4 | 0.97 | 4.19M | 6.7575 |
| 26 | Doubao-Seed-2.1-Lite | unknown | 11.6% (5/43) | 39.1% | 72.6 | 1.01 | 6.10M | 0.2616 |
| 27 | Doubao-Seed-2.1-Pro | unknown | 7.0% (3/43) | 33.0% | 65.8 | 0.97 | 4.93M | 1.3474 |

For aggregate results see [`results/summary.csv`](results/summary.csv) and the [results notes](results/README.md). Steps and tokens are averages over the tasks measured; when accuracy is equal, the model with the higher EIR ranks first.

### Per-task results

<p align="center">
  <a href="assets/per_task_results.png"><img src="assets/per_task_results.png" width="100%" alt="Which tasks each model solves"></a>
</p>

> **Which tasks each model solves.** Rows are the 27 models, ordered by tasks solved; columns are the 191 tasks, grouped into the eight task domains, with routine tasks before strategic ones and each group ordered by how many models solve the task. A filled cell is a correct run, shaded by its EIR. Click the figure to open it at full size; [`assets/per_task_results.pdf`](assets/per_task_results.pdf) is a vector version for unlimited zoom.

The result of every model on every task (solved or not, steps, EIR, task type, domain and subdomain) is in [`results/per_task.csv`](results/per_task.csv).

## Toolkit

TAE-Bench's toolkit `teb-tools` is provided with its source in this repository and exposes interfaces through MCP (`/mcp`) and REST (`/v1/tools/{name}`). The model under test calls tools through MCP and processes materials in `/workspace` of the task container; the tool service records call traces and per-step snapshots for the runner's scoring and evidence-graph labeling.

| Tool | What it does | Typical use |
| --- | --- | --- |
| 📖 `read` | Reads text, lists directories, and can also view images | View a ticket body, code, or a receipt photo |
| 📝 `write` | Creates a file or fully overwrites one | Write calculation results as a CSV report |
| ✏️ `edit` | Replaces an exact piece of text in a file | Fix a wrong condition in code or change a configuration |
| 🗂️ `glob` | Finds files by name or wildcard | Find all PDFs or the bills of a given month |
| 🔎 `grep` | Searches text files for keywords or regular expressions | Locate errors in logs or functions in code |
| 💻 `shell` | Runs Bash commands in the task container | Unpack files, query SQLite, run programs |
| 🐍 `python` | Runs Python in the task container, with data-analysis and scientific-computing libraries | Aggregate a table with pandas, fit parameters with scipy |
| 📄 `document` | Reads, searches, and renders PDF, Word, and PPT page by page; reads Excel cells and formulas | Look up contract clauses, view scanned pages, read a specified region of a financial sheet |
| 🔤 `text_stats` | Counts characters and word frequencies, matches text, compares differences, or checks suspected typos | Check word limits, find repeated content and text changes |
| 🔠 `ocr` | Recognizes Chinese and English text in images, returning text-box positions and confidence | Read receipt amounts and labels in screenshots |
| 🗃️ `rag_search` | Retrieves relevant passages from a local document collection, returning file, page, and position | Find relevant clauses in a set of policies or regulations |
| 📏 `ruler` | Measures distances, angles, areas, and perimeters in images; converts to real units given a scale | Measure lengths by a drawing's scale, measure the area of a region in a figure |
| 🔳 `barcode_decode` | Decodes QR codes and barcodes in images, returning content and position | Read an e-invoice QR code or a product barcode |
| 📍 `exif` | Reads metadata of photos, audio, and video; missing fields return null | Check a photo's capture time, GPS location, or a recording's duration |
| 🎨 `pixel_stats` | Computes the color, brightness, contrast, and share of a specified color in an image region | Compare the brightness of two regions, compute the proportion covered by a color |
| 🔍 `object_detect` | Detects, localizes, and counts objects from a text description, returning boxes and confidence | Box the vehicles or pedestrians in an image |
| 📊 `chart_extract` | Extracts a chart image into a title, headers, and data rows | Extract a data table from a bar or line chart |
| 🔬 `zoom` | Crops and enlarges part of an image, with an optional coordinate grid overlay | Read small text, legends, or curve intersections |
| 🖌️ `color_picker` | Reads the RGB, HEX, HSV, and Lab color of a specified pixel or small region | Sample the colors of a wall and a color card, check legend color values |
| 🎙️ `asr` | Transcribes speech in audio or video into text, with segment- or word-level timestamps | Extract decisions from a meeting recording, read a color code from a spoken order |
| 🥁 `audio_beat` | Analyzes the BPM, beats, downbeat times, and rhythmic stability of music | Measure the tempo of a piece of music, locate the time of each beat |
| 🧮 `calculator` | Evaluates numeric expressions, supporting exact fractions, math functions, and statistics | Compute ratios, interest, and means while avoiding accumulated decimal error |
| 📅 `datetime_calc` | Computes date differences, time-zone conversions, and business days, with holiday calendars | Compute a reimbursement deadline, convert local time to UTC |
| ⚖️ `unit_convert` | Converts physical units such as length, area, temperature, and speed | Convert inches to centimeters, square feet to square meters |
| 💱 `currency_convert` | Converts currencies at the most recent ECB reference rate on or before a specified date | Convert expenses in different currencies into a single currency |
| 🔐 `hash_codec` | Computes hashes of files or text, and encodes/decodes Base64, hexadecimal, etc. | Check a SHA-256 attestation, compute the MD5 of a delivered file |
| 🌐 `web_fetch` | Reads the body of a web page and searches snippets within it, or downloads PDFs and images | Read the rules at a given link, save web-page attachments |
| 🗺️ `poi_search` | Searches map places, queries nearby facilities, reverse-looks-up addresses, or converts coordinate systems | Check places near a photo's GPS position, query facilities around a location |
| ✅ `submit_answer` | Submits the final answer in the fields the task specifies and ends the task | Submit a computed amount, a judgment, and the path of a delivered file |

Speech transcription, OCR, object detection, chart extraction, and typo checking involve model estimates; key text and values should be checked against the original materials.

The service registers 31 interfaces in total. The current evaluation protocol 4 disables `web_search` and `image_search`, so the online protocol has 29 interfaces available; local-only additionally disables `web_fetch` and `poi_search`, leaving 27. All of these counts include `submit_answer`; when presented to the model, the names carry a `teb_` prefix. For the full list and protocol notes see the [environment notes](docs/environment.md#tool-service).

The tool implementations are in [`services/tools_docker/src/teb_tools/`](services/tools_docker/src/teb_tools/), the interface entry point is [`server.py`](services/tools_docker/src/teb_tools/server.py), and the build configuration and dependencies are in [`services/tools_docker/`](services/tools_docker/). The task container's execution service is in [`services/exec_docker/`](services/exec_docker/), and the allowed-tool list is defined in [`runner/policy.py`](runner/policy.py). For installation, startup, and run examples see [Quick start](docs/quickstart.md).

Some tools depend on local models: Whisper for speech recognition, BGE-M3 for retrieval, DePlot for chart extraction, and Grounding DINO for object detection, plus Chinese error-correction and beat-detection models. Git provides a [weights manifest](services/models/manifest.json) and a download script; the packaged weights can also be downloaded from Hugging Face, see the [tool model weights notes](docs/environment.md#tool-model-weights). For the response cache of networked tasks and how to install it, see [`release_assets/net_cache/`](release_assets/net_cache/README.md).

## Quick start

Requires Linux x86_64, Docker, Python 3.10+, and Node.js.

```bash
bash scripts/setup.sh                              # create .venv, install dependencies, generate .env
hf download SeerRay-Lab/TAE-Bench tasks/teb191_tasks.tar.zst SHA256SUMS --repo-type dataset --local-dir hf
tar --zstd -xf hf/tasks/teb191_tasks.tar.zst       # task package; extracts benchmark/
.venv/bin/python -m runner doctor --offline        # check the environment
.venv/bin/python -m runner list --suite teb191     # list the 191 tasks
```

For starting the tool service, configuring models, and running see [`docs/quickstart.md`](docs/quickstart.md); for environment details see [`docs/environment.md`](docs/environment.md); for parallel multi-model evaluation and scoring see [`docs/running_parallel.md`](docs/running_parallel.md).

## Repository contents

| Location | Content |
| --- | --- |
| `benchmark/` | The 191 tasks and the task suite (extracted here after downloading the task package from Hugging Face; not in Git) |
| `runner/` | Runs a task, scores it, and labels each step by the evidence graph |
| `services/` | Tool service and task container |
| `utils/` | Parallel evaluation, score aggregation, reference-solution replay, environment self-check |
| `release_assets/net_cache/` | Recorded web-page cache for networked tasks |
| `docs/` | Selection record, cognitive-demand grouping, metrics, evidence-graph protocol, run-result classification, known issues |
| `results/` | Aggregate scores, per-task results and cost estimates for the 27 models |
| `assets/` | Figures used in this README |

For known issues see [`docs/known_issues.md`](docs/known_issues.md).

## Citation

If you use TAE-Bench, please cite the [paper](https://arxiv.org/abs/2611.38972):

```bibtex
@article{liu2026taebench,
  title   = {Beyond Task Success: A Tool-Use Agent Efficiency Benchmark},
  author  = {Liu, Yu and
            Tan, Yuedong and
            Liu, Zhilin and
            Yang, Zhiwei and
            Deng, Zheyuan and
            Feng, Hanqi and
            Zhang, Wenxiao and
            Peng, Kunyu and
            Timofte, Radu and
            LI, Youxing and
            Peng, Zixiang and
            Wen, Di and
            Zheng, Junwei and
            Liu, Ruiping and
            Chen, Yufan and
            Zhao, Guobin and
            Wu, Minheng and
            Guo, Wenhao and
            Ma, Zhiyuan and
            Kong, Weitong and
            Zhang, Ruodi and
            Sun, Haiwen and
            Meng, Jiazhen and
            Lyu, Qingshuo and
            Li, Yanjing and
            Qian, Tingli and
            Qi, Xuan and
            Zhang, Chenhao and
            Xi, Xiuwen and
            Zhang, Shaojie and
            Fu, Pei and
            Hong, Jin B. and
            Liu, Yanbing and
            Luan, Jian and
            Poczos, Barnabas and
            Li, Li Erran},
  journal = {arXiv preprint arXiv:2611.38972},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.38972}
}
```

## License

The code is released under [Apache-2.0](LICENSE). For the licenses of the task package and tool weights see the [Hugging Face dataset card](https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench): the parts we wrote (task prompts, reference answers, reference solutions, checkers, evidence graphs, and original materials) are released under CC BY 4.0; adapted tasks and third-party materials keep the licenses of their original sources, with the sources given in `source_benchmark`, `source_task`, and `license_notes` of each task's `task.yaml`; model weights keep their own licenses.
