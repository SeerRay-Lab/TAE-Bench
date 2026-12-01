# Task selection

## Composition

| | Tasks |
| --- | ---: |
| Original | 106 |
| Adapted | 85 |
| Long-horizon tasks (minimum steps ≥ 6) | 168 |
| Short tasks | 23 |
| Routine execution / strategy reasoning (cognitive-demand grouping) | 148 / 43 |

- **Minimum steps**: the number of tool calls that the evidence graph marks as required when the reference solution is replayed (submission excluded).
- **Cognitive-demand grouping**: see [Cognitive-demand grouping](#cognitive-demand-grouping) below.

Sources of the adapted tasks: SpreadsheetBench 2 (19), Terminal-Bench 2.0/4.0 (15), Humanity's Last Exam (13), Terminal-Bench-Science 0.1 (13), FINCH (9), Toolathlon (6), τ²/τ³-bench (5), GDPval (2), FinQA, Spider 2.0, SROIE (1 each). Of these, 62 have the same task prompt, materials, and answer as the source task; the other 23 add materials and requirements from the same source on top of the source task.

## Cognitive-demand grouping

The 191 tasks are divided into two groups by the cognitive operations the task requires. Task length, number of tool calls, number of files, and modality do not by themselves determine the category.

| Group | Criterion | Tasks |
| --- | --- | ---: |
| Routine execution (routine) | All core deliverables can be completed with rules given in the task, unambiguous standard methods, computation in a known model (including back-solving and root finding within a determined model), routine measurement, or file handling | 148 |
| Strategy reasoning (strategic) | At least one core deliverable requires inferring a structure, relation, or cause that the materials do not give, judging among competing explanations on the evidence, or constructing and verifying a plan under mutually constraining conditions | 43 |

- **Basis**: it draws on the distinction of cognitive demand in the OECD PISA 2018 science framework (routine procedures and concept application, as against strategic analysis, evidence evaluation, and planning), and on the use of Webb's Depth of Knowledge (DOK): it looks at the cognitive operations required, not at the verbs in the task prompt or at the time taken. The two-way split is this benchmark's operationalization, not an official scale of either framework.
- **Required operations only**: optional complex steps in the reference solution do not raise the category; writing code, audio, or images does not by itself determine the category.
- **Labelling rules**: each task is labelled against the rules in [`cognitive_demand_rubric.json`](cognitive_demand_rubric.json), which were fixed before labelling (simple / hard correspond to routine execution / strategy reasoning).
- **Per-task record**: [`cognitive_demand.csv`](cognitive_demand.csv) lists, for each task, the category, whether it is a borderline task (67), the required operations, the rationale, why it does not belong to the other group, and the evidence locations. Evidence locations are relative to the task directory; `prompt` refers to the task prompt in `task.yaml`, and `gold/gold_calls.yaml` holds the calls of the reference solution.
- **Scope**: the grouping describes the cognitive operations a task requires, not an empirical difficulty, and is used as a descriptive stratification of the results.

## Selection criteria

Every task satisfies:

1. The reference solution is replayed in the real environment and the checker gives full marks;
2. Every required call of the reference solution is marked effective by the evidence graph;
3. Three human experts independently solve each task in full; humans author the nodes and support relations of its evidence graph and review each check, and every graph receives final human review.

For each task's source, length, minimum steps and cognitive-demand label, see [`selection.csv`](selection.csv).

## Integrity

The runner writes each task's identity hashes (task prompt, answer, checker, evidence graph, rules, etc.) into the run record and checks them against the current task files at scoring time; by default, a run made before the task files changed cannot be scored. The task package and the tool model weights package on Hugging Face come with `SHA256SUMS`. The evaluation protocol is protocol version 4, and the harness is opencode 1.18.31.
