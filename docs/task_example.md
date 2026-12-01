# What a task looks like: expense audit

[Back to home](../README.md)

A task in the extracted package, such as `benchmark/final/real_rcpt_dup_claims/`, has a prompt, source materials, an answer checker, and a graph for attributing evidence to tool calls.

| Path | Purpose |
| --- | --- |
| `task.yaml` | Prompt, answer schema, and evaluation budget |
| `materials/` | Inputs copied into the model's `/workspace` |
| `gold/answer.json` and `gold/checker.py` | Reference answer and scoring rules |
| `gold/gold_calls.yaml` | Instructions for replaying one reference solution |
| `gold/evidence.yaml` and `gold/rules/` | Evidence nodes, dependencies, and node checks |

In a fictional example, a claim for 42 units has a receipt total of 30 units. The governing policy caps the payable amount at the lower figure. The evidence graph can credit calls that retrieve the policy, read the receipt, or correctly calculate the payable amount. The answer checker separately verifies the submitted amount and claim identifiers.

The model receives the prompt and materials. Scoring and labeling use the contents of `gold/` on the host. To execute the reference instructions, follow [Reference replay](running_parallel.md#7-environment-acceptance-replaying-reference-solutions). Recorded reference executions (`gold_path.jsonl`) and their summaries (`gold_summary.json`) are generated locally.
