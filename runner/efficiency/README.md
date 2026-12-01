# Efficiency judgment: evidence graph

For the protocol see [`docs/evidence_protocol.md`](../../docs/evidence_protocol.md). Each task's evidence graph is at `benchmark/<task>/gold/evidence.yaml`, and its rule scripts are in `benchmark/<task>/gold/rules/`.

| File | Purpose |
| --- | --- |
| `evidence.py` | Protocol implementation: loading and validating the evidence graph, answer_match, rule_check, and per-step environment state |
| `match_steps.py` | Per-step judgment (`错误` (error) / `重复` (repeat) / `有效` (effective) / `冗余` (redundant)); the official labeler is its `label_run` |
| `session_steps.py` | Extracts, from opencode's session.json, each step as the model actually saw it |
| `enablers.py` | A step whose product is used by an effective step is also marked effective |
| `denial.py` | A value that the step's own text denies does not count as a hit |
| `view_gates.py` | Unified judgment of what a viewing step actually displayed |
| `provenance.py` | Traces which task material a model-generated image came from (for use by rule scripts) |
| `cover_lib.py` | Judgment functions shared by rule scripts |
| `backtrace.py` | Old labeling implementation, not used by the official labeler |

```bash
.venv/bin/python -B runner/efficiency/match_steps.py benchmark/<task>/gold/evidence.yaml <run_dir>   # judge one run step by step
```

Per-step state snapshots are written by the tool service (`services/tools_docker/src/teb_tools/core/snapshots.py`) and saved under `snapshots/` in the run directory after the run ends.
