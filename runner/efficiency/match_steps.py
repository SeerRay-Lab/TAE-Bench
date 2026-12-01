"""Label every step of a run against a task's evidence graph (protocol: docs/evidence_protocol.md).

    python3 runner/efficiency/match_steps.py benchmark/<task>/gold/evidence.yaml results/<run_id>/ [--json out.json]

Steps are what the model saw: the harness's session export (session.json, see session_steps.py) when the run has
one; otherwise the tool server's log (steps.jsonl). For state rules, snapshots/ holds the machine state per step. Labels, first rule
that applies:
  错误   the call failed (also a python / shell call whose process exited non-zero and whose output satisfied no node)
  重复   same tool and arguments as an earlier step (that step succeeded and returned the same output)
  有效   the first step of the run that satisfies the check of a node;
         or an 有效 step later in the run used what it produced: a file it
         wrote (the latest version before the use), or a file / directory name its listing first revealed
         (an ocr step that returned no image is no view of an image - imageless_ocr_gate; a step whose
         process died with a traceback created only the directories it is shown to have created - failed_producer_gate)
  冗余   everything else
Also reported: the nodes no step satisfied (leaves on a path the run did not take, or conclusions the model reached
in its own reasoning; neither is an error).
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import State, StateUnavailable, _denial, isolate_task, load, node_hit, validate  # noqa: E402
from session_steps import load_session_steps  # noqa: E402
import view_gates  # noqa: E402
# loaded with this module, not first at the credit() call: a rule may import another copy of runner/
# (e.g. a task checker importing runner.evaluate) and so put that copy's runner/efficiency first on sys.path
import enablers  # noqa: E402,F401


# the tool channel reports "completed" for a python / shell call whose process exits non-zero (the
# tool returns the output followed by "(exit code N)"). Such a call is not a completed piece of work: an identical call
# after it is the real work, not a 重复.
_EXIT_FAILED = re.compile(r"\(exit code (?!0\))-?\d+\)\s*$")


def _process_failed(step: dict) -> bool:
    return step.get("tool") in ("python", "shell") and bool(_EXIT_FAILED.search((step.get("output") or "")[-200:]))


# An OCR step returns text (and boxes / lines with coordinates), never an image, but
# provenance.shows() counted an ocr of a material as a view of it, so a node meaning "looked at this image" was met by an
# ocr whatever text it returned. Such an ocr is not a view of the image; what its text says still counts for the nodes
# that check that text (a node about reading the image's text keeps its hit).
def _textless(step: dict) -> dict:
    """The ocr step as if it had recognised no text: same call, same region / size fields, no text, boxes or lines."""
    out = step.get("output") or ""
    try:
        data = json.loads(out)
    except ValueError:
        data = None
    if isinstance(data, dict):
        data = dict(data)
        for key, empty in (("text", ""), ("box_count", 0), ("boxes", []), ("lines", [])):
            if key in data:
                data[key] = empty
        out = json.dumps(data, ensure_ascii=False)
    else:
        out = ""
    return {**step, "output": out}


_OCR_WORD = re.compile(r"(?<![A-Za-z])ocr(?![A-Za-z])", re.I)
_NAMES_OCR: dict = {}


def _rule_names_ocr(script: Path) -> bool:
    """The node's own rule script names OCR (docstring, comment or code, e.g. "crop/zoom/OCR covering the axis"): its
    author decided how an ocr counts for this node, so the gate leaves it alone."""
    if script not in _NAMES_OCR:
        try:
            _NAMES_OCR[script] = bool(_OCR_WORD.search(script.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            _NAMES_OCR[script] = True       # unreadable: keep the hit
    return _NAMES_OCR[script]


def _ocr_view_only(node, step, steps, index, snapshots, base, run_cache) -> bool:
    """True if this rule_check hit of an ocr step that returned no image comes only from provenance.shows() counting
    the ocr as a view of an image: the node's rule script does not name OCR at all, the rule no longer holds when shows() does not
    count the ocr, and it still holds when the ocr's text is taken away (a rule that needs the recognised text keeps its
    hit). Both re-checks run on a fresh per-run cache (sharing only provenance's run trace), so nothing they compute
    reaches the real labelling; any error keeps the hit."""
    import provenance
    if _rule_names_ocr(base / node["check"]["script"]):
        return False

    def fresh():
        keep = {k: v for k, v in run_cache.items() if k == "provenance._Trace"}
        return State(snapshots, step["step"], base, history=steps[:index + 1], cache=keep)
    try:
        provenance.IMAGELESS_OCR_VIEWS = False
        try:
            if node_hit(node, step, fresh(), base):
                return False            # the rule accepts the ocr on its own terms
        finally:
            provenance.IMAGELESS_OCR_VIEWS = True
        return bool(node_hit(node, _textless(step), fresh(), base))
    except Exception:  # noqa: BLE001 - incl. StateUnavailable: keep the hit
        return False


def _task_prompt(graph_path: Path):
    """The prompt of the task that owns <task>/gold/evidence.yaml (None if there is no readable task.yaml)."""
    try:
        import yaml
        spec = yaml.safe_load((Path(graph_path).resolve().parent.parent / "task.yaml").read_text())
    except (OSError, ValueError, ImportError):
        return None
    except Exception:  # noqa: BLE001 - yaml errors
        return None
    prompt = spec.get("prompt") if isinstance(spec, dict) else None
    return prompt if isinstance(prompt, str) else None


def label_run(graph_path: Path, run_dir: Path, same_output_repeat: bool = True, enabling_credit: bool = True,
              first_hit_only: bool = True, exit_code_failure: bool = True, imageless_ocr_gate: bool = True,
              failed_producer_gate: bool = True, denial_not_true_header: bool = True) -> dict:
    """same_output_repeat: an identical call is 重复 only if its output is identical too (a re-run after an edit is new work).
    On by default; False turns the rule off.
    exit_code_failure (False turns this rule off): a python / shell call whose process exited non-zero does not enter
    the set of calls already made, and is 错误 unless its output satisfied a node (what it printed before failing was seen
    by the model and still counts).
    enabling_credit: apply enablers.credit after node matching.
    first_hit_only: every node counts only for the first step that satisfies it.
    imageless_ocr_gate (False turns this rule off): an ocr step that returned no image does
    not satisfy a rule_check node through provenance.shows() alone, unless the node's rule script names OCR itself (see
    _ocr_view_only); such dropped nodes are listed in the row's "ocr_not_view".
    failed_producer_gate (False turns this rule off): enablers.credit does not take a
    directory as created by a step whose process died with a traceback unless that is shown to have happened (see
    enablers.credit).
    denial_not_true_header (False turns this rule off): a line the step's own text opens
    with "NOT TRUE:" / "UNTRUE:" (upper case) denies the claim typed after it (denial.NOT_TRUE_HEADER)."""
    # the denial switch is a module setting of denial.py (rules call evidence._denial() too); set it
    # for this run only
    den = _denial()
    before = den.NOT_TRUE_HEADER
    den.set_not_true_header(denial_not_true_header)
    try:
        return _label_run(graph_path, run_dir, same_output_repeat, enabling_credit, first_hit_only, exit_code_failure,
                          imageless_ocr_gate, failed_producer_gate, denial_not_true_header)
    finally:
        den.set_not_true_header(before)


def _label_run(graph_path, run_dir, same_output_repeat, enabling_credit, first_hit_only, exit_code_failure,
               imageless_ocr_gate, failed_producer_gate, denial_not_true_header) -> dict:
    isolate_task(Path(graph_path).parent)  # the task that owns this graph's gold/ folder
    nodes = load(graph_path)
    base = graph_path.parent
    problems = validate(nodes, base)
    if problems:
        raise SystemExit("证据图不合法:\n  " + "\n  ".join(problems))
    steps = load_session_steps(run_dir)
    source = "session.json"
    if steps is None:
        steps = [json.loads(l) for l in (run_dir / "steps.jsonl").read_text().split("\n") if l.strip()]  # not splitlines(): U+0085 in tool output
        source = "steps.jsonl"
    # a call the server never received (no step number) is still a step the model took: it failed
    steps = [s for s in steps if s.get("tool") != "submit_answer" and (s.get("step") is not None or source == "session.json")]
    for s in steps:
        if s.get("step") is None:
            s["ok"] = False
    snapshots = run_dir / "snapshots" if (run_dir / "snapshots").is_dir() else None
    # view_gates.py: REST logs keep returned images as server paths - give the rules the pixels the
    # model saw; a view of an overwritten image / PDF material satisfies no node unless the provenance trace attributes
    # it; a view that returned only (almost) uniform images satisfies no rule_check node
    task_dir = Path(graph_path).resolve().parent.parent
    if source == "steps.jsonl":
        view_gates.convert_server_images(steps, run_dir, snapshots, task_dir, State)
    gates = view_gates.Gates(task_dir, snapshots, steps)
    found: dict[str, int] = {}
    unknown: set[str] = set()
    seen_calls: set[str] = set()
    rows = []
    run_cache: dict = {}   # shared by all steps of this run (helpers that trace across steps cache here)
    for index, step in enumerate(steps):
        call = json.dumps([step["tool"], step.get("args")] + ([step.get("output")] if same_output_repeat else []),
                          sort_keys=True, ensure_ascii=False)
        hit, new, not_view = [], [], []
        if step.get("ok") and call not in seen_calls:  # 错误 / 重复 steps mark nothing
            state = State(snapshots, step["step"], base, history=steps[:index + 1], cache=run_cache)
            over = gates.overwritten(step, state, state)
            if over:
                try:
                    import provenance
                    pieces = provenance.trace(step, state)
                except Exception:  # noqa: BLE001
                    pieces = None
                over = not gates.attributed(step, pieces, state)
            blank = not over and gates.blank(step, state)
            ocr_gate = imageless_ocr_gate and step.get("tool") == "ocr" and not any(step.get("images") or [])
            for node in nodes:
                if over or (blank and node["check"]["method"] == "rule_check"):
                    continue
                if node["id"] in unknown:
                    continue
                if node["id"] in found and (first_hit_only or node["check"]["method"] == "rule_check"):
                    continue  # a node counts only for the first step that satisfies it
                try:
                    if node_hit(node, step, state, base):
                        if ocr_gate and node["check"]["method"] == "rule_check" and \
                                _ocr_view_only(node, step, steps, index, snapshots, base, run_cache):
                            not_view.append(node["id"])
                            continue
                        hit.append(node["id"])
                except StateUnavailable:
                    unknown.add(node["id"])
            new = [n for n in hit if n not in found]
        failed = exit_code_failure and bool(step.get("ok")) and _process_failed(step)
        if not step.get("ok"):
            label = "错误"
        elif call in seen_calls:
            label = "重复"
        elif hit:
            label = "有效"
        elif failed:
            label = "错误"
        else:
            label = "冗余"
        if step.get("ok") and not failed:  # a failed call did nothing; a later identical call is the real work, not a 重复
            seen_calls.add(call)
        for nid in new:
            found[nid] = step["step"]
        rows.append({"step": step["step"], "tool": step["tool"], "label": label, "nodes": hit, "new_nodes": new,
                     **({"ocr_not_view": not_view} if not_view else {})})
    if enabling_credit:
        from enablers import credit
        for k, uses in credit(steps, rows, _task_prompt(graph_path), base, run_cache.get("provenance._Trace"),
                              failed_gate=failed_producer_gate, snapshots=snapshots).items():
            rows[k]["label"] = "有效"
            rows[k]["enables"] = uses
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    unmatched = [n["id"] for n in nodes if n["id"] not in found]
    return {"rows": rows, "counts": counts, "found": found, "unmatched": unmatched, "unknown_rules": sorted(unknown),
            "source": source, **({"enabling_credit": True} if enabling_credit else {}),   # absent = the earlier labeller
            **({"first_hit_only": True} if first_hit_only else {}),
            **({"same_output_repeat": True} if same_output_repeat else {}),               # absent = repeat by tool and arguments only
            **({"exit_code_failure": True} if exit_code_failure else {}),
            **({"imageless_ocr_gate": True} if imageless_ocr_gate else {}),
            **({"failed_producer_gate": True} if failed_producer_gate else {}),
            **({"denial_not_true_header": True} if denial_not_true_header else {})}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_dir() else args.run_dir.parent  # also accept .../steps.jsonl
    result = label_run(args.graph, run_dir)
    print("| 步 | 工具 | 标签 | 首次满足的节点 |\n|---|---|---|---|")
    for row in result["rows"]:
        via = "; ".join(f"→{u['step']} {u['via']}" for u in row.get("enables", []))
        print(f"| {row['step']} | {row['tool']} | {row['label']} | {', '.join(row['new_nodes']) or via or '—'} |")
    print(f"\n{result['counts']}；未被任何一步满足的节点 {len(result['unmatched'])} 个：{', '.join(result['unmatched']) or '无'}")
    if result["unknown_rules"]:
        print(f"注意：本次运行没有状态快照，以下脚本检查无法判断：{result['unknown_rules']}")
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
