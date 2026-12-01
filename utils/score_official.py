#!/usr/bin/env python3
"""Official scores of a run_parallel batch: re-score and re-label every counted run, then aggregate the metrics.
Every run is evaluated with the release tree given by --frozen (docs/metrics.md).

    python -B utils/score_official.py <batch dir> --frozen . \
        [--jobs 3] [--image-hook "<cmd>"] [--summary-only]

Step 1 (skipped with --summary-only): for each counted run, `python -m runner evaluate <run> --out
<run>/official_frozen_eval.json` is executed INSIDE the frozen folder (its runner/ and benchmark/): the runner refuses a
run whose recorded task hashes differ from the frozen task files, re-runs the checker and re-labels every step with the
frozen evidence graph. Existing official files are kept (never overwritten). Runs are grouped by task (task images are
loaded once per task with --image-hook ensure/release); the 4 checker_serial tasks are evaluated strictly one run at a time.
Step 2: per-run rows (runs.jsonl / runs.csv, every field kept) and per-model summary (summary.json / summary.md):
  headline  accuracy            solved / tasks in the suite (every planned pair; not-yet-counted pairs count as 0, flagged)
            effective_rate      mean over SOLVED runs of effective steps / steps (= 1 - redundancy rate), one value per task
            relative_steps      geometric mean over SOLVED runs of steps / reference-solution steps
            tokens_total        sum over all counted runs of input + cache_read + cache_write + output + reasoning
  appendix  effective rate of all counted runs, raw step median / mean, token breakdown, failure classes,
            slices (long / short / own / adapted / routine / strategic), common-solved subset across the batch's models.
"""
import argparse, csv, json, math, os, re, signal, statistics, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "utils"))
from run_parallel import classify_attempt, effective  # noqa: E402

OFFICIAL = "official_frozen_eval.json"
SERIAL_TASKS = {"adapted/tbs_baseline_free_localization", "adapted/tbs_guided_wave_localization",
       "adapted/tbs_virtual_baseline_localizat", "adapted/tbs_genomic_model_ranking"}
FAIL_CLASSES = ("timeout", "truncated_32k", "truncated_32k_nosteps", "truncated_other", "context_overflow", "model_stopped", "labels_unavailable")


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def task_dir(frozen: Path, key: str) -> Path:
    g, i = key.split("/", 1)
    return frozen / "benchmark" / (i if g == "legacy" else f"{g}/{i}")


def ref_steps(frozen: Path, key: str) -> int:
    import yaml
    gc = yaml.safe_load((task_dir(frozen, key) / "gold" / "gold_calls.yaml").read_text())
    gc = gc.get("calls", gc) if isinstance(gc, dict) else gc
    return sum(1 for c in gc if c.get("tool") != "submit_answer")


def discover(out: Path):
    pairs = []
    for mdir in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            atts = sorted((p for p in tdir.iterdir() if p.is_dir() and re.fullmatch(r"a\d+", p.name)), key=lambda p: int(p.name[1:]))
            if not atts:
                continue
            launch = jload(atts[-1] / "launcher.json") or {}
            res = classify_attempt(atts[-1])
            res = reclassify_scoring_error(res)
            eff = effective(res["outcome"], len(atts)) if res["outcome"] not in OWN_CLASSES else {"counts": True, "rerun": False}
            pairs.append({"model": launch.get("model") or mdir.name, "task": launch.get("task") or tdir.name,
                          "attempts": len(atts), "outcome": res["outcome"], "counts": eff["counts"], "rerun": eff["rerun"],
                          "note": res.get("note"), "run_dir": res.get("run_dir")})
    return pairs


OWN_CLASSES = ("labels_unavailable", "truncated_32k_nosteps")


def reclassify_scoring_error(res):
    """The launcher files every run whose evaluation has no redundancy rate as `scoring_error` (not counted). When the
    checker DID score the run, it is a model result: zero steps because the first reply hit opencode's 32k output cap
    (-> truncated_32k_nosteps), or an evidence rule raised while labelling (-> labels_unavailable, efficiency NA;
    lh_state_vector_fit.py of tbs_neo_orbit overflowed on a 1e8-km state vector). Both are counted."""
    if res.get("outcome") != "scoring_error" or not res.get("run_dir"):
        return res
    rd = Path(res["run_dir"]); ev = jload(rd / "evaluation.json") or {}
    if ev.get("check") is None or ev.get("success") is None:
        return res
    sess = jload(rd / "session.json") or {}
    last = [m.get("info", {}) for m in sess.get("messages", []) if m.get("info", {}).get("role") == "assistant"][-1:]
    trunc = bool(last) and last[0].get("finish") == "length" and not ev.get("submitted")
    steps = (ev.get("efficiency") or {}).get("steps")
    out = dict(res)
    out["outcome"] = "truncated_32k_nosteps" if trunc and not steps else "labels_unavailable"
    out["note"] = ((ev.get("efficiency") or {}).get("note") or "") + (" (reclassified from scoring_error)")
    return out


def _complete(path):
    """The frozen evaluate_run writes its result in one write_text as its last step: a parseable file with the
    headline fields means the evaluation finished."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and {"success", "scoring_status", "efficiency"} <= d.keys()


EVAL_TIMEOUT = 3600


class _Done:
    def __init__(self, returncode, stdout, stderr):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _evaluate(cmd, cwd, env, timeout):
    """`runner evaluate` in its own process group. a plain subprocess.run timeout killed only the python
    child; its verifier container kept running and the TimeoutExpired took the whole scoring down (tbs_traffic_flux:
    the checker may run the upstream verifier several times, up to 1920 s each). On timeout the group gets SIGTERM
    (docker run passes it on to the container, which --rm then removes), SIGKILL 60 s later; the run is an error."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        return _Done(p.returncode, out, err)
    except subprocess.TimeoutExpired:
        for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        out, err = p.communicate()
        return _Done(124, out or "", (err or "") + f"\nscore_official: evaluation exceeded {timeout} s and was stopped")


def evaluate_task(task, runs, frozen, hook, log, within=1):
    env = dict(os.environ, TEB_ROOT=str(frozen), PYTHONDONTWRITEBYTECODE="1")
    if hook:
        subprocess.run(f"{hook} ensure {task}", shell=True, cwd=REPO, capture_output=True, text=True)
    def one(rd):
        outp = Path(rd) / OFFICIAL
        if outp.exists():
            return
        t0 = time.time()
        r = _evaluate([sys.executable, "-B", "-m", "runner", "evaluate", rd, "--out", str(outp)], frozen, env, EVAL_TIMEOUT)
        if r.returncode == 124 and outp.exists() and not _complete(outp):
            outp.unlink()                     # never leave a partial result behind
        if time.time() - t0 > 1800:
            log(f"[official] slow {task} {rd}: {time.time() - t0:.0f} s")
        errf = Path(rd) / "official_frozen_eval.error.txt"
        if not r.returncode and errf.exists():
            errf.unlink()
        if r.returncode and _complete(outp) and "is not JSON serializable" in r.stderr:
            # the frozen `runner evaluate` writes the result file (sets as
            # lists) and only then echoes the result to stdout without that fallback; the echo fails, the result
            # file is complete and is the official result
            (Path(rd) / "official_frozen_eval.cli_echo_error.txt").write_text(r.stderr[-4000:])
            log(f"[official] note {task} {rd}: result written; the CLI echo to stdout failed ")
        elif r.returncode:
            errf.write_text(r.stdout[-4000:] + "\n" + r.stderr[-4000:])
            log(f"[official] FAILED {task} {rd}: {r.stderr.strip().splitlines()[-1:]}")
    try:
        # runs of one task: --within at a time, always strictly one at a time for SERIAL_TASKS
        n = 1 if task in SERIAL_TASKS else max(1, within)
        if n == 1:
            for rd in runs:
                one(rd)
        else:
            with ThreadPoolExecutor(n) as inner:
                list(inner.map(one, runs))
    finally:
        if hook:
            subprocess.run(f"{hook} release {task}", shell=True, cwd=REPO, capture_output=True, text=True)


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(statistics.mean(math.log(x) for x in xs)) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def row_for(p, frozen, sel, refs):
    rd = Path(p["run_dir"]) if p.get("run_dir") else None
    off = jload(rd / OFFICIAL) if rd else None
    rt = jload(rd / "evaluation.json") if rd else None
    meta = jload(rd / "run.json") if rd else None
    eff = (off or {}).get("efficiency") or {}
    u = (meta or {}).get("usage") or {}
    s = sel.get(p["task"], {})
    steps, effn = eff.get("steps"), eff.get("effective")
    tok = {k: u.get(k) or 0 for k in ("input", "cache_read", "cache_write", "output", "reasoning")}
    rescored = p["outcome"] == "scoring_error" and bool(off) and (off or {}).get("success") is not None
    row = {**{k: p[k] for k in ("model", "task", "attempts", "outcome", "counts", "note")},
           **({"counts": True, "outcome": "complete", "note": "runtime scoring_error, scored by the frozen runner"}
              if rescored else {}),
           "official_error": bool(rd and (rd / "official_frozen_eval.error.txt").exists()),
           "part": s.get("part"), "length": s.get("length"),
           "cognitive_demand": s.get("cognitive_demand"),
           "official": bool(off), "success": (off or {}).get("success"), "checker_score": (off or {}).get("checker_score"),
           "runtime_success": (rt or {}).get("success"), "runtime_checker_score": (rt or {}).get("checker_score"),
           "submitted": (off or rt or {}).get("submitted"), "end_reason": (meta or {}).get("end_reason"),
           "steps": steps, "effective": effn, "labels": eff.get("labels"),
           "effective_rate": (effn / steps) if steps and effn is not None else None, "redundant_rate": eff.get("redundant_rate"),  # No rate without labels.
           "runtime_redundant_rate": (rt or {}).get("redundant_rate"),
           "ref_steps": refs[p["task"]], "relative_steps": (steps / refs[p["task"]]) if steps and refs[p["task"]] else None,
           **{f"tok_{k}": v for k, v in tok.items()}, "tok_total": sum(tok.values()), "turns": u.get("turns"),
           "wall_s": (meta or {}).get("wall_s"), "run_dir": str(rd) if rd else None}
    return row


def summarize(rows, tasks):
    models = sorted({r["model"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    solved_by = {m: {r["task"] for r in by[m] if r["counts"] and r["success"] is True} for m in models}
    common = set.intersection(*solved_by.values()) if solved_by else set()
    out = {"n_tasks": len(tasks), "common_solved_tasks": len(common), "models": {}}
    for m in models:
        rs = by[m]
        cnt = [r for r in rs if r["counts"]]
        sol = [r for r in cnt if r["success"] is True]
        com = [r for r in sol if r["task"] in common]

        def sl(f):
            sub = [r for r in cnt if f(r)]
            return {"tasks": len(sub), "solved": sum(1 for r in sub if r["success"] is True),
                    "effective_rate_solved": mean([r["effective_rate"] for r in sub if r["success"] is True])}
        out["models"][m] = {
            "headline": {"accuracy": sum(1 for r in sol) / len(tasks), "effective_rate": mean([r["effective_rate"] for r in sol]),
                         "relative_steps": gmean([r["relative_steps"] for r in sol]), "tokens_total": sum(r["tok_total"] for r in cnt)},
            "coverage": {"planned": len(tasks), "pairs_seen": len(rs), "counted": len(cnt), "official_scored": sum(1 for r in cnt if r["official"]),
                         "official_errors": sum(1 for r in rs if r.get("official_error")),
                         "not_counted": Counter(r["outcome"] for r in rs if not r["counts"]),
                         "missing_pairs": len(tasks) - len(rs)},
            "appendix": {
                "accuracy_of_counted": (len(sol) / len(cnt)) if cnt else None,
                "mean_checker_score": mean([r["checker_score"] for r in cnt]),
                "effective_rate_all_counted": mean([r["effective_rate"] for r in cnt]),
                "steps_solved_median": median([r["steps"] for r in sol if r["steps"]]),
                "steps_solved_mean": mean([r["steps"] for r in sol]), "steps_all_median": median([r["steps"] for r in cnt if r["steps"]]),
                "tokens": {k: sum(r[f"tok_{k}"] for r in cnt) for k in ("input", "cache_read", "cache_write", "output", "reasoning")},
                "tokens_per_run_median": median([r["tok_total"] for r in cnt]),
                "failure_classes": {c: sum(1 for r in cnt if r["outcome"] == c) for c in FAIL_CLASSES},
                "env_flagged_counted": sum(1 for r in cnt if r["outcome"] in ("env_tool_timeout", "env_error")),
                "runtime_vs_official_success_diff": sum(1 for r in cnt if r["official"] and r["success"] != r["runtime_success"]),
                "common_solved": {"tasks": len(com), "effective_rate": mean([r["effective_rate"] for r in com]),
                                  "relative_steps": gmean([r["relative_steps"] for r in com])},
                "slices": {"long": sl(lambda r: r["length"] == "long"), "short": sl(lambda r: r["length"] == "short"),
                           "own": sl(lambda r: r["part"] == "own"), "adapted": sl(lambda r: r["part"] == "adapted"),
                           "routine": sl(lambda r: r["cognitive_demand"] == "routine"),
                           "strategic": sl(lambda r: r["cognitive_demand"] == "strategic")}}}
    return out


def fmt(v, pct=False, nd=1):
    if v is None:
        return "—"
    return f"{100 * v:.{nd}f}%" if pct else (f"{v:,.0f}" if isinstance(v, (int,)) or v > 1000 else f"{v:.2f}")


def write_md(summary, path):
    L = [f"# 正式成绩（{summary['n_tasks']} 道题）", "",
         "| 模型 | 正确率 | 有效交互率（答对的题） | 相对步数（答对的题，几何平均） | 总 token | 已计入 / 计划 | 待处理 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in sorted(summary["models"].items(), key=lambda kv: -kv[1]["headline"]["accuracy"]):
        h, c = s["headline"], s["coverage"]
        L.append(f"| {m} | {fmt(h['accuracy'], True)} | {fmt(h['effective_rate'], True)} | {fmt(h['relative_steps'])} | "
                 f"{fmt(h['tokens_total'])} | {c['counted']} / {c['planned']} | {sum(c['not_counted'].values()) + c['missing_pairs']} |")
    L += ["", f"共同做对子集：{summary['common_solved_tasks']} 道题（所有模型都答对）。", "",
          "| 模型 | 共同子集有效交互率 | 共同子集相对步数 | 全部运行有效交互率 | 步数中位数（答对） | 32k 截断 | 上下文超限 | 超时 | 输出 token | 推理 token |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in sorted(summary["models"].items()):
        a = s["appendix"]
        L.append(f"| {m} | {fmt(a['common_solved']['effective_rate'], True)} | {fmt(a['common_solved']['relative_steps'])} | "
                 f"{fmt(a['effective_rate_all_counted'], True)} | {fmt(a['steps_solved_median'])} | {a['failure_classes']['truncated_32k'] + a['failure_classes']['truncated_32k_nosteps']} | "
                 f"{a['failure_classes']['context_overflow']} | {a['failure_classes']['timeout']} | {fmt(a['tokens']['output'])} | {fmt(a['tokens']['reasoning'])} |")
    Path(path).write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--suite", default="teb191")
    ap.add_argument("--jobs", type=int, default=3, help="tasks evaluated in parallel (runs of one task are serial)")
    ap.add_argument("--image-hook")
    ap.add_argument("--within", type=int, default=1, help="runs of one task evaluated in parallel (never for the tbs_* tasks scored serially)")
    ap.add_argument("--eval-timeout", type=int, default=3600, help="seconds per run evaluation before it is stopped (an error)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    global EVAL_TIMEOUT
    EVAL_TIMEOUT = a.eval_timeout
    frozen = a.frozen.resolve()
    a.out = a.out.resolve()   # runs are evaluated with cwd = frozen folder
    suite = json.loads((frozen / "benchmark" / "suites" / f"{a.suite}.json").read_text())
    # pairs are keyed by the suite key the launcher writes ('banking_desk_v1' for a legacy task), the
    # task folder / selection by group/task_id ('legacy/banking_desk_v1'); keying by the latter silently dropped the 10
    # legacy tasks of every model from the official rows while the accuracy denominator stayed 185
    gkey = {t["key"]: f"{t['group']}/{t['task_id']}" for t in suite["tasks"]}
    tasks = list(gkey)
    if (frozen / "selection.json").exists():
        sel_all = {x["task"]: x for x in json.loads((frozen / "selection.json").read_text()) if x.get("selected")}
    else:   # release tree: docs/selection.csv lists the selected tasks
        sel_all = {f"{r['group']}/{r['task_id']}": dict(r)
                   for r in csv.DictReader(open(frozen / "docs/selection.csv", encoding="utf-8-sig"))}
    sel = {k: sel_all[g] for k, g in gkey.items() if g in sel_all}
    refs = {k: ref_steps(frozen, g) for k, g in gkey.items()}
    pairs = discover(a.out)
    if not a.summary_only:
        todo = defaultdict(list)
        for p in pairs:
            # scoring_error runs are scored too: their runtime evaluation did not finish, the frozen
            # runner may score them now; a run whose official result exists is counted (see row_for)
            if (p["counts"] or p["outcome"] == "scoring_error") and p.get("run_dir") \
                    and not (Path(p["run_dir"]) / OFFICIAL).exists():
                todo[p["task"]].append(p["run_dir"])
        print(f"[official] evaluating {sum(len(v) for v in todo.values())} runs of {len(todo)} tasks", flush=True)
        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            list(ex.map(lambda kv: evaluate_task(kv[0], kv[1], frozen, a.image_hook, lambda s: print(s, flush=True), a.within), todo.items()))
    rows = [row_for(p, frozen, sel, refs) for p in pairs if p["task"] in refs]
    a.out.joinpath("official").mkdir(exist_ok=True)
    od = a.out / "official"
    with open(od / "runs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keys = [k for k in rows[0] if k != "labels"] if rows else []
    with open(od / "runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    summary = summarize(rows, tasks)
    (od / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda o: dict(o)))
    write_md(summary, od / "summary.md")
    print((od / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
