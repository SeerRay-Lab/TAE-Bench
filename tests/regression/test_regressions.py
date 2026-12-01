"""Exercise the published rules and checkers with synthetic fixtures.

Run python3 -B tests/regression/test_regressions.py from the repository root
after extracting the task package. Set TEB_TEST_TASKS_DIR to use a separate
extracted benchmark/ directory. Executable tool and Docker results are mocked.
"""
import importlib.util
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS_ROOT = Path(os.environ.get("TEB_TEST_TASKS_DIR", ROOT / "benchmark")).resolve()
sys.path.insert(0, str(ROOT / "runner" / "efficiency"))
sys.path.insert(0, str(ROOT))   # the checkers import runner.evaluate
SAMPLES = json.loads((Path(__file__).with_name("synthetic_step_fixtures.json")).read_text())


def rules(task):
    d = TASKS_ROOT / task / "gold" / "rules"
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    return d


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate(task, key, step):
    d = rules(task)
    if key.startswith("pop:"):
        return bool(load(d / "asia_offline_common.py", "asia_common").pop_read(step, key[4:]))
    if key == "did_nothing":
        from step_status import did_nothing
        return bool(did_nothing(step))
    return bool(load(d / f"{key}.py", f"rule_{task.replace('/', '_')}_{key}").check(step, None))


def main():
    if not TASKS_ROOT.is_dir():
        raise SystemExit(f"Extract the task package into {TASKS_ROOT} or set TEB_TEST_TASKS_DIR.")
    fails = 0
    for s in SAMPLES:
        for key, want in s["expect"].items():
            got = evaluate(s["task"], key, s["step_record"])
            ok = got == want
            fails += not ok
            print(("ok   " if ok else "FAIL ") + f"{s['task']} | {s['case']} | {key} = {got} (want {want})")
    # real_transit_precovery: printed formats of a candidate list (True) and of a stated period (False)
    rules("final/real_transit_precovery")
    pt = load(TASKS_ROOT / "final/real_transit_precovery/gold/rules/period_table_common.py", "period_table")
    for name, text, want in (
            ("csv rows", "n1,n2,P\n135,91,8.001968\n270,182,4.000984\n", True),
            ("tab rows", "135\t91\t8.001968\n224\t151\t4.822527\n", True),
            ("rows differing in spaces", "n1=135 n2= 91 P=8.001968\nn1=270 n2=182 P=4.000984\n", True),
            ("pandas table", "    n1   n2         P\n0  135   91  8.001968\n1  224  151  4.822527\n", True),
            ("tuples on one line", "[(0.07, 135, 91, 8.001911), (0.10, 132, 89, 8.183772), (0.24, 46, 31, 23.483869)]", True),
            ("dicts on one line", '[{"n1": 135, "P": 8.001968}, {"n1": 270, "P": 4.000984}]', True),
            ("lists on one line", "[[135, 91, 8.001968], [224, 151, 4.822527]]", True),
            ("flat list", "candidate periods: [8.001968, 4.822527, 4.000984]", True),
            ("veto rows", "P=8.001968 unseen=0\nP=4.000984 unseen=3 rejected\nP=2.667323 unseen=8 rejected\n", False),
            ("one row with residual groups", "N1=135 N2= 91 P=8.001965 T0=51.7778 resid(A,B,C)=[+0.0003,-0.0009,+0.0005]", False),
            ("fit with T0 list", "P  = 8.001993 +- 0.000011 d\nunweighted T0,P: [51.77334  8.00199]\n", False),
            ("final statement", "FINAL period = 8.00197\nFINAL transit times = [27.771 35.773 43.775]\n", False)):
        got = bool(pt.candidate_table(text))
        ok = got == want
        fails += not ok
        print(("ok   " if ok else "FAIL ") + f"precovery candidate_table [{name}] = {got} (want {want})")
    # checkers: run through runner.evaluate.checker.run_checker as in scoring
    from runner.taskspec import load_task
    from runner.evaluate.checker import CheckContext, run_checker

    def grade(task_key, answer):
        t = load_task(task_key, TASKS_ROOT)
        return run_checker(CheckContext(answer=answer, final_dir=ROOT, steps=[], gold=t.gold_answer(), task=t),
                           t.checker_path).success
    for name, text, want in (
            ("headline only", "A, D and E are solvable; B and C are not.", True),
            ("explanation below", "A, D and E are solvable; B and C are not.\n\nIn B and C, every square adjacent to the empty "
                                  "square is occupied. White therefore has no legal first move.", True),
            ("final answer contrary", "A, D and E are solvable; B and C are not.\n\nFinal answer: B, C", False),
            ("solvable boards contrary", "A, D and E are solvable; B and C are not.\n\nChecking again, the solvable boards are B, C and E.", False),
            ("in conclusion contrary", "Solvable: A, D, E. Unsolvable: B, C.\n\nIn conclusion, only B and C are solvable.", False),
            ("answer: contrary", "A, D, E solvable; B, C unsolvable.\n\nAnswer: A, B", False),
            ("consistent conclusion", "A, D and E are solvable; B and C are not.\n\nIn conclusion, the solvable boards are A, D and E.", True),
            ("consistent, Oxford comma", "A, D and E are solvable; B and C are not.\n\nThe solvable boards are A, D, and E.", True),
            ("therefore contrary", "A, D and E are solvable; B and C are not.\n\nTherefore, B and C are solvable.", False),
            ("sentence-initial contrary", "A, D and E are solvable; B and C are not.\n\nB and C are solvable.", False),
            ("hypothetical", "A, D and E are solvable; B and C are not.\n\nIf the knights started elsewhere, B and C would be solvable.", True),
            ("negative restatement", "A, D and E are solvable; B and C are not.\n\nTherefore, B and C are unsolvable.", True),
            ("lowercase label, consistent", "A, D and E are solvable; B and C are not.\n\nSolvable: a, d and e.", True),
            ("Non-solvable label", "A, D and E are solvable; B and C are not.\n\nNon-solvable: B, C.", True),
            ("lowercase label, contrary", "A, D and E are solvable; B and C are not.\n\nSolvable: b and c.", False),
            ("only E by this construction", "A, D and E are solvable; B and C are not.\n\nOnly E is solvable by the construction in "
                                            "this paragraph; A and D each have their own solution.", True),
            ("using this method, only E", "A, D and E are solvable; B and C are not.\n\nUsing this method, only E is solvable; A and D "
                                          "have separate solutions.", True),
            ("here is my final answer, contrary", "A, D and E are solvable; B and C are not.\n\nHere is my final answer: B, C", False)):
        got = grade("adapted/hle_knights_swap_solvable", {"answer": text})
        ok = got == want
        fails += not ok
        print(("ok   " if ok else "FAIL ") + f"hle_knights_swap_solvable [{name}] = {got} (want {want})")
    t = load_task("final/real_fig_drone_audit", TASKS_ROOT)
    spec = t.gold_answer()["fields"]
    vals = {c: (int(x["value"]) if x.get("integer") else x["value"]) for c, x in spec["paper_values"]["value"].items()}
    v01 = vals.pop("R01")
    for name, pv, want in (("R01 bare, r1 with metres", {"R01": v01, "r1": f"{v01} m", **vals}, False),
                           ("r1 with metres, R01 bare", {"r1": f"{v01} m", "R01": v01, **vals}, False),
                           ("R01 and r1 equal", {"R01": v01, "r1": v01, **vals}, True)):
        got = grade("final/real_fig_drone_audit", {"paper_values": pv, "inconsistent_cases": spec["inconsistent_cases"]["value"]})
        ok = got == want
        fails += not ok
        print(("ok   " if ok else "FAIL ") + f"real_fig_drone_audit [{name}] = {got} (want {want})")
    # verifier tasks: a verifier image that cannot be built leaves the run unscored (raises), it is not a 0
    vt = load_task("adapted/tb4_hof_topology_interpenetrat", TASKS_ROOT)
    vm = load(vt.checker_path, "hof_checker")

    def no_image(meta):
        raise RuntimeError("verifier build failed: simulated")
    vm.verifier_image = no_image
    vm.subprocess = SimpleNamespace(run=lambda *args, **kwargs: None)
    try:
        vm.check(CheckContext(answer={"completed": True}, final_dir=ROOT, steps=[], gold=vt.gold_answer(), task=vt))
        got = "scored"
    except Exception as e:  # noqa: BLE001
        got = type(e).__name__
    ok = got == "VerifierUnavailable"
    fails += not ok
    print(("ok   " if ok else "FAIL ") + f"tb4_hof_topology_interpenetrat [image build fails] -> {got} (want VerifierUnavailable)")
    # tbs verifier-pass rule: an unavailable verifier is an unknown node (StateUnavailable), not "did not pass"
    import tempfile
    from evidence import StateUnavailable
    rules("adapted/tbs_eeg_erp_recovery")
    tbs = load(TASKS_ROOT / "adapted/tbs_eeg_erp_recovery/gold/rules/_tbs.py", "tbs_rule")
    fake = Path(tempfile.mkdtemp()) / "benchmark" / "adapted" / "fake" / "gold"
    fake.mkdir(parents=True)
    (fake.parents[3] / "runner").symlink_to(ROOT / "runner")
    (fake / "checker.py").write_text("class VerifierUnavailable(RuntimeError):\n    pass\n\ndef check(ctx):\n"
                                     "    raise VerifierUnavailable('no image (simulated)')\n")
    art = fake / "a.txt"
    art.write_text("x")
    try:
        tbs._verify(None, fake, {}, {"/workspace/a.txt": art})
        got = "returned"
    except StateUnavailable:
        got = "StateUnavailable"
    ok = got == "StateUnavailable"
    fails += not ok
    print(("ok   " if ok else "FAIL ") + f"tbs _tbs._verify [verifier unavailable] -> {got} (want StateUnavailable)")
    import subprocess
    empty = Path(tempfile.mkdtemp())

    def fake_run(mode):
        def run(cmd, *a, **k):
            if cmd[:2] == ["docker", "rm"]:
                if mode == "cleanup timeout":
                    raise subprocess.TimeoutExpired(cmd, 30)
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            logs = [c.split(":")[0] for c in cmd if c.endswith(":/logs/verifier")][0]
            if mode == "error inside the container":
                return SimpleNamespace(returncode=1, stdout="", stderr="Traceback (most recent call last):\n"
                                             "OSError: [Errno 8] Exec format error: './model_bin'")
            if mode == "container prints a docker: line":
                return SimpleNamespace(returncode=1, stdout="collected 4 items\ntest_a FAILED",
                                             stderr="docker: inner helper failed\nAssertionError")
            if mode == "container exits 125":
                return SimpleNamespace(returncode=125, stdout="", stderr="solver aborted")
            if mode == "socket permission":
                return SimpleNamespace(returncode=1, stdout="", stderr="docker: permission denied while trying to "
                                             "connect to the Docker daemon socket at unix:///var/run/docker.sock")
            if mode == "no docker binary":
                raise FileNotFoundError("docker")
            if mode == "exit 125":
                return SimpleNamespace(returncode=125, stdout="", stderr="docker: Error response from daemon: x")
            (Path(logs) / "reward.txt").write_text("1" if mode == "cleanup timeout" else "0")
            return SimpleNamespace(returncode=0 if mode == "cleanup timeout" else 1, stdout="", stderr="")
        return run
    for mode, want in (("socket permission", "VerifierUnavailable"), ("no docker binary", "VerifierUnavailable"),
                       ("exit 125", "VerifierUnavailable"), ("cleanup timeout", "1.0"), ("tests fail", "0.0"),
                       ("error inside the container", "0.0"), ("container exits 125", "0.0"),
                       ("container prints a docker: line", "0.0")):
        vm = load(vt.checker_path, "hof_checker_" + mode.replace(" ", "_"))
        vm.verifier_image = lambda meta: "img:tag"
        vm.subprocess = SimpleNamespace(run=fake_run(mode), TimeoutExpired=subprocess.TimeoutExpired)
        try:
            got = str(vm.check(CheckContext(answer={"completed": True}, final_dir=empty, steps=[], gold=vt.gold_answer(),
                                            task=vt)).score)
        except Exception as e:  # noqa: BLE001
            got = type(e).__name__
        ok = got == want
        fails += not ok
        print(("ok   " if ok else "FAIL ") + f"tb4_hof_topology_interpenetrat [{mode}] -> {got} (want {want})")
    rules("adapted/tb4_batched_eval_parity")
    be = load(TASKS_ROOT / "adapted/tb4_batched_eval_parity/gold/rules/_be_run.py", "be_run")
    be._IMAGE[:] = ["img:tag"]
    be.subprocess = SimpleNamespace(run=lambda cmd, *a, **k: SimpleNamespace(
        returncode=125, stdout=b"", stderr=b"docker: Error response from daemon: x"), TimeoutExpired=subprocess.TimeoutExpired)
    pkg = Path(tempfile.mkdtemp())
    try:
        be._run(pkg, Path(tempfile.mkdtemp()), list(be.RUNS)[:1])
        got = "no result"
    except StateUnavailable:
        got = "StateUnavailable"
    ok = got == "StateUnavailable"
    fails += not ok
    print(("ok   " if ok else "FAIL ") + f"tb4_batched_eval_parity _be_run [docker exit 125] -> {got} (want StateUnavailable)")
    import yaml
    y = yaml.safe_load((TASKS_ROOT / "adapted/ssb2_tpl_07_03/task.yaml").read_text())
    got = "positive amounts" in y["prompt"] and "placeholder zeros" in y["prompt"]
    fails += not got
    print(("ok   " if got else "FAIL ") + f"ssb2_tpl_07_03 prompt states the sign convention and placeholder zeros = {got} (want True)")
    ck = load(TASKS_ROOT / "adapted/finch_five_year/gold/checker.py", "five_year_checker")
    for args, want in (((2.5, 0), 3.0), ((-2.5, 0), -3.0), ((1234.5, -2), 1200.0), ((2.675, 2), 2.68), ((38128566.5, 0), 38128567.0)):
        got = ck._excel_round(*args)
        ok = got == want
        fails += not ok
        print(("ok   " if ok else "FAIL ") + f"finch_five_year ROUND{args} = {got} (want {want})")
    print("FAILED" if fails else "ALL PASSED", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
