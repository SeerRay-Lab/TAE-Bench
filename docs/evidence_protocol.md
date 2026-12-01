# Evidence graph protocol

The evidence graph of each task is in `benchmark/<task>/gold/evidence.yaml`, and the state-based check scripts are in `benchmark/<task>/gold/rules/`. During evaluation, `runner/efficiency/match_steps.py` uses the evidence graph to label every tool step of a run as `有效` (effective) / `冗余` (redundant) / `错误` (error) / `重复` (repeat). Metrics computed from the labels, such as the redundancy rate, are described in [metrics.md](metrics.md).

## Node format

A node has only three fields, `id`, `from` and `check`:

- id: `{4-digit number}_{English evidence name}`, numbered consecutively from 0000 in file order; the evidence name uses only lowercase letters, digits and underscores
- from: null for an initial node (one that can only be obtained by a tool call); for a derived node, the list of ids of the nodes it depends on, which may only refer to nodes earlier in the file
- check: checks only the arguments, output and post-execution environment state of "tool-call steps"; the model's thinking, replies and final submission (submit_answer) are not part of the step-by-step evaluation
  - method: answer_match / rule_check (a node uses only one of them)
  - answer_match: write only value
    - A single number: compared numerically in the output; extra decimal places are rounded to the number of places of value; when value has decimals, a number without a decimal point does not count. Numbers are recognised as standalone digit strings, and thousands separators are not handled (`1,404` does not match 1404; if value is written as `1,404`, it is matched as text)
    - A single text: substring match in the output after removing all whitespace from both sides (PDF line breaks split Chinese sentences), case-sensitive
    - A && B && C: all parts must appear in the same step, in the arguments or the output, with at least one in the output [used only to prevent ambiguity]
    - [x, y]: a match on any one form counts; they must express the same fact
  - rule_check: write only script (a path relative to the gold/ directory, e.g. `rules/report_csv.py`), which defines `check(step, state) -> bool`; state is the environment after this step (files, databases, output of check commands); the script must be deterministic, and must not use the network or call a model

## Criteria for building evidence-graph nodes

1. Subject to being comprehensive, accurate and standard, it is better to identify a redundant step as effective than to misjudge an effective step as redundant; the goal is complete precision
2. Based on the premise that "if a tool is called correctly, the tool itself will return the correct result"
3. Cover all possible evidence, not all possible paths. One piece of evidence corresponds to exactly one step; if a piece of evidence has to be expressed by several steps, split it into several sub-evidence items (i.e. intermediate nodes)
4. One fact per node: each node is credited only to the first step that satisfies it (see below). When one node summarises several facts (for example a generic "has viewed the image", or accepting only a file name), the first hit may be a coincidence, and the step that actually reads the fact is then judged redundant

## Step labels

```
for each tool step (in order, excluding answer submission):
    if the call failed:
        label = 错误 (error)
    elif identical (same tool and arguments) to an earlier *successful* step:   # a failed step did nothing, so its retry counts as real work
        label = 重复 (repeat)
    else:
        label = 冗余 (redundant)
        for node in evidence graph:
            if node has already been satisfied by an earlier step:
                continue                     # each node is credited only to the first step that satisfies it
            if node's check passes:
                label = 有效 (effective)
                break

# Enabling credit (runner/efficiency/enablers.py)
repeat until nothing changes:
    for each step B with label = 有效:
        for each file f used by B (run, imported, read, loaded, viewed, or matched by a glob):
            A = the last step before B that successfully wrote f      # overwritten older versions do not count
            if A's label = 冗余: A's label = 有效 (record "used by B")
            if A only modified f in place (edit, sed -i, >>): also mark the last step before A that wrote f in full as 有效
        for each directory d containing a file that B writes or reads:
            if d was newly created with mkdir by a redundant step M before B (not seen before this run): M's label = 有效
        for each file or directory name n in B's arguments (not in the task prompt and not written in this run):
            if n first appears in the output of some directory-listing step L (n appeared in no earlier step's arguments or output) and L's label = 冗余:
                L's label = 有效 (record "found n for B")
```

## Implementation notes

The code is in `runner/efficiency/`: `evidence.py` (loading, validation, answer_match, rule_check, per-step state), `match_steps.py` (per-step judgement), `session_steps.py`, `denial.py`, `view_gates.py`, `provenance.py`, `enablers.py`.

- Steps are taken from the harness's session export `session.json` (every step as the model actually saw it: the arguments it issued and the output that entered its context); when there is no session export, the tool service's `steps.jsonl` is used. A call that the tool service did not receive (for example one rejected by the harness) also counts as a step, labelled error.
- Error and repeat steps are not checked against nodes. The call of a failed (error) step is not counted as "seen", so a step that retries with the same arguments after a failure and succeeds is effective, not a repeat.
- Each node (answer_match and rule_check alike) marks only the first step in the run that satisfies it as effective; steps that later print, re-read or recompute the same fact are redundant.
- A check states the fact itself, with no extra anchors (A && B is used only for the components of the fact itself, such as which flight, which day, what price). The value must be specific enough not to be satisfied by chance by an unrelated step: a collision credits the node to an unrelated step, and the step that actually reads the fact is then judged redundant.
- output means the text returned by the tool; the line-number prefix added by the `read` tool itself (`12: `) and the header/footer notes (such as `(End of file - total 13 lines)`) are not content.
- Values that the step itself negates do not count (`denial.py`): this applies only to tools written by the model (python / shell / bash / calculator / write / edit); the negation word must be typed by the model itself in the input of this step and be connected with the negated text in one passage (such as `It is FALSE that …`, `<value> is incorrect`, `NOT <value>`, `The source does NOT say: …`); the negated part is masked before answer_match is applied. The output of tools that display task materials (read, document, ocr, grep, zoom, etc.) is not filtered. For a rule script that matches text on its own, place a file whose name ends with `mask_denials.txt` under `rules/`, and the steps seen by the rule are masked in the same way.
- Two uniform gates for viewing steps (`view_gates.py`), applied to all tasks:
  - overwritten: an earlier step has modified or deleted an image / PDF task material, so viewing it by that path afterwards shows the model's own file, and this step satisfies no node; unless provenance tracing confirms that it still shows this material (a pixel-verified in-place crop or rotation, or re-saving with the original pixels, rotation by a multiple of 90°, or mirroring)
  - blank: a step whose returned image is entirely a single colour (grayscale standard deviation < 0.5) satisfies no rule_check node; answer_match nodes are not affected
  - For runs that have only `steps.jsonl` and no session export, returned images are restored, from the per-step snapshots by server-side path, to the pixels the model saw
- The state of rule_check (the state of the task container after this step): `state.path(p)` is the version of that file after this step (p is a path relative to /workspace, or an absolute path inside the container, such as `/home/task/.bashrc`), and None if the file does not exist; `state.text(p)`; `state.sql(db, query)` is a read-only query on the SQLite database after this step; `state.probe(name)` is the output, after this step and inside the task container, of a check command declared by the task (`probes` in task.yaml), such as an environment variable read by a newly opened interactive bash (for usage see `benchmark/shell_env_v1/gold/rules/`); `state.changed` is the files created or modified by this step (absolute paths in the container); `state.gold_dir` is the gold directory of this task. The state is recorded by the task container itself after each tool step (changed files in the tracked directories + output of the check commands; the tracked directories are /workspace, /home, /tmp, /etc by default, and task.yaml can change them with `track_roots`); teb-tools moves this step's result out of the container before returning it to the model (the task user has passwordless sudo, so old state left in the container could be read back); after the run ends it is exported to `snapshots/` in the run directory (by default `results/<run_id>/snapshots/`).
- rule_check can also see the steps before this one in the run: `state.history` is the list of steps from step 1 up to and including the current step, in the same format as `step` (tool / args / output / ok; viewing steps additionally have `images`: the images returned to the model), and does not include later steps; `state.cache` is a dictionary shared by all steps of the same run, for helper functions to cache across steps. A common use is recognising "the model crops an image itself and looks at it in the next step": the model first generates a PNG with PIL / numpy / OpenCV or zoom, document render_page, then reads / zooms / OCRs it in the next step, and the rule needs to know which part of the original material this image shows. `provenance.py` does static inference from the earlier steps without executing model code; it handles Python literals, arithmetic, loops and small functions, PIL/numpy/cv2 cropping, scaling, stitching and saving, shell heredocs, cp / mv, simple ImageMagick crops, and `python3 script.py` (the script content is taken from the earlier step that wrote it); the results of zoom and document render_page are read from their JSON output. Boxes that cannot be inferred are always treated as untraceable, with no guessing. The inferred region is also compared block by block, in pixels, with the image actually returned to the model in this step (`step["images"]`), and the zero-mean correlation coefficient must be ≥ 0.9 to count as confirmed. This threshold was calibrated on 678 real views: 98% of true regions reach 0.9; adjacent regions of the same size reach it only 4% of the time, mostly repetitive patterns such as ECG grids. When this step has no returned image to compare (e.g. OCR on a self-made image), viewing of such self-made images is not accepted; viewing the task material itself needs no comparison. The functions provided: `trace(step, state)` returns the `[(source, (left, top, right, bottom))]` seen in this step, where the source is a task-material image (workspace-relative path, original-image pixels) or a PDF page `"docs/a.pdf#p3"` (PDF point coordinates, so renderings at different dpi can be compared directly); `shows(step, state, source, point=… or box=…, min_cover=0.5, max_share=None)` judges whether this step saw enough of the point or box, and `max_share` can additionally require a close-up; `image_origin(path, state)` returns the source region that a file currently corresponds to; `written_images(step, state)` returns the images generated by this step and their sources. With these functions, viewing nodes can recognise the step that looks at the image; the step that crops the image is handled by the enabling-credit rule.
- Enabling credit (`enablers.py`): after node judgement is done, a redundant step also counts as effective if what it produced is used by a later effective step. There are three ways of being used.
  - Writing a file: a script is run (python3 x.py, python -m, bash x.sh with the commands inside the script followed, runpy.run_path) or imported; a data file is read, loaded, copied, format-converted or packaged; an image is viewed; or the file is matched by a glob with an explicit directory that really reads files, or by a shell `for f in <files>` loop. Files that are produced without being named also count: extraction into a directory (unzip -d, tar -x -C, zipfile / shutil extraction), format conversion into an output directory (soffice --convert-to), in-place saving of a LibreOffice document (UNO store()); when tool output is truncated and saved to `_teb/outputs/step_N.txt`, it counts as written by step N. Only the last step that wrote the file before the use is credited, because earlier overwritten versions did not enter later computation; if that last step only modified the file in place (edit, `sed -i`, `>>`, `tee -a`, reading it, changing it and writing it back), the last step before it that wrote the file in full is also credited, and the intermediate modifications do not count; if that last write is uncertain (a step that failed midway, a rerun of a script whose content cannot be inferred, an identical rerun, a write inside an "skip if the file already exists" check), nobody is credited.
  - Creating a directory: a directory not seen before this run was newly created with mkdir, and a later effective step writes or reads files inside it.
  - Listing a directory: a file or directory used by a later effective step is not given in the task prompt and first appears in the output of the step that lists the directory containing it (ls / find / tree, the glob tool, reading a directory, os.listdir / os.walk / glob / iterdir); that step then counts as effective, provided that the item was already in the task's initial workspace (the materials directory is authoritative), was not written or created by this run itself, and its name is not in the arguments of the listing step; listing the directory again afterwards does not count.
  - A step credited as effective can in turn serve as a "user" and be traced further back; for example write a script → run the script to generate a data file → load the data file and print the required fact, and all three steps count as effective. The premise is always that a later effective user exists: crops that were never viewed, scripts whose runs all failed or fed no effective step, and entries that were listed but never used all remain redundant; error and repeat steps are neither credited nor counted as users (a repeated write that is identical gives the credit to the first one).
  - "Used" is judged structurally, not textually. Python code is analysed by its syntax tree, and only counts if some expression evaluates to exactly this path (a literal, a simple variable, an f-string / % / format / path join built from them, an unmodified literal list or dict, a loop over them or over a small range, the known arguments substituted when calling a function defined in the same code, os.chdir) and it is passed to something other than print, logging, path tests, path construction or string methods. Control flow is followed as well: when the value of a condition (if, conditional expression, comprehension filter) can be computed from these known values, only that branch is followed; when it cannot be computed, variables bound differently in the branches become unknown, and reads, imports, runs and writes that happen only in some branches are not counted as certain (a write is recorded as uncertain); only the body of a single-branch if and the body of a try are counted as "run" (to accommodate patterns such as `if os.path.exists(p): load(p)`); for a loop that can break / return / raise / sys.exit, only what every iteration does is kept, and statements after `if <unknown condition>: continue` are treated as conditional; a glob result counts as having read all matching files only if every iteration of the loop directly reads "this item itself" (reading some other file derived from it does not count), and picking a single element with an index, pop() or max / min does not count as reading all matching files. Functions called by name are analysed at each call site with the arguments substituted (default values are those at definition time; globals and containers modified inside the function still count as modified after the call); methods of classes referenced in reachable code, and functions passed out as values, are analysed once at the definition (by the branch they are in; arguments unknown), and imports inside methods do not count (lazy imports). An import must resolve to this file via the importer's search path (for a script run by file name, the script's directory; for inline code and python -m, the working directory; plus directories the code adds to sys.path; relative imports only work inside a package); an imported module file counts only for its module-level code, plus the functions and classes the importer actually uses (`from m import f`, `m.f`; all of them for `import *`); `python -m mod` treats mod as the main program; when, in the search path of one process, the same module name has files written by this run in two directories, nobody is credited.
  - Shell commands are split command by command; only the arguments of commands that read files and of interpreters count; the arguments of rm / mkdir / echo / test / stat / ls / find, loop headers, exclusion patterns, redirections and tee targets do not count; `cd` changes the working directory of later commands (the working directory is unknown after `cd $VAR`, `cd ~`, `cd -`, popd, or a cd written after `||` or inside an if / loop body; a cd inside `( ... )` ends at the closing parenthesis). Each `*` in a glob matches only one path segment (`**` can span segments).
  - If, between the writer and the user, the file or a directory above it was deleted, or they were deleted by a glob (rm, find -delete / -exec rm, ls | xargs rm, a Python loop that deletes all entries of a directory or all matching files one by one), nobody is credited. An empty listing or a "directory does not exist" error cannot be taken as evidence that the directory originally existed. When a step cannot be analysed, all files it mentions that this run has written are treated as "write uncertain".
  - The implementation executes no code, and paths that cannot be inferred (including relative paths under an unknown working directory) are simply not followed, so it can only under-credit and never over-credit by guesswork. The `enables` column in a result row lists which steps this step was used by and in what way (writes / creates / reveals).
- When a run has no state snapshots, rule_check nodes cannot be judged (`unknown_rules` in the result), and no redundancy rate is given for this run.
- The output also lists "nodes not satisfied by any step" (leaves on paths this run did not take, or conclusions the model reached in its thinking); these are not errors.
- Evaluation uses the default setting of `label_run`, and the result carries `first_hit_only: true` and `enabling_credit: true`. `label_run(..., first_hit_only=False)` makes answer_match nodes count as effective at every step where the fact appears (rule_check nodes are always credited only once, at the first step); `enabling_credit=False` turns off enabling credit.

## Labelling rules enabled by default

`label_run` enables the following five items by default, and the result carries a `true` field of the same name for each; each can be turned off separately. The last item, numeric noise masking, has no switch.

- `same_output_repeat`: a step counts as a repeat only if the tool, arguments **and output** are all identical to an earlier successful step. Rerunning the same command after a file was changed and getting a different output is new work. When this item is turned off, only the tool and arguments are compared, as in the pseudo-code above.
- `exit_code_failure`: when the process of a python / shell step ends with a non-zero exit code (`(exit code N)` at the end of the output, N ≠ 0), the step is not counted as "seen"; if it hits no node, it is labelled error rather than redundant.
- `imageless_ocr_gate`: the OCR tool returns only text, no image. An OCR step that returned no image cannot satisfy "has viewed this image" rule_check nodes on the strength of `provenance.shows()` alone. Rules that depend on OCR text, and nodes whose rule script itself refers to OCR, are not affected; the nodes removed are listed in the `ocr_not_view` field of that row.
- `failed_producer_gate`: for a step whose process exited with a Traceback exception, enabling credit counts only the directories it actually created, i.e. those created by code before the failing statement, or directories where the snapshot shows this step wrote files; an mkdir that was not reached gets no credit and no longer holds the "first creation of the directory" position.
- `denial_not_true_header`: an upper-case `NOT TRUE:` / `NOT CORRECT:` / `NOT ACCURATE:` / `UNTRUE:` heading that the model writes at the start of a line itself negates the content that immediately follows it in the same passage, in the same way as the existing `FALSE:` heading.
- The numeric matching of answer_match additionally masks several positions that cannot be "seeing the fact": file paths and line numbers in Tracebacks and warnings; the link count, owner, date and time columns of `ls -l`; the `(exit code 0)` appended by the tool, and `(exit code 1)` after a Python exception. Other exit codes, file sizes, and image and array dimensions are not masked, because they may themselves be the fact the task asks for. This item has no switch; the masking logic is `evidence.mask_numeric_noise`.
- Helper function available to rule scripts, `step_status.did_nothing(step)`: judges whether the program of a python / shell step exited with an exception at the very first import and executed no statement before it. Rules that judge by code text that "some action was done" (such as cropping an image and saving it) should first exclude such steps; rules that judge facts written by the model are not affected. The labeller itself does not call this function.

## Command

```bash
.venv/bin/python -B runner/efficiency/match_steps.py benchmark/<task>/gold/evidence.yaml results/<run_id>/ [--json out.json]   # per-step judgement
```

It first validates the evidence graph (fields, numbering, from references, whether scripts exist) and exits with an error if it is invalid; it then outputs the label of every step and the node first satisfied (or the enabling-credit source), the count of each label, and the unsatisfied nodes. Run it with the Python that has `requirements-host.txt` installed: `provenance.py` depends on pypdfium2 to render PDF pages, and if it is missing there is no error, but the labels change.

## Example

Excerpt from `sql_chinook_v1`:

```yaml
- {id: 0000_def_fiscal_year, from: null, check: {method: answer_match, value: "Our fiscal year starts on 1 February"}}
- {id: 0001_def_net_revenue, from: null, check: {method: answer_match, value: "UnitPrice x Quantity minus the amount refunded for that line"}}
- {id: 0009_docs_listing, from: null, check: {method: answer_match, value: ["metrics_definitions.md && archive", "docs/metrics_definitions.md"]}}
- {id: 0011_genre_rock, from: [0000_def_fiscal_year, 0001_def_net_revenue, 0007_refunds], check: {method: answer_match, value: "Rock && 155.42"}}
- {id: 0018_genre_report, from: [0011_genre_rock, 0012_genre_latin, 0013_genre_metal], check: {method: rule_check, script: rules/report_csv.py}}
```

```python
# rules/report_csv.py
"""The genre report exists in the workspace and matches the gold rows (same check as checker.py)."""

import csv
import io
import json


def check(step, state):
    text = state.text("output/genre_revenue_fy2024.csv")
    if text is None:
        return False
    spec = json.loads((state.gold_dir / "answer.json").read_text())["report"]
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows or rows[0] != spec["header"] or len(rows) - 1 != len(spec["rows"]):
        return False
    try:
        return all(g[0] == e[0] and abs(float(g[1]) - float(e[1])) <= 0.01 for g, e in zip(rows[1:], spec["rows"]))
    except (IndexError, ValueError):
        return False
```
