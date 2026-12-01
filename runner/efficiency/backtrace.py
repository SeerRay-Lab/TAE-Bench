"""Step labelling with content-repeat detection and address backtracing.

    python3 runner/efficiency/backtrace.py <graph.yaml> <run_dir> [--json out.json]

1. 错误   the call failed.
2. 重复   the same call with the same output as an earlier step, or a read-only step whose output is exactly what one earlier step
          already showed (same content lines; line numbers / "file:line:" prefixes ignored). A subset (a filtered
          view) or a superset (more content) is not a repeat.
3. 有效   hits an evidence node (the usual protocol).
4. 回溯   every earlier non-repeated step that touched an address a 有效 step uses becomes 有效 too, recursively.
          Addresses are the things a step opens or queries: file paths, SQL tables, URLs; `import x` uses x.py. "Touched" = named in its
          arguments (read, run, written, queried) or listed in its output.
5. 冗余   everything else.
"""
import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import State  # noqa: E402
from match_steps import label_run  # noqa: E402
from session_steps import load_session_steps  # noqa: E402

EXT = ('py|sh|r|js|ts|sql|rq|csv|tsv|json|jsonl|txt|md|xlsx|xls|docx|pdf|pptx|parquet|db|sqlite|ttl|owl|xml|html|yaml|yml|eml|log|ipynb|png|jpg|wav|mp3|mp4'
       '|mol|cif|pdb|sdf|xyz|fasta|fa|fastq|vcf|gff|gtf|bed|toml|ini|cfg|conf|c|cc|cxx|h|hh|cpp|hpp|rs|go|java|scala|kt|rb|php|lua|jl|cs|sage|lean|so|step|stl|ttf|tex|npy|npz|pt|pth|safetensors|ckpt|gz|tar|zip|bin|dat|pkl|pickle|joblib|feather|h5|hdf5')  # + science / code (TB4); + python caches
PATH = re.compile(rf'[\w\-.()]+\.(?:{EXT})\b', re.I)                              # file names (directories dropped)
TABLE = re.compile(r'(?i)(?:\b(?:from|join|into|update)\s+|table_info\s*\(\s*|\.schema\s+)["\'`]?([A-Za-z_]\w*)')
URL = re.compile(r'https?://[^\s"\'<>)]+')
PREFIX = re.compile(r'^\s*(?:Line\s+)?\d+\s*[:|]\s?|^\S+?:\d+:')              # read / grep / rg line prefixes


GLOB = re.compile(rf'[\w\-.()*]*\*[\w\-.()*]*\.(?:{EXT})\b', re.I)
IMPORT = re.compile(r'(?:(?<=\\n)|(?<![\w.]))(?:from\s+([A-Za-z_]\w*)[\w.]*\s+import\b|import\s+([A-Za-z_]\w*))')  # own modules: import x -> x.py
RELIMPORT = re.compile(r'from\s+\.+([A-Za-z_]\w*)?\s+import\s+\(?([\w ,]+)')


def imports(text):
    """Modules a step imports, as file names (matched on the raw text: JSON-encoded code keeps \\n)."""
    mods = {(a or b) + '.py' for a, b in IMPORT.findall(text or '')}
    for mod, names in RELIMPORT.findall(text or ''):          # from .graph import X / from . import a, b
        mods |= {mod + '.py'} if mod else {n + '.py' for n in re.findall(r'[A-Za-z_]\w*', names)}
    return mods


def addresses(text):
    text = (text or '').replace('\\\\', '').replace('\\', '')                      # shell escapes: doc_\\(general\\)_012.md
    return set(PATH.findall(text)) | set(GLOB.findall(text)) | {t.lower() for t in TABLE.findall(text)} | set(URL.findall(text))


def overlap(touched, used):
    """Shared addresses; a glob the later step used matches the concrete names an earlier step touched."""
    globs = [g for g in used if '*' in g]
    return bool(touched & used) or any(fnmatch.fnmatch(t, g) for g in globs for t in touched)


def content(text):
    return {PREFIX.sub('', l).strip() for l in (text or '').splitlines() if len(PREFIX.sub('', l).strip()) >= 8}


def label(graph, run_dir):
    graph, run_dir = Path(graph), Path(run_dir)
    rows = {r['step']: r for r in label_run(graph, run_dir, same_output_repeat=True)['rows']}
    steps = load_session_steps(run_dir)                       # what the model saw; gold replays: the server log
    if steps is None:
        steps = [json.loads(l) for l in (run_dir / 'steps.jsonl').read_text().split('\n') if l.strip()]  # not splitlines(): U+0085 in tool output
    steps = [s for s in steps if s.get('step') in rows]
    snap = run_dir / 'snapshots' if (run_dir / 'snapshots').is_dir() else None
    wrote = lambda s: bool(snap) and bool(State(snap, s['step'], graph.parent).changed)

    # 2. content repeats: a read-only step whose output is exactly what an earlier step already showed
    seen = []
    for s in steps:
        r, shown = rows[s['step']], content(s.get('output'))
        if r['label'] in ('有效', '冗余') and shown and shown in seen and not wrote(s):
            r['label'], r['repeat_of_content'] = '重复', True
        if r['label'] != '错误':
            seen.append(shown)

    # 4. backtrace over addresses
    args = {s['step']: json.dumps(s.get('args'), ensure_ascii=False) for s in steps}
    uses = {k: addresses(v) for k, v in args.items()}
    touched = {s['step']: uses[s['step']] | addresses(s.get('output') or '') for s in steps}
    files = set().union(*touched.values()) if touched else set()     # own modules only: import numpy is no address
    for k, v in args.items():
        uses[k] |= imports(v) & files
        touched[k] |= imports(v) & files
    order = [s['step'] for s in steps]
    todo = [k for k in order if rows[k]['label'] == '有效']
    credited = set(todo)
    while todo:
        b = todo.pop()
        for a in order[:order.index(b)]:
            if a not in credited and rows[a]['label'] == '冗余' and overlap(touched[a], uses[b]):
                credited.add(a)
                rows[a].update(label='有效', via=b)
                todo.append(a)

    counts = {}
    for r in rows.values():
        counts[r['label']] = counts.get(r['label'], 0) + 1
    return {'rows': list(rows.values()), 'counts': counts}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('graph')
    p.add_argument('run_dir')
    p.add_argument('--json', type=Path)
    a = p.parse_args()
    res = label(a.graph, a.run_dir)
    print(json.dumps(res['counts'], ensure_ascii=False))
    if a.json:
        a.json.write_text(json.dumps(res, ensure_ascii=False, indent=1))
