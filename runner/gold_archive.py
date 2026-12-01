"""Resolve and verify durable golden archives for offline validation only."""
import hashlib
import json
import os
from pathlib import Path

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_gold_archive(summary, root):
    """Resolve explicit recovery archives only with a complete durable receipt.

    Never fall back from an invalid declared archive to a partial results export.
    The normal legacy results layout is unchanged when no alternate is declared.
    """
    root = Path(root)
    run_id = summary['run_id']
    canonical = root / 'results' / run_id
    declared_manifest = summary.get('archive_manifest')
    manifest_path = Path(declared_manifest) if declared_manifest else canonical / 'archive_manifest.json'
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    explicit = summary.get('archive_path')
    if not manifest_path.is_file():
        if explicit or declared_manifest:
            raise ValueError('declared gold archive requires a verified complete archive_manifest.json')
        return canonical
    if summary.get('archive_manifest_sha256') and sha256_file(manifest_path) != summary['archive_manifest_sha256']:
        raise ValueError('archive manifest differs from the pinned gold summary')
    receipt = json.loads(manifest_path.read_text())
    if receipt.get('run_id') != run_id or receipt.get('verified_complete') is not True:
        raise ValueError('archive manifest is incomplete or belongs to another run')
    run = Path(explicit or receipt['archive_path'])
    if not run.is_absolute():
        run = root / run
    if run.resolve() != Path(receipt['archive_path']).resolve() or not run.is_dir():
        raise ValueError('declared archive directory does not match the verified manifest')
    tar = Path(receipt['durable_tar'])
    if not tar.is_absolute():
        tar = root / tar
    if tar.stat().st_size != receipt['tar_bytes'] or sha256_file(tar) != receipt['tar_sha256']:
        raise ValueError('durable gold archive failed size/SHA256 verification')
    files = receipt.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('archive manifest has no complete file inventory')
    expected = set()
    for item in files:
        rel = Path(item['path'])
        if rel.is_absolute() or '..' in rel.parts or str(rel) in expected:
            raise ValueError('unsafe or duplicate archive manifest path')
        expected.add(str(rel))
        p = run / rel
        if item.get('type') == 'symlink':
            if not p.is_symlink() or os.readlink(p) != item['target']:
                raise ValueError(f'archive symlink differs: {rel}')
        elif not p.is_file() or p.stat().st_size != item['bytes'] or sha256_file(p) != item['sha256']:
            raise ValueError(f'archive file missing or changed: {rel}')
    actual = {str(p.relative_to(run)) for p in run.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != expected:
        raise ValueError('archive directory file set differs from its complete manifest')
    if not {'run.json', 'steps.jsonl', 'evaluation.json'} <= expected or not (run / 'snapshots').is_dir() or not (run / 'final').is_dir():
        raise ValueError('archive lacks required run, final state or snapshots')
    if json.loads((run / 'run.json').read_text()).get('run_id') != run_id:
        raise ValueError('archive run.json belongs to another run')
    return run


