"""Deterministic source identity for native checkouts and Git-free deployments.

The existing scientific comparison key includes ROS owner source and the deployed
GP provider. Git identity is additional evidence, never a substitute for bytes.
A supplied build revision is labeled unverified; no Git history enters an image.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


SCIENTIFIC_PATHS = (
    'src',
    'ml_workspace/research_models/gaussian_process/pyproject.toml',
    'ml_workspace/research_models/gaussian_process/adaptive_tracking_gp',
)
PACKAGED_PATHS = (*SCIENTIFIC_PATHS, 'Dockerfile', 'compose.yaml', '.dockerignore',
                  'README.md', 'LICENSE', 'tools/docker')
HASH_SCHEMA = 'adaptive-tracking-source-v2'


def _excluded(path):
    return (any(p.startswith('.') or p in {'__pycache__', 'build', 'install', 'log'}
                or p.endswith('.egg-info') for p in path.parts)
            or path.suffix in {'.pyc', '.pyo', '.so', '.bak', '.orig'})


def _inventory(root, paths):
    files = {}
    for name in paths:
        start = root / name
        if start.is_symlink():
            raise ValueError(f'source provenance does not permit symlinks: {name}')
        candidates = start.rglob('*') if start.is_dir() else [start]
        for path in candidates:
            relative = path.relative_to(root)
            # Top-level .dockerignore is a real deployment input.
            if relative.as_posix() != '.dockerignore' and _excluded(relative):
                continue
            if path.is_symlink():
                raise ValueError(f'source provenance does not permit symlinks: {relative}')
            if path.is_file():
                content = path.read_bytes()
                files[relative.as_posix()] = dict(bytes=len(content),
                    sha256=hashlib.sha256(content).hexdigest())
    return dict(sorted(files.items()))


def _digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def build_manifest(root, *, revision=None):
    """Identify source bytes without Git; optionally retain an asserted revision."""
    root = Path(root).resolve()
    if revision == '':
        revision = None
    if revision is not None and (not isinstance(revision, str)
            or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', revision)):
        raise ValueError('source revision must be a full lowercase Git object ID')
    scientific = _inventory(root, SCIENTIFIC_PATHS)
    if not any(name.startswith('src/') for name in scientific):
        raise ValueError('source provenance requires ROS package source')
    files = _inventory(root, PACKAGED_PATHS)
    return dict(schema_version=1, kind='packaged_source', hash_schema=HASH_SCHEMA,
        scientific_paths=list(SCIENTIFIC_PATHS), packaged_paths=list(PACKAGED_PATHS),
        worktree_source_sha256=_digest(scientific), packaged_source_sha256=_digest(files),
        files=files, revision=revision,
        revision_basis='supplied_unverified' if revision else 'unavailable',
        branch=None, status=None, tracked_diff_sha256=None)


def _git(root, *args):
    try:
        return subprocess.check_output(['git', '-C', str(root), *args],
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_provenance(root=None):
    """Validate explicit deployment evidence, or inspect a native source root.

    A configured manifest never silently falls back to another source identity.
    Archive/unavailable provenance cannot claim a clean Git diff or revision.
    """
    manifest_path = os.environ.get('ADAPTIVE_SOURCE_MANIFEST')
    if root is None and manifest_path:
        try:
            source_root = os.environ['ADAPTIVE_SOURCE_ROOT']
            supplied = json.loads(Path(manifest_path).read_text())
            actual = build_manifest(source_root, revision=supplied.get('revision'))
            if supplied != actual:
                raise ValueError('source manifest does not match packaged source')
            actual.pop('files')
            return actual
        except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
            raise ValueError(f'invalid source provenance manifest: {error}') from error
    if root is None:
        root = os.environ.get('ADAPTIVE_SOURCE_ROOT')
        if root is None:
            # Bind automatic discovery to the executing package, never cwd.
            # A detached installation needs an explicit source mapping/manifest.
            module = Path(__file__).resolve()
            for candidate in module.parents:
                owner = candidate / 'src/robot_experiments/robot_experiments/provenance.py'
                if owner.is_file() and owner.read_bytes() == module.read_bytes():
                    root = candidate
                    break
    root = Path(root).resolve() if root is not None else None
    if root is None or not (root / 'src').is_dir():
        return dict(kind='unavailable', hash_schema=HASH_SCHEMA, worktree_source_sha256=None,
            revision=None, branch=None, status=None, tracked_diff_sha256=None,
            reason='No source tree or explicit deployment manifest available')
    result = build_manifest(root)
    result.pop('files')
    top = _git(root, 'rev-parse', '--show-toplevel')
    revision = _git(root, 'rev-parse', 'HEAD') if top == str(root) else None
    diff = _git(root, 'diff', 'HEAD') if revision else None
    result.update(kind='git_checkout' if revision else 'source_archive', revision=revision,
        revision_basis='git' if revision else 'unavailable',
        branch=_git(root, 'branch', '--show-current') if revision else None,
        status=_git(root, 'status', '--short') if revision else None,
        tracked_diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff is not None else None)
    return result


def main():
    """Write build evidence using the same owner as runtime comparison identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', default=None)
    args = parser.parse_args()
    value = build_manifest(args.root, revision=args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2) + '\n')


if __name__ == '__main__':
    main()
