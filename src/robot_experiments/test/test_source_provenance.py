"""Scientific identity survives Git-free deployment without invented Git evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from robot_experiments import provenance


def source(root):
    for name, value in {
        'src/owner/model.py': 'equation = 1\n',
        'ml_workspace/research_models/gaussian_process/pyproject.toml': 'version = "1"\n',
        'ml_workspace/research_models/gaussian_process/adaptive_tracking_gp/model.py': 'kernel = 1\n',
        'Dockerfile': 'FROM test\n',
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    return root


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def commit(root):
    git(root, 'init', '-q')
    git(root, 'add', '.')
    git(root, '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid',
        'commit', '-qm', 'fixture')


def test_archive_provenance_is_deterministic_and_does_not_claim_git(tmp_path):
    root = source(tmp_path / 'archive')
    copy = tmp_path / 'elsewhere'
    shutil.copytree(root, copy)
    first = provenance.source_provenance(root)
    assert first == provenance.source_provenance(copy)
    assert first['kind'] == 'source_archive'
    assert first['worktree_source_sha256']
    assert all(first[k] is None for k in ('revision', 'branch', 'status', 'tracked_diff_sha256'))


def test_native_and_linked_worktree_have_the_same_scientific_identity(tmp_path):
    root = source(tmp_path / 'native')
    commit(root)
    linked = tmp_path / 'linked'
    git(root, 'worktree', 'add', '-q', '--detach', str(linked))
    archive = tmp_path / 'archive'
    shutil.copytree(root, archive, ignore=shutil.ignore_patterns('.git'))
    observations = [provenance.source_provenance(p) for p in (root, linked, archive)]
    assert len({p['worktree_source_sha256'] for p in observations}) == 1
    assert observations[0]['revision'] == git(root, 'rev-parse', 'HEAD')
    assert observations[0]['tracked_diff_sha256'] == hashlib.sha256(b'').hexdigest()
    assert observations[1]['revision'] == observations[0]['revision']
    (root / 'src/owner/model.py').write_text('changed\n')
    dirty = provenance.source_provenance(root)
    assert dirty['worktree_source_sha256'] != observations[0]['worktree_source_sha256']
    assert dirty['tracked_diff_sha256'] != observations[0]['tracked_diff_sha256']
    assert dirty['status']


def test_gp_source_changes_affect_scientific_comparability(tmp_path):
    root = source(tmp_path)
    before = provenance.source_provenance(root)
    (root / 'ml_workspace/research_models/gaussian_process/adaptive_tracking_gp/model.py').write_text('kernel = 2\n')
    assert provenance.source_provenance(root)['worktree_source_sha256'] != before['worktree_source_sha256']


def test_root_license_is_packaged_but_not_scientific_input(tmp_path):
    root = source(tmp_path)
    before = provenance.build_manifest(root)
    (root / 'LICENSE').write_text('license text\n')
    after = provenance.build_manifest(root)
    assert 'LICENSE' in after['files']
    assert after['packaged_source_sha256'] != before['packaged_source_sha256']
    assert after['worktree_source_sha256'] == before['worktree_source_sha256']


def test_generated_files_do_not_change_identity(tmp_path):
    root = source(tmp_path)
    before = provenance.build_manifest(root)
    for name in ('src/owner/__pycache__/model.pyc', 'src/owner/build/output',
                 'src/owner/owner.egg-info/PKG-INFO', 'src/owner/.git/HEAD'):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('generated')
    assert provenance.build_manifest(root) == before


@pytest.mark.parametrize('change', ['modified', 'missing', 'additional', 'manifest'])
def test_deployment_manifest_rejects_inconsistent_source(tmp_path, monkeypatch, change):
    root = source(tmp_path / 'image')
    manifest = tmp_path / 'source.json'
    manifest.write_text(json.dumps(provenance.build_manifest(root)))
    monkeypatch.setenv('ADAPTIVE_SOURCE_MANIFEST', str(manifest))
    monkeypatch.setenv('ADAPTIVE_SOURCE_ROOT', str(root))
    assert provenance.source_provenance()['kind'] == 'packaged_source'
    target = root / 'src/owner/model.py'
    if change == 'modified': target.write_text('wrong')
    elif change == 'missing': target.unlink()
    elif change == 'additional': (root / 'src/owner/new.py').write_text('new')
    else: manifest.write_text('{}')
    with pytest.raises(ValueError, match='provenance|source manifest'):
        provenance.source_provenance()


def test_supplied_revision_is_labeled_not_claimed_verified(tmp_path):
    root = source(tmp_path)
    manifest = provenance.build_manifest(root, revision='a' * 40)
    assert manifest['revision'] == 'a' * 40
    assert manifest['revision_basis'] == 'supplied_unverified'
    assert manifest['tracked_diff_sha256'] is None
    assert manifest['status'] is None
    with pytest.raises(ValueError, match='revision'):
        provenance.build_manifest(root, revision='latest')


def test_missing_source_is_explicitly_unavailable(tmp_path):
    observed = provenance.source_provenance(tmp_path)
    assert observed['worktree_source_sha256'] is None
    assert observed['kind'] == 'unavailable'
    assert observed['reason']


def test_source_symlinks_are_not_silently_followed(tmp_path):
    root = source(tmp_path / 'image')
    (root / 'src/owner/escape.py').symlink_to('/etc/hostname')
    with pytest.raises(ValueError, match='symlink'):
        provenance.build_manifest(root)


def test_packaged_identity_feeds_the_existing_explain_comparison_contract(tmp_path, monkeypatch):
    from robot_experiments.catalog import ExperimentCatalog
    from robot_experiments.explain import explain_experiment
    from robot_experiments.runner import _git

    src = Path(__file__).resolve().parents[2]
    root = source(tmp_path / 'image')
    manifest = tmp_path / 'source.json'
    manifest.write_text(json.dumps(provenance.build_manifest(root)))
    monkeypatch.setenv('ADAPTIVE_SOURCE_MANIFEST', str(manifest))
    monkeypatch.setenv('ADAPTIVE_SOURCE_ROOT', str(root))
    native = provenance.source_provenance(root)
    assert _git()['worktree_source_sha256'] == native['worktree_source_sha256']
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml', lambda name: src / name)
    catalog.initialize()
    spec = catalog.prepare('EXP-SAMPLE')
    explanation = explain_experiment(spec, lambda name: src / name)
    for run in explanation['runs']:
        evaluation = run['comparison']['protected_conditions']['evaluation']
        assert evaluation['source_sha256'] == native['worktree_source_sha256']
    assert explanation['comparison']['runtime_eligibility'] is None


def test_native_discovery_does_not_hash_an_unrelated_current_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv('ADAPTIVE_SOURCE_MANIFEST', raising=False)
    monkeypatch.delenv('ADAPTIVE_SOURCE_ROOT', raising=False)
    unrelated = source(tmp_path / 'unrelated')
    commit(unrelated)
    monkeypatch.chdir(unrelated)
    executing_root = Path(__file__).resolve().parents[3]
    expected = provenance.source_provenance(executing_root)
    assert provenance.source_provenance() == expected
    assert expected['worktree_source_sha256'] != provenance.source_provenance(unrelated)['worktree_source_sha256']


def test_detached_install_without_source_mapping_reports_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv('ADAPTIVE_SOURCE_MANIFEST', raising=False)
    monkeypatch.delenv('ADAPTIVE_SOURCE_ROOT', raising=False)
    installed = tmp_path / 'install/lib/python3.12/site-packages/robot_experiments/provenance.py'
    installed.parent.mkdir(parents=True)
    installed.write_bytes(Path(provenance.__file__).read_bytes())
    monkeypatch.setattr(provenance, '__file__', str(installed))
    unrelated = source(tmp_path / 'unrelated')
    commit(unrelated)
    monkeypatch.chdir(unrelated)
    assert provenance.source_provenance()['kind'] == 'unavailable'
