"""Deployment contracts; integration is explicitly separate from image execution."""
import importlib.util
import os
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_git_free_build_installs_only_runtime_gp_provider():
    docker = (ROOT / 'Dockerfile').read_text()
    assert "test -d .git" not in docker
    assert 'robot_experiments.provenance' in docker
    assert 'ml_workspace/research_models/gaussian_process' in docker
    assert '--no-deps --no-build-isolation' in docker
    assert 'ADAPTIVE_SOURCE_MANIFEST=/opt/testbed-image/source.json' in docker
    assert 'ADAPTIVE_ML_DATA_ROOT=/data/ml_workspace/data/raw' in docker
    assert 'WORKDIR /data' in docker


def test_entrypoint_preserves_existing_lifecycle_and_persistent_cli_cwd():
    entry = (ROOT / 'tools/docker/entrypoint.sh').read_text()
    assert 'cd /data' in entry
    assert 'exec "$@"' in entry
    assert 'cp -n' in entry
    assert 'rm -' not in entry
    assert 'chown' not in entry


def test_compose_security_and_persistence_defaults():
    compose = yaml.safe_load((ROOT / 'compose.yaml').read_text())
    service = compose['services']['testbed']
    assert service['user'] == '10001:10001'
    assert service['init'] is True
    assert service['cap_drop'] == ['ALL']
    assert service['security_opt'] == ['no-new-privileges:true']
    assert service['volumes'] == ['testbed-data:/data']
    assert service.get('network_mode') != 'host'
    assert not service.get('privileged')
    assert '127.0.0.1:' in service['ports'][0]
    assert not service.get('environment', {}).get('ENABLE_ACTUATION')


@pytest.fixture
def buildkit_context(tmp_path):
    """Use only declared public inputs plus synthetic forbidden files, never user data."""
    if os.environ.get('ADAPTIVE_TEST_DOCKER_CONTEXT') != '1':
        pytest.skip('opt in to actual Docker export with ADAPTIVE_TEST_DOCKER_CONTEXT=1')
    if shutil.which('docker') is None:
        pytest.fail('Docker CLI required by the explicitly enabled context regression')
    owner = runpy.run_path(str(ROOT / 'src/robot_experiments/robot_experiments/provenance.py'))
    required = set(owner['build_manifest'](ROOT)['files'])
    context = tmp_path / 'context'
    for name in required:
        target = context / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    # Export the real ignore policy without dependency installation or compilation.
    (context / 'Dockerfile').write_text('FROM scratch\nCOPY . /payload\n')
    forbidden = [
        'ml_workspace/data/raw/DO_NOT_SHIP.txt',
        'ml_workspace/data/processed/DO_NOT_SHIP.txt',
        'ml_workspace/notebooks/DO_NOT_SHIP.ipynb',
        'ml_workspace/test_support/DO_NOT_SHIP.txt',
        'tools/private_evidence/DO_NOT_SHIP.txt',
        '.git/DO_NOT_SHIP.txt',
        'src/robot_control/.git/DO_NOT_SHIP.txt',
        'ml_workspace/.venv-ml/DO_NOT_SHIP.txt',
        'tools/docker/.venv/DO_NOT_SHIP.txt',
        'tools/docker/__pycache__/DO_NOT_SHIP.pyc',
        'src/robot_control/build/DO_NOT_SHIP.txt',
        'src/robot_control/install/DO_NOT_SHIP.txt',
        'src/robot_control/log/DO_NOT_SHIP.txt',
        'src/robot_control/.env.local',
        'src/robot_control/.aws/credentials',
        'src/robot_control/.ssh/id_rsa',
        'src/robot_control/private.pem',
        'src/robot_control/private.key',
        'src/robot_control/credentials.json',
        'src/robot_control/secrets.yaml',
        'src/robot_control/config.local.yaml',
        'tools/docker/research.ipynb',
        'tools/docker/.ipynb_checkpoints/DO_NOT_SHIP.txt',
        'tools/docker/checkpoint.npz',
        'src/robot_control/weights.onnx',
        'ml_workspace/research_models/gaussian_process/adaptive_tracking_gp/model.pkl',
    ]
    for name in forbidden:
        assert name not in required
        path = context / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic exclusion sentinel; no private data\n')
    return context, required


def _export_context(context, destination):
    result = subprocess.run(
        ['docker', 'build', '--progress=plain', '--output',
         f'type=local,dest={destination}', str(context)],
        env={**os.environ, 'DOCKER_BUILDKIT': '1'}, capture_output=True, text=True,
        timeout=120)
    destination.with_suffix('.build.log').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    return destination / 'payload'


def _assert_context_inventory(export, context, required):
    actual = {str(p.relative_to(export)) for p in export.rglob('*') if p.is_file()}
    missing, unexpected = sorted(required - actual), sorted(actual - required)
    assert not missing, f'missing required deployment inputs: {missing}'
    assert not unexpected, f'unexpected deployment inputs: {unexpected}'
    for name in required:
        assert (export / name).read_bytes() == (context / name).read_bytes(), name


def test_buildkit_context_allowlist(buildkit_context, tmp_path):
    context, required = buildkit_context
    exported = _export_context(context, tmp_path / 'export')
    _assert_context_inventory(exported, context, required)


def test_buildkit_context_reports_missing_required_input(buildkit_context, tmp_path):
    context, required = buildkit_context
    with (context / '.dockerignore').open('a') as stream:
        stream.write('\ntools/docker/entrypoint.sh\n')
    exported = _export_context(context, tmp_path / 'export')
    with pytest.raises(AssertionError, match='missing required deployment inputs:.*entrypoint'):
        _assert_context_inventory(exported, context, required)


def test_installed_gp_registration_loading_and_ros_cli_child(tmp_path):
    pytest.importorskip('rclpy')
    path = ROOT / 'tools/docker/verify_install.py'
    spec = importlib.util.spec_from_file_location('deployment_verify', path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    result = verifier.verify_gp(tmp_path)
    assert set(result['implementations']) == {
        'research_rbf_gp_v1', 'research_independent_rbf_gp_v1'}
    assert result['child']['python'] == result['python']
    assert result['child']['predictions'] == result['predictions']
    assert result['compatibility_rejection_verified'] is True
    assert not any((ROOT / 'ml_workspace/data/raw').glob('*/manifest.json'))


def test_existing_cli_and_export_owners_use_persistent_destinations(tmp_path, monkeypatch):
    from robot_experiments.backend import ExperimentBackend
    from robot_experiments.catalog import ExperimentCatalog
    from robot_experiments.recording.dataset import export_options

    data = tmp_path / 'data'
    data.mkdir()
    monkeypatch.chdir(data)
    monkeypatch.setenv('ADAPTIVE_ML_DATA_ROOT', str(data / 'ml_workspace/data/raw'))
    catalog = ExperimentCatalog(data / 'catalog.yaml', lambda name: ROOT / 'src' / name)
    backend = ExperimentBackend(data, catalog=catalog)
    backend.initialize()
    frozen = catalog.path.read_bytes()
    spec = catalog.prepare('EXP-SAMPLE')
    assert Path(spec['output']['directory']).is_relative_to(data)
    assert spec['runtime']['enable_actuation'] is False
    assert spec['variants'][0]['plan']['runtime']['publish_commands'] is False
    assert Path(export_options(True)['output_root']) == data / 'ml_workspace/data/raw'
    assert catalog.path.read_bytes() == frozen
    assert backend.list_runs() == []
    assert backend.list_residual_models() == []
    assert len(backend.list_sessions()) == 1


def test_snapshot_repository_uses_the_verified_pinned_snapshot_key():
    import hashlib

    key = ROOT / 'tools/docker/ros-snapshots.asc'
    assert key.is_file()
    digest = '6d2ff4af9d56b304213de7664551f6986174a68bae76476b7ad21469b27a28c4'
    assert hashlib.sha256(key.read_bytes()).hexdigest() == digest
    docker = (ROOT / 'Dockerfile').read_text()
    assert 'signed-by=/usr/share/keyrings/ros-snapshots.asc' in docker
    assert digest in docker
    assert 'ros-jazzy-gz-physics-vendor=0.0.7-1noble.20260604.105412' in docker
    assert 'ros-jazzy-gz-dartsim-vendor=0.0.3-1noble.20260225.232143' in docker


@pytest.mark.parametrize('trailing_slash', [True, False])
def test_ubuntu_snapshot_rewrite_executes_the_dockerfile_sed(tmp_path, trailing_slash):
    """Execute the real RUN command against the pinned Noble image's Deb822 fields."""
    import os
    import re
    import shlex
    import subprocess

    docker = (ROOT / 'Dockerfile').read_text()
    logical = re.sub(r'\\\n\s*', ' ', docker)
    commands = re.findall(r'^RUN (sed .*?/etc/apt/sources.list.d/ubuntu.sources)$',
                          logical, re.MULTILINE)
    assert len(commands) == 1
    snapshot = re.search(r'^ARG UBUNTU_SNAPSHOT=(\S+)$', docker, re.MULTILINE)[1]
    suffix = '/' if trailing_slash else ''
    # Actual two repository stanzas from the pinned Ubuntu base image.
    original = (
        'Types: deb\n'
        f'URIs: http://archive.ubuntu.com/ubuntu{suffix}\n'
        'Suites: noble noble-updates noble-backports\n'
        'Components: main universe restricted multiverse\n'
        'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n\n'
        'Types: deb\n'
        f'URIs: http://security.ubuntu.com/ubuntu{suffix}\n'
        'Suites: noble-security\n'
        'Components: main universe restricted multiverse\n'
        'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n\n'
        '# Preserve lookalike hostnames and unrelated URLs.\n'
        'URIs: http://archiveXubuntuYcom/ubuntu/\n'
        'URIs: https://example.invalid/ubuntu/\n'
    )
    path = tmp_path / 'ubuntu.sources'
    path.write_text(original)
    command = commands[0].replace('/etc/apt/sources.list.d/ubuntu.sources',
                                  shlex.quote(str(path)))
    subprocess.run(['bash', '-o', 'pipefail', '-c', command], check=True,
                   env={**os.environ, 'UBUNTU_SNAPSHOT': snapshot},
                   capture_output=True, text=True)
    expected = original
    for host in ('archive', 'security'):
        expected = expected.replace(f'http://{host}.ubuntu.com/ubuntu{suffix}',
                                    f'http://snapshot.ubuntu.com/ubuntu/{snapshot}/')
    assert path.read_text() == expected
