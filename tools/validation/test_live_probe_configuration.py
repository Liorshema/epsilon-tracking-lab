"""Live probes select a real Catalog experiment without starting a simulator."""

import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize('filename', ['m02_resolution_reset.py', 'm09_live.py'])
@pytest.mark.parametrize('selection', [None, 'EXP-CUSTOM'])
def test_probe_uses_selected_catalog_experiment(tmp_path, monkeypatch, filename, selection):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location('probe_under_test', path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    selected = []

    class Prepared:
        def __init__(self, **kwargs):
            pass

        def prepare(self, experiment):
            selected.append(experiment)
            raise LookupError('stop before materialization or launch')

    mode = '--enable-actuation' if filename == 'm02_resolution_reset.py' else '--compute-only'
    argv = [str(path), '--output', str(tmp_path), mode]
    if selection:
        argv += ['--experiment', selection]
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(probe, 'ExperimentCatalog', Prepared)
    monkeypatch.setattr(probe, 'create_study_directory', lambda *args: tmp_path)
    with pytest.raises(LookupError, match='stop before materialization or launch'):
        probe.main()
    assert selected == [selection or 'EXP-SAMPLE']


@pytest.mark.parametrize('filename,mode,custom_system', [
    ('m02_resolution_reset.py', '--enable-actuation', False),
    ('m02_resolution_reset.py', '--enable-actuation', True),
    ('m09_live.py', '--enable-actuation', False),
    ('m09_live.py', '--compute-only', False),
])
def test_probe_materializes_the_explicit_mode(tmp_path, monkeypatch, filename, mode,
                                            custom_system):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location('probe_materialization', path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    from robot_experiments.catalog import ExperimentCatalog
    from robot_experiments.configuration import materialize_run
    source = Path(__file__).resolve().parents[2] / 'src'
    share = lambda name: source / name
    captured = []

    def materialize(*args, **kwargs):
        prepared = materialize_run(*args, **kwargs)
        captured.append(prepared)
        raise LookupError('stop after actual materialization, before ROS')

    argv = [str(path), '--output', str(tmp_path), mode]
    if custom_system:
        system = ExperimentCatalog(share=share).prepare('EXP-SAMPLE')['variants'][0]['plan']['source']
        argv += ['--system-config', str(system)]
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(probe, 'create_study_directory', lambda *args: tmp_path)
    monkeypatch.setattr(probe, 'get_package_share_directory', lambda name: str(share(name)))
    monkeypatch.setattr(probe, 'materialize_run', materialize)
    with pytest.raises(LookupError, match='stop after actual materialization'):
        probe.main()
    runtime = captured[0]['plan']['runtime']
    enabled = mode == '--enable-actuation'
    assert runtime['enable_actuation'] is enabled
    assert runtime['publish_commands'] is enabled


@pytest.mark.parametrize('filename', ['m02_resolution_reset.py', 'm09_live.py'])
def test_probe_requires_explicit_mode_before_any_catalog_access(tmp_path, monkeypatch, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location('probe_mode_required', path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(sys, 'argv', [str(path), '--output', str(tmp_path)])
    monkeypatch.setattr(probe, 'ExperimentCatalog', lambda **kwargs: pytest.fail('Catalog accessed'))
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2
