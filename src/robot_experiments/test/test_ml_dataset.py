"""Optional exports preserve recorded evidence and never change scientific outcomes."""
from test_support.catalog import historical_share
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import uuid

import pytest

from robot_experiments import runner
from robot_experiments.configuration import load_experiment
from robot_experiments.recording import TelemetryStore
from robot_experiments.reporting import write_json


SRC = Path(__file__).resolve().parents[2]
SHARE = lambda name: historical_share(name, SRC)


def recorded(directory, *, run_id=None, seed=42, variant='nominal'):
    directory.mkdir(parents=True)
    run_id = run_id or str(uuid.uuid4())
    identity = {'id': 'EXP-ISOLATED', 'revision': 2, 'definition_sha256': 'fixture'}
    write_json(directory / 'status.json', {
        'run_id': run_id, 'experiment_identity': identity,
        'execution_status': 'completed', 'acceptance': None})
    write_json(directory / 'metadata.json', {
        'run_id': run_id, 'experiment_identity': identity, 'seed': seed, 'variant': variant,
        'git': {'revision': 'fixture-not-a-real-revision'}, 'window': {'window_start': 1.0}})
    write_json(directory / 'resolved_configuration.json', {'context': {'world_frame': 'world'},
        'owner_snapshot': {'resources': {'fixture': {'content': {'gain': 0.25}}}}})
    (directory / 'inputs').mkdir()
    (directory / 'inputs/owner.yaml').write_text('gain: 0.25\n')
    write_json(directory / 'metrics.json', {'available': False})
    write_json(directory / 'time_series.json', {'series': {}})
    with_store = TelemetryStore({'topics': {'target_truth': '/target/truth'}}, directory / 'telemetry')
    for ns in (123456789, 223456789):
        with_store.record('target_truth', {'header': {
            'stamp': {'sec': 1, 'nanosec': ns}, 'frame_id': 'world'},
            'point': {'x': 0.125, 'y': -2.0, 'z': 3.75}}, arrival_monotonic=123.456)
    with_store.close()
    return run_id


def test_export_exact_records_identity_missing_fields_and_immutable_sources(tmp_path):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    result = export_run(source, tmp_path / 'raw')
    assert result['status'] == 'completed', result
    target = tmp_path / 'raw' / run_id
    manifest = json.loads((target / 'manifest.json').read_text())
    assert manifest['run_id'] == run_id
    assert manifest['experiment_identity']['revision'] == 2
    assert manifest['seed'] == 42 and manifest['variant'] == 'nominal'
    assert manifest['source_provenance']['git']['revision'] == 'fixture-not-a-real-revision'
    assert manifest['streams']['target_truth']['sample_count'] == 2
    assert manifest['streams']['target_truth']['frames'] == ['world']
    assert manifest['streams']['prediction']['available'] is False
    copied = (target / 'telemetry/target_truth.jsonl').read_bytes()
    assert copied == before[Path('telemetry/target_truth.jsonl')]
    sample = json.loads(copied.splitlines()[0])
    assert sample['source_time'] == 1.123456789
    assert sample['raw_message']['header']['stamp']['nanosec'] == 123456789
    assert sample['data'] == {'position': [0.125, -2.0, 3.75]}
    assert 'velocity' not in sample['data']
    assert manifest['streams']['target_truth']['sha256'] == hashlib.sha256(copied).hexdigest()
    assert (target / 'artifacts/inputs/owner.yaml').read_bytes() == before[Path('inputs/owner.yaml')]
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()} == before


def test_existing_dataset_not_overwritten_and_failures_explicit(tmp_path):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    root = tmp_path / 'raw'
    destination = root / run_id
    destination.mkdir(parents=True)
    (destination / 'sentinel').write_text('keep')
    result = export_run(source, root)
    assert result['status'] == 'failed' and result['error']
    assert list(destination.iterdir()) == [destination / 'sentinel']
    assert (destination / 'sentinel').read_text() == 'keep'
    bad_root = tmp_path / 'file'
    bad_root.write_text('not a directory')
    assert export_run(source, bad_root)['status'] == 'failed'
    assert not list(root.glob('.*partial*'))


def test_concurrent_exports_have_one_owner_and_preserve_winner(tmp_path):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    root = tmp_path / 'raw'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: export_run(source, root), range(2)))
    assert sorted(r['status'] for r in results) == ['completed', 'failed']
    assert json.loads((root / run_id / 'manifest.json').read_text())['run_id'] == run_id
    assert not list(root.glob('.*partial*'))


def test_invalid_json_or_missing_snapshots_never_published_complete(tmp_path):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    (source / 'telemetry/target_truth.jsonl').write_text('{broken\n')
    result = export_run(source, tmp_path / 'raw')
    assert result['status'] == 'failed'
    assert not (tmp_path / 'raw' / run_id).exists()
    assert not list((tmp_path / 'raw').glob('.*partial*'))
    (source / 'resolved_configuration.json').unlink()
    assert export_run(source, tmp_path / 'raw')['status'] == 'failed'


def test_partial_failed_run_and_prediction_order_remain_honest(tmp_path):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    status = json.loads((source / 'status.json').read_text())
    status.update(execution_status='failed', error={'code': 'readiness_timeout'})
    write_json(source / 'status.json', status)
    # Reopen only this synthetic recording fixture to add a final-trajectory stream.
    (source / 'telemetry/events.jsonl').unlink()
    store = TelemetryStore({'topics': {'prediction': '/prediction'}}, source / 'telemetry')
    store.record('prediction', {'header': {
        'stamp': {'sec': 1, 'nanosec': 123456789}, 'frame_id': 'world'},
        'timestamps': [1.223456789, 1.323456789], 'horizon': 2, 'state_dimension': 2,
        'states': [0.1, -0.2, 0.3, -0.4], 'model_name': 'fixture'}, 123.789)
    store.close()
    before = (source / 'telemetry/prediction.jsonl').read_bytes()
    exported = export_run(source, tmp_path / 'raw')
    assert exported['status'] == 'completed'
    target = tmp_path / 'raw' / run_id
    assert (target / 'telemetry/prediction.jsonl').read_bytes() == before
    manifest = json.loads((target / 'manifest.json').read_text())
    assert manifest['execution_status'] == 'failed' and manifest['acceptance'] is None
    assert manifest['streams']['prediction']['state_dimensions'] == [2]
    assert json.loads(before)['data']['states'] == [[0.1, -0.2], [0.3, -0.4]]
    assert json.loads((target / 'artifacts/status.json').read_text())['error']['code'] == 'readiness_timeout'


@pytest.mark.parametrize('case', ['in_progress', 'mismatched_id', 'symlink'])
def test_unfinalized_or_ambiguous_sources_rejected(tmp_path, case):
    from robot_experiments.recording.dataset import export_run
    source = tmp_path / 'source'
    run_id = recorded(source)
    if case == 'symlink':
        (source / 'inputs/alias.yaml').symlink_to(source / 'inputs/owner.yaml')
    else:
        status = json.loads((source / 'status.json').read_text())
        status.update({'execution_status': 'preparing'} if case == 'in_progress'
                      else {'run_id': str(uuid.uuid4())})
        write_json(source / 'status.json', status)
    result = export_run(source, tmp_path / 'raw')
    assert result['status'] == 'failed' and result['error']
    assert not (tmp_path / 'raw' / run_id).exists()


@pytest.mark.parametrize('enabled', [False, True])
def test_runner_optional_export_does_not_change_status_metrics_or_revision(tmp_path, monkeypatch, enabled):
    spec = load_experiment(historical_share('robot_experiments', SRC) / 'config/nominal.yaml', SHARE, tmp_path / 'runs')
    spec['seeds'] = [42, 43]
    original = deepcopy(spec)
    generated = []

    def run_one(spec, variant, seed, directory, share):
        run_id = recorded(directory, seed=seed, variant=variant['name'])
        generated.append((run_id, directory))
        return {'variant': variant['name'], 'seed': seed, 'execution_status': 'completed',
                'acceptance': None, 'comparison_contract': 'fixture', 'metrics': {},
                'artifacts': 'runs/' + directory.name,
                'status': json.loads((directory / 'status.json').read_text())}

    monkeypatch.setattr(runner, 'run_one', run_one)  # No ROS process in this fixture.
    options = ({'save_ml_dataset': True, 'ml_dataset_root': tmp_path / 'raw'} if enabled
               else {'save_ml_dataset': False, 'ml_dataset_root': '\0'})
    study, code = runner.run_experiment(spec, SHARE, **options)
    assert code == 3  # Execution completed, acceptance unknown; export cannot turn this into PASS.
    assert spec == original
    run_id, directory = generated[0]
    status = json.loads((directory / 'status.json').read_text())
    assert status['execution_status'] == 'completed' and status['acceptance'] is None
    assert json.loads((directory / 'metrics.json').read_text()) == {'available': False}
    assert (tmp_path / 'raw' / run_id).exists() is enabled
    assert (directory / 'ml_dataset_export.json').exists() is enabled
    if enabled:
        summary = json.loads((study / 'summary.json').read_text())
        assert summary['runs'][0]['ml_dataset_export']['status'] == 'completed'
        manifests = [json.loads((tmp_path / 'raw' / rid / 'manifest.json').read_text())
                     for rid, _ in generated]
        assert {m['seed'] for m in manifests} == {42, 43}
        assert len({m['run_id'] for m in manifests}) == 2
        assert all(m['variant'] == spec['variants'][0]['name'] for m in manifests)


def test_options_strict_default_and_cwd_independent(tmp_path, monkeypatch):
    from robot_experiments.recording.dataset import export_options
    monkeypatch.delenv('ADAPTIVE_ML_DATA_ROOT', raising=False)
    assert export_options() == {'save_ml_dataset': False, 'output_root': None}
    before = export_options(True)
    monkeypatch.chdir(tmp_path)
    assert export_options(True) == before
    assert before['save_ml_dataset'] is True
    assert Path(before['output_root']).is_absolute()
    monkeypatch.setenv('ADAPTIVE_ML_DATA_ROOT', str(tmp_path / 'custom'))
    assert export_options(True)['output_root'] == str(tmp_path / 'custom')
    with pytest.raises(ValueError, match='boolean'):
        export_options('false')


@pytest.mark.parametrize('path', ['', '   ', 42, '\0', '~missing_ml_export_user/raw'])
def test_disabled_export_ignores_unused_explicit_and_environment_paths(monkeypatch, path):
    from robot_experiments.recording.dataset import export_options
    assert export_options(False, path) == {'save_ml_dataset': False, 'output_root': None}
    if '\0' not in str(path):  # The OS itself forbids NUL in environment values.
        monkeypatch.setenv('ADAPTIVE_ML_DATA_ROOT', str(path))
        assert export_options(False) == {'save_ml_dataset': False, 'output_root': None}


@pytest.mark.parametrize('path', ['', '   ', 42, '\0'])
def test_enabled_export_still_rejects_invalid_paths(path):
    from robot_experiments.recording.dataset import export_options
    with pytest.raises((ValueError, TypeError)):
        export_options(True, path)


def test_optional_sidecar_failure_does_not_abort_study_or_change_scientific_status(tmp_path, monkeypatch):
    spec = load_experiment(historical_share('robot_experiments', SRC) / 'config/nominal.yaml', SHARE, tmp_path / 'runs')
    spec['seeds'] = [42, 43]

    def run_one(spec, variant, seed, directory, share):
        recorded(directory, seed=seed, variant=variant['name'])
        return {'variant': variant['name'], 'seed': seed, 'execution_status': 'completed',
                'acceptance': None, 'comparison_contract': 'fixture', 'metrics': {},
                'artifacts': 'runs/' + directory.name, 'status': {'error': None}}

    def write(path, value):
        if Path(path).name == 'ml_dataset_export.json':
            raise PermissionError('fixture: optional sidecar not writable')
        write_json(path, value)

    monkeypatch.setattr(runner, 'run_one', run_one)
    monkeypatch.setattr(runner, 'write_json', write)
    study, code = runner.run_experiment(spec, SHARE, save_ml_dataset=True,
                                       ml_dataset_root=tmp_path / 'raw')
    assert code == 3
    runs = json.loads((study / 'summary.json').read_text())['runs']
    assert [r['seed'] for r in runs] == [42, 43]
    assert all(r['execution_status'] == 'completed' and r['acceptance'] is None for r in runs)
    assert all(r['ml_dataset_export']['status'] == 'completed' for r in runs)
    assert all('PermissionError' in r['ml_dataset_export']['report_error'] for r in runs)


def test_backend_worker_option_is_execution_only_and_export_error_is_separate(tmp_path, monkeypatch):
    from robot_experiments.backend import ExperimentBackend
    from test_support.catalog import HistoricalCatalog as ExperimentCatalog
    from robot_experiments import jobs
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml', SHARE)
    catalog.initialize()
    api = ExperimentBackend(tmp_path / 'backend', catalog=catalog)
    before = catalog.path.read_bytes()
    monkeypatch.setattr(jobs.ExperimentJobs, '_spawn_worker', lambda *args: None)
    job = api.start_run('EXP-NOMINAL', 3, output=tmp_path / 'runs',
                        save_ml_dataset=True, ml_dataset_root=tmp_path / 'raw')
    job_dir = api.jobs.directory / job['job_id']
    request = json.loads((job_dir / 'request.json').read_text())
    assert request['dataset_export'] == {
        'save_ml_dataset': True, 'output_root': str(tmp_path / 'raw')}
    assert 'save_ml_dataset' not in request['record']['definition']['experiment']
    assert request['runtime_overrides'] == {'enable_actuation': False, 'gui': False}

    def run_one(spec, variant, seed, directory, share, **kwargs):
        recorded(directory)
        return {'variant': variant['name'], 'seed': seed, 'execution_status': 'completed',
                'acceptance': None, 'comparison_contract': 'fixture', 'metrics': {},
                'artifacts': 'runs/' + directory.name, 'status': {'error': None}}

    # Exercise the real worker and Runner orchestration, isolating only ROS execution.
    monkeypatch.setattr(runner, 'run_one', run_one)
    original_catalog = jobs.ExperimentCatalog
    monkeypatch.setattr(jobs, 'ExperimentCatalog', lambda path: original_catalog(path, SHARE))
    (tmp_path / 'raw').write_text('force export I/O failure')
    assert jobs.worker(job_dir) == 3
    final = api.get_job_status(job['job_id'])
    assert final['state'] == 'completed' and final['exit_code'] == 3
    assert final['ml_dataset_exports']
    assert all(r['status'] == 'failed' and r['error'] for r in final['ml_dataset_exports'])
    assert catalog.path.read_bytes() == before


def test_cli_uses_same_runner_options_without_mutating_experiment(tmp_path, monkeypatch, capsys):
    from robot_experiments import cli
    received = []

    def execute(spec, share, **options):
        received.append((spec, options))
        write_json(tmp_path / 'summary.json', {'runs': []})
        return tmp_path, 3

    monkeypatch.setattr(cli, 'run_experiment', execute)
    assert cli.main(['--config', str(historical_share('robot_experiments', SRC) / 'config/nominal.yaml'),
                     '--save-ml-dataset', '--ml-dataset-root', str(tmp_path / 'raw')], share=SHARE) == 3
    assert received[0][1] == {'save_ml_dataset': True, 'ml_dataset_root': tmp_path / 'raw'}
    assert 'save_ml_dataset' not in received[0][0]['runtime']


def baseline_experiment(tmp_path, capture=None):
    """Save a real isolated Position Hold revision, with no registered models."""
    from robot_experiments.backend import ExperimentBackend
    from test_support.catalog import HistoricalCatalog as ExperimentCatalog
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml', SHARE)
    catalog.initialize()
    api = ExperimentBackend(tmp_path / 'backend', catalog=catalog)
    draft = api.new_draft('EXP-CAPTURE', 'Baseline capture', 'EXP-NOMINAL', base_revision=3)
    draft['experiment']['components'] = dict.fromkeys(('predictor', 'adaptation', 'fusion'), 'none')
    draft['experiment']['runtime'] = {'enable_actuation': False, 'gui': False}
    if capture is not None:
        draft['experiment']['advanced'] = {'overrides': {'control': {'record_inference_context': capture}}}
    record = api.save_experiment(draft)
    return api, record


def stop_before_ros(monkeypatch):
    """Keep real Runner/materialization/export; stop before DDS or a process exists."""
    def stop(*, log_dir):
        TelemetryStore({'topics': {}}, Path(log_dir).parent / 'telemetry').close()
        raise runner.RunFailure('isolated_before_ros')
    monkeypatch.setattr(runner, 'DomainLease', stop)


@pytest.mark.parametrize('export,capture,expected', [
    (True, None, True), (True, False, True), (False, None, False), (False, True, True),
])
def test_baseline_export_materializes_context_without_learning_and_preserves_revision(
        tmp_path, monkeypatch, export, capture, expected):
    import numpy as np
    import yaml
    from robot_control.factory.control_factory import ControlFactory
    from robot_control.factory.project_components import create_project_registries
    from robot_control.factory.project_configuration import configured_control
    from robot_control.interfaces.control_data import RobotState, PredictedTargetTrajectory

    api, record = baseline_experiment(tmp_path, capture)
    spec = api.catalog.prepare(record['id'], record['revision'], output=tmp_path / 'runs')
    before_spec, before_catalog = deepcopy(spec), api.catalog.path.read_bytes()
    stop_before_ros(monkeypatch)
    study, code = runner.run_experiment(spec, SHARE, save_ml_dataset=export,
                                        ml_dataset_root=tmp_path / 'raw')
    # Deployment was deliberately stopped; a lossless export cannot invent success.
    assert code == 1
    summary = json.loads((study / 'summary.json').read_text())
    run = study / summary['runs'][0]['artifacts']
    assert summary['runs'][0]['status']['error']['code'] == 'isolated_before_ros'
    resolved = json.loads((run / 'resolved_configuration.json').read_text())
    owner = yaml.safe_load((run / 'inputs/control.yaml').read_text())['control_node']['ros__parameters']
    assert owner['record_inference_context'] is expected
    assert resolved['context']['control']['record_inference_context'] is expected
    assert resolved['system']['control_parameters']['record_inference_context'] is expected
    assert not json.loads(owner['residual_learning_configuration'])['enabled']
    assert not json.loads(owner['residual_compensation_configuration'])['enabled']
    assert not (run / 'inputs/residual_models').exists()
    assert resolved['system']['selection']['predictor_type'] == 'none'
    assert not resolved['system']['runtime']['enable_actuation']

    # Exercise the actual materialized control owner: capture has no model invocation
    # or command effect, and does not need any artifact/provider registration.
    plan = resolved['system']
    description = yaml.safe_load((run / 'inputs/robot_description.yaml').read_text())
    pipeline = ControlFactory(create_project_registries()).build(
        configured_control(owner, description, plan['strategy']))
    state = RobotState(np.zeros(7), np.zeros(6), 10., 'odom')
    reference = PredictedTargetTrajectory(np.tile([4., 0., 1., 0., 0., 0.], (2, 1)),
                                          np.array([10.1, 10.5]), 'odom')
    baseline = pipeline.compute(state, reference, 10., dt=.05)
    observed = pipeline.compute(state, reference, 10., dt=.05, capture_context=owner['record_inference_context'])
    assert (observed.inference_context is not None) is expected
    assert observed.shadow_report is None
    if expected:
        assert observed.inference_context['available'] is True
        assert 'compensation_report' not in observed.inference_context
    np.testing.assert_array_equal(observed.raw_output.command, baseline.raw_output.command)
    np.testing.assert_array_equal(observed.safe_output.command, baseline.safe_output.command)
    assert spec == before_spec
    assert api.catalog.path.read_bytes() == before_catalog
    metadata = json.loads((run / 'metadata.json').read_text())
    assert metadata['experiment_identity'] == spec['experiment_identity']
    assert metadata['experiment_definition'] == spec['experiment_definition']
    if export:
        runtime_spec = json.loads((study / 'resolved_experiment.json').read_text())
        assert runtime_spec['variants'][0]['owner_overrides']['control']['record_inference_context'] is True
        result = summary['runs'][0]['ml_dataset_export']
        assert result['status'] == 'completed', result
        copied = Path(result['path']) / 'artifacts'
        assert (copied / 'inputs/control.yaml').read_bytes() == (run / 'inputs/control.yaml').read_bytes()
        assert (copied / 'resolved_configuration.json').read_bytes() == (run / 'resolved_configuration.json').read_bytes()
        manifest = json.loads((Path(result['path']) / 'manifest.json').read_text())
        assert manifest['configuration']['sha256'] == hashlib.sha256((copied / 'resolved_configuration.json').read_bytes()).hexdigest()
        assert manifest['experiment_identity'] == spec['experiment_identity']
        assert manifest['execution_status'] == 'failed' and manifest['acceptance'] is None


@pytest.mark.parametrize('entrypoint', ['cli', 'job'])
def test_dataset_entrypoints_reach_materialized_context_capture(tmp_path, monkeypatch, capsys, entrypoint):
    from robot_experiments import cli, jobs
    api, record = baseline_experiment(tmp_path)
    before = api.catalog.path.read_bytes()
    stop_before_ros(monkeypatch)
    if entrypoint == 'cli':
        assert cli.main(['--catalog', str(api.catalog.path), '--experiment', record['id'],
            '--revision', str(record['revision']), '--output', str(tmp_path / 'runs'),
            '--save-ml-dataset', '--ml-dataset-root', str(tmp_path / 'raw')], share=SHARE) == 1
    else:
        # Same backend Job/worker path used by the Dashboard; no real worker spawn.
        monkeypatch.setattr(api.jobs, '_spawn_worker', lambda directory: None)
        job = api.start_run(record['id'], record['revision'], output=tmp_path / 'runs',
                            save_ml_dataset=True, ml_dataset_root=tmp_path / 'raw')
        original = jobs.ExperimentCatalog
        monkeypatch.setattr(jobs, 'ExperimentCatalog', lambda path: original(path, SHARE))
        assert jobs.worker(api.jobs.directory / job['job_id']) == 1
    manifests = list((tmp_path / 'raw').glob('*/manifest.json'))
    assert len(manifests) == 1
    exported = json.loads((manifests[0].parent / 'artifacts/resolved_configuration.json').read_text())
    assert exported['context']['control']['record_inference_context'] is True
    assert exported['system']['selection']['predictor_type'] == 'none'
    assert api.catalog.path.read_bytes() == before


@pytest.mark.parametrize('mode', ['offline', 'online', 'hybrid'])
def test_export_preserves_existing_learning_mode_and_explicit_capture(tmp_path, monkeypatch, mode):
    import numpy as np
    import yaml
    from robot_control.factory.control_factory import ControlFactory
    from robot_control.factory.project_components import create_project_registries
    from robot_control.factory.project_configuration import configured_control
    from robot_control.interfaces.control_data import RobotState, PredictedTargetTrajectory
    from robot_control.learning import ModelSpec, context_contract
    from robot_control.residual_models import register_model

    api, base = baseline_experiment(tmp_path, capture=True)
    plan = api.catalog.prepare(base['id'], base['revision'])['variants'][0]['plan']
    pipeline = ControlFactory(create_project_registries()).build(configured_control(
        plan['control_parameters'], yaml.safe_load(plan['description_path'].read_text()), plan['strategy']))
    context = pipeline.compute(RobotState(np.zeros(7), np.zeros(6), 10., 'odom'),
        PredictedTargetTrajectory(np.tile([4., 0., 1., 0., 0., 0.], (2, 1)), np.array([10.1, 10.5]), 'odom'),
        10., dt=.05, capture_context=True).inference_context
    contract = context_contract(context, horizon_s=.25, components=['radial_error_m'])
    model_spec = ModelSpec(contract, ('radial_error_m',), ('m',))
    source = tmp_path / 'model.npz'
    np.savez(source, weights=[[0.]], bias=[0.])
    refs = {role: register_model(tmp_path / 'models', identifier=role, version='1', role=role,
        implementation='frozen_linear_fixture' if role == 'offline' else 'mean_residual_fixture',
        spec=model_spec, files={'model.npz': source} if role == 'offline' else {},
        parameters={'file': 'model.npz'} if role == 'offline' else {}, provenance={'kind':'integration_fixture'})
        for role in ('offline', 'online')}
    draft = api.new_draft('EXP-LEARNING', mode, base['id'], base_revision=base['revision'])
    draft = api.draft_with_residual_learning(draft, mode=mode, operation='shadow', **refs)
    saved = api.save_experiment(draft)
    before = api.catalog.path.read_bytes()
    stop_before_ros(monkeypatch)
    for export in (False, True):
        spec = api.catalog.prepare(saved['id'], saved['revision'], output=tmp_path / str(export) / 'runs')
        original = deepcopy(spec)
        study, code = runner.run_experiment(spec, SHARE, save_ml_dataset=export,
                                            ml_dataset_root=tmp_path / 'raw')
        assert code == 1  # Deliberately no ROS deployment in these fixtures.
        run = next((study / 'runs').iterdir())
        config = json.loads((run / 'resolved_configuration.json').read_text())['context']['control']
        assert config['record_inference_context'] is True
        learning = json.loads(config['residual_learning_configuration'])
        assert learning['enabled'] and learning['shadow']
        for role in ('offline', 'online'):
            if mode in (role, 'hybrid'):
                assert learning[role]['sha256'] == refs[role]['sha256']
                assert Path(learning[role]['path']).is_relative_to(run / 'inputs')
            else:
                assert learning[role] is None
        assert not json.loads(config['residual_compensation_configuration'])['enabled']
        assert spec == original
    assert api.catalog.path.read_bytes() == before
