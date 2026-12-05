"""A future client uses authoritative owners and immutable recorded evidence."""
from test_support.catalog import historical_share

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import uuid

import pytest
from robot_configuration.yaml_loader import load_yaml
from robot_experiments.catalog import CatalogConflict
from test_support.catalog import HistoricalCatalog as ExperimentCatalog

SRC = Path(__file__).resolve().parents[2]


def share(package):
    return historical_share(package, SRC)


def backend(tmp_path, *, catalog=None, roots=()):
    from robot_experiments.backend import ExperimentBackend
    return ExperimentBackend(
        tmp_path / 'backend', catalog=catalog or ExperimentCatalog(share=share),
        result_roots=roots)


@pytest.fixture(scope='module')
def preview(tmp_path_factory):
    return backend(tmp_path_factory.mktemp('preview')).preview_experiment(
        Path(__file__).resolve().parents[3] / 'test_support/tracking.yaml')


def test_inherited_model_receiving_damping_override_is_explicit(preview):
    detail = preview['components']['target_dynamics']
    assert detail['id'] == 'saturated_fight_flight'
    assert detail['defaults']['damping'] == 0.5
    assert detail['effective']['damping'] == 0.23
    assert detail['overrides'] == {'damping': 0.23}
    assert detail['selection_source']['kind'] == 'inherited_base'
    assert detail['selection_source']['id'] == 'EXP-NOMINAL'
    assert detail['parameter_sources']['damping']['kind'] == 'experiment_override'
    assert 'unit' in detail['schema']['properties']['damping']
    assert preview['components']['robot_estimator']['id'] == 'ekf'
    assert preview['components']['target_estimator']['id'] == 'kf'
    assert preview['effective']['runs'][0]['seed_consumers'] == {
        'measurements.target_position.random_seed': 42}
    # Declared fixture/installed owner resources are legitimate even when the
    # entire isolated installation lives in a temporary directory. Generated
    # materialization paths must still never escape into the public preview.
    rendered = json.dumps(preview)
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    for package in SRC.iterdir():
        if not (package / 'package.xml').is_file():
            continue
        rendered = rendered.replace(str(share(package.name)), '<fixture-owner>')
        try:
            rendered = rendered.replace(get_package_share_directory(package.name), '<installed-owner>')
        except PackageNotFoundError:
            pass
    assert '/tmp/' not in rendered


def test_discovery_groups_historical_aliases_and_rejects_incompatible_context(tmp_path):
    api = backend(tmp_path)
    options = api.list_component_options('robot_estimator', context={
        'robot_state_layout': 'unsupported', 'robot_measurement_adapter': 'wheel_imu_joint_pose'})
    assert len(options) == 1 and options[0]['id'] == 'ekf'
    assert options[0]['aliases'] == ['robot_ekf']
    assert options[0]['deployable'] and options[0]['compatible'] is False
    assert options[0]['reasons']
    library = api.list_component_options('predictor')
    assert any(x['id'] == 'constant_acceleration' and not x['deployable'] for x in library)
    assert all(x['compatible'] is None for x in library)


@pytest.mark.parametrize('change', ['library', 'joint_count', 'joint_order'])
def test_validation_rejects_unsupported_models_and_physical_contract_mismatches(tmp_path, change):
    api = backend(tmp_path)
    doc = load_yaml(Path(__file__).resolve().parents[3] / 'test_support/tracking.yaml')
    if change == 'library':
        doc['experiment']['components']['predictor'] = 'constant_acceleration'
    elif change == 'joint_count':
        doc['experiment']['advanced'] = {'overrides': {'control': {'joint_count': 3}}}
    else:
        doc['experiment']['advanced'] = {'overrides': {'estimation': {
            'joint_names': ['wrist_joint', 'elbow_joint', 'shoulder_joint', 'base_yaw_joint']}}}
    value = api.validate_experiment(doc)
    assert value['valid'] is False and value['errors']
    assert not (api.directory / 'jobs').exists()


def test_public_builder_save_conflict_and_reset_keep_original_revisions_and_defaults(tmp_path):
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml', share)
    catalog.initialize()
    api = backend(tmp_path, catalog=catalog)
    original = catalog.get('EXP-NOMINAL', 1)
    owners = {p: p.read_bytes() for p in SRC.rglob('*.yaml')}
    doc = api.new_draft('EXP-BACKEND', 'Backend experiment', 'EXP-NOMINAL', base_revision=1)
    doc['experiment']['parameters'] = {'target_dynamics': {'damping': 0.23}}
    assert api.validate_experiment(doc)['valid']
    record = api.save_experiment(doc)
    changed = deepcopy(doc)
    changed['experiment']['parameters']['target_dynamics']['damping'] = 0.31
    assert api.save_experiment(changed, expected_revision=1)['revision'] == 2
    with pytest.raises(CatalogConflict):
        api.save_experiment(doc, expected_revision=1)
    assert [x['revision'] for x in api.list_revisions('EXP-BACKEND')] == [1, 2]
    assert catalog.get('EXP-BACKEND', 1) == record
    assert catalog.get('EXP-NOMINAL', 1) == original
    reset = api.reset_draft(changed)
    assert 'parameters' not in reset['experiment']
    assert changed['experiment']['parameters']['target_dynamics']['damping'] == 0.31
    assert all(p.read_bytes() == data for p, data in owners.items())


def recorded_run(root, *, outcome='completed', seed=42, noise=0.01, run_id=None):
    """Minimal Runner-owned artifact schema; telemetry is read, never generated by backend."""
    from robot_experiments.comparison import comparison_views
    from robot_experiments.reporting import write_json
    run_id = run_id or str(uuid.uuid4())
    study = root / run_id
    run = study / 'runs' / 'variant_seed42'
    run.mkdir(parents=True)
    identity = {'id': 'EXP-RECORDED', 'revision': 1, 'definition_sha256': 'a' * 64}
    write_json(study / 'experiment_identity.json', identity)
    failed = outcome != 'completed'
    write_json(run / 'status.json', {
        'schema_version': 1, 'run_id': run_id, 'experiment_identity': identity,
        'execution_status': 'failed' if failed else 'completed',
        'acceptance': None if failed else True, 'started_utc': '2026-01-01T00:00:00+00:00',
        'error': {'code': outcome} if failed else None,
        'cleanup': {'returncode': 0, 'survivors': []}})
    write_json(run / 'metadata.json', {'schema_version': 1, 'run_id': run_id,
               'variant': 'variant', 'seed': seed, 'experiment_identity': identity})
    metric = {'available': True, 'unit': 'm', 'sample_count': 10, 'mean': 0.2, 'max': 0.3}
    write_json(run / 'metrics.json', {'schema_version': 1, 'available': False,
               'reason': {'code': outcome}} if failed else {
        'schema_version': 1, 'contract': {'time_basis': 'simulation source epoch'},
        'evaluation_window': {'start': 1.0, 'end': 3.0, 'unit': 's'},
        'metrics': {'tracking_distance': metric}, 'safety': {'coverage_complete': True}})
    view = comparison_views({'description': {'robot': 'fixture'}, 'duration': 2.0,
                             'measurements': {'noise': noise}}, None, {
        'evaluation': {'required_metrics': ['tracking_distance']},
        'seed_consumers': {'measurements.target_position.random_seed': seed}})
    write_json(run / 'comparison.json', view)
    write_json(run / 'resolved_configuration.json', {
        'experiment': {'name': 'recorded'}, 'context': {}, 'system': {'identities': {}},
        'owner_snapshot': {'seed_consumers': {'measurements.target_position.random_seed': seed},
                           'resources': {}, 'reproducibility': 'recorded RNG contract'}})
    (run / 'inputs').mkdir()
    (run / 'inputs' / 'system.yaml').write_text('schema_version: 2\n')
    (run / 'telemetry').mkdir()
    (run / 'telemetry' / 'clock.jsonl').write_text(
        ''.join(json.dumps({'time': x}) + '\n' for x in range(10)))
    return run_id, run


def test_recorded_results_keep_execution_safety_and_unavailable_attempts_separate(tmp_path):
    complete, path = recorded_run(tmp_path / 'results')
    timeout, failed = recorded_run(tmp_path / 'results', outcome='readiness_timeout')
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    rows = api.list_runs(limit=1)
    assert len(rows) == 1
    assert api.get_run_status(complete)['execution_status'] == 'completed'
    good = api.get_run_results(complete)
    assert good['status']['acceptance'] is True
    assert good['metrics']['metrics']['tracking_distance']['mean'] == 0.2
    unknown = api.get_run_results(timeout)
    assert unknown['status']['acceptance'] is None
    assert unknown['metrics']['available'] is False
    assert unknown['metrics'].get('metrics') is None
    assert unknown['status']['error']['code'] == 'readiness_timeout'
    assert unknown['artifacts']['time_series'] is None
    assert good['artifacts']['frozen_inputs'] == str(path / 'inputs')
    assert api.read_telemetry(complete, 'clock', offset=3, limit=2)['records'] == [
        {'time': 3}, {'time': 4}]
    with pytest.raises(ValueError):
        api.read_telemetry(complete, '../status')
    assert len(api.list_runs(filters={'execution_status': 'failed'})) == 1
    assert all(p.read_bytes() == data for p, data in before.items())
    with pytest.raises(KeyError):
        api.get_run_results(str(uuid.uuid4()))


def test_duplicate_run_identity_is_reported_instead_of_picking_evidence(tmp_path):
    identifier, _ = recorded_run(tmp_path / 'first')
    recorded_run(tmp_path / 'second', run_id=identifier)
    api = backend(tmp_path, roots=[tmp_path / 'first', tmp_path / 'second'])
    with pytest.raises(ValueError, match='ambiguous|duplicate'):
        api.get_run_status(identifier)


def test_sessions_reference_runs_in_order_and_preserve_evidence_across_process_restart(tmp_path):
    import subprocess
    import sys
    first, path = recorded_run(tmp_path / 'results')
    second, other = recorded_run(tmp_path / 'results', outcome='readiness_timeout', noise=0.2)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (tmp_path / 'results').rglob('*') if p.is_file()}
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    session = api.create_session({'title': 'Compare', 'notes': 'A versus B'})
    api.add_run_to_session(session['session_id'], first)
    api.add_run_to_session(session['session_id'], first)
    api.add_run_to_session(session['session_id'], second)
    result = api.get_session_comparison(session['session_id'])
    assert [x['run_id'] for x in result['runs']] == [first, second]
    assert result['runs'][1]['metrics'].get('metrics') is None
    assert result['ranking'] is None
    assert result['comparability']['comparable'] is False
    assert result['comparability']['reasons']
    with pytest.raises(KeyError):
        api.add_run_to_session(session['session_id'], str(uuid.uuid4()))
    code = (
        'import json;from robot_experiments.backend import ExperimentBackend;'
        f'b=ExperimentBackend({str(api.directory)!r},'
        f'result_roots=[{str(tmp_path / "results")!r}]);'
        f'print(json.dumps(b.get_session_comparison({session["session_id"]!r})))')
    reopened = json.loads(subprocess.check_output([sys.executable, '-c', code]))
    assert [x['run_id'] for x in reopened['runs']] == [first, second]
    session_file = api.directory / 'sessions' / (session['session_id'] + '.json')
    stored = json.loads(session_file.read_text())
    assert stored['runs'] == [
        {'run_id': first, 'directory': str(path)}, {'run_id': second, 'directory': str(other)}]
    assert 'metrics' not in stored and 'telemetry' not in stored
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest
               for p, digest in original.items())


def test_concurrent_session_additions_are_atomic_and_deduplicated(tmp_path):
    import subprocess
    import sys
    first, _ = recorded_run(tmp_path / 'results')
    second, _ = recorded_run(tmp_path / 'results')
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    session = api.create_session()
    api.add_run_to_session(session['session_id'], first)
    code = (
        'from robot_experiments.backend import ExperimentBackend;'
        f'b=ExperimentBackend({str(api.directory)!r},'
        f'result_roots=[{str(tmp_path / "results")!r}]);'
        f'b.add_run_to_session({session["session_id"]!r},{second!r})')
    children = [subprocess.Popen([sys.executable, '-c', code]) for _ in range(3)]
    for child in children:
        assert child.wait(timeout=15) == 0
    result = api.get_session_comparison(session['session_id'])
    assert [x['run_id'] for x in result['runs']] == [first, second]
    assert result['comparability']['comparable'] is True
    assert api.list_sessions()[0]['run_count'] == 2


def test_missing_session_evidence_stays_visible_and_is_not_replaced(tmp_path):
    identifier, run = recorded_run(tmp_path / 'results')
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    session = api.create_session()
    api.add_run_to_session(session['session_id'], identifier)
    (run / 'status.json').unlink()
    result = api.get_session_comparison(session['session_id'])
    assert result['runs'][0]['run_id'] == identifier
    assert result['runs'][0]['available'] is False
    assert not result['comparability']['comparable']


def test_runner_notifies_job_of_study_before_first_run(tmp_path, monkeypatch):
    from robot_experiments import runner
    catalog = ExperimentCatalog(share=share)
    spec = catalog.prepare('EXP-NOMINAL', output=tmp_path / 'runs')
    seen = []

    def run_one(spec, variant, seed, directory, share, **kwargs):
        assert seen and seen[0].is_dir()
        assert (seen[0] / 'experiment_identity.json').is_file()
        return {'variant': variant['name'], 'seed': seed, 'execution_status': 'failed',
                'acceptance': None, 'comparison_contract': None, 'metrics': {},
                'status': {'error': {'code': 'cancelled'}}}

    monkeypatch.setattr(runner, 'run_one', run_one)
    study, code = runner.run_experiment(spec, share, on_study_created=seen.append)
    assert seen == [study] and code == 1


def test_job_identity_actuation_opt_in_and_cooperative_stop(tmp_path, monkeypatch):
    import os
    import threading
    import time
    from types import SimpleNamespace
    from robot_experiments import jobs
    from robot_experiments.reporting import write_json
    api = backend(tmp_path)
    # The external worker process is exercised with ROS/Gazebo in installed checks.
    # Here keep actual validation, request/status files and cooperative stop logic.
    monkeypatch.setattr(jobs.subprocess, 'Popen',
                        lambda *args, **kwargs: SimpleNamespace(pid=os.getpid()))
    initial = api.start_run('EXP-NOMINAL', 3, output=tmp_path / 'results')
    assert initial['run_ids'] == [] and initial['state'] == 'queued'
    job_id = initial['job_id']
    job_dir = api.jobs.directory / job_id
    request = json.loads((job_dir / 'request.json').read_text())
    assert request['runtime_overrides'] == {'enable_actuation': False, 'gui': False}
    assert request['record']['revision'] == 3
    run_id, run = recorded_run(tmp_path / 'results')
    write_json(job_dir / 'status.json',
               {'job_id': job_id, 'state': 'running', 'study': str(run.parent.parent)})
    live = api.get_job_status(job_id)
    assert live['run_ids'] == [run_id] and live['run_ids'][0] != job_id

    def complete():
        deadline = time.monotonic() + 10
        while not (job_dir / 'stop.request').exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        write_json(job_dir / 'status.json', {'job_id': job_id, 'state': 'cancelled',
                                             'study': str(run.parent.parent)})

    worker = threading.Thread(target=complete)
    worker.start()
    assert api.cancel_run(run_id)['state'] == 'cancelled'
    worker.join(10)
    assert api.cancel_run(run_id)['state'] == 'cancelled'
    assert (job_dir / 'stop.request').exists()
    assert api.get_run_status(run_id)['cleanup']['survivors'] == []
    assert api.gazebo_setup_capabilities()['interactive_setup_supported'] is True


def test_successful_execution_does_not_validate_missing_tracking_or_forged_conditions(tmp_path):
    first, _ = recorded_run(tmp_path / 'results')
    second, run = recorded_run(tmp_path / 'results')
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    session = api.create_session()
    api.add_run_to_session(session['session_id'], first)
    api.add_run_to_session(session['session_id'], second)
    # The original hash cannot authorize a changed physical/noise condition.
    comparison = json.loads((run / 'comparison.json').read_text())
    comparison['original_contract']['measurements']['noise'] = 123.0
    (run / 'comparison.json').write_text(json.dumps(comparison))
    value = api.get_session_comparison(session['session_id'])
    assert not value['comparability']['comparable']
    assert any('hash' in reason or 'fingerprint' in reason
               for reason in value['comparability']['reasons'])


def test_advanced_override_provenance_is_not_misattributed_to_direct_parameter():
    from robot_experiments.backend import ExperimentBackend
    doc = load_yaml(Path(__file__).resolve().parents[3] / 'test_support/tracking.yaml')
    doc['experiment']['advanced'] = {'overrides': {
        'target': {'target': {'dynamics': {'parameters': {'damping': 0.31}}}}}}
    api = ExperimentBackend('/tmp/unused-backend', catalog=ExperimentCatalog(share=share))
    value = api.preview_experiment(doc)
    detail = value['components']['target_dynamics']
    assert detail['effective']['damping'] == 0.31
    assert detail['parameter_sources']['damping']['kind'] == 'resolved_owner_or_inherited'


@pytest.mark.parametrize('change', ['definitions', 'units'])
def test_session_comparison_rejects_inconsistent_recorded_metric_contracts(tmp_path, change):
    first, _ = recorded_run(tmp_path / 'results')
    second, run = recorded_run(tmp_path / 'results')
    metrics = json.loads((run / 'metrics.json').read_text())
    if change == 'definitions':
        metrics['contract']['alignment'] = 'incompatible'
    else:
        metrics['metrics']['tracking_distance']['unit'] = 'cm'
    (run / 'metrics.json').write_text(json.dumps(metrics))
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    session = api.create_session()
    api.add_run_to_session(session['session_id'], first)
    api.add_run_to_session(session['session_id'], second)
    result = api.get_session_comparison(session['session_id'])
    assert not result['comparability']['comparable']
    assert any('metric' in reason and 'mismatch' in reason
               for reason in result['comparability']['reasons'])


def test_legacy_attempt_without_uuid_is_readable_without_assigning_identity(tmp_path):
    _, run = recorded_run(tmp_path / 'results')
    for name in ('status.json', 'metadata.json'):
        document = json.loads((run / name).read_text())
        document.pop('run_id')
        (run / name).write_text(json.dumps(document))
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    row = api.list_runs()[0]
    assert row['run_id'] is None
    value = api.get_historical_results(row['directory'])
    assert value['run_id'] is None
    assert value['metrics']['metrics']['tracking_distance']['mean'] == 0.2
    with pytest.raises(ValueError):
        api.get_historical_results(tmp_path)


def test_malformed_advanced_specification_returns_authoritative_validation_error(tmp_path):
    doc = load_yaml(Path(__file__).resolve().parents[3] / 'test_support/tracking.yaml')
    doc['experiment']['advanced'] = 'invalid'
    value = backend(tmp_path).validate_experiment(doc)
    assert value['valid'] is False
    assert any('advanced' in error for error in value['errors'])


def test_corrupt_session_metadata_is_rejected_on_reload(tmp_path):
    api = backend(tmp_path)
    session = api.create_session({'title': 'A'})
    path = api.directory / 'sessions' / (session['session_id'] + '.json')
    session['metadata'] = None
    path.write_text(json.dumps(session))
    with pytest.raises(ValueError, match='Session'):
        api.list_sessions()


def test_experiment_options_distinguish_one_file_bases_from_canonical_comparison_studies(tmp_path):
    api = backend(tmp_path)
    options = {item['id']: item for item in api.list_experiments()}
    assert options['EXP-NOMINAL']['one_file_authoring_supported'] is True
    assert options['EXP-SENSOR-NOISE']['one_file_authoring_supported'] is False
    with pytest.raises(ValueError, match='schema-1|one-file'):
        api.new_draft('EXP-UNSUPPORTED', 'Unsupported base', 'EXP-SENSOR-NOISE')


def test_validation_errors_do_not_offer_deleted_preparation_paths_as_resources(tmp_path):
    api = backend(tmp_path)
    doc = load_yaml(Path(__file__).resolve().parents[3] / 'test_support/tracking.yaml')
    doc['experiment']['advanced'] = {'overrides': {'control': {'joint_count': 3}}}
    value = api.validate_experiment(doc)
    assert not value['valid']
    assert 'control.joint_count' in value['errors'][0]
    assert '/tmp/experiment_definition_' not in value['errors'][0]


def test_saved_historical_revision_explanation_displays_canonical_ids_without_rewriting(tmp_path):
    api = backend(tmp_path)
    original = api.catalog.get('EXP-NOMINAL', 1)
    value = api.explain_experiment('EXP-NOMINAL', 1)
    system = value['runs'][0]['system']
    assert system['selection']['robot_estimator_type'] == 'ekf'
    assert system['selection']['target_estimator_type'] == 'kf'
    assert system['historical_selection'] == {
        'robot_estimator_type': 'robot_ekf', 'target_estimator_type': 'kalman'}
    assert api.catalog.get('EXP-NOMINAL', 1) == original


def test_canonical_comparison_study_explanation_uses_existing_owner_preflight(tmp_path):
    value = backend(tmp_path).explain_experiment('EXP-SENSOR-NOISE')
    assert len(value['runs']) == 2
    assert value['comparison']['runtime_eligibility'] is None
    assert all(run['configuration_validation']['passed'] for run in value['runs'])
    assert all(run['seed_consumers']['localization_sensor.random_seed'] == 3872720740
               for run in value['runs'])


def test_telemetry_iterator_covers_tail_with_bounded_pages_and_original_epochs(tmp_path):
    """Keep bounded pages, original order and the final partial page."""
    identifier, path = recorded_run(tmp_path / 'results')
    api = backend(tmp_path, roots=[tmp_path / 'results'])
    pages = list(api.iter_telemetry(identifier, 'clock', offset=1, limit=4))
    assert [p['offset'] for p in pages] == [1, 5, 9]
    assert [len(p['records']) for p in pages] == [4, 4, 1]
    assert [r for p in pages for r in p['records']] == [{'time': x} for x in range(1, 10)]
    assert all(p['source'] == str(path / 'telemetry' / 'clock.jsonl') for p in pages)
    assert list(api.iter_telemetry(identifier, 'clock', offset=10, limit=4)) == []
    for stream, limit in [('../status', 4), ('clock', 0), ('clock', 1001)]:
        with pytest.raises(ValueError):
            list(api.iter_telemetry(identifier, stream, limit=limit))
