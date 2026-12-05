"""Release bootstrap exercises real persistence, authoring and configuration owners."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import hashlib
import json

import pytest

from robot_experiments.backend import ExperimentBackend
from robot_experiments.catalog import ExperimentCatalog, CatalogConflict
from robot_experiments.configuration import materialize_run

SRC = Path(__file__).resolve().parents[2]


def share(name):
    return SRC / name


def backend(root):
    return ExperimentBackend(root, catalog=ExperimentCatalog(root / 'catalog.yaml', share),
                             residual_model_roots=[root / 'models'])


def initialize(root):
    return backend(Path(root)).initialize()


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def assert_sample(api):
    assert api.list_experiments() == [dict(id='EXP-SAMPLE', name='experiment_sample',
        revision=1, deleted=False, schema_version=1, one_file_authoring_supported=True,
        base_variants=['baseline'])]
    saved = api.catalog.get('EXP-SAMPLE', 1)
    assert len(saved['definition']['experiment']['variants']) == 1
    sessions = api.list_sessions()
    assert len(sessions) == 1 and sessions[0]['metadata']['title'] == 'session_sample'
    session = api.get_session(sessions[0]['session_id'])['session']
    assert session['runs'] == []
    assert session['experiments'] == [dict(experiment_id='EXP-SAMPLE', revision=1,
                                         sha256=saved['sha256'])]
    assert api.list_runs() == []
    assert not any(p.name in {'metrics.json', 'telemetry', 'manifest.json'}
                   for p in api.directory.rglob('*'))
    return session


def test_fresh_and_repeated_initialization(tmp_path):
    api = backend(tmp_path)
    api.initialize()
    assert_sample(api)
    before = snapshot(tmp_path)
    api.initialize()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('scaffold', [
    'models', 'jobs', 'sessions', 'runs', '.deletions', 'catalog.yaml.lock',
])
def test_empty_precreated_owner_paths_allow_fresh_initialization(tmp_path, scaffold):
    path = tmp_path / scaffold
    if scaffold == 'catalog.yaml.lock':
        path.touch()
    else:
        path.mkdir()
    inode = path.stat().st_ino
    api = backend(tmp_path)
    assert api.initialize()['state'] == 'completed'
    assert_sample(api)
    assert path.stat().st_ino == inode


def test_combined_empty_scaffolding_allows_fresh_initialization(tmp_path):
    for name in ['models', 'jobs', 'sessions', 'runs', '.deletions']:
        (tmp_path / name).mkdir()
    (tmp_path / 'catalog.yaml.lock').touch()
    api = backend(tmp_path)
    assert api.initialize()['state'] == 'completed'
    assert_sample(api)


def external_backend(root, role):
    data, external = root / 'data', root / 'external'
    data.mkdir()
    external.mkdir()
    option = {'model': 'residual_model_roots', 'managed_run': 'managed_result_roots',
              'registered_result': 'result_roots'}[role]
    api = ExperimentBackend(data, catalog=ExperimentCatalog(data / 'catalog.yaml', share),
                            **{option: [external]})
    return api, external


@pytest.mark.parametrize('role', ['model', 'managed_run', 'registered_result'])
def test_empty_external_roots_allow_fresh_initialization(tmp_path, role):
    api, external = external_backend(tmp_path, role)
    inode = external.stat().st_ino
    assert api.initialize()['state'] == 'completed'
    assert_sample(api)
    assert list(external.iterdir()) == []
    assert external.stat().st_ino == inode


@pytest.mark.parametrize('owner', ['models', 'jobs', 'sessions', 'runs', '.deletions'])
@pytest.mark.parametrize('evidence', ['empty_record', 'malformed_record', 'incomplete_directory'])
def test_nonempty_owner_roots_preserve_incomplete_user_data(tmp_path, owner, evidence):
    entry = tmp_path / owner / 'partial'
    entry.parent.mkdir()
    if evidence == 'incomplete_directory':
        entry.mkdir()
    else:
        entry.write_text('' if evidence == 'empty_record' else '{invalid json')
    before, paths = snapshot(tmp_path), set(tmp_path.rglob('*'))
    api = backend(tmp_path)
    assert api.initialize() == {'state': 'existing'}
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob('*')) == paths


@pytest.mark.parametrize('role', ['model', 'managed_run', 'registered_result'])
@pytest.mark.parametrize('evidence', ['empty_record', 'malformed_record', 'incomplete_directory'])
def test_nonempty_external_roots_preserve_user_data(tmp_path, role, evidence):
    api, external = external_backend(tmp_path, role)
    entry = external / 'partial'
    if evidence == 'incomplete_directory':
        entry.mkdir()
    else:
        entry.write_text('' if evidence == 'empty_record' else '{invalid json')
    before, paths = snapshot(tmp_path), set(tmp_path.rglob('*'))
    assert api.initialize() == {'state': 'existing'}
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob('*')) == paths


@pytest.mark.parametrize('name', ['catalog.yaml', 'dynamics_library.yaml'])
@pytest.mark.parametrize('evidence', ['empty_record', 'malformed_record', 'directory'])
def test_existing_record_paths_are_never_treated_as_scaffolding(tmp_path, name, evidence):
    entry = tmp_path / name
    if evidence == 'directory':
        entry.mkdir()
    else:
        entry.write_text('' if evidence == 'empty_record' else '{invalid yaml')
    before, paths = snapshot(tmp_path), set(tmp_path.rglob('*'))
    assert backend(tmp_path).initialize() == {'state': 'existing'}
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob('*')) == paths


@pytest.mark.parametrize('evidence', ['nonempty_file', 'directory', 'symlink'])
def test_unexpected_catalog_lock_entries_are_preserved(tmp_path, evidence):
    lock = tmp_path / 'catalog.yaml.lock'
    if evidence == 'directory':
        lock.mkdir()
    elif evidence == 'symlink':
        lock.symlink_to(tmp_path / 'missing')
    else:
        lock.write_text('unexpected user content')
    before, paths = snapshot(tmp_path), set(tmp_path.rglob('*'))
    assert backend(tmp_path).initialize() == {'state': 'existing'}
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob('*')) == paths


@pytest.mark.parametrize('owner', ['models', 'jobs', 'sessions', 'runs', '.deletions'])
def test_dangling_owner_symlinks_are_not_empty_scaffolding(tmp_path, owner):
    entry = tmp_path / owner
    entry.symlink_to(tmp_path / 'missing', target_is_directory=True)
    api = ExperimentBackend(tmp_path, catalog=ExperimentCatalog(tmp_path / 'catalog.yaml', share))
    before, paths = snapshot(tmp_path), set(tmp_path.rglob('*'))
    assert api.initialize() == {'state': 'existing'}
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob('*')) == paths
    assert entry.is_symlink()


def test_unreadable_owner_root_is_conservatively_preserved(tmp_path, monkeypatch):
    owner = tmp_path / 'models'
    owner.mkdir()
    iterdir = Path.iterdir

    def unreadable(path):
        if path == owner:
            raise PermissionError('owner contents cannot be inspected')
        return iterdir(path)

    monkeypatch.setattr(Path, 'iterdir', unreadable)
    assert backend(tmp_path).initialize() == {'state': 'existing'}
    assert not (tmp_path / 'catalog.yaml').exists()
    assert not (tmp_path / '.initialization.lock').exists()


def test_concurrent_initialization_with_empty_scaffolding(tmp_path):
    for name in ['models', 'jobs', 'sessions', 'runs', '.deletions']:
        (tmp_path / name).mkdir()
    (tmp_path / 'catalog.yaml.lock').touch()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(initialize, [str(tmp_path)] * 8))
    assert_sample(backend(tmp_path))


def test_deployment_logs_are_not_an_existing_experiment_installation(tmp_path):
    (tmp_path / 'deployments').mkdir()
    (tmp_path / 'deployments/image.json').write_text('{}')
    (tmp_path / 'ros-log').mkdir()
    api = backend(tmp_path)
    api.initialize()
    assert_sample(api)


def test_interruption_before_catalog_creation_recovers(tmp_path, monkeypatch):
    api = backend(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(api.catalog, 'initialize', lambda: (_ for _ in ()).throw(RuntimeError('before catalog')))
        with pytest.raises(RuntimeError, match='before catalog'):
            api.initialize()
    initialize(str(tmp_path))
    assert_sample(backend(tmp_path))


def test_concurrent_initialization(tmp_path):
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(initialize, [str(tmp_path)] * 8))
    assert_sample(backend(tmp_path))


def test_concurrent_catalog_creation_cannot_hide_pending_initialization(tmp_path, monkeypatch):
    api = backend(tmp_path)
    receipt = tmp_path / '.initialization.json'
    exists = Path.exists
    initialize_catalog = api.catalog.initialize
    interleave = True

    def interrupted_catalog():
        initialize_catalog()
        raise RuntimeError('other initializer interrupted after catalog creation')

    def interleaved_exists(path):
        nonlocal interleave
        observed = exists(path)
        if path == receipt and interleave:
            interleave = False
            # Another initializer writes its receipt and Catalog after this
            # caller observes no receipt, then exits before creating a Session.
            with monkeypatch.context() as patch:
                patch.setattr(api.catalog, 'initialize', interrupted_catalog)
                with pytest.raises(RuntimeError, match='other initializer interrupted'):
                    api.initialize()
        return observed

    monkeypatch.setattr(Path, 'exists', interleaved_exists)
    api.initialize()
    assert_sample(api)
    assert json.loads(receipt.read_text())['state'] == 'completed'


@pytest.mark.parametrize('boundary', ['catalog', 'session', 'pin'])
def test_interrupted_initialization_recovers_without_duplicates(tmp_path, monkeypatch, boundary):
    api = backend(tmp_path)
    owner, name = ((api.catalog, 'initialize') if boundary == 'catalog' else
                   (api, 'create_session' if boundary == 'session' else 'add_experiment_to_session'))
    original = getattr(owner, name)
    def interrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        raise RuntimeError('interrupted after durable ' + boundary)
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, interrupted)
        with pytest.raises(RuntimeError, match='interrupted'):
            api.initialize()
    initialize(str(tmp_path))
    assert_sample(backend(tmp_path))


@pytest.mark.parametrize('remove', ['session', 'experiment', 'both'])
def test_deleted_samples_are_not_recreated(tmp_path, remove):
    api = backend(tmp_path)
    api.initialize()
    session = assert_sample(api)
    if remove in ('session', 'both'):
        selected = api.get_session(session['session_id'])
        api.delete_session(session['session_id'], expected_token=selected['token'])
    if remove in ('experiment', 'both'):
        api.catalog.delete('EXP-SAMPLE', expected_revision=1)
    before = snapshot(tmp_path)
    initialize(str(tmp_path))
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('existing', ['catalog', 'session', 'library', 'model', 'run'])
def test_existing_installation_is_not_seeded_or_changed(tmp_path, existing):
    api = backend(tmp_path)
    if existing == 'catalog':
        api.catalog.initialize()
    elif existing == 'session':
        api.create_session({'title': 'User session'})
    else:
        path = tmp_path / {'library': 'dynamics_library.yaml', 'model': 'models/user/1/manifest.json',
                           'run': 'runs/user/metrics.json'}[existing]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('user-owned evidence')
    before = snapshot(tmp_path)
    api.initialize()
    assert snapshot(tmp_path) == before


def test_additional_resources_and_immutable_revisions(tmp_path):
    api = backend(tmp_path)
    api.initialize()
    original = deepcopy(api.catalog.get('EXP-SAMPLE', 1))
    draft = api.new_draft('EXP-ADDITIONAL', 'Additional', 'EXP-SAMPLE')
    assert api.validate_experiment(draft)['valid']
    created = api.save_experiment(draft)
    draft['experiment']['execution'] = {'duration': 7.0}
    api.save_experiment(draft, expected_revision=1)
    assert api.catalog.get('EXP-ADDITIONAL', 1) == created
    assert api.catalog.get('EXP-SAMPLE', 1) == original
    second = api.create_session({'title': 'Second'})
    token = api.get_session(second['session_id'])['token']
    api.add_experiment_to_session(second['session_id'], 'EXP-ADDITIONAL', 2, expected_token=token)
    assert len(api.list_sessions()) == 2


def test_preview_validate_and_runtime_materialization(tmp_path):
    api = backend(tmp_path)
    api.initialize()
    draft = api.new_draft('EXP-DRAFT', 'Draft', 'EXP-SAMPLE')
    preview = api.preview_experiment(draft)
    assert preview['components']['controller']['id'] == 'weighted_least_squares'
    assert api.validate_experiment(draft)['valid']
    for enabled in (False, True):
        spec = api.catalog.prepare('EXP-SAMPLE', runtime_overrides={'enable_actuation': enabled})
        directory = tmp_path / ('enabled' if enabled else 'disabled')
        directory.mkdir()
        result = materialize_run(spec['variants'][0], 42, directory, share, spec['runtime'])
        parameters = result['plan']['control_parameters']
        assert result['plan']['runtime']['publish_commands'] is enabled
        assert json.loads(parameters['residual_learning_configuration'])['enabled'] is False
        assert json.loads(parameters['residual_compensation_configuration'])['enabled'] is False


def test_dashboard_exposes_one_sample_without_creating_history(tmp_path):
    from robot_dashboard.app import create_app
    api = backend(tmp_path)
    api.initialize()
    client = create_app(api).server.test_client()
    response = client.get('/_dash-layout')
    assert response.status_code == 200
    assert 'experiment_sample' in response.get_data(as_text=True)
    assert_sample(api)


def test_shipped_authoring_example_uses_the_product_sample(tmp_path):
    api = backend(tmp_path)
    api.initialize()
    example = share('robot_experiments') / 'examples/tracking.yaml'
    assert api.validate_experiment(example)['valid']
    preview = api.preview_experiment(example)
    assert preview['components']['predictor']['id'] == 'constant_velocity'
    saved = api.save_experiment(example)
    assert saved['id'] == 'EXP-CUSTOM' and saved['revision'] == 1
    assert api.catalog.prepare(saved['id'], saved['revision'])['variants']
    assert api.list_runs() == []


@pytest.mark.parametrize('name', ['attractor_3d', 'halvorsen', 'aizawa', 'thomas',
                                 'drone_bounded', 'aerobatic_bounded', 'bird_bounded', 'glider_bounded'])
def test_custom_models_preserve_definition_and_numerics_without_research_data(tmp_path, name):
    import numpy as np
    from robot_simulation.dynamics.motion_composition import compile_definition
    from robot_simulation.dynamics.equation_model import EquationDynamics
    from robot_simulation.integration.rk4 import RK4Integrator
    expected = json.loads((SRC.parent / 'test_support/dynamics_expectations.json').read_text())[name]
    api = backend(tmp_path)
    api.initialize()
    definition = api.dynamics.templates()[name]['definition']
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert digest == expected['sha256']
    assert api.dynamics.validate(definition)['valid']
    model = EquationDynamics(model=compile_definition(definition)['model'])
    model.validate_deployment('world')
    np.testing.assert_array_equal(model.initial_state, expected['initial_state'])
    np.testing.assert_array_equal(model.derivative(model.initial_state, [], 0., {}), expected['derivative'])
    x = model.initial_state.copy()
    for i in range(100):
        x = RK4Integrator().step(model, x, [], i*.002, .002, {})
    np.testing.assert_array_equal(x, expected['state_at_0_2'])
    saved = api.dynamics.create('DYN-CUSTOM', name, definition)
    draft = api.draft_with_dynamics(api.new_draft('EXP-CUSTOM', name, 'EXP-SAMPLE'),
                                    'DYN-CUSTOM', revision=saved['revision'])
    # Prescribed mapped trajectories have no acceleration-state injection contract.
    draft['experiment']['resources'] = {'environment': 'environment_none'}
    draft = api.draft_with_robot_response(draft, False)
    assert api.validate_experiment(draft)['valid']
    record = api.save_experiment(draft)
    assert api.catalog.prepare(record['id'])['variants']


def test_all_direct_launch_compositions_remain_valid():
    from robot_experiments.launching import launch_profile
    from robot_configuration.yaml_loader import load_yaml
    cases = load_yaml(share('robot_experiments') / 'config/experiments.yaml')['direct_launch']['cases']
    for case in cases:
        assert launch_profile(case, share)['identities']


def test_catalog_cli_initializes_the_same_session_store(tmp_path, capsys):
    from robot_experiments.cli import main
    args = ['catalog', 'init', '--catalog', str(tmp_path / 'catalog.yaml')]
    assert main(args, share=share) == 0
    assert_sample(backend(tmp_path))
    before = snapshot(tmp_path)
    assert main(args, share=share) == 0
    assert snapshot(tmp_path) == before


def test_pending_initialization_never_overwrites_a_user_edited_session(tmp_path, monkeypatch):
    api = backend(tmp_path)
    original = api.create_session
    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('interrupted')
    with monkeypatch.context() as patch:
        patch.setattr(api, 'create_session', interrupted)
        with pytest.raises(RuntimeError):
            api.initialize()
    sid = api.list_sessions()[0]['session_id']
    selected = api.get_session(sid)
    api.rename_session(sid, 'User edited', expected_token=selected['token'])
    before = snapshot(tmp_path)
    with pytest.raises(CatalogConflict, match='changed'):
        api.initialize()
    assert snapshot(tmp_path) == before


def test_receipt_symlink_is_rejected_without_touching_external_data(tmp_path):
    external = tmp_path / 'external.json'
    external.write_text('{}')
    root = tmp_path / 'state'
    root.mkdir()
    (root / '.initialization.json').symlink_to(external)
    with pytest.raises(ValueError, match='owned regular'):
        backend(root).initialize()
    assert external.read_text() == '{}'
