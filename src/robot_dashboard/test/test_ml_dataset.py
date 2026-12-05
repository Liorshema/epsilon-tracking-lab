"""Real Dash callback to backend job request; synthetic execution, no ROS launch."""
from test_support.catalog import historical_share
import json
from pathlib import Path

import pytest

from robot_dashboard.app import create_app
from robot_dashboard.execution import new_execution_state
from robot_experiments.backend import ExperimentBackend
from test_support.catalog import HistoricalCatalog as ExperimentCatalog


@pytest.mark.parametrize('enabled,root,valid_start', [
    (False, 'valid', True), (True, 'valid', True),
    (False, '', True), (False, '\0', True), (True, '', True),
    (True, '\0', False),
])
def test_run_callback_persists_export_option_without_revising_experiment(
        tmp_path, monkeypatch, enabled, root, valid_start):
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml',
                                lambda p: historical_share(p, Path(__file__).resolve().parents[2]))
    catalog.initialize()
    backend = ExperimentBackend(tmp_path / 'backend', catalog=catalog)
    session = backend.create_session()['session_id']
    monkeypatch.setattr(backend.jobs, '_spawn_worker', lambda directory: None)
    before = catalog.path.read_bytes()
    app = create_app(backend)
    layout = app.server.test_client().get('/_dash-layout').get_json()

    def find(node, identifier):
        if isinstance(node, dict):
            if node.get('props', {}).get('id') == identifier:
                return node['props']
            for value in node.values():
                match = find(value, identifier)
                if match is not None:
                    return match
        if isinstance(node, list):
            for value in node:
                match = find(value, identifier)
                if match is not None:
                    return match

    checkbox = find(layout, 'save-ml-dataset')
    assert checkbox is not None, 'Run Settings must expose the optional dataset checkbox'
    assert checkbox['value'] == []
    key, meta = next((key, meta) for key, meta in app.callback_map.items()
                     if any(i['id'] == 'start-experiment' for i in meta['inputs']))
    values = {'execution-state': new_execution_state(), 'source-experiment': 'EXP-NOMINAL',
              'source-revision': 3, 'current-session': session, 'run-output': str(tmp_path / 'runs'),
              'actuation-opt-in': [], 'run-gui': [], 'cancel-scope': 'job', 'results-run': None,
              'save-ml-dataset': ['save'] if enabled else [],
              'ml-dataset-root': str(tmp_path / 'raw') if root == 'valid' else root}
    response = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property} for o in meta['output']],
        'inputs': [{**i, 'value': 1 if i['id'] == 'start-experiment' else 0} for i in meta['inputs']],
        'state': [{**s, 'value': values[s['id']]} for s in meta['state']],
        'changedPropIds': ['start-experiment.n_clicks']})
    assert response.status_code == 200, response.get_data(as_text=True)
    returned = response.get_json()['response']
    state = returned['execution-state']['data']
    if not valid_start:
        assert not state.get('job_id'), state
        assert 'save-ml-dataset' not in returned  # Preserve selection on failed Start.
        assert not list(backend.jobs.directory.glob('*/request.json'))
        assert catalog.path.read_bytes() == before
        return
    assert state['job']['state'] == 'queued', state
    assert returned['save-ml-dataset']['value'] == []
    assert state['launch']['save_ml_dataset'] is enabled
    request = json.loads((backend.jobs.directory / state['job_id'] / 'request.json').read_text())
    assert request['dataset_export']['save_ml_dataset'] is enabled
    if not enabled:
        assert request['dataset_export']['output_root'] is None
    elif root == 'valid':
        assert request['dataset_export']['output_root'] == str(tmp_path / 'raw')
    else:
        assert Path(request['dataset_export']['output_root']).is_absolute()
    assert request['session_id'] == session
    assert request['runtime_overrides']['enable_actuation'] is False
    assert catalog.path.read_bytes() == before
    # A later poll must not reset a newly selected checkbox or start another Job.
    values.update({'execution-state': state, 'save-ml-dataset': ['save']})
    polled = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property} for o in meta['output']],
        'inputs': [{**i, 'value': 1} for i in meta['inputs']],
        'state': [{**s, 'value': values[s['id']]} for s in meta['state']],
        'changedPropIds': ['execution-poll.n_intervals']})
    assert polled.status_code == 200, polled.get_data(as_text=True)
    assert 'save-ml-dataset' not in polled.get_json()['response']
    assert len(list(backend.jobs.directory.glob('*/request.json'))) == 1


def test_export_failures_visible_separately_from_completed_execution():
    from robot_dashboard.execution import _job_view
    rendered = _job_view({'job_id': 'fixture', 'job': {'state': 'completed',
        'ml_dataset_exports': [{'run_id': 'recorded-run', 'status': 'failed',
                               'path': '/raw/recorded-run', 'error': 'PermissionError: fixture'}]}})
    assert 'ML dataset' in str(rendered)
    assert 'PermissionError: fixture' in str(rendered)
    assert 'Completed' in str(rendered)


def test_successful_export_with_sidecar_error_keeps_both_outcomes_visible():
    from robot_dashboard.execution import _job_view
    rendered = _job_view({'job_id': 'fixture', 'job': {'state': 'completed',
        'ml_dataset_exports': [{'run_id': 'recorded-run', 'status': 'completed',
                               'path': '/raw/recorded-run', 'error': None,
                               'report_error': 'PermissionError: optional sidecar'}]}})
    assert '/raw/recorded-run' in str(rendered)
    assert 'Report error: PermissionError: optional sidecar' in str(rendered)
    assert 'Completed' in str(rendered)
