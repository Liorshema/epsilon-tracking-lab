"""Actual Dash callback work counts and partial updates; isolated Catalog only.

Prepared for local execution. No timing thresholds or synthetic science results.
"""
from test_support.catalog import historical_share
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from dash import html

from robot_dashboard.app import component_cards, create_app
from robot_dashboard.forms import begin_draft, fingerprint
from robot_experiments.backend import ExperimentBackend
from test_support.catalog import HistoricalCatalog as ExperimentCatalog


@pytest.fixture
def lab(tmp_path):
    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml',
                                share=lambda p: historical_share(p, Path(__file__).parents[2]))
    catalog.initialize()
    backend = ExperimentBackend(tmp_path / 'state', catalog=catalog)
    app = create_app(backend)
    # Test the registered endpoint, without initial page discovery in work counts.
    app.layout = html.Div('Callback fixture')
    state = begin_draft(backend, 'EXP-NOMINAL', 3, 'imm', 'create', 'EXP-LAB', 'Lab')
    # Explicit legacy selections remain supported even after their UI selectors retire.
    state['spec']['experiment']['components'].update(predictor='imm',adaptation='residual',fusion='weighted_correction')
    state['preview']=backend.preview_experiment(state['spec'])
    state['components']=state['preview']['components']
    state['inherited_components'] = deepcopy(state['components'])
    component_cards(backend, state)
    return app, backend, state


def action(app, state, trigger, *, selections=None, values=None, fields=None, residual=None):
    """Send a real serialized Dash request, including current unsaved form edits."""
    key, meta = next((k, v) for k, v in app.callback_map.items()
                     if k.startswith('..builder-state.data'))
    selections = selections or {}
    values, fields = values or [], fields or []
    inputs = [None] * 5 + [list(selections.values()), values,
        [['override']] * len(fields), 6.0, '[42]', [], None, [], list((residual or {}).values())]
    states = [[{'role': r} for r in selections], fields, 'EXP-NOMINAL', 3,
              'create', 'EXP-LAB', 'Lab', state, [{'type':'residual','key':key} for key in (residual or {})]]
    changed = (json.dumps(trigger, sort_keys=True, separators=(',', ':')) + '.value'
               if isinstance(trigger, dict) else trigger + '.n_clicks')
    response = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property}
                    for o in meta['output']],
        'inputs': [{**i, 'value': v} for i, v in zip(meta['inputs'], inputs)],
        'state': [{**i, 'value': v} for i, v in zip(meta['state'], states)],
        'changedPropIds': [changed],
    })
    assert response.status_code in (200, 204), response.get_data(as_text=True)
    return response.get_json()['response'] if response.status_code == 200 else {}


@pytest.mark.parametrize('role,model', [('controller', 'mpc'), ('controller', 'jacobian')])
def test_switch_patches_one_card_preserves_edits_and_invalidates_validation(lab, monkeypatch, role, model):
    app, backend, state = lab
    # Pick a different supported option even if a fixture's inherited model changes.
    if state['components'][role]['id'] == model:
        model = next(o['id'] for o in backend.list_component_options(role)
                     if o['deployable'] and o['id'] != model)
    state.update(stage='Validated', validated_digest=fingerprint(state['spec']))
    before = deepcopy(state)
    options = Mock(wraps=backend.list_component_options)
    monkeypatch.setattr(backend, 'list_component_options', options)
    for owner, method in [(backend.author, 'discover'), (backend.dynamics, 'list'),
                          (backend, 'list_environment_options'), (backend, 'preview_experiment'),
                          (backend, 'validate_experiment')]:
        monkeypatch.setattr(owner, method, Mock(side_effect=AssertionError('Unrelated work: ' + method)))
    field = {'role': 'target_dynamics', 'key': 'damping', 'kind': 'number'}
    result = action(app, state, {'type': 'component', 'role': role},
                    selections={role: model}, values=[0.31], fields=[field])
    updated = result['builder-state']['data']
    assert updated['stage'] == 'Draft', updated.get('message')
    assert updated['validated_digest'] is None
    assert updated['spec']['experiment']['parameters']['target_dynamics']['damping'] == 0.31
    assert updated['components']['target_dynamics'] == before['components']['target_dynamics']
    assert updated['spec']['experiment']['components'][role] == model
    assert options.call_count == 1 and options.call_args.args == (role,)
    patch = result['component-cards']['children']
    assert patch['__dash_patch_update'] == '__dash_patch_update'
    assert len(patch['operations']) == 1
    operation = patch['operations'][0]
    assert operation['location'] == before['card_paths'][role]
    assert operation['params']['value']['props']['data-role'] == role
    assert 'execution-fields' not in result
    # The old validation cannot authorize saving this changed form.
    rejected = action(app, updated, 'save-draft', selections={role: model},
                      values=[0.31], fields=[field])['builder-state']['data']
    assert rejected['stage'] == 'Invalid' and 'Validate the current form' in rejected['message']
    assert not any(r['id'] == 'EXP-LAB' for r in backend.list_experiments())
    assert state == before


def test_remounted_unchanged_selection_is_noop(lab, monkeypatch):
    app, backend, state = lab
    # Match the execution values emitted by the newly loaded controls.
    from robot_dashboard.forms import apply_execution
    state['spec'] = apply_execution(state['spec'], 6.0, '[42]')
    state['form_digest'] = fingerprint(state['spec'])
    monkeypatch.setattr(backend, 'list_component_options', Mock(side_effect=AssertionError('No metadata needed')))
    assert action(app, state, {'type': 'component', 'role': 'predictor'},
                  selections={'predictor': state['spec']['experiment']['components']['predictor']}) == {}


def test_switched_model_validates_saves_and_reloads_exact_configuration(lab):
    app, backend, state = lab
    before = backend.catalog.path.read_bytes()
    field = {'role': 'target_dynamics', 'key': 'damping', 'kind': 'number'}
    selection = {'predictor': 'none'}
    switched = action(app, state, {'type': 'component', 'role': 'predictor'},
                      selections=selection, values=[0.31], fields=[field])['builder-state']['data']
    assert switched['components']['adaptation']['id'] == 'residual'
    assert switched['components']['fusion']['id'] == 'weighted_correction'
    # None requires both correction components disabled; test real preflight rejection.
    for trigger in ('preview-draft', 'validate-draft'):
        switched = action(app, switched, trigger, selections=selection,
                          values=[0.31], fields=[field])['builder-state']['data']
        assert switched['stage'] == 'Invalid', switched.get('message')
        assert 'none: incompatible' in switched['message']
        assert 'adaptation_type' in switched['message']
        assert switched['validated_digest'] is None
        assert switched['spec']['experiment']['parameters']['target_dynamics']['damping'] == 0.31
    assert backend.catalog.path.read_bytes() == before
    # Apply each supported selection through the same callbacks as the dropdowns.
    for role in ('adaptation', 'fusion'):
        selection[role] = 'none'
        switched = action(app, switched, {'type': 'component', 'role': role},
                          selections=selection, values=[0.31], fields=[field])['builder-state']['data']
        assert switched['stage'] == 'Draft', switched.get('message')
        assert switched['spec']['experiment']['components'][role] == 'none'
        assert switched['spec']['experiment']['parameters']['target_dynamics']['damping'] == 0.31
    for trigger, stage in [('preview-draft', 'Previewed'), ('validate-draft', 'Validated')]:
        switched = action(app, switched, trigger, selections=selection,
                          values=[0.31], fields=[field])['builder-state']['data']
        assert switched['stage'] == stage, switched.get('message')
    assert backend.catalog.path.read_bytes() == before
    saved = action(app, switched, 'save-draft', selections=selection,
                   values=[0.31], fields=[field])['builder-state']['data']
    assert saved['stage'] == 'Saved', saved.get('message')
    record = backend.catalog.get('EXP-LAB', 1)
    variant = record['definition']['experiment']['variants'][0]['name']
    reloaded = begin_draft(backend, 'EXP-LAB', 1, variant, 'revise')
    assert all(reloaded['components'][role]['id'] == 'none' for role in selection)
    assert reloaded['components']['target_dynamics']['effective']['damping'] == 0.31
    assert reloaded['preview']['effective']['experiment']['duration'] == 6.0
    assert backend.catalog.get('EXP-LAB', 1) == record


def test_unknown_selection_invalidates_approval_with_explicit_error(lab):
    app, _, state = lab
    state.update(stage='Validated', validated_digest=fingerprint(state['spec']))
    result = action(app, state, {'type': 'component', 'role': 'predictor'},
                    selections={'predictor': 'unregistered-selection'})
    updated = result['builder-state']['data']
    assert updated['stage'] == 'Invalid' and updated['validated_digest'] is None
    assert 'predictor: selected model is unavailable' in updated['message']
    assert 'component-cards' not in result


def test_load_has_one_preflight_and_does_not_discover_all_roles(lab, monkeypatch):
    app, backend, _ = lab
    preview = Mock(wraps=backend.preview_experiment)
    discover = Mock(wraps=backend.author.discover)
    monkeypatch.setattr(backend, 'preview_experiment', preview)
    monkeypatch.setattr(backend.author, 'discover', discover)
    result = action(app, None, 'load-draft')
    loaded = result['builder-state']['data']
    assert loaded['stage'] == 'Draft', loaded.get('message')
    assert preview.call_count == 1
    # Environment discovery still uses Author, card role discovery no longer does.
    assert discover.call_count == 1
    assert set(loaded['card_paths']) == (
        set(loaded['components']) - {'predictor','adaptation','fusion'}) | {'residual_learning'}
    assert isinstance(result['component-cards']['children'], list)


@pytest.mark.parametrize('busy,feedback', [(True, ''), (False, ''), (False, 'Invalid ID')])
def test_busy_indicator_does_not_repeat_identity_catalog_checks(lab, monkeypatch, busy, feedback):
    app, backend, _ = lab
    monkeypatch.setattr(backend, 'propose_experiment_id', Mock(side_effect=AssertionError('Repeated collision check')))
    key, meta = next((k, v) for k, v in app.callback_map.items()
                     if k.startswith('..new-id.value...new-id.disabled'))
    inputs = ['create', 'Lab', [], 'EXP-LAB', busy]
    response = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property} for o in meta['output']],
        'inputs': [{**i, 'value': v} for i, v in zip(meta['inputs'], inputs)],
        'state': [{**s, 'value': feedback} for s in meta['state']],
        'changedPropIds': ['editor-busy.data'],
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    assert response.get_json()['response'] == {'load-draft': {'disabled': busy or bool(feedback)}}


def test_callback_timing_is_opt_in_and_includes_serialized_response(lab):
    app, _, _ = lab
    client = app.server.test_client()
    assert 'Server-Timing' not in client.get('/').headers
    key, meta = next((k, v) for k, v in app.callback_map.items()
                     if k.startswith('..draft-identity.children'))
    request = {'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property} for o in meta['output']],
        'inputs': [{**i, 'value': None} for i in meta['inputs']], 'state': [],
        'changedPropIds': ['editor-busy.data']}
    ordinary = client.post('/_dash-update-component', json=request)
    timed = client.post('/_dash-update-component', json=request, headers={'X-Dashboard-Profile': '1'})
    assert ordinary.status_code == timed.status_code == 200
    assert ordinary.get_json() == timed.get_json()
    assert 'Server-Timing' not in ordinary.headers
    assert timed.headers['Server-Timing'].startswith('dash_callback;dur=')
