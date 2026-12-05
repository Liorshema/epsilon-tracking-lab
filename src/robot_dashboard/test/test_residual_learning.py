"""Residual authoring uses real owner preflight and immutable Catalog fixtures."""
from test_support.catalog import historical_share
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from robot_dashboard.forms import begin_draft
from robot_experiments.backend import ExperimentBackend
from test_support.catalog import HistoricalCatalog as ExperimentCatalog


@pytest.fixture
def research(tmp_path):
    from robot_control.factory.control_factory import ControlFactory
    from robot_control.factory.project_components import create_project_registries
    from robot_control.factory.project_configuration import configured_control
    from robot_control.interfaces.control_data import RobotState, PredictedTargetTrajectory
    from robot_control.learning import ModelSpec, context_contract
    from robot_control.residual_models import register_model
    from robot_configuration.yaml_loader import load_yaml

    catalog = ExperimentCatalog(tmp_path / 'catalog.yaml', lambda p: historical_share(p, Path(__file__).parents[2]))
    catalog.initialize()
    backend = ExperimentBackend(tmp_path / 'workspace', catalog=catalog)
    plan = catalog.prepare('EXP-NOMINAL', 3)['variants'][0]['plan']
    config = configured_control(plan['control_parameters'], load_yaml(plan['description_path']), plan['strategy'])
    pipeline = ControlFactory(create_project_registries()).build(config)
    context = pipeline.compute(RobotState(np.zeros(7), np.zeros(6), 10., 'odom'),
        PredictedTargetTrajectory(np.tile([4., 0., 1., 0., 0., 0.], (2, 1)),
                                 np.array([10.1, 11.]), 'odom'), 10., dt=.05,
        capture_context=True).inference_context
    spec = ModelSpec(context_contract(context, horizon_s=.25, components=['radial_error_m']),
                     ('radial_error_m',), ('m',))
    source = tmp_path / 'coefficients.npz'
    np.savez(source, weights=[[0.]], bias=[0.])
    references = {}
    for role in ('offline', 'online'):
        references[role] = register_model(backend.directory / 'models', identifier=role,
            version='1', role=role, spec=spec,
            implementation='frozen_linear_fixture' if role == 'offline' else 'mean_residual_fixture',
            files={'model.npz':source} if role == 'offline' else {},
            parameters={'file':'model.npz'} if role == 'offline' else {},
            provenance={'kind':'integration_fixture'})
    return backend, references


def initial(backend, mode='create'):
    return begin_draft(backend, 'EXP-NOMINAL', 3, 'imm', mode, 'EXP-RESEARCH', 'Research')


def test_new_default_is_unmodified_position_hold_and_saved_reference_is_preserved(research):
    backend, _ = research
    before = backend.catalog.path.read_bytes()
    created = initial(backend)
    assert {k:created['components'][k]['id'] for k in ('predictor','adaptation','fusion')} == dict.fromkeys(
        ('predictor','adaptation','fusion'), 'none')
    assert backend.residual_settings(created['preview'])['mode'] == 'disabled'
    revised = initial(backend, 'revise')
    assert revised['components']['predictor']['id'] == 'imm'
    assert revised['components']['adaptation']['id'] == 'residual'
    assert revised['components']['fusion']['id'] == 'weighted_correction'
    assert backend.catalog.path.read_bytes() == before


@pytest.mark.parametrize('mode', ['disabled','offline','online','hybrid'])
@pytest.mark.parametrize('operation', ['shadow','active'])
def test_modes_preflight_roundtrip_and_immutable_model_snapshots(research, tmp_path, mode, operation):
    from robot_experiments.configuration import materialize_run
    backend, refs = research
    state = initial(backend)
    parameters = dict(components=['radial_error_m'], gains=[.2], rate_limits=[.05], rate_units=['m/s'])
    strategy = dict(type='forecast_increment', parameters=parameters)
    spec = backend.draft_with_residual_learning(state['spec'], mode=mode, operation=operation,
        offline=refs['offline'], online=refs['online'], strategy=strategy)
    if mode == 'disabled' and operation == 'active':
        assert not backend.validate_experiment(spec)['valid']
        return
    checked = backend.validate_experiment(spec, include_preview=True)
    assert checked['valid'], checked['errors']
    settings = backend.residual_settings(checked['preview'])
    assert settings['mode'] == mode and settings['operation'] == operation
    assert settings['compensation']['enabled'] == (operation=='active')
    record = backend.save_experiment(spec)
    original_bytes = backend.catalog.path.read_bytes()
    loaded = backend.preview_experiment(backend.new_draft('EXP-RELOAD','Reload',record['id'],base_revision=1))
    assert backend.residual_settings(loaded) == settings
    plan = backend.catalog.prepare(record['id'], 1)
    directory = tmp_path / 'materialized'
    directory.mkdir()
    bundle = materialize_run(plan['variants'][0],42,directory,backend.catalog.share,plan['runtime'],run_id='isolated')
    effective = json.loads(bundle['plan']['control_parameters']['residual_learning_configuration'])
    if mode != 'disabled':
        assert bundle['plan']['control_parameters']['record_inference_context']
        for role in ('offline','online'):
            if effective[role]:
                assert effective[role]['sha256'] == refs[role]['sha256']
                assert Path(effective[role]['path']).is_relative_to(directory)
    assert backend.catalog.path.read_bytes() == original_bytes
    assert spec != state['spec']


def test_discovery_role_version_hash_metadata_and_missing_saved_reference(research):
    backend, refs = research
    options = backend.list_residual_models()
    assert len(options) == 2
    row = next(o for o in options if o['reference']==refs['offline'])
    assert row['manifest']['spec']['feature_names'] == ['radial_error_m']
    assert row['manifest']['spec']['contract']['horizon_s'] == .25
    assert row['manifest']['provenance']['kind'] == 'integration_fixture'
    missing = {**refs['offline'], 'path':str(backend.directory/'missing/manifest.json')}
    rows = backend.list_residual_models(references=[missing])
    assert any(o['reference']==missing and not o['valid'] and o['error'] for o in rows)
    (Path(refs['offline']['path']).parent/'model.npz').write_bytes(b'corrupt')
    assert not next(o for o in backend.list_residual_models() if o['reference']==refs['offline'])['valid']


@pytest.mark.parametrize('fault', ['role','hash','controller','contract','policy'])
def test_authoritative_preflight_rejects_incompatible_learning(research, fault):
    backend, refs = research
    state = initial(backend)
    chosen = deepcopy(refs)
    if fault=='role': chosen['offline']=refs['online']
    if fault=='hash': chosen['offline']['sha256']='0'*64
    if fault=='contract':
        from robot_control.learning import ErrorContract, ModelSpec
        from robot_control.residual_models import inspect_model, register_model
        model=deepcopy(inspect_model(refs['online'])['spec'])
        model['contract']['horizon_s']=.5
        spec=ModelSpec(contract=ErrorContract(**model.pop('contract')),**model)
        chosen['online']=register_model(backend.directory/'models',identifier='online',version='2',
            role='online',implementation='mean_residual_fixture',spec=spec,files={},parameters={},
            provenance={'kind':'integration_fixture'})
    if fault=='controller': state['spec']['experiment']['components']['controller']='jacobian'
    strategy=dict(type='forecast_increment',parameters=dict(components=['radial_error_m'],
        gains=[.2],rate_limits=[-.05 if fault=='policy' else .05],rate_units=['m/s']))
    spec = backend.draft_with_residual_learning(state['spec'],mode='hybrid',operation='active',
        **chosen,strategy=strategy)
    assert not backend.validate_experiment(spec)['valid']


def test_render_has_learning_controls_but_no_target_prediction_selectors(research):
    from robot_dashboard.app import component_cards
    backend,_=research
    state=initial(backend);state['inherited_components']=deepcopy(state['components'])
    text=json.dumps(component_cards(backend,state),default=lambda node:node.to_plotly_json())
    assert '"type": "residual", "key": "mode"' in text
    assert '"type": "residual", "key": "operation"' not in text  # Baseline exposes no command-use control
    for role in ('predictor','adaptation','fusion'):
        assert f'"role": "{role}"' not in text


def test_real_callback_learning_edit_invalidates_save_and_roundtrips(research):
    from robot_dashboard.app import component_cards, create_app
    from .test_lab_performance import action
    backend, refs=research
    state=begin_draft(backend,'EXP-NOMINAL',3,'imm','create','EXP-LAB','Lab')
    state['inherited_components']=deepcopy(state['components'])
    component_cards(backend,state)
    app=create_app(backend)
    values={**state['residual_form'], 'mode':'hybrid','operation':'active',
        'offline':json.dumps(refs['offline'],sort_keys=True),'online':json.dumps(refs['online'],sort_keys=True),
        'components':'["radial_error_m"]','gains':'[0.2]','rate_limits':'[0.05]','rate_units':'["m/s"]'}
    field={'role':'target_dynamics','key':'damping','kind':'number'}
    updated=action(app,state,{'type':'residual','key':'operation'},residual=values,
        values=[.31],fields=[field])
    state=updated['builder-state']['data']
    assert state['stage']=='Draft' and state['validated_digest'] is None
    assert state['spec']['experiment']['parameters']['target_dynamics']['damping']==.31
    assert len(updated['component-cards']['children']['operations'])==1
    rejected=action(app,state,'save-draft',residual=values)['builder-state']['data']
    assert rejected['stage']=='Invalid'
    for trigger, stage in [('preview-draft','Previewed'),('validate-draft','Validated'),('save-draft','Saved')]:
        state=action(app,state,trigger,residual=values,values=[.31],fields=[field])['builder-state']['data']
        assert state['stage']==stage,state['message']
    reloaded=backend.preview_experiment(backend.new_draft('EXP-CHECK','Check','EXP-LAB',base_revision=1))
    settings=backend.residual_settings(reloaded)
    assert settings['mode']=='hybrid' and settings['operation']=='active'
    assert settings['learning']['offline']==refs['offline']
    assert reloaded['components']['predictor']['id']=='none'


def test_invalid_visible_residual_edit_cannot_validate_an_old_spec(research):
    from robot_dashboard.app import component_cards,create_app
    from .test_lab_performance import action
    backend,_=research
    state=begin_draft(backend,'EXP-NOMINAL',3,'imm','create','EXP-LAB','Lab')
    state['inherited_components']=deepcopy(state['components']);component_cards(backend,state)
    app=create_app(backend)
    values={**state['residual_form'],'operation':'active','gains':'not JSON'}
    state=action(app,state,{'type':'residual','key':'gains'},residual=values)['builder-state']['data']
    assert state['stage']=='Invalid' and state['validated_digest'] is None
    # Invalid JSON must not loop when the error patch remounts its unchanged input.
    assert action(app,state,{'type':'residual','key':'gains'},residual=values)=={}
    state=action(app,state,'validate-draft',residual=values)['builder-state']['data']
    assert state['stage']=='Invalid' and state['validated_digest'] is None


@pytest.mark.parametrize('mode', ['offline','online','hybrid'])
def test_incomplete_mode_cannot_silently_save_as_a_different_mode(research,mode):
    backend,refs=research
    state=initial(backend)
    with pytest.raises(ValueError,match='required'):
        backend.draft_with_residual_learning(state['spec'],mode=mode,operation='shadow',
            offline=refs['offline'] if mode=='hybrid' else None,online=None)


def test_baseline_transition_disables_compensation_and_missing_mode_stays_editable(research):
    from robot_dashboard.app import component_cards,create_app
    from .test_lab_performance import action
    backend,refs=research
    state=begin_draft(backend,'EXP-NOMINAL',3,'imm','create','EXP-LAB','Lab')
    state['inherited_components']=deepcopy(state['components']);component_cards(backend,state)
    app=create_app(backend)
    values={**state['residual_form'],'mode':'offline'}
    response=action(app,state,{'type':'residual','key':'mode'},residual=values)
    state=response['builder-state']['data']
    assert state['stage']=='Invalid' and 'required' in state['message']
    assert 'component-cards' in response  # the selected role must become editable
    # A remounted incomplete form must not enter a repeating callback/error cycle.
    assert action(app,state,{'type':'residual','key':'mode'},residual=values)=={}
    values.update(offline=json.dumps(refs['offline'],sort_keys=True),operation='active',
        components='["radial_error_m"]',gains='[0.2]',rate_limits='[0.05]',rate_units='["m/s"]')
    state=action(app,state,{'type':'residual','key':'operation'},residual=values)['builder-state']['data']
    assert state['stage']=='Draft',state['message']
    values['mode']='disabled'
    state=action(app,state,{'type':'residual','key':'mode'},residual=values)['builder-state']['data']
    assert state['stage']=='Draft',state['message']
    assert state['residual_form']['operation']=='shadow'
    result=backend.validate_experiment(state['spec'],include_preview=True)
    assert result['valid'],result['errors']
    assert not backend.residual_settings(result['preview'])['compensation']['enabled']


def test_model_version_pin_survives_new_registration_and_missing_saved_pin_is_explicit(research):
    from robot_control.learning import ErrorContract, ModelSpec
    from robot_control.residual_models import inspect_model, register_model
    backend,refs=research
    model=deepcopy(inspect_model(refs['online'])['spec'])
    spec=ModelSpec(contract=ErrorContract(**model.pop('contract')),**model)
    register_model(backend.directory/'models',identifier='online',version='2',role='online',
        implementation='mean_residual_fixture',spec=spec,files={},parameters={},
        provenance={'kind':'online_initialization'})
    state=initial(backend)
    draft=backend.draft_with_residual_learning(state['spec'],mode='online',operation='shadow',online=refs['online'])
    saved=backend.save_experiment(draft)
    value=backend.preview_experiment(backend.new_draft('EXP-CHECK','Check',saved['id'],base_revision=1))
    assert backend.residual_settings(value)['learning']['online']==refs['online']
    assert {r['reference']['version'] for r in backend.list_residual_models()
            if r['reference'].get('id')=='online'}=={'1','2'}
    original=backend.catalog.path.read_bytes()
    Path(refs['online']['path']).unlink()  # isolated fixture only
    with pytest.raises((ValueError,OSError)):
        begin_draft(backend,saved['id'],1,'imm','revise')
    assert backend.catalog.path.read_bytes()==original


@pytest.mark.parametrize('mode', ['disabled','offline','online','hybrid'])
def test_residual_component_uses_existing_collapsed_parameters_and_conditional_roles(research,mode):
    from robot_dashboard.app import component_cards
    backend,refs=research
    state=initial(backend)
    state['inherited_components']=deepcopy(state['components'])
    state['residual_form']=dict(mode=mode,operation='shadow',
        offline=json.dumps(refs['offline']),online=json.dumps(refs['online']))
    cards=component_cards(backend,state)
    card=cards[0].to_plotly_json()['props']
    assert card['className']=='component-card residual-card'
    children=card['children']
    assert len(children)==3  # heading, primary selector, existing Parameters disclosure
    parameters=children[2].to_plotly_json()
    assert parameters['type']=='Details'
    assert parameters['props']['className']=='component-parameters'
    assert not parameters['props'].get('open',False)
    def walk(node):
        if isinstance(node,(tuple,list)):
            return [n for child in node for n in walk(child)]
        if not hasattr(node,'to_plotly_json'):return []
        obj=node.to_plotly_json()
        return [obj]+walk(obj['props'].get('children'))
    ids=[n['props'].get('id') for n in walk(children)]
    for role in ('offline','online'):
        assert ({'type':'residual','key':role} in ids)==(mode in (role,'hybrid'))
    assert 'Target reference (read-only)' not in json.dumps(card,default=lambda n:n.to_plotly_json())
    assert 'Target reference (read-only)' in json.dumps(cards[-1],default=lambda n:n.to_plotly_json())


def test_partial_mounted_fields_preserve_hidden_pins_and_do_not_rebuild_scalar_form(research):
    from robot_dashboard.app import component_cards,create_app
    from .test_lab_performance import action
    backend,refs=research
    state=begin_draft(backend,'EXP-NOMINAL',3,'imm','create','EXP-PARTIAL','Partial form')
    state['inherited_components']=deepcopy(state['components'])
    component_cards(backend,state)
    app=create_app(backend)
    values={**state['residual_form'],'mode':'hybrid','operation':'active',
        'offline':json.dumps(refs['offline'],sort_keys=True),
        'online':json.dumps(refs['online'],sort_keys=True),
        'components':'["radial_error_m"]','gains':'[0.2]',
        'rate_limits':'[0.05]','rate_units':'["m/s"]'}
    state=action(app,state,{'type':'residual','key':'operation'},residual=values)['builder-state']['data']
    state=action(app,state,{'type':'residual','key':'mode'},residual={'mode':'offline'})['builder-state']['data']
    assert state['residual_form']['online']==values['online']
    state=action(app,state,{'type':'residual','key':'mode'},residual={'mode':'hybrid'})['builder-state']['data']
    assert state['residual_form']['online']==values['online']
    state['validated_digest']='previous-validation'
    updated=action(app,state,{'type':'residual','key':'gains'},residual={'gains':'[0.3]'})
    assert 'component-cards' not in updated
    state=updated['builder-state']['data']
    assert state['validated_digest'] is None
    assert state['residual_form']['gains']=='[0.3]'
    assert state['residual_form']['offline']==values['offline']
    assert state['residual_form']['online']==values['online']
