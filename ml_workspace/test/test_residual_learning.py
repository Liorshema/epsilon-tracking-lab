"""Causal residual-learning datasets and lifecycle safeguards."""
import json
from dataclasses import replace

import numpy as np
import pytest

from ml_workspace.scripts import tracking_prediction as api
from ml_workspace.test.test_tracking_prediction import Learner, spec
from ml_workspace.test.test_tracking import tracking_run
from ml_workspace.test.test_datasets import dataset


def test_same_mutable_model_cannot_occupy_frozen_and_online_roles():
    s=spec(); model=Learner(2)
    with pytest.raises(ValueError,match='same model instance'):
        api.TrackingErrorSession(s,predictor=api.BoundModel(model,s),adaptation=api.BoundModel(model,s),
            match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)


def test_causal_dataset_matches_online_tickets_labels_and_vectors(tracking_run):
    from ml_workspace.scripts.features import build_causal_tracking_dataset, replay_tracking_events
    options=dict(horizon_s=.2,match_tolerance_s=.05,pending_ttl_s=10.,max_pending=8,
                 features=['radial_error_m'],components=['radial_error_m'])
    table=build_causal_tracking_dataset(tracking_run,**options)
    assert table.attrs['label_policy']=='first_forward_on_delivery'
    assert table.source_time.tolist()==[.1,.3]
    assert table.label_available.tolist()==[True,False]
    assert table.label_time.iloc[0]==.3
    assert table.label_radial_error_m.iloc[0]==pytest.approx(-.7)
    events=list(replay_tracking_events(tracking_run,**options))
    forecasts=[e['prediction']['forecast'] for e in events if e['prediction'].get('forecast') is not None]
    labels=[u for e in events for u in e['updates'] if u['status']=='supervised']
    assert forecasts[0].X.tolist()==[[-.9]]
    assert labels[0]['forecast'].ticket==table.ticket.iloc[0]
    assert labels[0]['observation'].source_time==table.label_time.iloc[0]
    assert forecasts[0].X[0].tolist()==table.loc[0,table.attrs['feature_columns']].tolist()
    assert not table.attrs['runtime_parity_verified']
    assert table.attrs['coverage']['pending']==1


def test_causal_history_uses_elapsed_source_time_no_future_or_run_leakage():
    from robot_control.learning import CausalErrorFeatures
    s=spec(1)
    s=replace(s,feature_names=('e0','e0__lag_1','e0__rate'),feature_units=('m','m','m/s'))
    projector=CausalErrorFeatures(s)
    projector.start_run('a')
    obs=lambda t,v:api.ErrorObservation('a',s.contract,t,t+10,[v])
    with pytest.raises(ValueError,match='history'):
        projector.capture(obs(0.,1.))
    snap=projector.capture(obs(.2,3.))
    assert snap.X.tolist()==[[3.,1.,10.]]
    assert snap.source_times==(.2,0.,.2)
    with pytest.raises(ValueError,match='duplicate|out-of-order'):
        projector.capture(obs(.1,2.))
    projector.start_run('b')
    with pytest.raises(ValueError,match='Run'):
        projector.capture(obs(.3,5.))


def test_unknown_angular_metadata_stays_rejected_and_nearest_policy_remains(tracking_run):
    from ml_workspace.scripts.features import build_causal_tracking_dataset,build_tracking_dataset
    with pytest.raises(ValueError,match='angular chart'):
        build_causal_tracking_dataset(tracking_run,horizon_s=.2,features=['pointing_tangent_1_rad'],
            match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    legacy=build_tracking_dataset(tracking_run,horizon_s=.2,max_skew=.05,feature_streams=())
    assert legacy.attrs['transformation']['label_method']=='nearest future published error; no interpolation'


def test_shared_projection_context_relative_features_and_basis_compatibility():
    from robot_control.learning import context_contract,ContextShadow
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    context=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,
                                   capture_context=True).inference_context
    contract=context_contract(context,horizon_s=.2)
    s=api.ModelSpec(contract,('relative_position_x_m','position_x_error_m'),('m','m'))
    model=Learner(1)
    engine=api.TrackingErrorSession(s,adaptation=api.BoundModel(model,s),enabled=True,
                                   match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    shadow=ContextShadow(engine);shadow.start_run('a')
    report=shadow(context)
    assert report['prediction']['forecast'].X.tolist()==[[3.,2.]]
    changed=json.loads(json.dumps(context));changed['task']['selection_matrix']=[[0,1,0,0,0,0]]
    assert shadow(changed)['prediction']['status']=='failed'


def test_exact_context_dataset_and_injected_shadow_have_identical_associations(dataset):
    from ml_workspace.scripts.datasets import load_run
    from ml_workspace.scripts.features import build_causal_tracking_dataset,replay_tracking_events
    from ml_workspace.test.test_tracking import configure,control_record
    from ml_workspace.test.test_datasets import write_stream
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    from robot_control.learning import ContextShadow,context_contract,shadow_record
    configure(dataset,controller='jacobian',task='cartesian',selection=np.eye(6)[[0]].tolist())
    template=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,
                                     capture_context=True).inference_context
    records=[];contexts=[]
    for i,t in enumerate([.1,.3,.5]):
        c=json.loads(json.dumps(template))
        c.update(evaluation_time=t,inference_time=t,inference_monotonic=100.+t,
                 reference_query_time=t,clock_session='clock-A')
        c['features']['position_x_error_m']=1.+i
        contexts.append(c)
        r=control_record(t+.01,[1.+i],arrival=200+t)
        r['data']['inference_context_json']=json.dumps(c)
        records.append(r)
    write_stream(dataset,'control',records)
    run=load_run(dataset)
    options=dict(features=['position_x_error_m','relative_position_x_m'],horizon_s=.2,
                 match_tolerance_s=.05,pending_ttl_s=10,max_pending=8,scored=False)
    table=build_causal_tracking_dataset(run,**options)
    assert table.source_time.tolist()==[.1,.3,.5] # not .11/.31/.51 publication epochs
    assert table.label_available.tolist()==[True,True,False]
    assert table.label_position_x_error_m.iloc[:2].tolist()==[2.,3.]
    c=context_contract(contexts[0],horizon_s=.2)
    s=api.ModelSpec(c,tuple(options['features']),('m','m'))
    engine=api.TrackingErrorSession(s,adaptation=api.BoundModel(Learner(1),s),enabled=True,
        match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    shadow=ContextShadow(engine);shadow.start_run(run.metadata['run_id'])
    live=[shadow(c) for c in contexts]
    assert [e['prediction']['forecast'].X[0].tolist() for e in live]==table[options['features']].values.tolist()
    labels=[u for e in live for u in e['updates'] if u['status']=='updated']
    assert [u['observation'].source_time for u in labels]==table.label_time.iloc[:2].tolist()
    assert [u['forecast'].ticket for u in labels]==table.ticket.iloc[:2].tolist()
    json.dumps(shadow_record(live[-1]),allow_nan=False)
    assert table.attrs['context_mode']=='context'
    assert table.attrs['runtime_parity_verified'] is False # synthetic ≠ live ROS


def test_chart_barrier_discards_pending_and_history_not_fabricated_labels():
    from robot_control.learning import ContextShadow,context_contract
    from robot_control.tracking.velocity_task import DistancePointingTask
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    context=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,capture_context=True).inference_context
    task=DistancePointingTask(radius=1,forward_axis_local=[1,0,0],tangent_axis_local=[0,-1,0])
    context['task']=task.learning_metadata(np.eye(4),np.eye(4),[2,0,0])
    context['features'].update(radial_error_m=1.,pointing_tangent_1_rad=0.,pointing_tangent_2_rad=0.)
    context['feature_units'].update(radial_error_m='m',pointing_tangent_1_rad='rad',pointing_tangent_2_rad='rad')
    c=context_contract(context,horizon_s=.2);s=api.ModelSpec(c,c.components,c.units)
    engine=api.TrackingErrorSession(s,adaptation=api.BoundModel(Learner(3),s),enabled=True,
        match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    shadow=ContextShadow(engine);shadow.start_run('a')
    assert shadow(context)['prediction']['status']=='predicted'
    invalid=json.loads(json.dumps(context));invalid['task']['chart']['valid']=False
    invalid['task']['chart']['reason']='cut / domain exit'
    assert shadow(invalid)['discarded']==1 and not engine.pending
    assert engine.stats['updated']==0
    changed=json.loads(json.dumps(context))
    changed['task']['chart']['definition']['basis_local']=[[0,0],[1,0],[0,1]]
    assert shadow(changed)['prediction']['status']=='failed'


def test_ttl_capacity_duplicates_and_ooo_causal_dataset_are_reported(dataset):
    from ml_workspace.scripts.datasets import load_run
    from ml_workspace.scripts.features import build_causal_tracking_dataset
    from ml_workspace.test.test_tracking import configure,control_record
    from ml_workspace.test.test_datasets import write_stream
    configure(dataset)
    # Delivery order matters. The .2-source observation arrives late, after .4.
    write_stream(dataset,'control',[control_record(t,[t,0,0],arrival=a)
        for t,a in [(0,10),(.1,10.1),(.4,10.2),(.2,10.3),(.4,10.4),(.8,12)]])
    table=build_causal_tracking_dataset(load_run(dataset),features=['radial_error_m'],components=['radial_error_m'],
        horizon_s=.2,match_tolerance_s=.01,pending_ttl_s=1,max_pending=1,scored=False)
    assert table.source_time.tolist()==[0,.1,.4,.2,.4,.8]
    assert table.attrs['coverage']['evicted']==2
    assert table.attrs['coverage']['expired']==1
    assert not table.label_available.any()
    assert table.label_reason.iloc[0]=='pending capacity eviction'
    assert not table.features_complete.iloc[3] and not table.features_complete.iloc[4]


def test_context_lookahead_identity_is_stable_across_simulation_epochs():
    from robot_control.learning import context_contract
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    context=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,capture_context=True).inference_context
    context['lookahead_s']=.25
    first=context_contract(context,horizon_s=.2)
    context.update(evaluation_time=123.1,reference_query_time=123.35)
    assert context_contract(context,horizon_s=.2)==first


def test_residual_dataset_exports_isolated_data(tracking_run, tmp_path):
    from ml_workspace.scripts.datasets import save_processed
    from ml_workspace.scripts.features import build_causal_tracking_dataset
    before = {p:p.read_bytes() for p in tracking_run.path.rglob('*') if p.is_file()}
    frame = build_causal_tracking_dataset(tracking_run, features=['radial_error_m',
        'radial_error_m__lag_1', 'radial_error_m__rate'], components=['radial_error_m'],
        horizon_s=.25, match_tolerance_s=.05, pending_ttl_s=10., max_pending=128)
    save_processed(frame, tmp_path/'causal-export', sources=[tracking_run],
        transformation=frame.attrs['transformation'], column_roles=frame.attrs['column_roles'])
    metadata=json.loads((tmp_path/'causal-export/metadata.json').read_text())
    assert metadata['alignment']['label_policy']=='first_forward_on_delivery'
    assert metadata['alignment']['runtime_parity_verified'] is False
    assert before == {p:p.read_bytes() for p in before}


def test_default_feature_library_rejects_hidden_metadata_and_unsupported_velocities(tracking_run):
    from ml_workspace.scripts.features import build_causal_tracking_dataset
    options=dict(horizon_s=.2,components=['radial_error_m'],match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    for features in [['seed'],['truth_x'],['relative_velocity_x_m_s']]:
        with pytest.raises(ValueError):build_causal_tracking_dataset(tracking_run,features=features,**options)


def test_delayed_labels_use_evaluation_epoch_not_later_inference_clock_sample():
    from robot_control.learning import ContextShadow,context_contract
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    c=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,
        capture_context=True,inference_clock=lambda:10.04).inference_context
    contract=context_contract(c,horizon_s=.2);s=api.ModelSpec(contract,contract.components,contract.units)
    model=Learner(1)
    engine=api.TrackingErrorSession(s,adaptation=api.BoundModel(model,s),enabled=True,
        match_tolerance_s=.01,pending_ttl_s=10,max_pending=8)
    shadow=ContextShadow(engine);shadow.start_run('a')
    c['clock_session']='epoch-A'
    first=shadow(c)['prediction']['forecast']
    assert first.target_time==pytest.approx(10.24)
    assert first.features.source_times==(10.,)
    c.update(evaluation_time=10.2,inference_time=10.25,inference_monotonic=c['inference_monotonic']+1)
    assert not shadow(c)['updates'] # an error evaluated at 10.2 is too early
    c.update(evaluation_time=10.24,inference_time=10.3,inference_monotonic=c['inference_monotonic']+1)
    result=shadow(c)
    assert result['updates'][0]['forecast'].ticket==first.ticket
    assert result['updates'][0]['observation'].source_time==10.24
    learned=model.updates.copy()
    c.update(clock_session='epoch-B',evaluation_time=10.45,inference_time=10.5)
    rejected=shadow(c)
    assert rejected['prediction']['status']=='failed' and not engine.pending
    assert len(model.updates)==len(learned)


def test_rejected_delivery_clock_does_not_pollute_causal_history():
    from robot_control.learning import ContextShadow
    c=api.ErrorContract('scalar',('e',),('m',),'observed signed','odom',.2)
    s=api.ModelSpec(c,('e','e__lag_1'),('m','m'))
    engine=api.TrackingErrorSession(s,adaptation=api.BoundModel(Learner(1),s),enabled=True,
        match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    shadow=ContextShadow(engine);shadow.start_run('a')
    shadow.event(api.ErrorObservation('a',c,0.,10.,[1.]))
    rejected=shadow.event(api.ErrorObservation('a',c,.1,9.,[99.]))
    assert rejected['prediction']['status']=='failed'
    forecast=shadow.event(api.ErrorObservation('a',c,.2,11.,[3.]))['prediction']['forecast']
    assert forecast.X.tolist()==[[3.,1.]]


def test_missing_exact_context_is_retained_without_publication_time_substitution(dataset):
    from ml_workspace.scripts.datasets import load_run
    from ml_workspace.scripts.features import build_causal_tracking_dataset
    from ml_workspace.test.test_tracking import configure,control_record
    from ml_workspace.test.test_datasets import write_stream
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    context=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,capture_context=True).inference_context
    context.update(evaluation_time=.1,inference_time=.1,inference_monotonic=100.)
    configure(dataset,controller='jacobian',task='cartesian',selection=np.eye(6)[[0]].tolist())
    first=control_record(.11,[2.]);first['data']['inference_context_json']=json.dumps(context)
    write_stream(dataset,'control',[first,control_record(.2,[3.])])
    table=build_causal_tracking_dataset(load_run(dataset),features=['position_x_error_m'],horizon_s=.2,
        match_tolerance_s=.05,pending_ttl_s=10,max_pending=8)
    assert len(table)==2 and np.isnan(table.source_time.iloc[1])
    assert not table.features_complete.iloc[1]
    assert 'missing exact inference context' in table.feature_reason.iloc[1]
