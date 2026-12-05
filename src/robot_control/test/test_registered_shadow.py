"""Factory-loaded shadow models consume the real pre-safety context, never commands."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from robot_control.learning import context_contract, ModelSpec, ContextShadow, shadow_record
from robot_control.residual_models import register_model, build_shadow
from test_control_factory import registries, config, factory
from test_control_execution_pipeline import robot_state, prediction


def registered(tmp_path, context, *, role='offline', model_spec=None):
    contract=context_contract(context,horizon_s=.19,components=['position_x_error_m'])
    value=model_spec or ModelSpec(contract,('position_x_error_m',),('m',))
    source=tmp_path/'model.npz'; np.savez(source,weights=[[.25]],bias=[.1])
    return register_model(tmp_path/'models',identifier=role,version='1',role=role,spec=value,
        implementation='frozen_linear_fixture' if role=='offline' else 'mean_residual_fixture',
        parameters={'file':'model.npz'} if role=='offline' else {},
        files={'model.npz':source} if role=='offline' else {},
        provenance={'kind':'integration_fixture'})


def settings(offline=None,online=None):
    return dict(enabled=True,shadow=True,offline=offline,online=online,
                match_tolerance_s=.02,pending_ttl_s=10.,max_pending=8,run_id='run-fixture')


@pytest.mark.parametrize('mode', ['baseline','offline','online','hybrid'])
def test_real_factory_shadow_and_full_trace_replay_are_exact(tmp_path,factory,config,robot_state,prediction,mode):
    baseline=factory.build(config)
    context=baseline.compute(robot_state,prediction,10.,capture_context=True).inference_context
    offline=registered(tmp_path,context) if mode in ('offline','hybrid') else None
    online=registered(tmp_path,context,role='online') if mode in ('online','hybrid') else None
    selected=deepcopy(config); selected['residual_learning']=settings(offline,online)
    pipeline=factory.build(selected)
    rows=[]
    for i in range(6):
        t=10.+i*.2
        state=replace(robot_state,timestamp=t)
        reference=replace(prediction,timestamps=np.array([t+.1,t+.2]))
        ordinary=baseline.compute(state,reference,t)
        result=pipeline.compute(state,reference,t,clock_session='clock-A',context_sequence=i+1,
                                inference_clock=lambda t=t:t+.01)
        np.testing.assert_array_equal(result.raw_output.command,ordinary.raw_output.command)
        np.testing.assert_array_equal(result.safe_output.command,ordinary.safe_output.command)
        if mode=='baseline':
            assert result.shadow_report is None
            continue
        record=shadow_record(result.shadow_report)
        json.dumps(record,allow_nan=False)
        assert record['invocation_kind']=='registered_model'
        assert record['run_id']=='run-fixture'
        assert record['context_sequence']==i+1
        assert record['forecast']['X']==[[2.]]
        assert record['forecast']['offline']==([[.6]] if offline else [[0.]])
        assert all(v>=0 for v in record['timing_seconds'].values())
        rows.append((result.inference_context,record))
    if mode=='baseline':return
    replay=build_shadow(settings(offline,online))
    for context,live in rows:
        recorded=shadow_record(replay(context))
        for key in ('forecast','updates','continuity','models','run_id','context_sequence'):
            assert recorded.get(key)==live.get(key)
    if online:
        assert replay.session.adaptation.model.count==5
        assert replay.session.adaptation.model.mean==pytest.approx([1.4 if offline else 2.])
    assert len(replay.session.pending)==1
    assert replay.session.stats['issued']==6


def test_invalid_decision_and_clock_reset_reach_existing_lifecycle(tmp_path,factory,config,robot_state,prediction):
    context=factory.build(config).compute(robot_state,prediction,10.,capture_context=True).inference_context
    selected=deepcopy(config); selected['residual_learning']=settings(online=registered(tmp_path,context,role='online'))
    pipeline=factory.build(selected)
    pipeline.compute(robot_state,prediction,10.,clock_session='one',context_sequence=1)
    observer=pipeline._controller.shadow_observer
    assert len(observer.session.pending)==1
    report=pipeline.observe_invalid_context(dict(schema_version=2,available=False,
        clock_session='one',context_sequence=2,reason='stale inputs'))
    assert report['discarded']==1 and not observer.session.pending
    assert report['prediction']['forecast'] is None
    observer.session.adaptation.model.update([[0.]],[[4.]])
    pipeline.reset_learning()
    assert observer.session.adaptation.model.count==0 and observer.last_sequence is None


@pytest.mark.parametrize('field,value', [('task_id','distance_pointing'),('frame_id','world')])
def test_static_owner_mismatch_rejects_without_fabricating_context(tmp_path,factory,config,robot_state,prediction,field,value):
    context=factory.build(config).compute(robot_state,prediction,10.,capture_context=True).inference_context
    contract=context_contract(context,horizon_s=.19,components=['position_x_error_m'])
    model_spec=ModelSpec(replace(contract,**{field:value}),('position_x_error_m',),('m',))
    selected=deepcopy(config); selected['residual_learning']=settings(registered(tmp_path,context,model_spec=model_spec))
    # Task type is statically known. Frame is only known at actual inference here.
    if field=='task_id':
        with pytest.raises(ValueError,match='task'):factory.build(selected)
    else:
        report=factory.build(selected).compute(robot_state,prediction,10.,clock_session='one',context_sequence=1).shadow_report
        assert report['prediction']['forecast'] is None and 'mismatch' in report['prediction']['reason']


@pytest.mark.parametrize('fault', ['prediction_exception','bad_shape','nonfinite','update_exception','reset_exception'])
def test_runtime_fault_is_quarantined_without_modifying_commands(tmp_path,factory,config,robot_state,prediction,fault):
    baseline=factory.build(config)
    context=baseline.compute(robot_state,prediction,10.,capture_context=True).inference_context
    online=fault in ('update_exception','reset_exception')
    selected=deepcopy(config); selected['residual_learning']=settings(
        online=registered(tmp_path,context,role='online')) if online else settings(registered(tmp_path,context))
    pipeline=factory.build(selected); observer=pipeline._controller.shadow_observer
    model=observer.session.adaptation.model if online else observer.session.predictor.model
    def broken(*args):raise RuntimeError('research model failure')
    if fault=='reset_exception':
        model.reset=broken; pipeline.reset_learning()
    elif fault=='update_exception':model.update=broken
    else:
        from robot_control.learning import BoundModel
        class Broken:
            def predict(self,X):
                if fault=='prediction_exception':return broken()
                return np.array([[np.nan]]) if fault=='nonfinite' else np.zeros((1,2))
        observer.session.predictor=BoundModel(Broken(),observer.session.spec)
    for i in range(2):
        t=10.+i*.2;state=replace(robot_state,timestamp=t)
        reference=replace(prediction,timestamps=np.array([t+.1,t+.2]))
        before=baseline.compute(state,reference,t)
        after=pipeline.compute(state,reference,t,clock_session='one',context_sequence=i+1)
        np.testing.assert_array_equal(before.raw_output.command,after.raw_output.command)
        np.testing.assert_array_equal(before.safe_output.command,after.safe_output.command)
    assert observer.session.faulted
    assert after.shadow_report['prediction']['forecast'] is None


@pytest.mark.parametrize('change', ['units','names','semantics','chart','bindings'])
def test_registered_dynamic_compatibility_uses_actual_context(tmp_path,factory,config,robot_state,prediction,change):
    context=factory.build(config).compute(robot_state,prediction,10.,capture_context=True).inference_context
    contract=context_contract(context,horizon_s=.19,components=['position_x_error_m'])
    value=ModelSpec(contract,contract.components,contract.units)
    if change=='units':value=replace(value,feature_units=('rad',))
    if change=='names':value=replace(value,feature_names=('missing_feature',))
    if change=='semantics':value=replace(value,contract=replace(contract,semantics='different reference policy'))
    if change=='chart':value=replace(value,contract=replace(contract,chart_id='different-chart'))
    if change=='bindings':value=replace(value,feature_contracts=('wrong-robot-binding',))
    selected=deepcopy(config);selected['residual_learning']=settings(registered(tmp_path,context,model_spec=value))
    result=factory.build(selected).compute(robot_state,prediction,10.,clock_session='one',context_sequence=1)
    assert result.shadow_report['prediction']['forecast'] is None
    assert result.shadow_report['prediction']['reason']


def test_fault_record_preserves_discarded_pending_tickets(tmp_path,factory,config,robot_state,prediction):
    context=factory.build(config).compute(robot_state,prediction,10.,capture_context=True).inference_context
    selected=deepcopy(config);selected['residual_learning']=settings(registered(tmp_path,context))
    pipeline=factory.build(selected);observer=pipeline._controller.shadow_observer
    pipeline.compute(robot_state,prediction,10.,clock_session='one',context_sequence=1)
    from robot_control.learning import BoundModel
    class Broken:
        def predict(self,X):raise RuntimeError('failure after first ticket')
    observer.session.predictor=BoundModel(Broken(),observer.session.spec)
    result=pipeline.compute(robot_state,prediction,10.05,clock_session='one',context_sequence=2)
    record=shadow_record(result.shadow_report)
    assert record['discarded']==1
    assert observer.session.faulted and not observer.session.pending


def test_final_safety_rejection_preserves_attempted_learning_and_replay_barrier(tmp_path,factory,config,robot_state,prediction):
    from robot_control.safety.constraint_bounds import JointPositionViolation
    context=factory.build(config).compute(robot_state,prediction,10.,capture_context=True).inference_context
    selected=deepcopy(config)
    selected['safety']['joint']={'lower':[-1.,-1.],'upper':[1.,1.],'velocity_indices':[2,3]}
    selected['residual_learning']=settings(online=registered(tmp_path,context,role='online'))
    pipeline=factory.build(selected)
    first=pipeline.compute(robot_state,prediction,10.,dt=.1,clock_session='one',context_sequence=1)
    with pytest.raises(JointPositionViolation) as error:
        pipeline.compute(replace(robot_state,configuration=np.array([0.,0.,0.,2.,0.]),timestamp=10.2),
            replace(prediction,timestamps=np.array([10.3,10.4])),10.2,dt=.1,clock_session='one',context_sequence=2)
    live=pipeline._controller.shadow_observer
    assert live.session.adaptation.model.count==1  # genuine pre-safety update cannot be rolled back generically
    attempted=error.value.inference_context
    assert attempted['learning_barrier_after']
    assert not live.session.pending
    replay=build_shadow(selected['residual_learning'])
    replay(first.inference_context)
    actual=shadow_record(replay(attempted));want=shadow_record(error.value.shadow_report)
    for key in ('forecast','updates','post_inference_barrier','continuity'):
        assert actual.get(key)==want.get(key)
    assert replay.session.adaptation.model.count==1 and not replay.session.pending
