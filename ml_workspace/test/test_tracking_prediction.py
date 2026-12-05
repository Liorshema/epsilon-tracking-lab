"""Causal error-forecast contracts, independent of ROS and ML libraries."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def api():
    from ml_workspace.scripts import tracking_prediction
    return tracking_prediction


def contract(dim=2, horizon=.25, units=None, chart=None):
    return api().ErrorContract('test_task',tuple('e'+str(i) for i in range(dim)),
        units or ('m',)*dim,'signed observed error; synthetic convention','odom',horizon,chart)


def spec(dim=2, selected=None):
    c=contract(dim)
    names=c.components if selected is None else tuple(selected)
    return api().ModelSpec(c,names,tuple(c.units[c.components.index(n)] for n in names))


class Constant:
    def __init__(self, output):self.output=np.array(output,dtype=float);self.calls=0
    def predict(self,X):self.calls+=1;return np.tile(self.output,(len(X),1))


class Learner(Constant):
    def __init__(self,dim):super().__init__(np.zeros(dim));self.updates=[];self.resets=0
    def update(self,X,y):self.updates.append((X.copy(),y.copy()));self.output=y[0].copy()
    def reset(self):self.output[:]=0;self.updates=[];self.resets+=1


def event(c,t,values=None,received=None,run='a'):
    return api().ErrorObservation(run,c,t,t+10 if received is None else received,
                                  np.ones(len(c.components)) if values is None else values)


def session(s,offline=None,online=None,enabled=True,capacity=5,ttl=10):
    a=api()
    obj=a.TrackingErrorSession(s,predictor=a.BoundModel(offline,s) if offline is not None else None,
        adaptation=a.BoundModel(online,s) if online is not None else None,
        enabled=enabled,match_tolerance_s=.05,pending_ttl_s=ttl,max_pending=capacity)
    obj.start_run('a')
    return obj


def test_custom_predictor_named_order_shape_and_own_feature_dimensions():
    a=api();s=spec(3,('e2','e0'))
    class Custom:
        def predict(self,X):return np.column_stack([X[:,0],X[:,1],X.sum(axis=1)])
    bound=a.BoundModel(Custom(),s)
    assert bound.predict(pd.DataFrame({'e0':[2.],'e2':[3.]})).tolist()==[[3.,2.,5.]]
    with pytest.raises(ValueError,match='feature'):
        bound.predict(pd.DataFrame({'e0':[2.],'run_id':[3.]}))
    with pytest.raises(ValueError,match='shape'):
        bound.predict([1,2])
    with pytest.raises(ValueError):bound.predict([[np.nan,2.]])


@pytest.mark.parametrize('output', [[1.], [float('nan'),0], [float('inf'),0], [[[1,2]]]])
def test_invalid_model_output_is_failed_not_successful_zero(output):
    s=spec();e=session(s,Constant(output))
    result=e.predict(api().error_features(event(s.contract,0),s))
    assert result['status']=='failed' and result['forecast'] is None
    assert result['reason'] and e.faulted


def test_fixed_linear_predictor_is_immutable_and_never_fit():
    from ml_workspace.scripts.linear_baseline import FrozenLinear
    weights=np.array([[1.,2.],[3.,4.]]);bias=np.array([.5,-.5])
    model=FrozenLinear(weights,bias)
    weights[:]=99;bias[:]=99
    expected=np.array([[7.5,9.5]])
    assert np.array_equal(model.predict(np.array([[1.,2.]])),expected)
    with pytest.raises(ValueError):model.weights.setflags(write=True)
    assert not hasattr(model,'fit') and not hasattr(model,'update')


@pytest.mark.parametrize('offline,online,expected,mode',[
    (None,None,None,'baseline'),([1,2],None,[[1,2]],'offline'),
    (None,[3,4],[[3,4]],'online'),([1,2],[3,4],[[4,6]],'hybrid')])
def test_four_modes_and_additive_fusion(offline,online,expected,mode):
    s=spec();adapt=Learner(2) if online else None
    e=session(s,Constant(offline) if offline else None,adapt)
    if adapt:adapt.output=np.array(online,dtype=float)
    result=e.predict(api().error_features(event(s.contract,0),s))
    assert result['mode']==mode
    if expected is None:
        assert result['forecast'] is None and result['status']=='baseline'
    else:
        assert result['status']=='predicted'
        assert result['forecast'].fused.tolist()==expected


def test_delayed_residual_uses_original_prediction_and_immutable_features_once():
    a=api();s=spec();offline=Constant([1,2]);learner=Learner(2);e=session(s,offline,learner)
    obs=event(s.contract,0,[4,5]);snap=a.error_features(obs,s)
    prediction=e.predict(snap)['forecast']
    with pytest.raises(ValueError):prediction.X[0,0]=100
    with pytest.raises(ValueError):prediction.offline.setflags(write=True)
    offline.output[:]=100  # An intentionally untrusted model changes later.
    assert e.observe(event(s.contract,.2,[99,99]))==[]
    updates=e.observe(event(s.contract,.27,[5,7]))
    assert len(updates)==1 and updates[0]['status']=='updated'
    assert learner.updates[0][0].tolist()==[[4,5]]
    assert learner.updates[0][1].tolist()==[[4,5]]  # [5,7]-original [1,2]
    assert updates[0]['observation'].source_time==.27
    assert updates[0]['forecast'].target_time==.25
    assert e.observe(event(s.contract,.27,[5,7],received=10.3))==[]
    assert len(learner.updates)==1 and offline.calls==1


def test_no_early_label_and_first_delivered_forward_observation_wins():
    a=api();s=spec();learner=Learner(2);e=session(s,None,learner)
    e.predict(a.error_features(event(s.contract,0),s))
    assert e.observe(event(s.contract,.24,[1,1]))==[]
    first=e.observe(event(s.contract,.29,[2,3]))
    assert first[0]['residual'].tolist()==[[2,3]]
    assert e.observe(event(s.contract,.26,[7,8],received=10.31))==[]
    assert len(learner.updates)==1  # no retrospective replacement by nearer label


def test_out_of_order_source_can_supervise_without_expiring_on_source_progress():
    a=api();s=spec();learner=Learner(2);e=session(s,None,learner)
    e.predict(a.error_features(event(s.contract,0),s))
    assert e.observe(event(s.contract,.8,[9,9]))==[]
    updates=e.observe(event(s.contract,.26,[3,4],received=10.9))
    assert updates[0]['status']=='updated'
    assert e.predict(a.error_features(event(s.contract,.26,received=11.),s))['status']=='failed'


def test_pending_ttl_and_capacity_are_bounded_and_explicit():
    a=api();s=spec();e=session(s,Constant([1,2]),capacity=2,ttl=1)
    for t in [0.,.01,.02]:r=e.predict(a.error_features(event(s.contract,t),s))
    assert len(e.pending)==2 and r['evicted'] is not None
    expired=e.advance(11.02)
    assert len(expired)==2 and all(x['status']=='expired' for x in expired)
    assert len(e.pending)==0 and e.stats['evicted']==1


@pytest.mark.parametrize('field,value',[
    ('units',('rad','m')),('horizon_s',.5),('frame_id','world'),
    ('semantics','opposite sign'),('chart_id','other'),('components',('q0','q1'))])
def test_bound_models_and_observations_require_identical_contracts(field,value):
    a=api();s=spec();bad=replace(s.contract,**{field:value});bad_spec=a.ModelSpec(bad,bad.components,bad.units)
    with pytest.raises(ValueError,match='contract'):
        a.TrackingErrorSession(s,predictor=a.BoundModel(Constant([0,0]),bad_spec),
            enabled=True,match_tolerance_s=.05,pending_ttl_s=10,max_pending=4)
    e=session(s,Constant([1,2]));e.predict(a.error_features(event(s.contract,0),s))
    result=e.observe(event(bad,.25))
    assert result[0]['status']=='rejected' and len(e.pending)==1


def test_unverified_angular_chart_is_rejected_not_inferred():
    a=api();c=contract(units=('m','rad'));s=a.ModelSpec(c,c.components,c.units)
    e=session(s,Constant([0,0]))
    result=e.predict(a.error_features(event(c,0),s))
    assert result['status']=='failed' and 'chart' in result['reason']


def test_capture_rejects_future_features_late_availability_and_metadata_features():
    a=api();s=spec()
    kwargs=dict(run_id='a',anchor_time=1.,issued_at=11.,values={'e0':1,'e1':2},
                source_times={'e0':1.,'e1':1.},available_at={'e0':11.,'e1':11.})
    for key,change in [('source_times',{'e0':1.1,'e1':1.}),('available_at',{'e0':11.1,'e1':11.})]:
        with pytest.raises(ValueError):s.capture(**(kwargs|{key:change}))
    for forbidden in ['run_id','experiment_id','seed','source_time','target_dynamics']:
        with pytest.raises(ValueError):a.ModelSpec(s.contract,(forbidden,),('1',))


def test_run_reset_clears_pending_online_state_not_offline_parameters():
    a=api();s=spec();learner=Learner(2);offline=Constant([1,2]);e=session(s,offline,learner)
    e.predict(a.error_features(event(s.contract,0),s))
    e.start_run('b')
    assert not e.pending and learner.resets==2 and offline.calls==1
    assert e.observe(event(s.contract,.26,run='a'))[0]['status']=='rejected'
    assert e.predict(a.error_features(event(s.contract,0,run='b'),s))['status']=='predicted'
    assert offline.calls==2


def test_delivery_clock_regression_and_observation_before_issue_are_rejected():
    a=api();s=spec();e=session(s,Constant([0,0]))
    e.predict(a.error_features(event(s.contract,0,received=10.),s))
    assert e.observe(event(s.contract,.25,received=9.))[0]['status']=='rejected'
    assert len(e.pending)==1


def test_model_exception_quarantines_and_baseline_command_is_unchanged():
    a=api();s=spec()
    class Broken:
        def predict(self,X):raise RuntimeError('model exploded')
    e=session(s,Broken());command=np.array([.2,-.3,1.])
    unchanged,result=a.shadow_step(command,e,event(s.contract,0))
    assert np.array_equal(command,unchanged)
    assert result['prediction']['status']=='failed' and 'model exploded' in result['prediction']['reason']
    assert e.faulted


def test_disabled_is_default_and_never_calls_learning_models():
    a=api();s=spec();offline=Constant([1,2]);learner=Learner(2)
    e=a.TrackingErrorSession(s,predictor=a.BoundModel(offline,s),adaptation=a.BoundModel(learner,s),
                           match_tolerance_s=.05,pending_ttl_s=10,max_pending=4)
    e.start_run('a')
    command=np.array([.1,.2])
    result=a.shadow_step(command,e,event(s.contract,0))
    assert np.array_equal(result[0],command)
    assert result[1]['prediction']['status']=='disabled'
    assert offline.calls==0 and learner.calls==0 and learner.resets==0 and not e.pending


def test_mutating_online_failure_is_explicit_and_requires_reset():
    a=api();s=spec()
    class Broken(Learner):
        def update(self,X,y):self.output[:]=99;raise RuntimeError('partial update')
    learner=Broken(2);e=session(s,None,learner)
    e.predict(a.error_features(event(s.contract,0),s))
    result=e.observe(event(s.contract,.25))
    assert result[0]['status']=='failed' and e.faulted and not e.pending
    assert e.predict(a.error_features(event(s.contract,.3),s))['status']=='failed'
    e.start_run('a');assert not e.faulted and not learner.output.any()


def test_generic_feature_and_error_dimensions_with_known_angular_chart():
    a=api();c=contract(4,units=('m','rad','rad','m'),chart='chart-A')
    s=a.ModelSpec(c,('error_a','error_b','error_c'),('m/s','1','rad/s'))
    e=session(s,Constant([1,2,3,4]))
    snap=s.capture(run_id='a',anchor_time=0.,issued_at=10.,values=dict(error_a=1,error_b=2,error_c=3),
        source_times=dict(error_a=-.1,error_b=0.,error_c=0.),available_at=dict(error_a=9.,error_b=10.,error_c=10.))
    assert e.predict(snap)['forecast'].fused.shape==(1,4)


def test_offline_feature_projection_and_runtime_projection_share_semantics(tracking_run):
    a=api();run=tracking_run
    c=a.contract_from_run(run,horizon_s=.2,components=('radial_error_m',))
    s=a.ModelSpec(c,c.components,c.units)
    errors=run.tracking_errors()
    frame=a.offline_error_features(run,s)
    obs=a.ErrorObservation(run.metadata['run_id'],c,errors.source_time.iloc[0],errors.arrival_monotonic.iloc[0],
                           [errors.radial_error_m.iloc[0]])
    snap=a.error_features(obs,s)
    assert np.array_equal(frame.iloc[[0]].to_numpy(),snap.X)
    assert frame.attrs['runtime_parity_verified'] is False


# Public fixture reuse; test math remains outside production code.
from ml_workspace.test.test_tracking import tracking_run
from ml_workspace.test.test_datasets import dataset


def test_residual_is_relative_to_offline_not_to_already_fused_prediction():
    a=api();s=spec();learner=Learner(2);e=session(s,Constant([1,2]),learner)
    learner.output[:]=[2,3]
    forecast=e.predict(a.error_features(event(s.contract,0),s))['forecast']
    assert forecast.fused.tolist()==[[3,5]]
    update=e.observe(event(s.contract,.25,[5,7]))[0]
    assert update['residual'].tolist()==[[4,5]]


def test_calls_without_run_start_report_failure_instead_of_crashing():
    a=api();s=spec()
    e=a.TrackingErrorSession(s,predictor=a.BoundModel(Constant([1,2]),s),enabled=True,
        match_tolerance_s=.05,pending_ttl_s=10,max_pending=2)
    assert e.predict(a.error_features(event(s.contract,0),s))['status']=='failed'
    assert e.observe(event(s.contract,.25))[0]['status']=='rejected'


def test_nonfinite_residual_failure_never_escapes_shadow_boundary():
    a=api();s=spec();e=session(s,Constant([-1e308,-1e308]),Learner(2))
    e.predict(a.error_features(event(s.contract,0),s))
    command=np.array([.1,.2])
    copied,result=a.shadow_step(command,e,event(s.contract,.25,[1e308,1e308]))
    assert np.array_equal(copied,command)
    assert result['updates'][0]['status']=='failed' and e.faulted


def test_offline_projection_rejects_other_task_reference_configuration(tracking_run):
    a=api();run=tracking_run
    c=a.contract_from_run(run,horizon_s=.25,components=('radial_error_m',))
    s=a.ModelSpec(c,c.components,c.units)
    root=run.path
    config=json.loads((root/'artifacts/config.json').read_text())
    config['system']['strategy']['tracking']['lookahead_time']=.5
    (root/'artifacts/config.json').write_text(json.dumps(config))
    from ml_workspace.scripts.datasets import load_run
    with pytest.raises(ValueError,match='contract'):
        a.offline_error_features(load_run(root),s)


def test_models_and_session_import_without_any_robot_or_ros_packages():
    repo=Path(__file__).resolve().parents[2]
    code='''
import sys
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
 def find_spec(self, fullname,path=None,target=None):
  if ((fullname.startswith(('robot_','rclpy','rosbag'))
       and fullname not in ('robot_control','robot_control.learning'))
      or fullname.startswith(('geometry_msgs','nav_msgs','sensor_msgs','std_msgs','tf2_ros','launch'))):
   raise AssertionError('unexpected runtime dependency '+fullname)
sys.meta_path.insert(0,Block())
from ml_workspace.scripts.tracking_prediction import ErrorContract,ModelSpec,TrackingErrorSession
from ml_workspace.scripts.linear_baseline import FrozenLinear
from adaptive_tracking_fixtures.mean_residual import MeanResidual
c=ErrorContract('scalar',('e',),('m',),'synthetic signed','test',.1)
s=ModelSpec(c,('e',),('m',))
assert TrackingErrorSession(s,match_tolerance_s=.05,pending_ttl_s=1,max_pending=2).enabled is False
'''
    result=subprocess.run([sys.executable,'-I','-c','import sys;sys.path.insert(0,'+repr(str(repo))+');sys.path.insert(0,'+repr(str(repo/'src/robot_control'))+')\n'+code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_example_online_algorithm_reset_and_single_step_delayed_learning():
    from adaptive_tracking_fixtures.mean_residual import MeanResidual
    a=api();s=spec();learner=MeanResidual(2);e=session(s,Constant([1,2]),learner)
    e.predict(a.error_features(event(s.contract,0),s))
    e.observe(event(s.contract,.25,[5,7]))
    assert learner.mean.tolist()==[4,5] and learner.count==1
    e.start_run('b');assert learner.count==0 and not learner.mean.any()


def test_same_frozen_model_reused_across_independent_runs_with_no_identifier_features():
    from ml_workspace.scripts.linear_baseline import FrozenLinear
    a=api();s=spec();model=FrozenLinear(np.eye(2),np.zeros(2));e=session(s,model)
    first=e.predict(a.error_features(event(s.contract,0,[3,4]),s))['forecast'].fused.copy()
    e.start_run('new-unseen-dynamics')
    second=e.predict(a.error_features(event(s.contract,0,[3,4],run='new-unseen-dynamics'),s))['forecast'].fused
    assert np.array_equal(first,second)


def test_genuine_control_pipeline_command_unchanged_in_disabled_and_shadow_modes():
    from test_control_execution_pipeline import make_pipeline,robot_state,prediction
    a=api();baseline=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,dt=.1)
    c=a.ErrorContract('cartesian',('position_x_error_m',),('m',),'selected desired-minus-current','odom',.25)
    s=a.ModelSpec(c,c.components,c.units)
    for enabled in [False,True]:
        e=session(s,Constant([1000.]),enabled=enabled)
        current=make_pipeline().compute(robot_state.__wrapped__(),prediction.__wrapped__(),10.,dt=.1)
        obs=event(c,10.,current.diagnostics.controller['task_error'],received=100.)
        command,result=a.shadow_step(current.safe_output.command,e,obs)
        assert np.array_equal(command,baseline.safe_output.command)
        assert np.array_equal(current.raw_output.command,baseline.raw_output.command)
        assert result['prediction']['status']==('predicted' if enabled else 'disabled')


def test_replay_uses_existing_export_and_shared_projection_without_commands_changing(tracking_run):
    a=api();c=a.contract_from_run(tracking_run,horizon_s=.2,components=('radial_error_m',))
    s=a.ModelSpec(c,c.components,c.units)
    learner=Learner(1)
    e=a.TrackingErrorSession(s,predictor=a.BoundModel(Constant([0.]),s),adaptation=a.BoundModel(learner,s),
        enabled=True,match_tolerance_s=.05,pending_ttl_s=10,max_pending=5)
    rows=list(a.replay_errors(tracking_run,e))
    assert [r['source_time'] for r in rows]==[.1,.3]
    assert all(r['baseline_unchanged'] for r in rows)
    assert e.stats['updated']==1
    assert learner.updates[0][1].tolist()==[[-.7]]


def test_source_float_roundoff_does_not_miss_exact_horizon_boundary():
    a=api();c=contract(horizon=.2);s=a.ModelSpec(c,c.components,c.units);e=session(s,None,Learner(2))
    e.predict(a.error_features(event(c,.1),s))
    result=e.observe(event(c,.3,[3,4]))
    assert len(result)==1 and result[0]['status']=='updated'


def test_forecast_target_epoch_must_be_finite_and_strictly_resolvable():
    a=api();c=contract(horizon=1e308);s=a.ModelSpec(c,c.components,c.units);e=session(s,Constant([0,0]))
    result=e.predict(a.error_features(event(c,1e308,received=10.),s))
    assert result['status']=='failed' and result['forecast'] is None
