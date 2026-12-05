"""Analytical policy and owner-solver checks, independent of model internals."""
from copy import deepcopy
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from robot_control.learning import context_contract, ModelSpec, Forecast
from robot_control.interfaces.control_data import ControlInput, RobotState, TrackingReference
from robot_models.interfaces.model_data import ModelData
from robot_models.constraints.velocity_limits import VelocityLimits
from robot_control.safety.safe_control_pipeline import SafeControlPipeline
from robot_control.tracking.velocity_task import DistancePointingTask
from test_weighted_controller import controller


def policy(**changes):
    assert importlib.util.find_spec('robot_control.compensation'), 'compensation policy is not implemented'
    parameters = dict(components=['range', 'angle_a', 'angle_b'], gains=[2., 2., 2.],
                      rate_limits=[.15, .3, .1], rate_units=['m/s', 'rad/s', 'rad/s'])
    parameters.update(changes)
    return importlib.import_module('robot_control.compensation').ForecastIncrementCompensation(**parameters)


def event(future=(1.5, .3, -.3)):
    context = dict(schema_version=2, available=True, stage='after_baseline_before_safety',
        evaluation_time=10., inference_time=10., prediction_sampling='linear', lookahead_s=0.,
        frame_id='odom', features=dict(range=1., angle_a=.2, angle_b=-.1),
        task=dict(task_id='distance_pointing', components=['range', 'angle_a', 'angle_b'],
                  units=['m', 'rad', 'rad'], sign='owner-defined',
                  chart={'definition':{'representation':'fixture tangent'}, 'valid':True}))
    contract = context_contract(context, horizon_s=.25)
    spec = ModelSpec(contract, contract.components, contract.units)
    snapshot = spec.capture(run_id='fixture', anchor_time=10., issued_at=5.,
        values=context['features'], source_times={n:10. for n in contract.components},
        available_at={n:5. for n in contract.components})
    forecast = Forecast(1, snapshot, 10.25, np.array([future]), np.zeros((1,3)), np.array([future]))
    return context, forecast


def test_signed_increment_and_mixed_unit_bounds():
    context, forecast = event()
    result = policy().evaluate(context, forecast, 10.01)
    np.testing.assert_allclose(result['requested_task_rate'], [-1., -.2, .4], atol=1e-15)
    np.testing.assert_allclose(result['bounded_task_rate'], [-.15, -.2, .1], atol=1e-15)


@pytest.mark.parametrize('dimension',[1,2,3])
def test_policy_preserves_owner_task_dimension(dimension):
    context,_=event()
    context['task']['task_id']='analytical_fixture'
    names=context['task']['components']=context['task']['components'][:dimension]
    units=context['task']['units']=context['task']['units'][:dimension]
    contract=context_contract(context,horizon_s=.25)
    spec=ModelSpec(contract,tuple(names),tuple(units))
    snapshot=spec.capture(run_id='fixture',anchor_time=10.,issued_at=5.,
        values={n:context['features'][n] for n in names},source_times={n:10. for n in names},
        available_at={n:5. for n in names})
    future=np.array([[1.5,.3,-.3][:dimension]])
    forecast=Forecast(1,snapshot,10.25,future,np.zeros((1,dimension)),future)
    result=policy(components=names,gains=[1.]*dimension,rate_limits=[1.]*dimension,
        rate_units=['m/s','rad/s','rad/s'][:dimension]).evaluate(context,forecast,10.)
    np.testing.assert_allclose(result['bounded_task_rate'],[-.5,-.1,.2][:dimension],atol=1e-15)


@pytest.mark.parametrize('kind', ['zero-increment', 'zero-gain'])
def test_zero_correction_is_exact(kind):
    context, forecast = event((1., .2, -.1) if kind=='zero-increment' else (1.5, .3, -.3))
    instance = policy(gains=[0.,0.,0.]) if kind=='zero-gain' else policy()
    np.testing.assert_array_equal(instance.evaluate(context, forecast, 10.)['bounded_task_rate'], np.zeros(3))


@pytest.mark.parametrize('components,gains,limits,units,expected', [
    (['angle_b', 'range'], [1.,1.], [.1,.2], ['rad/s','m/s'], [-.2,0.,.1]),
    (['angle_a'], [1.], [.2], ['rad/s'], [0.,-.1,0.]),
])
def test_component_embedding_is_named_and_order_independent(components,gains,limits,units,expected):
    context, forecast = event()
    result = policy(components=components,gains=gains,rate_limits=limits,rate_units=units).evaluate(context,forecast,10.)
    np.testing.assert_allclose(result['bounded_task_rate'], expected, atol=1e-15)


@pytest.mark.parametrize('fault', ['frame', 'chart', 'components', 'expired', 'different-event', 'nonfinite'])
def test_invalid_or_stale_contract_is_rejected(fault):
    context, forecast = event()
    now = 10.
    if fault=='frame':context['frame_id']='world'
    elif fault=='chart':context['task']['chart']['valid']=False
    elif fault=='components':context['task']['components'][0]='another'
    elif fault=='expired':now=10.25
    elif fault=='different-event':context['inference_time']=10.01
    else:context['features']['range']=float('nan')
    with pytest.raises(ValueError):policy().evaluate(context,forecast,now)


@pytest.mark.parametrize('change', [dict(gains=[-1.,2.,2.]), dict(gains=[True,2.,2.]),
    dict(rate_limits=[float('inf'),1.,1.]), dict(rate_limits=[0.,1.,1.]),
    dict(components=['range','range','angle_b']), dict(rate_units=['m','rad/s','rad/s']),
    dict(gains=[1.]), dict(components=[]), dict(gains=[float('nan'),2.,2.])])
def test_malformed_policy_parameters_fail(change):
    with pytest.raises((ValueError,TypeError)):policy(**change)


@pytest.mark.parametrize('axis', ['translation','rotation'])
def test_shared_wls_mapping_has_known_correct_direction_and_no_diagnostic_mutation(axis):
    safety = SafeControlPipeline(VelocityLimits(np.array([-3.]),np.array([3.])))
    task = DistancePointingTask(radius=1.,forward_axis_local=[1.,0.,0.],tangent_axis_local=[0.,1.,0.])
    instance = controller([1.],safety=safety,task=task,gains=[1.,1.,1.],
        task_weights=[1.,1.,1.],task_scales=[1.,1.,1.])
    # Physical translation toward a target on +X: de_range/du=-1.
    # Positive yaw toward a target at +0.2 rad: de_pointing_a/du=-1.
    spatial = np.zeros((6,1)); spatial[0 if axis=='translation' else 5,0]=1.
    target=np.array([2.,0.,0.]) if axis=='translation' else np.array([np.cos(.2),np.sin(.2),0.])
    data=ModelData(np.eye(4),np.zeros(6),np.eye(4),np.zeros(6),spatial)
    inputs=ControlInput(RobotState(np.zeros(1),np.zeros(1),10.,'odom'),TrackingReference(target),
        target_state=np.r_[target,[0.,0.,0.]],dt=.05)
    model=SimpleNamespace(generalized_velocity_dimension=1)
    ordinary=instance.compute(inputs,model,data)
    before=deepcopy(instance.last_diagnostics)
    assert hasattr(instance,'compute_with_task_rate'), 'shared task-rate solve is not implemented'
    rate=np.array([-.4,0.,0.]) if axis=='translation' else np.array([0.,-.1,0.])
    changed=instance.compute_with_task_rate(inputs,model,data,rate)
    # Velocity scale 3 means regularization coefficient is damping/3.
    expected=(1.4 if axis=='translation' else .3)/(1.+(.1/3.)**2)
    np.testing.assert_allclose(changed.command,[expected],atol=1e-10)
    assert changed.command[0]>ordinary.command[0]>0.
    for name,value in before.items():np.testing.assert_array_equal(instance.last_diagnostics[name],value)
    np.testing.assert_array_equal(instance.compute_with_task_rate(inputs,model,data,np.zeros(3)).command,ordinary.command)


@pytest.fixture
def deployed():
    from robot_control.configuration import load_control_parameters
    from robot_control.factory.project_configuration import configured_control
    from robot_control.factory.project_components import create_project_registries, robot_configuration_from_description
    from robot_control.factory.control_factory import ControlFactory
    from robot_description.model_parameters import default_robot_description_path
    from robot_configuration.yaml_loader import load_yaml
    from robot_control.interfaces.control_data import PredictedTargetTrajectory
    parameters=load_control_parameters(group='parameters')['control_node']['ros__parameters']
    description=load_yaml(default_robot_description_path())
    robot=robot_configuration_from_description(description)
    parameters.update(base_model_type=robot['base']['type'],manipulator_model_type=robot['manipulator']['type'])
    parameters.update(kinematics_adapter_type='planar',controller_type='weighted_least_squares',
                      reference_geometry_type='sphere',reference_policy_type='radial')
    strategy=load_control_parameters(group='distance_pointing')
    strategy['controller']['type']='weighted_least_squares'
    config= configured_control(parameters,description,strategy)
    factory=ControlFactory(create_project_registries())
    state=RobotState(np.zeros(7),np.zeros(6),10.,'odom')
    prediction=PredictedTargetTrajectory(np.tile([4.,0.,1.,0.,0.,0.],(2,1)),np.array([10.1,11.]),'odom')
    baseline=factory.build(config).compute(state,prediction,10.,dt=.05,capture_context=True)
    return factory,config,state,prediction,baseline


def active_configuration(tmp_path, deployed, mode='offline', *, enabled=True):
    from robot_control.residual_models import register_model
    factory,config,state,prediction,baseline=deployed
    config=deepcopy(config)
    contract=context_contract(baseline.inference_context,horizon_s=.25,components=['radial_error_m'])
    model_spec=ModelSpec(contract,contract.components,contract.units)
    source=tmp_path/'model.npz'
    np.savez(source,weights=[[0.]],bias=[baseline.inference_context['features']['radial_error_m']+.2])
    models={}
    for role in ('offline','online'):
        models[role]=(register_model(tmp_path/'models',identifier=role,version='1',role=role,
            implementation='frozen_linear_fixture' if role=='offline' else 'mean_residual_fixture',
            spec=model_spec,files={'model.npz':source} if role=='offline' else {},
            parameters={'file':'model.npz'} if role=='offline' else {},
            provenance={'kind':'integration_fixture'}) if mode in (role,'hybrid') else None)
    config['residual_learning']=dict(enabled=True,shadow=True,**models,
        match_tolerance_s=.02,pending_ttl_s=10.,max_pending=32)
    config['residual_compensation']=dict(enabled=enabled)
    if enabled:
        config['residual_compensation']['strategy']=dict(type='forecast_increment',parameters=dict(
            components=['radial_error_m'],gains=[.5],rate_limits=[.05],rate_units=['m/s']))
    return factory.build(config),config


@pytest.mark.parametrize('mode',['offline','online','hybrid'])
def test_active_factory_single_learning_event_safety_and_history(tmp_path,deployed,mode):
    from dataclasses import replace
    from robot_control.learning import shadow_record
    pipeline,config=active_configuration(tmp_path,deployed,mode)
    factory,_,state,prediction,baseline=deployed
    observer=pipeline._controller.shadow_observer
    first=pipeline.compute(state,prediction,10.,dt=.05,clock_session='session',context_sequence=1)
    report=first.inference_context.get('compensation_report')
    assert report is not None, 'active compensation was not invoked'
    assert report['status']=='applied'
    np.testing.assert_array_equal(report['baseline_command'],baseline.raw_output.command)
    assert not np.array_equal(first.raw_output.command,baseline.raw_output.command)
    assert abs(report['bounded_task_rate'][0])<=.05
    assert np.all(first.safe_output.command>=pipeline._controller._safety.velocity_limits.lower)
    assert np.all(first.safe_output.command<=pipeline._controller._safety.velocity_limits.upper)
    assert observer.session.stats['issued']==1
    second=pipeline.compute(replace(state,timestamp=10.25),replace(prediction,timestamps=np.array([10.35,11.25])),
        10.25,dt=.05,clock_session='session',context_sequence=2)
    assert observer.session.stats['issued']==2
    if observer.session.adaptation is not None:assert observer.session.adaptation.model.count==1
    previous=second.inference_context
    named=[(name,value) for name,value in previous['features'].items() if name.startswith('previous_raw_command:')]
    assert len(named)==len(first.raw_output.command)
    np.testing.assert_array_equal([v for _,v in named],first.raw_output.command)
    # Recording retains ordinary learning evidence unchanged and is JSON-safe.
    import json
    json.dumps(previous|{'shadow_report':shadow_record(second.shadow_report)},allow_nan=False)
    assert report['configuration']==config['residual_compensation']
    # Fresh registered replay consumes the recorded active-policy history,
    # including actual previous computed commands, without re-running control.
    from robot_control.residual_models import build_shadow
    replay=build_shadow(config['residual_learning'],run_id=observer.session.run_id)
    for actual in (first,second):
        event=replay(actual.inference_context)
        recorded=shadow_record(actual.shadow_report); repeated=shadow_record(event)
        for key in ('forecast','updates','continuity','status','reason'):
            assert repeated.get(key)==recorded.get(key)
        f=event['prediction']['forecast']
        r=actual.inference_context['compensation_report']
        proposal=pipeline._controller.compensation_strategy.evaluate(actual.inference_context,f,r['used_at'])
        np.testing.assert_array_equal(proposal['bounded_task_rate'],r['bounded_task_rate'])


def test_default_and_shadow_commands_remain_identical(tmp_path,deployed):
    pipeline,_=active_configuration(tmp_path,deployed,enabled=False)
    _,_,state,prediction,baseline=deployed
    shadow=pipeline.compute(state,prediction,10.,dt=.05)
    np.testing.assert_array_equal(shadow.raw_output.command,baseline.raw_output.command)
    np.testing.assert_array_equal(shadow.safe_output.command,baseline.safe_output.command)
    assert shadow.inference_context.get('compensation_report') is None


@pytest.mark.parametrize('failure',['model','missing-feature','policy','solver','stale','expires-during-solve'])
def test_failed_compensation_returns_baseline_through_safety(tmp_path,deployed,monkeypatch,failure):
    pipeline,_=active_configuration(tmp_path,deployed)
    _,_,state,prediction,baseline=deployed
    def fail(*args,**kwargs):raise ValueError('deliberate fixture failure')
    safe=pipeline._controller
    if failure=='model':monkeypatch.setattr(type(safe.shadow_observer.session.predictor.model),'predict',fail)
    elif failure=='missing-feature':
        original=safe._tracking.inference_context
        def unavailable(*args,**kwargs):
            context=original(*args,**kwargs);context['features'].pop('radial_error_m')
            return context
        monkeypatch.setattr(safe._tracking,'inference_context',unavailable)
    elif failure=='policy':
        assert hasattr(safe,'compensation_strategy'), 'compensation policy not wired'
        monkeypatch.setattr(safe.compensation_strategy,'evaluate',fail)
    elif failure=='solver':
        assert hasattr(safe._tracking,'compute_with_task_rate'), 'compensation solver not wired'
        monkeypatch.setattr(safe._tracking,'compute_with_task_rate',fail)
    clock=iter([10.,10.,10.3] if failure=='expires-during-solve' else [10.,10.3])
    result=pipeline.compute(state,prediction,10.,dt=.05,
        inference_clock=(lambda:next(clock)) if failure in ('stale','expires-during-solve') else None)
    np.testing.assert_array_equal(result.raw_output.command,baseline.raw_output.command)
    np.testing.assert_array_equal(result.safe_output.command,baseline.safe_output.command)
    report=result.inference_context.get('compensation_report')
    assert report and report['status']=='fallback'
    assert report['reason']


def test_zero_gain_skips_second_solve_and_final_safety_still_clamps_bad_mapper(tmp_path,deployed,monkeypatch):
    from robot_control.interfaces.control_data import ControlOutput, ControlMode
    pipeline,config=active_configuration(tmp_path,deployed)
    config['residual_compensation']['strategy']['parameters']['gains']=[0.]
    zero=deployed[0].build(config)
    _,_,state,prediction,baseline=deployed
    def forbidden(*args):raise AssertionError('zero correction must not solve twice')
    monkeypatch.setattr(zero._controller._tracking,'compute_with_task_rate',forbidden)
    result=zero.compute(state,prediction,10.,dt=.05)
    assert result.inference_context['compensation_report']['status']=='zero_correction'
    np.testing.assert_array_equal(result.raw_output.command,baseline.raw_output.command)
    # Simulate an erroneous finite mapper output; the real final safety is authoritative.
    monkeypatch.setattr(pipeline._controller._tracking,'compute_with_task_rate',
        lambda rate:ControlOutput(np.full(6,100.),ControlMode.VELOCITY))
    result=pipeline.compute(state,prediction,10.,dt=.05)
    np.testing.assert_array_equal(result.safe_output.command,pipeline._controller._safety.velocity_limits.upper)
    assert result.inference_context['compensation_report']['safety_intervened']


def test_final_safety_rejection_records_one_learning_event_and_barrier(tmp_path,deployed,monkeypatch):
    pipeline,_=active_configuration(tmp_path,deployed,mode='hybrid')
    def reject(**kwargs):raise ValueError('final safety rejected fixture')
    monkeypatch.setattr(pipeline._controller._safety,'apply',reject)
    with pytest.raises(ValueError) as failure:
        pipeline.compute(deployed[2],deployed[3],10.,dt=.05)
    error=failure.value
    assert error.inference_context['compensation_report']['safety_status']=='rejected'
    assert error.shadow_report['prediction']['forecast'].ticket==1
    assert error.shadow_report['post_inference_barrier']['discarded']==1
    assert pipeline._controller.shadow_observer.session.stats['issued']==1


@pytest.mark.parametrize('fault',['no-learning','jacobian','cartesian','component','units','missing-strategy'])
def test_contradictory_or_unsupported_deployment_fails_preflight(tmp_path,deployed,fault):
    _,config=active_configuration(tmp_path,deployed)
    factory=deployed[0]
    if fault=='no-learning':config['residual_learning']={'enabled':False}
    elif fault=='jacobian':
        config['controller']={'type':'jacobian','task_selection':[[1,0,0,0,0,0]],'parameters':{'gains':[[1.]],'damping':.1}}
    elif fault=='cartesian':
        config['controller']['task']={'type':'cartesian','parameters':{'selection_matrix':np.eye(6)[:3].tolist()}}
    elif fault=='component':config['residual_compensation']['strategy']['parameters']['components']=['not_forecast']
    elif fault=='units':config['residual_compensation']['strategy']['parameters']['rate_units']=['rad/s']
    else:config['residual_compensation'].pop('strategy')
    with pytest.raises((ValueError,KeyError)):factory.build(config)
