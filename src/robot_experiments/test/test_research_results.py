"""Read-only recorded residual supervision and physical tracking-point evidence."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from robot_control.learning import (BoundModel, ErrorObservation, ModelSpec,
                                    TrackingErrorSession, context_contract, shadow_record)


class Constant:
    def __init__(self, values): self.values = values
    def predict(self, X): return np.tile(self.values, (len(X), 1))
    def reset(self): pass
    def update(self, X, y): pass


def ledger(mode='hybrid', units=('m',), label=None, fail_update=False):
    class FailingUpdate(Constant):
        def update(self, X, y):raise RuntimeError('isolated training failure')
    online_class=FailingUpdate if fail_update else Constant
    names = tuple('error_'+str(i) for i in range(len(units)))
    def context(t, sequence):
        return dict(schema_version=2, available=True, evaluation_time=t, inference_time=t,
            inference_monotonic=100+t, clock_session='clock', context_sequence=sequence,
            stage='after_baseline_before_safety', prediction_sampling='linear', lookahead_s=0.,
            frame_id='world', task=dict(task_id='fixture', components=list(names), units=list(units),
                                      chart={'definition': {'representation':'fixed-test-chart'}}))
    contract = context_contract(context(0., 1), horizon_s=.25)
    spec = ModelSpec(contract, ('input',), ('m',))
    session = TrackingErrorSession(spec, predictor=BoundModel(Constant([2.]*len(units)), spec)
        if mode in ('offline','hybrid') else None,
        adaptation=BoundModel(online_class([3.]*len(units)), spec) if mode in ('online','hybrid') else None,
        enabled=True, match_tolerance_s=.05, pending_ttl_s=10., max_pending=128)
    session.start_run('run')
    records=[]
    for sequence,t in enumerate((0.,.25),1):
        c=context(t,sequence)
        updates=session.observe(ErrorObservation('run',contract,t,100+t,
                                                 np.array(label or [6.]*len(units))))
        snap=spec.capture(run_id='run',anchor_time=t,issued_at=100+t,
                          values={'input':1.},source_times={'input':t},available_at={'input':100+t})
        report=shadow_record(dict(updates=updates,prediction=session.predict(snap),run_id='run',
                                  clock_session='clock',context_sequence=sequence))
        c['shadow_report']=report
        records.append(dict(source_time=t,data={'inference_context_json':json.dumps(c)}))
    learning=dict(enabled=True,shadow=True,offline={'id':'offline'} if mode in ('offline','hybrid') else None,
        online={'id':'online'} if mode in ('online','hybrid') else None,
        match_tolerance_s=.05,pending_ttl_s=10.,max_pending=128)
    return records,learning


@pytest.mark.parametrize('mode,rmse', [('offline',4.),('online',3.),('hybrid',1.)])
def test_prediction_uses_recorded_final_forecast_and_actual_ticket_supervision(mode, rmse):
    from robot_experiments.research_results import residual_prediction_metrics
    records,learning=ledger(mode)
    before=deepcopy(records)
    result=residual_prediction_metrics(records,learning,(0.,1.),'run')
    assert result['available']
    assert result['components'][0]['rmse']==rmse
    assert result['components'][0]['unit']=='m'
    assert result['coverage']['issued']==2 and result['coverage']['matched']==1
    assert result['coverage']['unmatched']==1
    assert records==before


def test_prediction_keeps_components_units_and_missingness_separate():
    from robot_experiments.research_results import residual_prediction_metrics
    records,learning=ledger('hybrid',('m','rad'),label=[6.,8.])
    result=residual_prediction_metrics(records,learning,(0.,1.),'run')
    assert [m['rmse'] for m in result['components']]==[1.,3.]
    assert [m['unit'] for m in result['components']]==['m','rad']
    assert 'rmse' not in result  # no dimensionally invalid combined scalar
    assert not residual_prediction_metrics(records,{'enabled':False},(0.,1.),'run')['available']
    assert not residual_prediction_metrics([],learning,(0.,1.),'run')['available']


@pytest.mark.parametrize('fault', ['unknown_ticket','contract','early_label','outside_window','duplicate'])
def test_prediction_does_not_invent_or_reassociate_labels(fault):
    from robot_experiments.research_results import residual_prediction_metrics
    records,learning=ledger()
    c=json.loads(records[1]['data']['inference_context_json'])
    if fault=='unknown_ticket': c['shadow_report']['updates'][0]['ticket']=99
    if fault=='contract': c['task']['units']=['rad']
    if fault=='early_label': c['shadow_report']['updates'][0]['label_time']=.2
    if fault=='duplicate': c['shadow_report']['updates']*=2
    records[1]['data']['inference_context_json']=json.dumps(c)
    result=residual_prediction_metrics(records,learning,(.1,1.) if fault=='outside_window' else (0.,1.),'run')
    if fault=='duplicate':
        assert result['coverage']['matched']==1 and result['coverage']['rejected']>=1
    else:
        assert not result['available']
        assert result['reason']


def physical_context():
    import yaml
    description=yaml.safe_load((Path(__file__).parents[2]/'robot_description/config/robots/mobile_manipulator.yaml').read_text())
    names=[key+'_joint' for key in description['robot']['manipulator']['joints']]
    from robot_control.configuration import load_control_parameters
    control=load_control_parameters(group='parameters')['control_node']['ros__parameters']
    strategy=load_control_parameters(group='distance_pointing')
    strategy['controller']['type']='weighted_least_squares'
    control.update(base_model_type='differential_drive',manipulator_model_type='serial_arm',
        controller_type='weighted_least_squares',kinematics_adapter_type='whole_body',
        reference_geometry_type='sphere',reference_policy_type='radial',
        strategy_configuration=json.dumps(strategy))
    return dict(description=description,joint_names=names,world_frame='world',
        robot={'ground_truth_odometry':{'child_frame_id':'base_link'}},
        control=control)


def test_actual_uses_physical_base_named_joints_and_authoritative_mount():
    from robot_experiments.research_results import physical_tracking_trajectory
    from robot_bringup.factory.model_factory import create_robot_model
    from robot_description.model_parameters import robot_model_parameters_from_description
    from robot_models.whole_body.kinematics import WholeBodyKinematics
    c=physical_context();names=c['joint_names']
    base=[dict(source_time=1.,frame_id='world',units={'position':'m','source_time':'s'},data=dict(position=[2.,3.,.4],orientation=[0.,0.,np.sqrt(.5),np.sqrt(.5)],child_frame_id='base_link'))]
    joints=[dict(source_time=.99,units={'joint_position':'rad','source_time':'s'}, data=dict(names=list(reversed(names)),position=[.4,.3,.2,.1]))]
    result=physical_tracking_trajectory(base,joints,c,.08)
    transform=np.eye(4);transform[:3,3]=[2.,3.,.4]
    transform[:3,:3]=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
    expected=WholeBodyKinematics.compute(create_robot_model(robot_model_parameters_from_description(c['description'])),
                                          transform,np.array([.1,.2,.3,.4]))
    expected=expected[:3,3]+c['control']['tracking_radius']*(expected[:3,:3]@np.array(c['control']['tracking_forward_axis']))
    assert result['coverage']['valid_count']==1
    row=result['records'][0]
    np.testing.assert_allclose(row['data']['position'],expected)
    assert row['frame_id']=='world' and row['source_time']==1.
    assert row['provenance']['joint_source_time']==.99
    assert row['data']['position']!=base[0]['data']['position']


@pytest.mark.parametrize('fault',['missing','future','stale','frame','names','clock_reset','units','child'])
def test_actual_refuses_unestablished_physical_evidence(fault):
    from robot_experiments.research_results import physical_tracking_trajectory
    c=physical_context()
    base=[dict(source_time=1.,frame_id='world',units={'position':'m','source_time':'s'},data=dict(position=[0.,0.,.25],orientation=[0.,0.,0.,1.],child_frame_id='base_link'))]
    joint=[dict(source_time=1.,units={'joint_position':'rad','source_time':'s'},data=dict(names=c['joint_names'],position=[0.]*len(c['joint_names'])))]
    if fault=='missing': joint=[]
    if fault=='future': joint[0]['source_time']=1.01
    if fault=='stale': joint[0]['source_time']=.8
    if fault=='frame': base[0]['frame_id']='odom'
    if fault=='units': base[0]['units']['position']='cm'
    if fault=='child': base[0]['data']['child_frame_id']='unrelated_link'
    if fault=='names': joint[0]['data']['names']=['unknown']*len(c['joint_names'])
    if fault=='clock_reset': base.append(dict(base[0],source_time=.5))
    result=physical_tracking_trajectory(base,joint,c,.08)
    assert result['coverage']['valid_count']==0
    assert result['coverage']['reason']


@pytest.mark.parametrize('fault', ['clock_session','malformed_context','malformed_update','forecast_shape'])
def test_corrupt_or_ambiguous_recorded_forecasts_are_unavailable(fault):
    from robot_experiments.research_results import residual_prediction_metrics
    records,learning=ledger()
    c=json.loads(records[1]['data']['inference_context_json'])
    if fault=='clock_session':c['clock_session']='other-clock'
    if fault=='malformed_context':c=[]
    if fault=='malformed_update':c['shadow_report']['updates']=[None]
    if fault=='forecast_shape':
        first=json.loads(records[0]['data']['inference_context_json'])
        first['shadow_report']['forecast']['offline']=[2.]
        records[0]['data']['inference_context_json']=json.dumps(first)
    records[1]['data']['inference_context_json']=json.dumps(c)
    result=residual_prediction_metrics(records,learning,(0.,1.),'run')
    assert not result['available'] and result['reason']


def test_public_physical_cache_is_detached_and_invalidates_changed_inputs(tmp_path):
    import uuid
    from robot_experiments.backend import ExperimentBackend
    from robot_experiments.reporting import write_json
    run=tmp_path/'study/runs/one';run.mkdir(parents=True)
    rid=str(uuid.uuid4());c=physical_context();c['readiness_max_age']=.08
    write_json(run/'status.json',dict(run_id=rid,execution_status='completed'))
    write_json(run/'metadata.json',dict(run_id=rid,window={'window_start':0.,'window_end':2.}))
    write_json(run/'resolved_configuration.json',{'context':c})
    telemetry=run/'telemetry';telemetry.mkdir()
    base=dict(source_time=1.,frame_id='world',units={'position':'m','source_time':'s'},
              data=dict(position=[0.,0.,.25],orientation=[0.,0.,0.,1.],child_frame_id='base_link'))
    joint=dict(source_time=1.,units={'joint_position':'rad','source_time':'s'},
               data=dict(names=c['joint_names'],position=[0.]*len(c['joint_names'])))
    for name,row in [('base_truth',base),('joints',joint)]:
        (telemetry/(name+'.jsonl')).write_text(json.dumps(row)+'\n')
    api=ExperimentBackend(tmp_path/'client',result_roots=[tmp_path/'study'])
    first=api.read_tracking_trajectory(rid)
    assert first['coverage']['valid_count']==1
    original=first['records'][0]['data']['position'][0]
    first['records'][0]['data']['position'][0]=999.
    assert api.read_tracking_trajectory(rid)['records'][0]['data']['position'][0]==original
    base['data']['position'][0]=2.
    (telemetry/'base_truth.jsonl').write_text(json.dumps(base)+'\n')
    assert api.read_tracking_trajectory(rid)['records'][0]['data']['position'][0]==original+2.
    assert not api.read_residual_prediction(rid)['available']
    outside=tmp_path/'outside.jsonl'
    outside.write_text(json.dumps(base)+'\n')
    (telemetry/'base_truth.jsonl').unlink()
    (telemetry/'base_truth.jsonl').symlink_to(outside)
    (telemetry/'control.jsonl').symlink_to(outside)
    for reader in (api.read_tracking_trajectory,api.read_residual_prediction):
        with pytest.raises(ValueError,match='escapes Run directory'):
            reader(rid)


def test_matched_forecast_remains_evaluable_when_online_training_fails():
    from robot_experiments.research_results import residual_prediction_metrics
    records,learning=ledger(fail_update=True)
    update=json.loads(records[1]['data']['inference_context_json'])['shadow_report']['updates'][0]
    assert update['status']=='failed' and 'label_values' in update
    result=residual_prediction_metrics(records,learning,(0.,1.),'run')
    assert result['available'] and result['components'][0]['rmse']==1.
    assert result['coverage']['matched']==1
    assert result['diagnostics']['recorded supervision failure']==1


@pytest.mark.parametrize('axis,radius', [([2.,0.,0.],1.7),([0.,0.,-3.],.6)])
def test_pointing_endpoint_matches_analytical_pose_and_perfect_tracking(monkeypatch,axis,radius):
    from robot_experiments.research_results import physical_tracking_trajectory
    from robot_models.whole_body.kinematics import WholeBodyKinematics
    from robot_models.task_space.distance_pointing import DistancePointingGeometry
    c=physical_context();c['control'].update(tracking_radius=radius,tracking_forward_axis=axis)
    # Known tracking pose, independent of real robot FK: translation + 90deg Y.
    pose=np.array([[0.,0.,1.,2.],[0.,1.,0.,-1.],[-1.,0.,0.,.5],[0.,0.,0.,1.]])
    monkeypatch.setattr(WholeBodyKinematics,'compute',lambda *args:pose)
    base=[dict(source_time=1.,frame_id='world',units={'position':'m','source_time':'s'},
        data=dict(position=[0.,0.,0.],orientation=[0.,0.,0.,1.],child_frame_id='base_link'))]
    joint=[dict(source_time=.99,units={'joint_position':'rad','source_time':'s'},
        data=dict(names=c['joint_names'],position=[0.]*len(c['joint_names'])))]
    expected=np.array([2.,-1.,.5])+radius*(np.array([0.,0.,-1.]) if axis[0] else np.array([-1.,0.,0.]))
    result=physical_tracking_trajectory(base,joint,c,.08)
    assert result['coverage']['valid_count']==1,result
    row=result['records'][0]
    np.testing.assert_allclose(row['data']['position'],expected)
    np.testing.assert_allclose(row['provenance']['tracking_origin'],pose[:3,3])
    assert row['provenance']['tracking_radius_m']==radius
    geometry=DistancePointingGeometry(radius,axis,c['control']['tracking_up_axis'])
    error,_,_=geometry.evaluate(pose,expected,np.zeros((6,1)),np.zeros(3))
    np.testing.assert_allclose(error,0.,atol=1e-12)  # perfect Distance + Pointing => Actual = Truth


@pytest.mark.parametrize('fault',['task','missing_task','radius','axis'])
def test_pointing_endpoint_requires_supported_frozen_task_geometry(fault):
    from robot_experiments.research_results import physical_tracking_trajectory
    c=physical_context()
    if fault=='task':
        s=json.loads(c['control']['strategy_configuration'])
        s['controller']['task']={'type':'cartesian','parameters':{}}
        c['control']['strategy_configuration']=json.dumps(s)
    if fault=='missing_task':c['control']['strategy_configuration']=''
    if fault=='radius':c['control']['tracking_radius']=0.
    if fault=='axis':c['control']['tracking_forward_axis']=[0.,0.,0.]
    result=physical_tracking_trajectory([],[],c,.08)
    assert result['records']==[] and not result['coverage']['complete_scan']
    assert result['coverage']['reason']
