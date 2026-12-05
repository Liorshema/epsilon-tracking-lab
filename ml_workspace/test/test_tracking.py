"""Analytical signed-error and source/Recorder-causal dataset contracts."""
import json

import numpy as np
import pandas as pd
import pytest

from ml_workspace.scripts.datasets import load_run, save_processed
from ml_workspace.test.test_datasets import dataset, observation, write_stream


def configure(root, controller='weighted_least_squares', task='distance_pointing', selection=None):
    control = {'type': controller, 'parameters': {'gains': [1.]}}
    if task is not None:
        control['task'] = {'type': task, 'parameters': {}}
    if selection is not None:
        control['task_selection'] = selection
        if task is not None:
            control['task']['parameters']['selection_matrix'] = selection
    config = {'system': {'strategy': {'controller': control, 'tracking': {'lookahead_time': .25}},
                         'runtime': {'enable_actuation': False, 'publish_commands': False}},
              'context': {'control': {'tracking_radius': 1., 'tracking_forward_axis': [1,0,0],
                                      'tracking_up_axis': [0,-1,0]}}}
    (root/'artifacts/config.json').write_text(json.dumps(config))


def control_record(t, error, *, arrival=None, valid=True, frame='odom', safe=None):
    record = observation(t, {'valid': valid, 'reason': '' if valid else 'stale input',
                            'task_error': error, 'safe_velocity': [.1,.2] if safe is None else safe,
                            'robot_state_time': t-.01, 'prediction_reference_time': t-.03}, frame)
    if arrival is not None: record['arrival_monotonic'] = arrival
    return record


@pytest.fixture
def tracking_run(dataset):
    configure(dataset)
    write_stream(dataset, 'control', [control_record(t, [t-1, t/10, -t/5])
                                     for t in [0., .1, .3, .5]])
    return load_run(dataset)


def test_signed_error_names_units_and_provenance(tracking_run):
    errors = tracking_run.tracking_errors()
    assert errors.radial_error_m.tolist() == [-1., -.9, -.7, -.5]
    assert errors.pointing_tangent_1_rad.iloc[1] == pytest.approx(.01)
    assert errors.pointing_tangent_2_rad.iloc[1] == pytest.approx(-.02)
    assert errors.frame_id.unique().tolist() == ['odom']
    assert errors.task_id.unique().tolist() == ['distance_pointing']
    contract = errors.attrs['task_contract']
    assert contract['components']['radial_error_m']['unit'] == 'm'
    assert contract['components']['pointing_tangent_1_rad']['unit'] == 'rad'
    assert contract['geometry']['forward_axis_local'] == [1,0,0]
    assert contract['geometry']['tangent_axis_local'] == [0,-1,0]
    assert contract['semantics'] == 'controller_estimate_predicted_reference'
    assert 'not ground truth' in contract['reference']
    assert errors.iloc[1].robot_state_time == pytest.approx(.09)
    assert errors.attrs['run_context']['source_provenance']['git']['head'] == 'original'


def test_extracted_values_agree_with_actual_analytical_distance_owner(dataset):
    from robot_models.task_space.distance_pointing import DistancePointingGeometry
    geometry = DistancePointingGeometry(radius=1., forward_axis_local=[1,0,0], tangent_axis_local=[0,-1,0])
    theta = .2
    targets = [[.5,0,0], [2*np.cos(theta), -2*np.sin(theta),0], [2*np.cos(theta),0,2*np.sin(theta)]]
    owner_errors = [geometry.evaluate(np.eye(4), p, np.eye(6), np.zeros(3))[0].tolist() for p in targets]
    configure(dataset)
    write_stream(dataset, 'control', [control_record(t, e) for t,e in zip([0.,.1,.3],owner_errors)])
    errors = load_run(dataset).tracking_errors()
    assert errors[['radial_error_m','pointing_tangent_1_rad','pointing_tangent_2_rad']].to_numpy() == pytest.approx(np.array([
        [-.5,0,0], [1.,theta,0], [1.,0,-theta]]))


@pytest.mark.parametrize('controller,sign', [('jacobian',1),('weighted_least_squares',-1),('mpc',-1)])
def test_cartesian_owner_signs_and_selected_dimension(dataset, controller, sign):
    from robot_control.tracking.task_space_error import TaskSpaceError
    from robot_models.spatial.rotations import rotation_z
    selection = np.eye(6)[[0,5]]
    current, desired = np.eye(4), np.eye(4)
    desired[0,3], desired[:3,:3] = .4, rotation_z(.2)
    if controller == 'jacobian':
        recorded = TaskSpaceError(selection).compute(current, desired)
    else:
        from robot_control.tracking.velocity_task import CartesianVelocityTask
        from robot_models.interfaces.model_data import ModelData
        model_data = ModelData(current, np.zeros(6), desired, np.zeros(6), np.eye(6)[:,:2])
        recorded = CartesianVelocityTask(selection).evaluate(None, model_data).error
    configure(dataset, controller=controller, task=None if controller=='jacobian' else 'cartesian', selection=selection.tolist())
    write_stream(dataset, 'control', [control_record(.1, recorded.tolist())])
    errors = load_run(dataset).tracking_errors()
    assert errors.position_x_error_m.iloc[0] == pytest.approx(sign*.4)
    assert errors.rotation_z_error_rad.iloc[0] == pytest.approx(sign*.2)
    assert len(errors.attrs['task_contract']['components']) == 2
    assert errors.attrs['task_contract']['pose_sign'] == sign
    if controller == 'mpc':
        assert 'initial horizon' in errors.attrs['task_contract']['reference']


def test_absolute_metrics_are_separate_and_not_used_as_labels(tracking_run):
    errors = tracking_run.tracking_errors()
    assert errors.radial_error_m.iloc[1] < 0
    assert tracking_run.metric_series('tracking_distance').empty
    assert 'absolute' not in errors.columns and 'ground_truth_error' not in errors.columns
    from ml_workspace.scripts.features import build_tracking_dataset
    table = build_tracking_dataset(tracking_run, horizon_s=.2, max_skew=.01, feature_streams=())
    assert table.label_radial_error_m.iloc[0] == pytest.approx(-.7)
    assert table.attrs['label_semantics'] == 'future_published_controller_estimate_predicted_reference'


def test_time_horizon_irregular_samples_and_missing_future_labels(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    table = build_tracking_dataset(tracking_run, horizon_s=.2, max_skew=.01, feature_streams=())
    assert table.source_time.tolist() == [.1,.3]
    assert table.requested_label_time.tolist() == pytest.approx([.3,.5])
    assert table.label_available.tolist() == [True,False]  # .5 is outside the scoring window
    assert table.label_time.iloc[0] == pytest.approx(.3)
    assert pd.isna(table.label_radial_error_m.iloc[1])
    assert table.label_reason.iloc[1] == 'outside observations'
    assert table.feature_radial_error_m.iloc[0] == -.9
    wider = build_tracking_dataset(tracking_run, horizon_s=.4, max_skew=.01, feature_streams=(), scored=False)
    assert wider.requested_label_time.iloc[1] == pytest.approx(.5)
    assert wider.label_radial_error_m.iloc[1] == -.5


def test_nearest_label_is_bounded_and_strictly_after_features(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    table = build_tracking_dataset(tracking_run, horizon_s=.02, max_skew=.05, feature_streams=())
    assert not table.label_available.any()  # nearest label would be the anchor itself
    assert 'future' in table.label_reason.iloc[0]
    assert table.label_reason.iloc[1] == 'outside observations'


def test_causal_features_enforce_source_and_recorder_arrival_without_clock_conversion(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    # Future source already received; latest past source received too late. Fall
    # back to the earlier eligible observation, never the symmetric nearest point.
    records = [observation(.09, {'mean':[9,8]}, frame='world'),
               observation(.1, {'mean':[99,88]}, frame='world'),
               observation(.11, {'mean':[999,888]}, frame='world')]
    for r,a in zip(records,[1000.08,1000.11,1000.05]):r['arrival_monotonic']=a
    write_stream(root,'target_estimate',records)
    table = build_tracking_dataset(load_run(root), horizon_s=.2, max_skew=.05,
                                   feature_streams=('target_estimate',))
    row=table.iloc[0]
    assert row.feature_target_estimate == [9,8]
    assert row.target_estimate_source_time == .09
    assert row.target_estimate_arrival_monotonic == 1000.08
    assert row.target_estimate_frame_id == 'world'  # no subtraction with odom error
    assert table.attrs['runtime_availability_proven'] is False
    assert table.attrs['availability_policy'] == 'source_time_and_recorder_arrival'


def test_causal_features_reject_only_future_or_late_data_and_report_missing(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    late=observation(.09,{'mean':[4,5]});late['arrival_monotonic']=1000.2
    write_stream(root,'robot_estimate',[late,observation(.11,{'mean':[6,7]})])
    table=build_tracking_dataset(load_run(root),horizon_s=.2,max_skew=.05,feature_streams=('robot_estimate',))
    assert table.feature_robot_estimate.iloc[0] is None
    assert not table.features_complete.iloc[0]
    assert table.robot_estimate_reason.iloc[0]


def test_out_of_order_duplicates_use_existing_preparation_without_raw_changes(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    records=[control_record(t,[t-1,0,0]) for t in [.3,.1,.1,.5]]
    records[2]['data']['task_error'][0]=999
    write_stream(root,'control',records)
    before=(root/'telemetry/control.jsonl').read_bytes()
    table=build_tracking_dataset(load_run(root),horizon_s=.2,max_skew=.01,feature_streams=(),scored=False)
    assert table.source_time.tolist()==[.1,.3,.5]
    assert table.feature_radial_error_m.iloc[0]==-.9
    assert table.attrs['preparation']['control']['duplicates']==1
    assert table.attrs['preparation']['control']['out_of_order']==1
    assert (root/'telemetry/control.jsonl').read_bytes()==before


def test_invalid_control_or_missing_error_remains_missing_not_filled(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    write_stream(root,'control',[control_record(.1,[1,2,3]),control_record(.3,[],valid=False)])
    run=load_run(root)
    errors=run.tracking_errors()
    assert errors.error_available.tolist()==[True,False]
    table=build_tracking_dataset(run,horizon_s=.2,max_skew=.01,feature_streams=())
    assert len(table)==2 and not table.label_available.any()
    assert table.label_reason.iloc[0]=='stale input'
    assert pd.isna(table.label_radial_error_m.iloc[0])
    assert pd.isna(table.feature_radial_error_m.iloc[1])


@pytest.mark.parametrize('error',[[],[1.,2.],[1.,2.,float('nan')]])
def test_malformed_signed_vector_is_unavailable_not_reinterpreted(tracking_run,error):
    root=tracking_run.path
    write_stream(root,'control',[control_record(.1,error)])
    row=load_run(root).tracking_errors().iloc[0]
    assert not row.error_available and pd.isna(row.radial_error_m)
    assert row.error_reason


@pytest.mark.parametrize('controller,task,selection',[
    ('future_controller','distance_pointing',None),
    ('weighted_least_squares','unregistered_task',None),
    ('weighted_least_squares','cartesian',[[1,0,0,0,1,0]]),
    ('weighted_least_squares','cartesian',None),
])
def test_unsupported_contract_is_explicit(tracking_run,controller,task,selection):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    configure(root,controller,task,selection)
    run=load_run(root)
    errors=run.tracking_errors()
    assert not errors.attrs['task_contract']['supported']
    assert not errors.error_available.any()
    table=build_tracking_dataset(run,horizon_s=.2,max_skew=.05)
    assert table.empty and table.attrs['unavailable_reason']


def test_missing_control_has_explicit_unavailable_state(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    (root/'telemetry/control.jsonl').unlink()
    run=load_run(root)
    assert run.tracking_errors().empty
    table=build_tracking_dataset(run,horizon_s=.2,max_skew=.05)
    assert table.empty and 'control' in table.attrs['unavailable_reason']


def test_training_context_keeps_compute_only_failed_and_safety_unknown_distinct(tracking_run):
    context=tracking_run.tracking_errors().attrs['run_context']
    assert context['execution_status']=='completed' and context['acceptance'] is False
    assert context['runtime']['enable_actuation'] is False
    assert context['runtime']['publish_commands'] is False
    assert context['command_availability']=='missing'
    assert context['training_approved'] is None
    assert context['scoring_window']==(.1,.3)
    assert context['safety_status'] is None
    assert 'missing' in context['missing_streams']


def test_run_boundary_is_never_crossed(tracking_run,tmp_path):
    from ml_workspace.scripts.features import build_tracking_dataset
    table=build_tracking_dataset(tracking_run,horizon_s=.2,max_skew=.01,feature_streams=())
    assert table.run_id.unique().tolist()==['fixture-run']
    assert table.loc[table.label_available,'label_run_id'].unique().tolist()==['fixture-run']
    with pytest.raises(TypeError,match='single Run'):
        build_tracking_dataset([tracking_run,tracking_run],horizon_s=.2,max_skew=.01)


def test_dataset_export_roles_provenance_and_raw_immutability(tracking_run,tmp_path):
    from ml_workspace.scripts.features import build_tracking_dataset
    before={str(p):p.read_bytes() for p in tracking_run.path.rglob('*') if p.is_file()}
    table=build_tracking_dataset(tracking_run,horizon_s=.2,max_skew=.01,feature_streams=())
    path=save_processed(table,tmp_path/'processed',sources=[tracking_run],
                        transformation=table.attrs['transformation'],column_roles=table.attrs['column_roles'])
    metadata=json.loads((path/'metadata.json').read_text())
    assert metadata['column_roles']['label_radial_error_m']=='future_label'
    assert metadata['column_roles']['feature_radial_error_m']=='feature'
    assert metadata['alignment']['runtime_availability_proven'] is False
    assert metadata['alignment']['preparation_code_sha256']
    assert before=={str(p):p.read_bytes() for p in tracking_run.path.rglob('*') if p.is_file()}
    pd.testing.assert_frame_equal(build_tracking_dataset(tracking_run,horizon_s=.2,max_skew=.01,feature_streams=()),table)


@pytest.mark.parametrize('horizon,skew',[(0.,.05),(-1.,.05),(float('nan'),.05),(.2,0.)])
def test_invalid_horizon_or_skew_is_rejected(tracking_run,horizon,skew):
    from ml_workspace.scripts.features import build_tracking_dataset
    with pytest.raises(ValueError):
        build_tracking_dataset(tracking_run,horizon_s=horizon,max_skew=skew)


def test_future_labels_do_not_silently_cross_frame_boundaries(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    write_stream(root,'control',[control_record(.1,[1,2,3]),control_record(.3,[4,5,6],frame='world')])
    table=build_tracking_dataset(load_run(root),horizon_s=.2,max_skew=.01,feature_streams=())
    assert not table.label_available.iloc[0]
    assert 'frame' in table.label_reason.iloc[0]


def test_prewindow_observation_is_usable_history_not_a_future_label(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    write_stream(root,'robot_estimate',[observation(.09,{'mean':[1.,2.]},frame='odom')])
    table=build_tracking_dataset(load_run(root),horizon_s=.2,max_skew=.05,feature_streams=('robot_estimate',))
    assert table.robot_estimate_source_time.iloc[0]==.09
    assert table.feature_robot_estimate.iloc[0]==[1.,2.]
    assert table.source_time.iloc[0]==.1
    assert table.label_time.iloc[0]==pytest.approx(.3)


def test_separate_runs_with_adjacent_epochs_cannot_supply_each_others_labels(tracking_run,tmp_path):
    import shutil
    from ml_workspace.scripts.features import build_tracking_dataset
    from ml_workspace.test.test_datasets import rewrite_manifest
    first=tracking_run.path
    second=first.parent/'different-run'
    shutil.copytree(first,second)
    rewrite_manifest(second, lambda m:m.update(run_id='different-run'))
    write_stream(first,'control',[control_record(.1,[1,2,3])])
    write_stream(second,'control',[control_record(.3,[4,5,6])])
    a=build_tracking_dataset(load_run(first),horizon_s=.2,max_skew=.01,feature_streams=())
    b=build_tracking_dataset(load_run(second),horizon_s=.2,max_skew=.01,feature_streams=())
    assert not a.label_available.any() and not b.label_available.any()
    assert a.run_id.tolist()==['fixture-run'] and b.run_id.tolist()==['different-run']


def test_failed_actuated_safety_failed_run_is_inspectable_without_training_approval(tracking_run):
    from ml_workspace.test.test_datasets import rewrite_manifest
    root=tracking_run.path
    config=json.loads((root/'artifacts/config.json').read_text())
    config['system']['runtime']={'enable_actuation':True,'publish_commands':True}
    (root/'artifacts/config.json').write_text(json.dumps(config))
    status={'safety_status':{'accepted':False,'failed_checks':['position']},'acceptance_gates':{'physical_joint_limits':False}}
    (root/'artifacts/status.json').write_text(json.dumps(status))
    rewrite_manifest(root,lambda m:(m.update(execution_status='failed'),m['artifacts'].update({'status.json':{'path':'artifacts/status.json'}})))
    errors=load_run(root).tracking_errors()
    context=errors.attrs['run_context']
    assert context['execution_status']=='failed'
    assert context['runtime']['enable_actuation'] is True
    assert context['safety_status']['accepted'] is False
    assert context['acceptance_gates']['physical_joint_limits'] is False
    assert context['training_approved'] is None
    assert errors.error_available.any()  # not discarded because acceptance/status was poor


def test_tracking_preparation_has_no_ros_or_robot_model_runtime_imports(tracking_run):
    import subprocess,sys
    from pathlib import Path
    repo=Path(__file__).resolve().parents[2]
    code='''
import sys
from importlib.abc import MetaPathFinder
class BlockRuntime(MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'rclpy','robot_bringup','robot_control','robot_models','robot_description','robot_interfaces'}:
   raise AssertionError('unexpected runtime import: '+fullname)
sys.meta_path.insert(0,BlockRuntime())
from ml_workspace.scripts.datasets import load_run
from ml_workspace.scripts.features import build_tracking_dataset
r=load_run(sys.argv[1])
assert r.tracking_errors().error_available.all()
t=build_tracking_dataset(r,horizon_s=.2,max_skew=.01,feature_streams=())
assert t.label_available.iloc[0]
'''
    result=subprocess.run([sys.executable,'-I','-c',
        'import sys;sys.path[:0]='+repr([str(repo),str(repo/'src/robot_experiments')])+'\n'+code,
        str(tracking_run.path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_future_label_input_epochs_and_clock_domains_remain_explicit(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    table=build_tracking_dataset(tracking_run,horizon_s=.2,max_skew=.01,feature_streams=())
    assert table.label_robot_state_time.iloc[0]==pytest.approx(.29)
    assert table.label_prediction_reference_time.iloc[0]==pytest.approx(.27)
    assert table.attrs['column_roles']['label_robot_state_time']=='metadata'
    assert 'monotonic' in table.attrs['timestamp_semantics']['arrival_monotonic']
    assert 'publication' in table.attrs['timestamp_semantics']['label_time']


def test_missing_scoring_window_requires_explicit_unscored_analysis(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    from ml_workspace.test.test_datasets import rewrite_manifest
    root=tracking_run.path
    rewrite_manifest(root,lambda m:m.update(window=None))
    run=load_run(root)
    table=build_tracking_dataset(run,horizon_s=.2,max_skew=.05)
    assert table.empty and 'scoring window' in table.attrs['unavailable_reason']
    assert not build_tracking_dataset(run,horizon_s=.2,max_skew=.05,scored=False).empty


def test_invalid_unframed_future_decision_preserves_its_actual_failure_reason(tracking_run):
    from ml_workspace.scripts.features import build_tracking_dataset
    root=tracking_run.path
    write_stream(root,'control',[control_record(.1,[1,2,3]),control_record(.3,[],valid=False,frame='')])
    table=build_tracking_dataset(load_run(root),horizon_s=.2,max_skew=.01,feature_streams=())
    assert table.label_reason.iloc[0]=='stale input'
    assert not table.label_available.iloc[0]
