"""Exact pre-safety inference context, owner charts and observer isolation."""
import json

import numpy as np
import pytest

from robot_models.task_space.distance_pointing import DistancePointingGeometry
from robot_control.tracking.task_space_error import TaskSpaceError
from test_control_execution_pipeline import make_pipeline, robot_state, prediction


def test_context_off_by_default_and_opt_in_preserves_commands(robot_state,prediction):
    baseline=make_pipeline().compute(robot_state,prediction,10.,dt=.1)
    assert baseline.inference_context is None
    result=make_pipeline().compute(robot_state,prediction,10.,dt=.1,capture_context=True,
                                   prediction_reference_time=9.95)
    assert np.array_equal(baseline.raw_output.command,result.raw_output.command)
    assert np.array_equal(baseline.safe_output.command,result.safe_output.command)
    context=result.inference_context
    assert context['evaluation_time']==10. and context['inference_time']==10.
    assert context['robot_state_time']==10. and context['prediction_reference_time']==9.95
    assert context['reference_query_time']==10.
    assert context['prediction_times']==[10.1,10.2]
    assert context['task']['components']==['position_x_error_m']
    assert context['task']['units']==['m']
    assert context['features']['relative_position_x_m']==3.
    assert context['features']['relative_position_z_m']==0.
    assert context['features']['position_x_error_m']==2.
    assert context['stage']=='after_baseline_before_safety'
    assert 'safe_velocity' not in context['features']
    json.dumps(context,allow_nan=False)


def test_observer_failure_or_mutation_cannot_change_safety_input(robot_state,prediction):
    pipeline=make_pipeline(velocity_limit=.3)
    baseline=pipeline.compute(robot_state,prediction,10.,dt=.1)
    def broken(context):
        context['features']['position_x_error_m']=999
        raise RuntimeError('research failure')
    pipeline._controller.shadow_observer=broken
    result=pipeline.compute(robot_state,prediction,10.,dt=.1)
    assert np.array_equal(result.raw_output.command,baseline.raw_output.command)
    assert np.array_equal(result.safe_output.command,baseline.safe_output.command)
    assert result.inference_context['features']['position_x_error_m']==2.
    assert result.shadow_report['status']=='failed'


def test_distance_chart_basis_is_owner_defined_and_antipode_invalid():
    geometry=DistancePointingGeometry(radius=1,forward_axis_local=[1,0,0],tangent_axis_local=[0,-1,0])
    chart=geometry.learning_chart(np.eye(4),[1,-.1,0])
    assert chart['valid']
    assert chart['definition']['basis_local']==[[0.,0.],[-1.,0.],[0.,-1.]]
    assert chart['definition']['representation']=='spherical_log_tracking_local'
    assert not geometry.learning_chart(np.eye(4),[-1,0,0])['valid']
    assert not geometry.learning_chart(np.eye(4),[0,0,0])['valid']
    # Learning conservatively uses the forward hemisphere, separate from control's escape chart.
    assert not geometry.learning_chart(np.eye(4),[-1,.01,0])['valid']


def test_cartesian_orientation_chart_rejects_pi_cut_and_keeps_selection_signs():
    task=TaskSpaceError(np.eye(6)[[0,5]])
    pose=np.eye(4);desired=np.eye(4)
    metadata=task.learning_metadata(pose,desired)
    assert metadata['components']==['position_x_error_m','rotation_z_error_rad']
    assert metadata['units']==['m','rad']
    assert metadata['chart']['valid']
    desired[:3,:3]=np.diag([-1.,-1.,1.])
    assert not task.learning_metadata(pose,desired)['chart']['valid']


def test_inference_clock_sample_is_not_relabelled_as_error_evaluation_time(robot_state,prediction):
    result=make_pipeline().compute(robot_state,prediction,10.,capture_context=True,inference_clock=lambda:10.04)
    context=result.inference_context
    assert context['evaluation_time']==10.
    assert context['inference_time']==10.04
    assert context['inference_epoch_kind']=='controller_clock_sample'
    assert context['feature_source_time']==10.


def test_relative_features_use_same_external_frame_under_translated_rotated_base(robot_state,prediction):
    from dataclasses import replace
    state=replace(robot_state,configuration=np.array([1.,2.,np.pi/2,0.,0.]))
    context=make_pipeline().compute(state,prediction,10.,capture_context=True).inference_context
    assert context['frame_id']=='odom'
    assert [context['features']['relative_position_'+a+'_m'] for a in 'xyz']==pytest.approx([2.,-2.,0.])
    assert context['features']['relative_distance_m']==pytest.approx(np.sqrt(8.))
    with pytest.raises(ValueError,match='frames'):
        make_pipeline().compute(state,replace(prediction,frame_id='world'),10.,capture_context=True)


def test_unserializable_observer_report_is_failed_without_losing_baseline(robot_state,prediction):
    pipeline=make_pipeline()
    baseline=pipeline.compute(robot_state,prediction,10.)
    pipeline._controller.shadow_observer=lambda context:{'unexpected_array':np.array([1.])}
    result=pipeline.compute(robot_state,prediction,10.)
    assert result.shadow_report['status']=='failed'
    assert np.array_equal(result.safe_output.command,baseline.safe_output.command)
    assert result.inference_context['available']


def test_clock_session_reaches_observer_before_telemetry_publication(robot_state,prediction):
    pipeline=make_pipeline();seen=[]
    pipeline._controller.shadow_observer=lambda context:seen.append(context['clock_session'])
    result=pipeline.compute(robot_state,prediction,10.,clock_session='epoch-A')
    assert seen==['epoch-A']
    assert result.inference_context['clock_session']=='epoch-A'
