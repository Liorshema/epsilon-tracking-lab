"""Physical feature capture through the deployed numerical control boundary."""
from dataclasses import replace

import numpy as np
import pytest

from robot_control.adapters.planar_kinematics_adapter import PlanarKinematicsAdapter
from robot_control.interfaces.control_data import PredictedTargetTrajectory, RobotState
from robot_control.tracking.tracking_frame_kinematics import TrackingFrameKinematics
from robot_control.tracking.velocity_task import DistancePointingTask
from robot_models.base.differential_drive.kinematics import DifferentialDriveKinematics
from robot_models.whole_body.composer import WholeBodyComposer
from test_control_execution_pipeline import make_pipeline, TestManipulator


class MixedArm(TestManipulator):
    """One prismatic x slide and one terminal revolute z joint."""

    @property
    def joint_types(self):
        return ('prismatic', 'revolute')

    def forward_kinematics(self, q):
        c, s = np.cos(q[1]), np.sin(q[1])
        result = np.eye(4)
        result[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        result[:3, 3] = [1 + q[0], 0, .5]
        return result

    def jacobian(self, q):
        result = np.zeros((6, 2))
        result[0, 0] = result[5, 1] = 1
        return result


def physical_pipeline():
    pipeline = make_pipeline(velocity_limit=.3)
    tracking = pipeline._controller._tracking
    model = WholeBodyComposer(DifferentialDriveKinematics(.1, .5), MixedArm())
    tracking._model = tracking._pipeline._model = model
    builder = tracking._pipeline._model_data_builder
    builder._model = model
    mount = np.eye(4)
    mount[0, 3] = .2
    tracking._tracking_frame_kinematics = builder._tracking_frame_kinematics = TrackingFrameKinematics(mount)
    pipeline._kinematics_adapter = PlanarKinematicsAdapter(2, joint_names=['slide', 'hinge'])
    tracking.robot_identity = {'fixture': 'mixed-arm', 'mount_x_m': .2}
    return pipeline


def state(t=10.):
    return RobotState([1, 2, np.pi/2, .3, .4], [.5, .3, .2, .4], t, 'odom')


def reference(t=10., layout='position_velocity'):
    return PredictedTargetTrajectory([[3, 4, 1, 1, 2, 3], [3.2, 4.4, 1.6, 2, 3, 4]],
        [t+.1, t+.3], 'odom', state_layout=layout)


def capture(pipeline=None, t=10., **kwargs):
    return (pipeline or physical_pipeline()).compute(state(t), reference(t), t,
        capture_context=True, clock_session='one', prediction_reference_time=t-.1, **kwargs)


def test_tracking_twist_distinguishes_base_arm_and_offset_in_external_frame():
    pipeline = physical_pipeline()
    baseline = pipeline.compute(state(), reference(), 10.)
    result = capture(pipeline)
    context = result.inference_context
    assert context['schema_version'] == 2
    f = context['features']
    c, s = np.cos(.4), np.sin(.4)
    p = np.array([1.3+.2*c, .2*s, .5])
    local = np.array([.5, 0, 0]) + np.cross([0, 0, .3], p) + [.2, 0, 0] + np.cross([0, 0, .4], [.2*c, .2*s, 0])
    expected = np.array([-local[1], local[0], local[2]])
    assert [f[f'tracking_linear_velocity_{a}_m_s'] for a in 'xyz'] == pytest.approx(expected)
    assert [f[f'base_linear_velocity_{a}_m_s'] for a in 'xyz'] == pytest.approx([0, .5, 0], abs=1e-12)
    assert f['tracking_angular_velocity_z_rad_s'] == pytest.approx(.7)
    assert f['base_angular_velocity_z_rad_s'] == .3
    assert f['tracking_speed_m_s'] == pytest.approx(np.linalg.norm(expected))
    assert np.array_equal(result.raw_output.command, baseline.raw_output.command)
    assert np.array_equal(result.safe_output.command, baseline.safe_output.command)
    d = context['feature_definitions']['tracking_linear_velocity_x_m_s']
    assert d['frame'] == 'odom' and d['reference_point'] == 'tracking_origin'
    assert d['source_epoch'] == 'robot_state_time'


def test_reference_velocity_is_selected_prediction_not_feedforward_zero_or_estimate():
    pipeline = physical_pipeline()
    context = capture(pipeline).inference_context
    assert [context['features'][f'reference_velocity_{a}_m_s'] for a in 'xyz'] == [1, 2, 3]
    assert context['reference_sample_time'] == 10.1
    assert not context['reference_velocity_feedforward_enabled']
    pipeline._controller._tracking._prediction_sampling = 'linear'
    pipeline._controller._tracking._lookahead_time = .2
    context = capture(pipeline).inference_context
    assert context['reference_sample_time'] == 10.2
    assert [context['features'][f'reference_velocity_{a}_m_s'] for a in 'xyz'] == pytest.approx([1.5, 2.5, 3.5])
    assert context['feature_definitions']['reference_relative_velocity_x_m_s']['simultaneous_physical_state'] is False


def test_named_joint_units_and_order_are_owned_not_inferred_from_dimension():
    context = capture().inference_context
    assert context['features']['joint_position:slide'] == .3
    assert context['features']['joint_velocity:hinge'] == .4
    assert context['feature_units']['joint_position:slide'] == 'm'
    assert context['feature_units']['joint_position:hinge'] == 'rad'
    assert context['feature_units']['joint_velocity:slide'] == 'm/s'
    assert context['feature_units']['joint_velocity:hinge'] == 'rad/s'
    assert context['feature_definitions']['joint_position:slide']['compatibility']


def test_reference_radial_tangential_rates_use_declared_owner_minimum_distance():
    pipeline = physical_pipeline()
    tracking = pipeline._controller._tracking
    task = DistancePointingTask(radius=1, forward_axis_local=[1, 0, 0], tangent_axis_local=[0, 0, 1])
    from robot_control.controllers.weighted_least_squares import WeightedLeastSquaresController
    tracking._controller = tracking._pipeline._controller = WeightedLeastSquaresController(
        task, pipeline._controller._safety, [1]*3, [1]*3, [1]*3, [1]*4,
        .1, 0, 0, 0, 0)
    context = capture(pipeline).inference_context
    f = context['features']
    r = np.array([f[f'relative_position_{a}_m'] for a in 'xyz'])
    vr = np.array([f[f'reference_velocity_{a}_m_s'] - f[f'tracking_linear_velocity_{a}_m_s'] for a in 'xyz'])
    n = r / np.linalg.norm(r)
    radial = n @ vr
    tangent = vr - n*radial
    assert f['reference_radial_velocity_m_s'] == pytest.approx(radial)
    assert f['reference_tangential_speed_m_s'] == pytest.approx(np.linalg.norm(tangent))
    assert [f[f'reference_los_direction_rate_{a}_s_inv'] for a in 'xyz'] == pytest.approx(tangent/np.linalg.norm(r))
    assert np.dot(n, tangent) == pytest.approx(0, abs=1e-12)


def test_unknown_prediction_layout_never_certifies_velocity_from_six_columns():
    pipeline = physical_pipeline()
    result = pipeline.compute(state(), reference(layout=None), 10., capture_context=True)
    context = result.inference_context
    assert context['available']
    assert 'reference_velocity_x_m_s' not in context['features']
    assert 'layout' in context['feature_definitions']['reference_velocity_x_m_s']['reason']
    assert 'tracking_speed_m_s' in context['features']


def test_previous_commands_are_computed_successes_not_applied_or_same_cycle():
    pipeline = physical_pipeline()
    first = capture(pipeline, context_sequence=1)
    assert 'previous_safe_command:joint:slide' not in first.inference_context['features']
    second = capture(pipeline, t=10.1, context_sequence=2)
    f = second.inference_context['features']
    assert f['previous_safe_command:joint:slide'] == first.safe_output.command[2]
    assert f['previous_raw_command:joint:slide'] == first.raw_output.command[2]
    d = second.inference_context['feature_definitions']['previous_safe_command:joint:slide']
    assert d['source_epoch'] == 'previous_command_time'
    assert second.inference_context['previous_command_time'] == 10.
    assert d['meaning'].startswith('previous successfully computed')
    assert 'applied_command' not in f
    gap = capture(pipeline, t=10.2, context_sequence=4).inference_context
    assert 'previous_safe_command:joint:slide' not in gap['features']
    reset = pipeline.compute(state(.5), reference(.5), .5, capture_context=True,
                             clock_session='two', context_sequence=1).inference_context
    assert 'previous_safe_command:joint:slide' not in reset['features']


def test_nonfinite_states_rejected_and_unknown_joint_types_are_explicit():
    with pytest.raises(ValueError, match='nonfinite'):
        replace(state(), velocity=[.5, .3, np.nan, .4])
    pipeline = physical_pipeline()
    pipeline._kinematics_adapter = PlanarKinematicsAdapter(2)  # no owner joint names
    context = capture(pipeline).inference_context
    assert not any(n.startswith('joint_position:') for n in context['features'])
    assert 'joint' in context['unsupported_groups']


def test_intervening_disabled_capture_or_failed_computation_cannot_reuse_stale_command():
    pipeline = physical_pipeline()
    capture(pipeline, t=10.)
    pipeline.compute(state(10.1), reference(10.1), 10.1)  # no capture
    resumed = capture(pipeline, t=10.2).inference_context
    assert 'previous_safe_command:joint:slide' not in resumed['features']
    with pytest.raises(ValueError, match='horizon'):
        pipeline.compute(state(11.), reference(10.), 11., capture_context=True)
    resumed = capture(pipeline, t=11.1).inference_context
    assert 'previous_safe_command:joint:slide' not in resumed['features']


@pytest.mark.parametrize('count', [1, 3])
def test_owner_named_feature_capture_supports_different_manipulator_dimensions(count):
    from robot_models.constraints.velocity_limits import VelocityLimits
    from robot_control.safety.safe_control_pipeline import SafeControlPipeline

    class Slides(TestManipulator):
        @property
        def dof(self):
            return count

        @property
        def joint_types(self):
            return ('prismatic',) * count

        def forward_kinematics(self, q):
            result = np.eye(4)
            result[:count, 3] = q
            return result

        def jacobian(self, q):
            result = np.zeros((6, count))
            result[:count] = np.eye(count)
            return result

    pipeline = make_pipeline()
    tracking = pipeline._controller._tracking
    model = WholeBodyComposer(DifferentialDriveKinematics(.1, .5), Slides())
    tracking._model = tracking._pipeline._model = model
    tracking._pipeline._model_data_builder._model = model
    tracking.robot_identity = {'fixture': 'slides', 'count': count}
    pipeline._kinematics_adapter = PlanarKinematicsAdapter(count, joint_names=[f's{i}' for i in range(count)])
    pipeline._controller._safety = SafeControlPipeline(VelocityLimits(-np.ones(2+count), np.ones(2+count)))
    robot = RobotState(np.r_[0., 0., 0., np.arange(count)*.1], np.r_[.5, .2, np.ones(count)*.3], 10., 'odom')
    context = pipeline.compute(robot, reference(), 10., capture_context=True,
                                prediction_reference_time=9.9).inference_context
    f = context['features']
    assert [f[f'joint_position:s{i}'] for i in range(count)] == pytest.approx(robot.configuration[3:])
    assert [f[f'joint_velocity:s{i}'] for i in range(count)] == [.3]*count
    assert len([n for n in f if n.startswith('joint_position:')]) == count
    expected = np.zeros(3)
    expected[:count] = .3
    expected += np.cross([0, 0, .2], tracking.last_diagnostics.actual_pose[:3, 3]) + [.5, 0, 0]
    assert [f[f'tracking_linear_velocity_{a}_m_s'] for a in 'xyz'] == pytest.approx(expected)


@pytest.mark.parametrize('distance', [0., 1e-5])
def test_owner_range_guard_does_not_fabricate_radial_or_los_rates(distance):
    from robot_control.tracking.physical_features import physical_features
    pipeline = physical_pipeline()
    capture(pipeline)
    tracking = pipeline._controller._tracking
    model_data = tracking._pipeline.last_model_data
    target = np.r_[model_data.end_effector_transform_world[:3, 3] + [distance, 0, 0], [1, 2, 3]]
    task = DistancePointingTask(radius=1, minimum_distance=1e-4,
        forward_axis_local=[1, 0, 0], tangent_axis_local=[0, 0, 1])
    metadata = task.learning_metadata(model_data.end_effector_transform_world, np.eye(4), target[:3])
    f, units, definitions, _ = physical_features(model=tracking._model, robot_state=state(),
        transform_world_base=tracking._last_base_transform, joint_positions=tracking._last_joint_positions,
        model_data=model_data, joint_names=('slide', 'hinge'), reference_state=target,
        reference_layout='position_velocity', task_metadata=metadata, robot_identity=tracking.robot_identity)
    assert 'reference_radial_velocity_m_s' not in f
    assert 'minimum' in definitions['reference_radial_velocity_m_s']['reason']
    assert 'reference_los_direction_rate_x_s_inv' not in f
    assert 'reference_relative_velocity_x_m_s' in f


@pytest.mark.parametrize('invalid_state', [None, 'bad_configuration'])
def test_early_adapter_rejection_invalidates_previous_computed_command(invalid_state):
    pipeline = physical_pipeline()
    capture(pipeline, t=10.)
    bad_state = None if invalid_state is None else replace(state(10.1), configuration=[1, 2, 0])
    with pytest.raises((TypeError, ValueError)):
        pipeline.compute(bad_state, reference(10.1), 10.1, capture_context=True)
    context = capture(pipeline, t=10.2).inference_context
    assert context['previous_command_time'] is None
    assert 'previous_safe_command:joint:slide' not in context['features']


@pytest.mark.parametrize('dimension', [3, 9])
def test_declared_velocity_layout_must_match_original_unpadded_trajectory(dimension):
    pipeline = physical_pipeline()
    original = reference()
    states = original.states[:, :3] if dimension == 3 else np.c_[original.states, np.ones((2, 3))]
    prediction = replace(original, states=states)
    result = pipeline.compute(state(), prediction, 10., capture_context=True, prediction_reference_time=9.9)
    assert result.inference_context['available']
    assert 'reference_velocity_x_m_s' not in result.inference_context['features']
    assert 'reference_relative_velocity_x_m_s' not in result.inference_context['features']


def test_failed_capture_preserves_sequence_session_and_baseline_safety():
    pipeline = physical_pipeline()
    baseline = pipeline.compute(state(), reference(), 10.)

    def broken_metadata(*args):
        raise ValueError('owner context unavailable')

    pipeline._controller._tracking._controller.learning_metadata = broken_metadata
    result = pipeline.compute(state(), reference(), 10., capture_context=True,
                              context_sequence=7, clock_session='one')
    context = result.inference_context
    assert not context['available']
    assert context['schema_version'] == 2
    assert context['context_sequence'] == 7
    assert context['clock_session'] == 'one'
    assert 'inference_time' not in context  # no invented timestamp after failed capture
    assert np.array_equal(result.raw_output.command, baseline.raw_output.command)
    assert np.array_equal(result.safe_output.command, baseline.safe_output.command)
