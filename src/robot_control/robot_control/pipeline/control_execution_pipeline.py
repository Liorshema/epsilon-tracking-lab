
"""Bridge robot-state kinematics and safe tracking computation.

This module is independent of ROS, Gazebo, and actuator interfaces.
It computes raw and constrained commands without executing them.
"""

from typing import Optional

from numpy.typing import NDArray
import numpy as np

from robot_control.adapters.planar_kinematics_adapter import (
    PlanarKinematicsAdapter,
)
from robot_control.interfaces.control_data import (
    PredictedTargetTrajectory,
    RobotState,
)
from robot_control.pipeline.safe_tracking_controller import (
    SafeTrackingController,
    SafeTrackingResult,
)

Array = NDArray[np.float64]


class ControlExecutionPipeline:
    """Adapt robot state and delegate safe tracking computation.

    The kinematics adapter and safe tracking implementation are
    injected externally, allowing alternative robot-state layouts
    without modifying this component.
    """

    def __init__(
        self,
        kinematics_adapter: PlanarKinematicsAdapter,
        controller: SafeTrackingController,
    ) -> None:
        """Configure the execution pipeline.

        Args:
            kinematics_adapter: Converts robot state into model inputs.
            controller: Computes tracking and constrained outputs.
        """
        if not isinstance(kinematics_adapter, PlanarKinematicsAdapter):
            raise TypeError(
                "kinematics_adapter must be PlanarKinematicsAdapter"
            )

        if not isinstance(controller, SafeTrackingController):
            raise TypeError(
                "controller must be SafeTrackingController"
            )

        self._kinematics_adapter = kinematics_adapter
        self._controller = controller

    def observe_invalid_context(self,context):
        """Deliver upstream invalid decisions to the same shadow continuity barrier."""
        self._controller.invalidate_previous_command()
        observer=self._controller.shadow_observer
        if observer is None:return None
        try:return observer(context)
        except Exception as error:return {'status':'failed','reason':str(error)}

    def reset_learning(self):
        """Reset online/history state at the existing explicit controller clock reset."""
        self._controller.invalidate_previous_command()
        observer=self._controller.shadow_observer
        if observer is not None and hasattr(observer,'start_run'):
            return observer.start_run(observer.session.run_id)

    @property
    def component_types(self) -> dict[str, str]:
        """Expose actual constructed components without bypassing safety."""
        tracking = self._controller._tracking
        return {name: type(component).__module__ + '.' + type(component).__name__
                for name, component in [('controller', tracking._controller),
                                        ('model', tracking._model),
                                        ('safety', self._controller._safety)]}

    def compute(
        self,
        robot_state: RobotState,
        prediction: PredictedTargetTrajectory,
        now: float,
        previous_velocity: Optional[Array] = None,
        dt: Optional[float] = None,
        capture_context=False,
        prediction_reference_time=None,
        inference_clock=None,
        clock_session=None,
        context_sequence=None,
    ) -> SafeTrackingResult:
        """Compute raw and safe commands without executing them.

        Args:
            robot_state: Current validated control-state estimate.
            prediction: Validated future target trajectory.
            now: Current time in the prediction clock.
            previous_velocity: Previous applied command or velocity,
                according to the configured acceleration policy.
            dt: Positive time interval used by safety constraints.

        Returns:
            SafeTrackingResult containing raw and constrained commands.

        Notes:
            Input freshness and frame consistency must be validated
            upstream. This function does not publish commands.
        """
        try:
            if not isinstance(robot_state, RobotState):
                raise TypeError("robot_state must be RobotState")
            if not isinstance(prediction, PredictedTargetTrajectory):
                raise TypeError("prediction must be PredictedTargetTrajectory")
            kinematics = self._kinematics_adapter.convert(robot_state)
        except (TypeError, ValueError):
            self._controller.invalidate_previous_command()
            raise

        return self._controller.compute(
            robot_state=robot_state,
            prediction=prediction,
            transform_world_base=kinematics.transform_world_base,
            joint_positions=kinematics.joint_positions,
            now=now,
            previous_velocity=previous_velocity,
            dt=dt,
            capture_context=capture_context,
            prediction_reference_time=prediction_reference_time,
            inference_clock=inference_clock,
            clock_session=clock_session,
            context_sequence=context_sequence,
            joint_names=self._kinematics_adapter.joint_names,
        )
