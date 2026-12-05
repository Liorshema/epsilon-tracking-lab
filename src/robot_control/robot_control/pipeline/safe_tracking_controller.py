
"""Compose prediction-based tracking with command safety.

This module is independent of ROS, Gazebo, and actuator interfaces.
It calculates and constrains commands without executing them.
"""

from dataclasses import dataclass
from typing import Optional
from copy import deepcopy
from time import perf_counter
import json

import numpy as np
from numpy.typing import NDArray

from robot_control.interfaces.control_data import (
    ControlOutput,
    PredictedTargetTrajectory,
    RobotState,
)
from robot_control.pipeline.tracking_control_orchestrator import (
    TrackingControlOrchestrator,
    TrackingDiagnostics,
)
from robot_control.safety.safe_control_pipeline import SafeControlPipeline

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SafeTrackingResult:
    """Preserve both the requested and constrained control outputs."""

    raw_output: ControlOutput
    safe_output: ControlOutput
    diagnostics: Optional[TrackingDiagnostics] = None
    inference_context: Optional[dict] = None
    shadow_report: Optional[dict] = None


class SafeTrackingController:
    """Combine tracking computation and independent command constraints."""

    def __init__(
        self,
        tracking: TrackingControlOrchestrator,
        safety: SafeControlPipeline,
        shadow_observer=None,
    ) -> None:
        """Inject tracking and safety implementations."""
        if not isinstance(tracking, TrackingControlOrchestrator):
            raise TypeError(
                "tracking must be TrackingControlOrchestrator"
            )

        if not isinstance(safety, SafeControlPipeline):
            raise TypeError("safety must be SafeControlPipeline")

        self._tracking = tracking
        self._safety = safety
        self.shadow_observer = shadow_observer
        self.compensation_strategy = None
        self.compensation_configuration = None
        self._previous_computed = None

    def _compensate(self, baseline, context, report, inference_clock):
        """Model/strategy failures retain the original baseline before final safety."""
        started = perf_counter()
        evidence = dict(schema_version=1, configuration=deepcopy(self.compensation_configuration),
            status='fallback', reason=None, baseline_command=baseline.command.tolist(),
            controller_diagnostics_scope='original_baseline_solve')
        output = baseline
        policy_started = solve_started = None
        try:
            forecast = (report or {}).get('prediction',{}).get('forecast')
            if forecast is None:
                raise ValueError('compatible forecast unavailable: '+str((report or {}).get('reason') or
                    (report or {}).get('prediction',{}).get('reason') or 'no prediction'))
            used_at = inference_clock() if inference_clock is not None else context['inference_time']
            policy_started = perf_counter()
            proposal = self.compensation_strategy.evaluate(deepcopy(context),forecast,used_at)
            evidence['policy_seconds'] = perf_counter()-policy_started
            json.dumps(proposal,allow_nan=False)
            rate = np.asarray(proposal['bounded_task_rate'],dtype=float)
            if rate.shape!=(len(context['task']['components']),) or not np.isfinite(rate).all():
                raise ValueError('invalid full-task compensation rate')
            evidence.update(proposal)
            solve_started = perf_counter()
            candidate = (self._tracking.compute_with_task_rate(rate) if np.any(rate) else baseline)
            if (not isinstance(candidate,ControlOutput) or candidate.command.shape!=baseline.command.shape
                    or candidate.mode!=baseline.mode or not np.isfinite(candidate.command).all()):
                raise ValueError('invalid compensated command')
            evidence['solve_seconds'] = perf_counter()-solve_started
            if inference_clock is not None:
                finished_at = float(inference_clock())
                if not np.isfinite(finished_at) or finished_at<used_at or finished_at>=forecast.target_time:
                    raise ValueError('compensation forecast expired or clock regressed during solve')
                evidence['solve_finished_at'] = finished_at
            output = candidate
            evidence.update(status='applied' if np.any(rate) else 'zero_correction')
        except Exception as error:
            evidence['reason'] = str(error) or type(error).__name__
            if policy_started is not None and 'policy_seconds' not in evidence:
                evidence['policy_seconds'] = perf_counter()-policy_started
            if solve_started is not None and 'solve_seconds' not in evidence:
                evidence['solve_seconds'] = perf_counter()-solve_started
        evidence.update(seconds=perf_counter()-started,
            compensated_raw_command=output.command.tolist(),
            delta_command=(output.command-baseline.command).tolist())
        return output, evidence

    def invalidate_previous_command(self):
        """Break previous-computation continuity when upstream adaptation fails."""
        self._previous_computed = None

    def compute(
        self,
        robot_state: RobotState,
        prediction: PredictedTargetTrajectory,
        transform_world_base: Array,
        joint_positions: Array,
        now: float,
        previous_velocity: Optional[Array] = None,
        dt: Optional[float] = None,
        capture_context=False,
        prediction_reference_time=None,
        inference_clock=None,
        clock_session=None,
        context_sequence=None,
        joint_names=(),
    ) -> SafeTrackingResult:
        """Compute tracking output and project it onto safety limits.

        Args:
            robot_state: Current estimated robot state.
            prediction: Predicted target trajectory.
            transform_world_base: Current 4x4 base pose in world.
            joint_positions: Current manipulator configuration.
            now: Current time in the prediction clock.
            previous_velocity: Velocity at the previous control step.
            dt: Positive interval between control steps.

        Returns:
            Raw and safety-constrained commands.

        Raises:
            ValueError: If tracking or constraints cannot be satisfied.

        Notes:
            Data freshness must be checked by the upstream validator.
            This component never publishes or executes commands.
        """
        previous_computed = self._previous_computed
        self._previous_computed = None
        raw_output = self._tracking.compute(
            robot_state=robot_state,
            prediction=prediction,
            transform_world_base=transform_world_base,
            joint_positions=joint_positions,
            now=now,
            dt=dt,
            previous_velocity=previous_velocity,
        )

        context = report = None
        if capture_context or self.shadow_observer is not None:
            started = perf_counter()
            try:
                previous = previous_computed
                if previous is not None and (previous['session'] != clock_session
                        or previous['time'] >= now
                        or (context_sequence is not None and previous['sequence'] != context_sequence-1)):
                    previous = None
                candidate = self._tracking.inference_context(
                    robot_state, prediction, now, prediction_reference_time, inference_clock,
                    joint_names=joint_names, previous_commands=previous)
                candidate['clock_session'] = clock_session
                candidate['context_sequence'] = context_sequence
                json.dumps(candidate, allow_nan=False)
                context = candidate
                if self.shadow_observer is not None:
                    report = self.shadow_observer(deepcopy(context))
                    from robot_control.learning import shadow_record
                    json.dumps(shadow_record(report), allow_nan=False)
            except Exception as error:
                report = {'status': 'failed', 'reason': f'shadow/context unavailable: {error}'}
                if context is None:
                    context = {'schema_version': 2, 'available': False, 'reason': str(error),
                               'clock_session': clock_session, 'context_sequence': context_sequence,
                               'evaluation_time': float(now)}
            context['shadow_seconds'] = perf_counter() - started

        compensation = None
        if self.compensation_strategy is not None:
            raw_output, compensation = self._compensate(raw_output,context,report,inference_clock)
            if context is not None:
                context['compensation_report'] = compensation

        try:
            safe_output = self._safety.apply(
                output=raw_output,
                previous_velocity=previous_velocity,
                joint_positions=joint_positions,
                dt=dt,
            )
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            if compensation is not None:
                compensation.update(safety_status='rejected',safety_reason=str(error))
            # Inference genuinely preceded this rejection. Preserve its updates;
            # arbitrary researcher state cannot be rolled back or reconstructed.
            barrier=getattr(self.shadow_observer,'barrier',None)
            if context is not None and callable(barrier):
                context['learning_barrier_after']=str(error)
                context['final_safety_rejected']=True
                report['post_inference_barrier']=barrier(str(error))
                error.inference_context=context
                error.shadow_report=report
            raise

        if compensation is not None:
            compensation.update(safe_command=safe_output.command.tolist(), safety_status='applied',
                safety_intervened=not np.array_equal(raw_output.command,safe_output.command))

        if capture_context or self.shadow_observer is not None:
            from robot_control.interfaces.control_data import ControlMode
            self._previous_computed = (dict(raw=raw_output.command.copy(), safe=safe_output.command.copy(),
                time=float(now), session=clock_session, sequence=context_sequence)
                if raw_output.mode == safe_output.mode == ControlMode.VELOCITY else None)

        return SafeTrackingResult(
            raw_output=raw_output,
            safe_output=safe_output,
            diagnostics=self._tracking.last_diagnostics,
            inference_context=context,
            shadow_report=report,
        )
