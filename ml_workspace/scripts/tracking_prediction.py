"""Research imports and exported-Run adapters for canonical residual learning.

The numerical API lives in robot_control.learning (NumPy/stdlib only), so runtime
never depends on research scripts. These imports preserve the M3 public API.
"""
import json
import numpy as np
import pandas as pd

from robot_control.learning import (
    ErrorContract, ModelSpec, FeatureSnapshot, ErrorObservation, BoundModel,
    Forecast, TrackingErrorSession, error_features, shadow_step,
    CausalErrorFeatures, ContextShadow, context_contract, feature_dictionary, shadow_record,
)


def registered_replay(run, *, configuration=None, scored=False):
    """Fresh artifact-backed canonical replay. Full runtime is the parity default.

    Frozen Run-input references relocate to their lossless exported copies. User
    configuration is explicit; it is never silently substituted for a saved model.
    """
    from pathlib import Path
    from copy import deepcopy
    from robot_control.residual_models import build_shadow, learning_configuration
    from .features import replay_tracking_events
    if configuration is None:
        parameters=run.configuration['system']['control_parameters']
        configuration=learning_configuration(parameters.get('residual_learning_configuration'))
        configuration=deepcopy(configuration)
        if configuration['enabled']:
            source=Path(run.metadata['source_run'])
            for role in ('offline','online'):
                reference=configuration[role]
                if reference is None:continue
                try:relative=str(Path(reference['path']).relative_to(source))
                except ValueError as error:raise ValueError('registered model is not frozen in this Run') from error
                artifact=run.metadata['artifacts'].get(relative)
                if artifact is None:raise ValueError('registered model manifest absent from exported Run inputs')
                reference['path']=str(run._path(artifact['path']))
    observer=build_shadow(configuration,run_id=run.metadata['run_id'])
    if observer is None:raise ValueError('no registered residual model selected')
    session=observer.session
    yield from replay_tracking_events(run,features=session.spec.feature_names,
        components=session.spec.contract.components,horizon_s=session.spec.contract.horizon_s,
        match_tolerance_s=session.tolerance,pending_ttl_s=session.ttl,max_pending=session.capacity,
        scored=scored,context_mode='context',observer=observer)


def contract_from_run(run,*,horizon_s,components=None,frame_id=None):
    """Use M2.1's owner contract; no ROS, math duplication or invented chart IDs."""
    errors = run.tracking_errors()
    task = errors.attrs['task_contract']
    if not task['supported']:raise ValueError(task['reason'])
    names = tuple(task['components']) if components is None else tuple(components)
    if not names or any(n not in task['components'] for n in names):
        raise ValueError('unknown requested error component')
    frames = set(errors.loc[errors.error_available,'frame_id'])
    if frame_id is None:
        if len(frames) != 1:raise ValueError('single explicit recorded frame required')
        frame_id = next(iter(frames))
    if frame_id not in frames:raise ValueError('requested frame not present')
    system = (run.configuration or {}).get('system',{})
    signature = {k:v for k,v in task.items() if k not in ('controller_parameters','sources','reason','supported')}
    signature['lookahead_configuration'] = (system.get('strategy') or {}).get('tracking',{})
    return ErrorContract(task['task_id'],names,tuple(task['components'][n]['unit'] for n in names),
                         json.dumps(signature,sort_keys=True),frame_id,horizon_s)


def offline_error_features(run,spec):
    """Use exactly the runtime error-event projection; no command/state shortcuts."""
    expected = contract_from_run(run,horizon_s=spec.contract.horizon_s,
                                 components=spec.contract.components,frame_id=spec.contract.frame_id)
    if expected != spec.contract:
        raise ValueError('offline feature task/reference/unit contract mismatch')
    errors = run.tracking_errors()
    task = errors.attrs['task_contract']
    rows = []
    for row in errors.to_dict('records'):
        if not row['error_available'] or row['frame_id'] != spec.contract.frame_id:
            rows.append([np.nan]*len(spec.feature_names));continue
        obs = ErrorObservation(row['run_id'],spec.contract,row['source_time'],row['arrival_monotonic'],
                               [row[n] for n in spec.contract.components])
        rows.append(error_features(obs,spec).X[0].tolist())
    frame = pd.DataFrame(rows,columns=spec.feature_names,index=errors.index)
    frame.attrs = {'runtime_parity_verified':False,'anchor':'recorded publication/source epoch',
                   'limitation':'same feature transformation, not proven controller availability',
                   'task_contract':task}
    return frame



def replay_errors(run,session,*,scored=True):
    """Read-only deterministic harness, NOT a live controller or experiment Runner.

    Events are delivered in recorded callback order. Current safe velocities are
    copied only for command-equivalence checking; they never enter model features.
    Unknown angular chart identity cannot be replaced by a caller's invented chart.
    """
    expected = contract_from_run(run,horizon_s=session.spec.contract.horizon_s,
        components=session.spec.contract.components,frame_id=session.spec.contract.frame_id)
    if expected != session.spec.contract:
        raise ValueError('recorded task/reference/chart contract incompatible with replay')
    errors = run.tracking_errors()
    window = run.scoring_window if scored else None
    if scored and window is None:
        raise ValueError('recorded scoring window unavailable; choose scored=False explicitly')
    started = session.start_run(run.metadata['run_id'])
    if started['status'] == 'failed':
        yield {'status':'failed','reason':started['reason']}
        return
    for row in errors.sort_values('arrival_monotonic',kind='stable').to_dict('records'):
        stamp,arrival = row['source_time'],row['arrival_monotonic']
        if window is not None and not window[0] <= stamp <= window[1]:
            continue
        if not row['error_available'] or row['frame_id'] != expected.frame_id:
            expired = session.advance(arrival) if session.enabled else []
            yield {'status':'unavailable','reason':row['error_reason'] or 'incompatible frame',
                   'source_time':stamp,'delivered_at':arrival,'expired':expired}
            continue
        obs = ErrorObservation(run.metadata['run_id'],expected,stamp,arrival,
                               [row[n] for n in expected.components])
        command,learning = shadow_step(row['safe_velocity'],session,obs)
        yield {'status':'observed','source_time':stamp,'delivered_at':arrival,
               'baseline_command':command,'learning':learning,
               'baseline_unchanged':np.array_equal(command,np.asarray(row['safe_velocity']))}
