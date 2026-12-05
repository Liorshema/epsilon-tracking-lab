"""Signed tracking-error contracts and single-Run causal research tables.

This is an offline preparation utility, not a controller or training framework.
Only recorded errors are decoded: physical truth and absolute metrics stay separate.
"""
from bisect import bisect_right
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import Run, SourceIndex, finite_vector, prepare, _sha


_ERROR_BASE = ['run_id', 'source_time', 'arrival_monotonic', 'clock', 'frame_id',
               'controller_type', 'task_id', 'error_available', 'error_reason',
               'robot_state_time', 'prediction_reference_time', 'recorded_task_error',
               'safe_velocity']


def _contract(run):
    config = run.configuration or {}
    system = config.get('system', {})
    parameters = config.get('context', {}).get('control', {})
    controller = (system.get('strategy') or {}).get('controller')
    legacy = controller is None
    controller = controller or {'type': parameters.get('controller_type')}
    kind = controller.get('type')
    task = controller.get('task') or {}
    task_id = task.get('type', 'cartesian' if kind == 'jacobian' else None)
    result = {'supported': False, 'controller_type': kind, 'task_id': task_id,
              'components': {}, 'semantics': 'controller_estimate_predicted_reference',
              'reference': 'Estimated robot pose vs predicted reference, not ground truth',
              'controller_parameters': deepcopy(controller.get('parameters', {})),
              'sources': ['robot_control/tracking/velocity_task.py',
                          'robot_control/tracking/task_space_error.py',
                          'robot_models/task_space/distance_pointing.py',
                          'robot_models/task_space/pose_error.py']}
    try:
        if kind not in ('jacobian', 'weighted_least_squares', 'mpc'):
            raise ValueError('controller error semantics are not supported')
        if kind == 'mpc':
            result['reference'] += '; initial horizon error at evaluation_time (not diagnostic lookahead pose)'
        else:
            result['reference'] += '; selected reference at evaluation_time + lookahead'
        if task_id == 'distance_pointing' and kind != 'jacobian':
            geometry = {'radius': parameters.get('tracking_radius'),
                        'forward_axis_local': parameters.get('tracking_forward_axis'),
                        'tangent_axis_local': parameters.get('tracking_up_axis')}
            geometry.update({key: task.get('parameters', {})[key] for key in geometry
                             if key in task.get('parameters', {})})
            if geometry['radius'] is None or not math.isfinite(geometry['radius']) or geometry['radius'] <= 0:
                raise ValueError('frozen radius unavailable/invalid')
            forward = finite_vector(geometry['forward_axis_local'], 3)
            tangent = finite_vector(geometry['tangent_axis_local'], 3)
            if np.linalg.norm(forward) == 0 or np.linalg.norm(np.cross(forward, tangent)) == 0:
                raise ValueError('frozen pointing axes invalid')
            result['geometry'] = geometry
            result['components'] = {
                'radial_error_m': {'unit': 'm', 'meaning': 'range minus radius; positive too far',
                                   'coordinates': 'scalar distance in telemetry frame'},
                'pointing_tangent_1_rad': {'unit': 'rad', 'meaning': 'first spherical-log chart coordinate',
                                          'coordinates': 'tracking-local projected tangent axis'},
                'pointing_tangent_2_rad': {'unit': 'rad', 'meaning': 'second spherical-log chart coordinate',
                                          'coordinates': 'tracking-local forward cross tangent axis'}}
            result['chart_warning'] = 'Antipodal escape chart; WLS may select its sign-flipped alternative. No interpolation.'
        elif task_id == 'cartesian':
            selection = task.get('parameters', {}).get('selection_matrix', controller.get('task_selection'))
            # The owner's shared selection comes from context axes if not embedded.
            if selection is None and (legacy or task):
                axes = parameters.get('controller_task_axes', [])
                if axes and all(type(i) is int and 0 <= i < 6 for i in axes):
                    selection = np.eye(6)[axes]
            selection = np.asarray(selection, dtype=float)
            if (selection.ndim != 2 or selection.shape[1] != 6 or not len(selection)
                    or not np.isfinite(selection).all()):
                raise ValueError('frozen Cartesian selection matrix unavailable/invalid')
            result['selection_matrix'] = selection.tolist()
            result['pose_sign'] = 1 if kind == 'jacobian' else -1
            for i, row in enumerate(selection):
                axes = np.flatnonzero(row)
                if not len(axes) or (np.any(axes < 3) and np.any(axes >= 3)):
                    raise ValueError('unsupported zero or mixed metre/radian Cartesian selection row')
                linear = bool(axes[0] < 3)
                unit = 'm' if linear else 'rad'
                group = 'position' if linear else 'rotation'
                if len(axes) == 1 and row[axes[0]] == 1:
                    name = f'{group}_{"xyz"[axes[0] % 3]}_error_{unit}'
                else:
                    name = f'{group}_task_row_{i}_error_{unit}'
                if name in result['components']:
                    name = f'{group}_task_row_{i}_error_{unit}'
                result['components'][name] = {'unit': unit, 'selection_row': row.tolist(),
                    'coordinates': 'external telemetry frame',
                    'meaning': 'S [desired-current position, R Log(R.T R_des)] times pose_sign'}
        else:
            raise ValueError('task error contract is not supported')
        result['supported'] = True
        result['reason'] = None
    except (ValueError, TypeError) as error:
        result['supported'] = False
        result['reason'] = str(error)
    return result


def _context(run, contract):
    config = run.configuration or {}
    system = config.get('system', {})
    streams = run.streams()
    availability = dict(zip(streams.stream, streams.status)) if len(streams) else {}
    status = run._artifact(run.metadata.get('artifacts', {}).get('status.json')) or {}
    return {'run_id': run.metadata['run_id'], 'execution_status': run.metadata.get('execution_status'),
            'acceptance': run.metadata.get('acceptance'),
            'safety_status': status.get('safety_status'), 'acceptance_gates': status.get('acceptance_gates'),
            'runtime': deepcopy(system.get('runtime', system.get('manifest', {}).get('runtime', {}))),
            'control_publish_commands': config.get('context', {}).get('control', {}).get('publish_commands'),
            'command_availability': availability.get('command', 'missing'),
            'missing_streams': [name for name, value in availability.items() if value == 'missing'],
            'empty_streams': [name for name, value in availability.items() if value == 'empty'],
            'scoring_window': run.scoring_window, 'task_id': contract['task_id'],
            'source_provenance': deepcopy(run.metadata.get('source_provenance')),
            'configuration_reference': deepcopy(run.metadata.get('configuration')),
            'training_approved': None}


def tracking_errors(run):
    """Decode signed recorded task components, preserving missing/invalid decisions."""
    contract = _contract(run)
    components = list(contract['components'])
    records = run.records('control') if 'control' in run.metadata['streams'] else []
    rows = []
    for record in records:
        data = record['data']
        row = {key: record.get(key) for key in ['source_time','arrival_monotonic','clock','frame_id']}
        row.update(run_id=run.metadata['run_id'], controller_type=contract['controller_type'],
                   task_id=contract['task_id'], robot_state_time=data.get('robot_state_time'),
                   prediction_reference_time=data.get('prediction_reference_time'),
                   recorded_task_error=deepcopy(data.get('task_error')),
                   safe_velocity=deepcopy(data.get('safe_velocity')))
        reason = contract.get('reason')
        if not reason and not data.get('valid', False):
            reason = data.get('reason') or 'invalid control decision'
        if not reason and not record.get('frame_id'):
            reason = 'unspecified telemetry frame'
        values = None
        if not reason:
            try:
                values = finite_vector(data.get('task_error'), len(components))
            except (ValueError, TypeError):
                reason = 'missing, nonfinite or incompatible task_error vector'
        row.update(error_available=reason is None, error_reason=reason)
        row.update({name: float(values[i]) if reason is None else np.nan
                    for i,name in enumerate(components)})
        rows.append(row)
    table = pd.DataFrame(rows, columns=_ERROR_BASE + components)
    table.attrs = {'task_contract': contract, 'run_context': _context(run, contract),
                   'source_time_semantics': 'controller telemetry publication/header simulation epoch, seconds',
                   'ordering': 'original recorded arrival order',
                   'available': bool(rows) and any(row['error_available'] for row in rows)}
    return table


def _prepared_records(records, window, max_skew):
    # Reuse the authoritative sort/duplicate/fault logic; no new timestamp parser.
    times = [r['source_time'] for r in records if isinstance(r.get('source_time'), (int,float))
             and math.isfinite(r['source_time'])]
    start, end = window if window is not None else ((min(times), max(times)) if times else (0.,0.))
    _, selected, stats = prepare(records, start, end, max_skew)
    return selected, stats


def _causal(index, time, arrival, skew):
    """Bounded backward lookup under two separate clock-domain inequalities.

    This is intentionally different from offline symmetric nearest alignment.
    Preparation is shared. Never subtract arrival from simulation source time.
    """
    if arrival is None or not math.isfinite(arrival):
        return None, 'anchor Recorder arrival unavailable'
    i = bisect_right(index.times, time) - 1
    while i >= 0 and time - index.times[i] <= skew + 1e-12:
        record = index.records[i]
        received = record.get('arrival_monotonic')
        if received is not None and math.isfinite(received) and received <= arrival:
            return record, None
        i -= 1
    return None, 'no source-past observation serviced by Recorder within max_skew'


def _future(index, time, anchor, skew, frame):
    if not index.times:
        return None, 'missing error observations'
    # Same floating arithmetic tolerance as the existing SourceIndex skew guard;
    # preserves original query/observation epochs, not a timestamp rewrite.
    if time < index.times[0] - 1e-12 or time > index.times[-1] + 1e-12:
        return None, 'outside observations'
    try:
        record = index.nearest(time, skew)
    except ValueError as error:
        return None, str(error)
    if record['source_time'] <= anchor:
        return record, 'matched label must be strictly future'
    row = record['data']
    if not row['error_available']:
        return record, row['error_reason']
    if not frame or record.get('frame_id') != frame:
        return record, 'incompatible error frames'
    return record, None


def build_tracking_dataset(run, *, horizon_s, max_skew, feature_streams=('robot_estimate','target_estimate'),
                           scored=True):
    """Build one Run's current error/command/state features and future error labels.

    StateEstimate features retain intact mean vectors, never guessed state layouts.
    Per-stream source/arrival/frame/reason columns are metadata, not model features.
    Future labels are nearest *published observed errors*, not physical truth.
    Missing rows remain present; sample_complete is not training/safety approval.
    """
    if not isinstance(run, Run):
        raise TypeError('build_tracking_dataset requires a single Run')
    if any(isinstance(v,bool) or not math.isfinite(v) or v <= 0 for v in [horizon_s,max_skew]):
        raise ValueError('horizon_s and max_skew must be finite positive seconds')
    if isinstance(feature_streams,str) or len(set(feature_streams)) != len(feature_streams):
        raise ValueError('feature_streams must be a sequence of unique StateEstimate stream names')
    errors = run.tracking_errors()
    components = list(errors.attrs['task_contract']['components'])
    features = ['feature_' + name for name in components] + ['feature_safe_velocity']
    features += ['feature_' + name for name in feature_streams]
    labels = ['label_' + name for name in components]
    metadata = {'task_contract': deepcopy(errors.attrs['task_contract']),
        'run_context': deepcopy(errors.attrs['run_context']), 'feature_columns': features,
        'label_columns': labels,
        'label_semantics': 'future_published_controller_estimate_predicted_reference',
        'availability_policy': 'source_time_and_recorder_arrival',
        'runtime_availability_proven': False,
        'timestamp_semantics': {
            'source_time': 'controller telemetry publication simulation epoch, seconds',
            'arrival_monotonic': 'Recorder callback-entry host monotonic seconds; separate clock domain',
            'requested_label_time': 'source_time + horizon_s, simulation seconds',
            'label_time': 'matched future telemetry publication simulation epoch, seconds',
            'robot_state_time': 'recorded input state simulation epoch; negative means absent',
            'prediction_reference_time': 'recorded forecast reference simulation epoch; negative means absent',
            'label_robot_state_time': 'matched label input state simulation epoch',
            'label_prediction_reference_time': 'matched label forecast reference simulation epoch'},
        'availability_limit': 'Recorder callback ordering is not controller input availability; exact evaluation time unrecorded',
        'preparation_code_sha256': _sha(Path(__file__)),
        'transformation': {'operation': 'tracking error learning samples', 'horizon_s': horizon_s,
                          'max_skew': max_skew, 'feature_streams': list(feature_streams), 'scored': scored,
                          'label_method': 'nearest future published error; no interpolation'},
        'preparation': {}, 'unavailable_reason': None}
    window = run.scoring_window if scored else None
    reason = errors.attrs['task_contract'].get('reason')
    if not reason and errors.empty:
        reason = 'missing or empty control telemetry'
    if not reason and scored and window is None:
        reason = 'recorded scoring window unavailable; choose scored=False explicitly'
    if reason:
        table = pd.DataFrame(columns=['run_id','source_time'] + features + labels)
        metadata['unavailable_reason'] = reason
        metadata['column_roles'] = {c:'metadata' for c in table.columns}
        table.attrs = metadata
        return table
    records = [{key: row[key] for key in ['source_time','arrival_monotonic','clock','frame_id']} |
               {'data':row} for row in errors.to_dict('records')]
    anchors, stats = _prepared_records(records, window, max_skew)
    metadata['preparation']['control'] = stats
    index = SourceIndex(anchors)
    state_indexes = {}
    for name in feature_streams:
        if name not in ('robot_estimate','target_estimate'):
            raise ValueError('feature_streams currently supports normalized robot_estimate and target_estimate')
        observations = run.records(name) if name in run.metadata['streams'] else []
        # Scoring restricts anchors/labels; genuine past history may precede it.
        selected, stats = _prepared_records(observations, None, max_skew)
        state_indexes[name] = SourceIndex(selected)
        metadata['preparation'][name] = stats
    rows = []
    for anchor in anchors:
        error = anchor['data']
        time, arrival = anchor['source_time'], anchor['arrival_monotonic']
        row = {'run_id':run.metadata['run_id'], 'source_time':time,
               'arrival_monotonic':arrival, 'frame_id':anchor.get('frame_id'),
               'task_id':error['task_id'], 'robot_state_time':error['robot_state_time'],
               'prediction_reference_time':error['prediction_reference_time']}
        row.update({'feature_'+name:error[name] for name in components})
        row['feature_safe_velocity'] = None
        reasons = [error['error_reason']] if not error['error_available'] else []
        if error['error_available']:
            try:
                velocity = np.asarray(error['safe_velocity'],dtype=float)
                if velocity.ndim != 1 or not velocity.size or not np.isfinite(velocity).all():
                    raise ValueError('invalid safe velocity')
                row['feature_safe_velocity'] = velocity.tolist()
            except (ValueError,TypeError):
                reasons.append('computed safe velocity unavailable')
        for name, source in state_indexes.items():
            observed, missing = _causal(source, time, arrival, max_skew)
            value = None
            if observed is not None:
                try:
                    vector = np.asarray(observed['data']['mean'],dtype=float)
                    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                        raise ValueError('invalid estimate mean')
                    value = vector.tolist()
                except (KeyError,ValueError,TypeError):
                    missing = 'estimate mean unavailable or invalid'
            row['feature_'+name] = value
            row[name+'_source_time'] = observed['source_time'] if observed else None
            row[name+'_arrival_monotonic'] = observed['arrival_monotonic'] if observed else None
            row[name+'_frame_id'] = observed.get('frame_id') if observed else None
            row[name+'_reason'] = missing
            if missing:
                reasons.append(name + ': ' + missing)
        query = time + horizon_s
        future, missing = _future(index, query, time, max_skew, anchor.get('frame_id'))
        row.update(requested_label_time=query, label_time=future['source_time'] if future else None,
                   label_run_id=run.metadata['run_id'] if future else None,
                   label_robot_state_time=future['data']['robot_state_time'] if future else None,
                   label_prediction_reference_time=future['data']['prediction_reference_time'] if future else None,
                   label_available=missing is None, label_reason=missing,
                   features_complete=not reasons, feature_missing_reasons=reasons,
                   sample_complete=not reasons and missing is None)
        row.update({'label_'+name:future['data'][name] if missing is None else np.nan for name in components})
        rows.append(row)
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['run_id','source_time'] + features + labels)
    metadata['column_roles'] = {name: 'feature' if name in features else (
        'future_label' if name in labels else 'metadata') for name in table}
    metadata['units'] = {prefix+name:value['unit'] for name,value in errors.attrs['task_contract']['components'].items()
                         for prefix in ['feature_','label_']}
    metadata['units'].update({name:'owner-defined mixed vector; original ordering' for name in features if name not in metadata['units']})
    metadata['coverage'] = {'anchors':len(table), 'labels_available':int(table.label_available.sum()) if rows else 0,
                            'features_complete':int(table.features_complete.sum()) if rows else 0}
    table.attrs = metadata
    return table


def _causal_feature_inventory(run, *, components, horizon_s, context_mode, history_steps=0):
    from robot_control.learning import context_contract, feature_dictionary
    from .tracking_prediction import contract_from_run
    import json
    if context_mode not in ('auto','publication','context'):
        raise ValueError('context_mode must be auto, publication or context')
    records = run.records('control') if 'control' in run.metadata['streams'] else []
    contexts = []
    for record in records:
        raw = record['data'].get('inference_context_json')
        try:context = json.loads(raw) if raw else None
        except (ValueError,TypeError):context = {'available':False,'reason':'malformed inference context'}
        if context is not None and not isinstance(context, dict):
            context = {'available':False,'reason':'malformed inference context'}
        contexts.append(context)
    use_context = context_mode == 'context' or (context_mode == 'auto' and any(contexts))
    available = [c for c in contexts if c and c.get('available')] if use_context else []
    if use_context:
        if not available:raise ValueError('exact inference context unavailable; no publication fallback')
        contract = context_contract(available[0],horizon_s=horizon_s,components=components)
        extra_units, definitions = {}, {}
        for c in available:
            for n,u in c['feature_units'].items():extra_units.setdefault(n,u)
            for n,d in c.get('feature_definitions',{}).items():definitions.setdefault(n,d)
        dictionary = feature_dictionary(contract,extra_units=extra_units,
            feature_definitions=definitions,history_steps=history_steps)
        for name, descriptor in dictionary.items():
            if descriptor.get('derived_history'):
                descriptor.update(available=None, available_records=None,
                    reason='derived causally; availability evaluated per event across history barriers')
                continue
            count = sum(name in c['features'] for c in available)
            descriptor.update(available_records=count, available_context_records=len(available))
            descriptor['available'] = count > 0
            if count == 0:
                descriptor['reason'] = descriptor.get('reason') or 'required feature not recorded in this Run'
    else:
        contract = contract_from_run(run,horizon_s=horizon_s,components=components)
        dictionary = feature_dictionary(contract,history_steps=history_steps)
        for d in dictionary.values():
            d['inference_availability'] = 'historical publication proxy; runtime availability unverified'
    return contract,records,contexts,use_context,dictionary


def causal_feature_dictionary(run, *, horizon_s, components=None, history_steps=1, context_mode='auto'):
    """Discover recorded owner-defined scalars; no vector-layout decoding or joins.

    Availability is for retained context records, not proof of live completeness.
    Missing historical physical fields are absent rather than filled with zeros.
    """
    if not isinstance(run,Run):raise TypeError('a single exported Run is required')
    return _causal_feature_inventory(run,components=components,horizon_s=horizon_s,
        context_mode=context_mode,history_steps=history_steps)[-1]


def _learning_setup(run, *, features, components, horizon_s, match_tolerance_s,
                    pending_ttl_s, max_pending, context_mode):
    from robot_control.learning import (BoundModel,ModelSpec,TrackingErrorSession,
                                       feature_dictionary,CausalErrorFeatures)
    from .linear_baseline import FrozenLinear
    contract,records,contexts,use_context,dictionary = _causal_feature_inventory(
        run,components=components,horizon_s=horizon_s,context_mode=context_mode)
    contract.check_chart()
    names = tuple(contract.components) if features is None else tuple(features)
    if isinstance(features,str):raise ValueError('features must be a sequence of names')
    provisional = ModelSpec(contract,names,tuple('1' for _ in names))
    history = CausalErrorFeatures(provisional).lag
    dictionary = feature_dictionary(contract,history_steps=history) | dictionary
    missing = [name for name in names if name not in dictionary]
    if missing:
        raise ValueError('unsupported features; exact owner context required: ' + ', '.join(missing))
    bindings = tuple(dictionary[n].get('compatibility','') for n in names)
    spec = ModelSpec(contract,names,tuple(dictionary[n]['unit'] for n in names),
                     feature_contracts=bindings if any(bindings) else ())
    # Zero coefficients only register causal tickets; labels are real observations.
    collector = FrozenLinear(np.zeros((len(names),len(contract.components))),np.zeros(len(contract.components)))
    session = TrackingErrorSession(spec,predictor=BoundModel(collector,spec),enabled=True,
        match_tolerance_s=match_tolerance_s,pending_ttl_s=pending_ttl_s,max_pending=max_pending)
    return session,records,contexts,use_context,dictionary


def replay_tracking_events(run, *, features=None, components=None, horizon_s,
                           match_tolerance_s, pending_ttl_s, max_pending, scored=True,
                           context_mode='auto', session=None, include_excluded=False, observer=None):
    """Drive the canonical M3 matcher/projector, never a second label algorithm.

    New exact contexts use controller delivery epochs; legacy recordings explicitly
    use publication/source and Recorder delivery epochs, with no runtime claim.
    Optional compatible sessions permit the identical path with research models.
    All recorded producer sequences are inspected. include_excluded exposes
    metadata-only excluded decisions for recording audits, never learning inputs.
    A registered observer retains its model provenance and explicit reset markers.
    """
    from robot_control.learning import ContextShadow,ErrorObservation
    if not isinstance(run,Run):raise TypeError('a single exported Run is required')
    if observer is not None:
        if session is not None and session is not observer.session:
            raise ValueError('observer/session lifecycle differs')
        session=observer.session
    collector,records,contexts,use_context,_ = _learning_setup(run,features=features,components=components,
        horizon_s=horizon_s,match_tolerance_s=match_tolerance_s,pending_ttl_s=pending_ttl_s,
        max_pending=max_pending,context_mode=context_mode)
    if session is None:session=collector
    elif (session.spec != collector.spec or session.tolerance != match_tolerance_s
          or session.ttl != pending_ttl_s or session.capacity != max_pending):
        raise ValueError('session contract or matching policy differs from dataset')
    shadow = observer if observer is not None else ContextShadow(session)
    shadow.start_run(run.metadata['run_id'])
    window = run.scoring_window if scored else None
    if scored and window is None:raise ValueError('scoring window unavailable; choose scored=False')
    errors = run.tracking_errors().to_dict('records')
    selection_boundary = False
    # Preserve recorded delivery order; never sort scientific events to improve coverage.
    for index,(record,context) in enumerate(zip(records,contexts)):
        source = (context.get('inference_time') if context else None) if use_context else record['source_time']
        # Keep unknown-context decisions explicitly unclassified, rather than
        # inventing an evaluation/inference epoch from publication time.
        selected = window is None or source is None or window[0] <= source <= window[1]
        observation = None
        boundary = None
        if selected and selection_boundary:
            boundary = shadow.barrier('learning selection boundary')
            selection_boundary = False
        if not selected:
            # Only sequence metadata is consumed: no feature history, observation,
            # label matching, TTL advancement or model invocation outside selection.
            continuity = shadow.observe_sequence(context or {}) if use_context else {}
            selection_boundary = True
            if not include_excluded:continue
            report = {'updates':[], 'prediction':{'status':'excluded','forecast':None},
                      'continuity':continuity}
        elif use_context:
            report = shadow(context or {'available':False,'reason':'missing exact inference context'})
            if context and context.get('available'):
                try:
                    observation = ErrorObservation(run.metadata['run_id'],session.spec.contract,
                        context['evaluation_time'],context['inference_monotonic'],
                        [context['features'][n] for n in session.spec.contract.components])
                except (ValueError,KeyError,TypeError):pass
        else:
            row = errors[index]
            if row['error_available'] and row['frame_id']==session.spec.contract.frame_id:
                observation = ErrorObservation(run.metadata['run_id'],session.spec.contract,
                    row['source_time'],row['arrival_monotonic'],[row[n] for n in session.spec.contract.components])
                report = shadow.event(observation)
            else:
                report = shadow.barrier(row['error_reason'] or 'incompatible frame')
        if boundary is not None:
            report['discarded'] = report.get('discarded',0) + boundary['discarded']
            report['barrier'] = True
            report['selection_boundary'] = True
        yield {'event_index':index,'source_time':source,'publication_time':record['source_time'],
               'selected':selected,
               'observation':observation,
               'context_mode':'context' if use_context else 'publication',
               'context_sequence':context.get('context_sequence') if context else None,
               'clock_session':context.get('clock_session') if context else None,
               'inference_monotonic':context.get('inference_monotonic') if context else None,
               'robot_state_time':context.get('robot_state_time') if context else None,
               'prediction_reference_time':context.get('prediction_reference_time') if context else None,
               'reference_sample_time':context.get('reference_sample_time') if context else None,
               'previous_command_time':context.get('previous_command_time') if context else None,
               **report}
        if observer is not None and context and context.get('learning_reset_after') is True:
            shadow.start_run(run.metadata['run_id'])


def build_causal_tracking_dataset(run, *, features=None, components=None, horizon_s,
                                 match_tolerance_s, pending_ttl_s, max_pending, scored=True,
                                 context_mode='auto'):
    """Flat numeric X/y with explicit missingness, using actual M3 supervision.

    This complements (does not replace) build_tracking_dataset's nearest analysis.
    Run/epoch/diagnostic columns remain metadata, not automatically model inputs.
    """
    options=dict(features=features,components=components,horizon_s=horizon_s,
        match_tolerance_s=match_tolerance_s,pending_ttl_s=pending_ttl_s,max_pending=max_pending,
        scored=scored,context_mode=context_mode)
    setup={k:v for k,v in options.items() if k!='scored'}
    session,_,_,use_context,dictionary = _learning_setup(run,**setup)
    names = list(session.spec.feature_names)
    labels = ['label_'+n for n in session.spec.contract.components]
    rows,tickets = [],{}
    continuity_segment = 0
    barrier_after = False
    completeness = dict(sequence_gaps=0, duplicate_or_reordered=0, sequence_fields_present=0,
                        sequenced_records=0, unavailable_records=0, invalid_records=0,
                        recorded_decisions=0, prefix_and_tail_complete=False,
                        scope='all recorded producer decisions in Recorder order; no proof of unrecorded prefix/tail or live model parity')
    excluded = unclassified = 0
    for event in replay_tracking_events(run,session=session,include_excluded=True,**options):
        prediction = event['prediction'];forecast = prediction.get('forecast')
        continuity = event.get('continuity', {})
        status = continuity.get('status','unavailable')
        completeness['recorded_decisions'] += 1
        completeness['sequence_gaps'] += continuity.get('missing_events',0)
        completeness['duplicate_or_reordered'] += int(status == 'duplicate_or_reordered')
        completeness['sequence_fields_present'] += int(event['context_sequence'] is not None)
        completeness['sequenced_records'] += int(status in ('first_observed','contiguous','gap'))
        completeness['unavailable_records'] += int(status == 'unavailable')
        completeness['invalid_records'] += int(bool(continuity.get('reason')))
        if not event['selected']:
            excluded += 1
            continue
        unclassified += int(event['source_time'] is None)
        if barrier_after or event.get('barrier') or continuity.get('status') == 'gap':continuity_segment += 1
        post_barrier=event.get('post_inference_barrier') or {}
        barrier_after=bool(post_barrier)
        row = {'run_id':run.metadata['run_id'],'source_time':event['source_time'],
               'publication_time':event['publication_time'],
               'evaluation_time':event['observation'].source_time if event['observation'] else None,
               'event_index':event['event_index'],'ticket':forecast.ticket if forecast else None,
               **{n:event.get(n) for n in ['context_sequence','clock_session','inference_monotonic',
                   'robot_state_time','prediction_reference_time','reference_sample_time','previous_command_time']},
               'continuity_status':continuity.get('status','unavailable'),
               'missing_context_events':continuity.get('missing_events',0),
               'continuity_segment':continuity_segment,
               'selection_boundary':event.get('selection_boundary',False),
               'barrier_after':barrier_after,
               'features_complete':forecast is not None,'feature_reason':prediction.get('reason'),
               'label_available':False,'label_time':None,'label_arrival':None,
               'label_event_index':None,'label_reason':'pending at recording end' if forecast else 'anchor not issued'}
        row.update({n:float(forecast.X[0,i]) if forecast else np.nan for i,n in enumerate(names)})
        row.update({n:np.nan for n in labels})
        rows.append(row)
        if forecast:tickets[forecast.ticket]=row
        for update in event['updates'] + prediction.get('expired',[]):
            f = update.get('forecast');matched = tickets.get(f.ticket) if f is not None else None
            if matched is None:continue
            if update['status'] in ('supervised','updated'):
                obs = update['observation']
                matched.update(label_available=True,label_time=obs.source_time,label_arrival=obs.delivered_at,
                               label_event_index=event['event_index'],label_reason=None)
                matched.update({name:float(obs.values[i]) for i,name in enumerate(labels)})
            else:matched['label_reason'] = update.get('reason') or update['status']
        if prediction.get('evicted') is not None:
            tickets[prediction['evicted'].ticket]['label_reason']='pending capacity eviction'
        if event.get('discarded') or post_barrier.get('discarded'):
            pending_ids={f.ticket for f in session.pending}
            for ticket,previous in tickets.items():
                if ticket not in pending_ids and not previous['label_available'] and previous['label_reason']=='pending at recording end':
                    previous['label_reason']='compatibility/continuity barrier'
    table = pd.DataFrame(rows,columns=['run_id','source_time','publication_time','evaluation_time','event_index','ticket',
        'context_sequence','clock_session','inference_monotonic','robot_state_time','prediction_reference_time',
        'reference_sample_time','previous_command_time','continuity_status','missing_context_events','continuity_segment',
        'selection_boundary','barrier_after',*names,*labels,
        'features_complete','feature_reason','label_available','label_time','label_arrival','label_event_index','label_reason'])
    table['sample_complete'] = table.features_complete & table.label_available
    completeness['status'] = ('gaps_detected' if completeness['sequence_gaps'] else
        'duplicate_or_reordered' if completeness['duplicate_or_reordered'] else
        'contiguous_observed_interval' if completeness['recorded_decisions'] and not (
            completeness['unavailable_records'] or completeness['invalid_records']) else 'unavailable')
    table.attrs={'feature_columns':names,'label_columns':labels,'label_policy':'first_forward_on_delivery',
        'feature_dictionary':{n:dictionary[n] for n in names},
        'units':{n:dictionary[n]['unit'] for n in names} | dict(zip(labels,session.spec.contract.units)),
        'contract':vars(session.spec.contract),'run_context':_context(run,_contract(run)),
        'context_mode':'context' if use_context else 'publication',
        'label_semantics':'future observed signed controller error, not physical truth',
        'timestamp_semantics':{'source_time':'inference epoch in exact-context mode; publication epoch in legacy mode',
            'publication_time':'original recorded header simulation epoch',
            'evaluation_time':'observed error evaluation epoch; publication proxy in legacy mode',
            'label_time':'matched observed error source/evaluation epoch in selected mode',
            'label_arrival':'controller monotonic delivery in context mode; Recorder monotonic in legacy mode'},
        'runtime_parity_verified':False,
        'feature_contracts':list(session.spec.feature_contracts),
        'context_completeness':completeness,
        'selection':{'retained_decisions':len(table), 'excluded_decisions':excluded,
            'retained_unknown_epoch':unclassified,
            'scope':'selected learning decisions only; excluded observations never supply features or labels'},
        'parity_evidence':'same canonical projector/matcher on retained context trace; live model execution unverified',
        'transformation':options,'preparation_code_sha256':_sha(Path(__file__)),
        'coverage':{'anchors':len(table),'issued':session.stats['issued'],
                    'labels_available':int(table.label_available.sum()),'pending':len(session.pending),
                    'expired':session.stats['expired'],'evicted':session.stats['evicted']},
        'column_roles':{n:'feature' if n in names else 'future_label' if n in labels else 'metadata' for n in table}}
    return table
