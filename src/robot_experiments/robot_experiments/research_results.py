"""Read-only residual supervision and sampled physical tracking-point evidence.

No model invocation, new label matching, recorded metric replacement or safety
acceptance. Simulation epochs and monotonic delivery epochs remain separate.
"""
from collections import Counter
import json
import math

import numpy as np

from robot_control.learning import ErrorContract, context_contract
from robot_control.residual_models import learning_configuration
from .metrics import _ordered, _transform
from .metrics.alignment import finite_vector
from .metrics.joint_diagnostics import causal_indices
from .metrics.manipulation import _records

_INVALID = (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError, FloatingPointError)


def residual_prediction_metrics(records, learning, window, run_id):
    """Summarize final recorded forecasts using their recorded supervision tickets.

    Both origin/target and actual matched observation must lie in the scored
    simulation window. Components are never pooled across units or contracts.
    Serialized supervision is authoritative; no nearest/future-label search occurs.
    """
    result = dict(available=False, components=[], reason='No matched residual forecasts',
        definition='RMSE of final recorded fused tracking-error forecast minus recorded ticket label',
        coverage=dict(issued=0, matched=0, unmatched=0, rejected=0, excluded=0,
                      control_records=0,context_records=0,missing_context_records=0,sequence_gaps=0), diagnostics={})
    counts=result['coverage']; issues=Counter()
    try:
        settings=learning_configuration(learning)
        if not settings['enabled']:
            result['reason']='Residual learning disabled / Baseline'
            return result
        low,high=map(float,window)
        if not math.isfinite(low+high) or high<=low:raise ValueError('Scoring window unavailable')
        tolerance=float(settings['match_tolerance_s'])
        if not math.isfinite(tolerance) or tolerance<=0:raise ValueError('Invalid owner match tolerance')
        if type(settings['max_pending']) is not int or settings['max_pending']<1:
            raise ValueError('Invalid owner pending capacity')
        pending={}; active_session=None; last_ticket=0; last_sequence=None; contract=None; sums=None
        for record in records:
            try:
                counts['control_records']+=1
                raw=record['data'].get('inference_context_json')
                if not raw:
                    counts['missing_context_records']+=1;continue
                c=json.loads(raw)
                if not isinstance(c,dict):raise ValueError('Malformed inference context')
                counts['context_records']+=1
                report=c.get('shadow_report')
                if not isinstance(report,dict):continue
                if report.get('run_id')!=run_id:raise ValueError('Recorded learning Run identity mismatch')
                session=c['clock_session']
                if not isinstance(session,str) or not session:raise ValueError('Clock session unavailable')
                if active_session is not None and session!=active_session:
                    result['reason']='Multiple controller clock sessions; scoring epoch ambiguous';return result
                active_session=session
                sequence=c.get('context_sequence')
                if type(sequence) is int and last_sequence is not None and sequence>last_sequence+1:
                    counts['sequence_gaps']+=sequence-last_sequence-1
                if type(sequence) is int:last_sequence=sequence
                if report.get('barrier') or (report.get('continuity') or {}).get('status') in ('gap','duplicate_or_reordered'):
                    pending.clear()
                for update in report.get('updates',[]):
                    if not isinstance(update,dict):raise ValueError('Malformed recorded supervision')
                    if update.get('status')=='failed':
                        issues['recorded supervision failure']+=1
                        if not all(k in update for k in ('ticket','label_time','label_delivered_at','label_values')):
                            continue
                    elif update.get('status') not in ('updated','supervised'):
                        continue
                    f=pending.pop(update.get('ticket'),None)
                    if f is None:
                        counts['rejected']+=1;issues['missing/duplicate forecast ticket']+=1;continue
                    if f.get('excluded'):
                        continue
                    try:
                        current=context_contract(c,horizon_s=f['contract'].horizon_s,
                                                 components=f['contract'].components)
                        if current!=f['contract']:raise ValueError('Incompatible label error contract')
                        time=float(update['label_time']); delivered=float(update['label_delivered_at'])
                        if (not math.isfinite(time+delivered) or not low<=time<=high
                                or time<f['target_time']-1e-12 or time>f['target_time']+tolerance+1e-12
                                or time<=f['anchor_time'] or delivered<=f['issued_at']
                                or abs(time-float(c['evaluation_time']))>1e-12):
                            raise ValueError('Recorded supervision timing inconsistent or outside scoring window')
                        label=finite_vector(update['label_values'],len(f['contract'].components))
                        error=f['values']-label
                        with np.errstate(over='raise',invalid='raise'):
                            squared=error*error
                            total=sums+squared
                        sums=total;counts['matched']+=1
                    except _INVALID as exc:
                        counts['rejected']+=1;issues[str(exc)]+=1
                for expired in report.get('expired',[]):pending.pop(expired.get('ticket'),None)
                pending.pop(report.get('evicted_ticket'),None)
                f=report.get('forecast')
                if not f:continue
                ticket=f['ticket']
                if type(ticket) is not int or ticket<=last_ticket:raise ValueError('Duplicate/reordered forecast ticket')
                last_ticket=ticket
                anchor,target,horizon,issued=map(float,(f['anchor_time'],f['target_time'],f['horizon_s'],f['issued_at']))
                if not np.isfinite([anchor,target,horizon,issued]).all() or abs(target-anchor-horizon)>1e-12:
                    raise ValueError('Forecast horizon inconsistent')
                if not low<=anchor<=high or target>high or target<=anchor:
                    counts['excluded']+=1
                    pending[ticket]={'excluded':True}
                    if len(pending)>settings['max_pending']:pending.pop(next(iter(pending)))
                    continue
                expected=context_contract(c,horizon_s=horizon,components=f['components'])
                recorded=ErrorContract(expected.task_id,tuple(f['components']),tuple(f['units']),
                    f['task_semantics'],f['frame_id'],horizon,f.get('chart_id'))
                recorded.check_chart()
                if recorded!=expected:raise ValueError('Incompatible forecast error contract')
                if contract is not None and contract!=recorded:
                    result['reason']='Multiple incompatible forecast error contracts in scoring window'
                    result['diagnostics']=dict(issues);return result
                contract=recorded
                count=len(contract.components)
                values=np.asarray(f['fused'],float)
                offline=np.asarray(f['offline'],float);online=np.asarray(f['online'],float)
                if (values.shape!=(1,count) or offline.shape!=(1,count) or online.shape!=(1,count)
                        or not np.isfinite(values).all()
                        or not np.array_equal(values,offline+online)):
                    raise ValueError('Malformed/inconsistent final forecast')
                if sums is None:sums=np.zeros(count)
                pending[ticket]=dict(contract=contract,anchor_time=anchor,target_time=target,
                                     issued_at=issued,values=values[0])
                counts['issued']+=1
                if len(pending)>settings['max_pending']:
                    pending.pop(next(iter(pending)));issues['recorded pending history exceeds owner capacity']+=1
                if report.get('post_inference_barrier'):pending.clear()
            except _INVALID as exc:
                counts['rejected']+=1;issues[str(exc)]+=1
        counts['unmatched']=counts['issued']-counts['matched']
        result['diagnostics']=dict(issues)
        if counts['matched']:
            result.update(available=True,reason=None,contract=vars(contract),horizon_s=contract.horizon_s,
                components=[dict(name=name,unit=unit,rmse=float(math.sqrt(value/counts['matched'])),
                                 sample_count=counts['matched'])
                            for name,unit,value in zip(contract.components,contract.units,sums)])
    except _INVALID as exc:result['reason']=str(exc)
    return result


def physical_tracking_trajectory(base_records, joint_records, context, max_skew, *, strategy=None, max_points=4000):
    """Physical Distance + Pointing radius endpoint from authoritative FK.

    Each derived point retains both source epochs. Missing or stale physical
    feedback is a gap, never an estimated/commanded/desired substitute.
    """
    result=dict(records=[],coverage=dict(valid_count=0,invalid_count=0,complete_scan=True,
        max_skew=max_skew,sampled=False,reason='Physical base/joint evidence unavailable'),
        source='Physical Distance + Pointing endpoint: tracking origin + radius * world optical axis')
    try:
        from robot_bringup.factory.model_factory import create_robot_model
        from robot_description.model_parameters import robot_model_parameters_from_description
        from robot_models.whole_body.kinematics import WholeBodyKinematics
        if not math.isfinite(max_skew) or max_skew<0 or type(max_points) is not int or max_points<2:
            raise ValueError('Invalid display/alignment bounds')
        control=context['control']
        if (control.get('base_model_type')!='differential_drive'
                or control.get('manipulator_model_type')!='serial_arm'):
            raise ValueError('Physical FK unsupported for selected robot model')
        from robot_control.factory.project_configuration import configured_control
        from robot_models.task_space.distance_pointing import DistancePointingGeometry
        if strategy is None and control.get('strategy_configuration'):
            strategy=json.loads(control['strategy_configuration'])
        configured=configured_control(control,context['description'],strategy)
        task=configured['controller'].get('task') or {}
        if task.get('type')!='distance_pointing':
            raise ValueError('Actual pointing endpoint requires a frozen Distance + Pointing task')
        geometry=DistancePointingGeometry(**task['parameters'])
        model=create_robot_model(robot_model_parameters_from_description(context['description']))
        names=context['joint_names'];frame=context['world_frame']
        if not frame or len(names)!=model.manipulator.dof or len(set(names))!=len(names):
            raise ValueError('Physical joint/frame contract unavailable')
        base,rejected=_records(base_records);joints,joint_rejected=_records(joint_records)
        result['coverage']['invalid_count']=rejected+joint_rejected
        child=context.get('robot',{}).get('ground_truth_odometry',{}).get('child_frame_id')
        if not isinstance(child,str) or not child:
            raise ValueError('Physical base child frame unavailable')
        valid_joints=[]
        for r in joints:
            try:
                if r.get('units',{}).get('joint_position')!='rad' or r.get('units',{}).get('source_time')!='s':
                    raise ValueError('Physical joint units unavailable/incompatible')
                valid_joints.append((r,_ordered(r['data'],names,'position')))
            except _INVALID:result['coverage']['invalid_count']+=1
        indices=causal_indices([r['source_time'] for r,q in valid_joints],
                               [r['source_time'] for r in base],max_skew)
        rows=[]; previous=None; segment=0; previous_valid=False
        for b,index in zip(base,indices):
            if not previous_valid or (previous is not None and b['source_time']-previous>max_skew):segment+=1
            row=dict(schema_version=1,source_time=b['source_time'],frame_id=frame,units={'position':'m','source_time':'s'},
                     data={'position':None},provenance={'base_source_time':b['source_time']})
            try:
                if b.get('frame_id')!=frame:raise ValueError('Physical base frame mismatch')
                if b.get('units',{}).get('position')!='m' or b.get('units',{}).get('source_time')!='s':
                    raise ValueError('Physical base units unavailable/incompatible')
                if b['data'].get('child_frame_id')!=child:
                    raise ValueError('Physical base child frame mismatch')
                if index<0:raise ValueError('Physical joints absent, future or stale')
                joint,q=valid_joints[index]
                pose=WholeBodyKinematics.compute(model,_transform(b['data']),q)
                direction=pose[:3,:3]@geometry.axis
                row['data']['position']=(pose[:3,3]+geometry.radius*direction).tolist()
                row['provenance'].update(tracking_origin=pose[:3,3].tolist(),
                    optical_axis_world=direction.tolist(),tracking_radius_m=geometry.radius)
                row['provenance']['joint_source_time']=joint['source_time']
                result['coverage']['valid_count']+=1
            except _INVALID as exc:
                row['provenance']['unavailable']=str(exc);result['coverage']['invalid_count']+=1
            row['display_segment']=segment
            previous=b['source_time'];previous_valid=row['data']['position'] is not None
            rows.append(row)
        # Keep gap boundaries as well as real endpoints during display-only sampling.
        if len(rows)>max_points:
            # Segment identity preserves genuine gaps even when their missing row
            # is not selected; no coordinates are interpolated.
            indices=np.unique(np.linspace(0,len(rows)-1,max_points,dtype=int))
            rows=[rows[i] for i in indices];result['coverage']['sampled']=True
        result['records']=rows
        if result['coverage']['valid_count']:result['coverage']['reason']=None
    except _INVALID as exc:
        result['records']=[];result['coverage'].update(valid_count=0,reason=str(exc),complete_scan=False)
    return result
