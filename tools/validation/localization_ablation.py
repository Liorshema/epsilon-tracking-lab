"""Read-only localization ablation evidence. Never starts ROS or changes Run artifacts.

Use --run PATH for a single historical Run, or --off PATH --on PATH for a pair.
Saved Runner metrics/acceptance remain authoritative; added summaries are sampled
diagnostics, not new acceptance gates or a comparison ranking.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import yaml

from robot_control.factory.project_configuration import configured_control
from robot_experiments.metrics.alignment import statistics


def read(path):
    return json.loads(path.read_text())


def records(directory, stream):
    path = directory / 'telemetry' / (stream + '.jsonl')
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def in_window(record, start, end):
    t = record.get('source_time')
    return isinstance(t, (int, float)) and np.isfinite(t) and start <= t <= end


def observed_errors(rows, controller, start, end):
    task = controller.get('task', {})
    if task.get('type') != 'distance_pointing':
        return dict(available=False, reason='Recorded task is not Distance + Pointing')
    radial, pointing = [], []
    rejected = 0
    for row in rows:
        if not in_window(row, start, end):
            continue
        data = row['data']
        try:
            error = np.asarray(data['task_error'], dtype=float)
            if not data.get('valid') or error.shape != (3,) or not np.isfinite(error).all():
                raise ValueError('Invalid recorded task error')
            radial.append(abs(float(error[0])))
            pointing.append(float(np.linalg.norm(error[1:])) * 180 / np.pi)
        except (KeyError, ValueError, TypeError):
            rejected += 1
    return dict(distance_error=statistics(radial, 'm'), pointing_error=statistics(pointing, 'deg'),
                excluded_records=rejected,
                semantics='Recorded controller error against estimated robot and selected predicted reference; not truth')


def localization_diagnostics(rows, measurements, start, end):
    snapshots = []
    for row in rows:
        parsed = row['data'].get('parsed', {})
        if not isinstance(parsed, dict):
            continue
        time = parsed.get('time')
        if not isinstance(time, (int, float)) or not np.isfinite(time):
            continue
        loc = parsed.get('localization')
        if isinstance(loc, dict):
            snapshots.append(dict(time=time, **loc))
    selected = [s for s in snapshots if start <= s['time'] <= end]
    before = [s for s in snapshots if s['time'] < start]
    bracket = ([before[-1]] if before else []) + selected
    resets = any(any(b.get(k, 0) < a.get(k, 0) for k in ('updates', 'rejected', 'recoveries'))
                 for a, b in zip(snapshots, snapshots[1:]))
    return dict(measurement_count_total=len(measurements),
                measurement_count_scoring=sum(in_window(r, start, end) for r in measurements),
                diagnostics_available=bool(snapshots), counter_reset_detected=resets,
                last_cumulative_snapshot=snapshots[-1] if snapshots else None,
                scoring_counter_bracket=([bracket[0], bracket[-1]] if bracket else []),
                sampled_nis=statistics([s['nis'] for s in selected
                    if isinstance(s.get('nis'), (int, float)) and np.isfinite(s['nis'])], '1'),
                trusted_diagnostic_samples=sum(s.get('trusted') is True for s in selected),
                diagnostic_samples_scoring=len(selected),
                caveat='Periodic snapshots repeat the latest NIS; counters are cumulative. Brackets are not exact scoring-boundary counts; unavailable is not zero rejection.')


def command_bounds(rows, safety, start, end):
    lower = np.asarray(safety['velocity']['lower'], float)
    upper = np.asarray(safety['velocity']['upper'], float)
    peak = None
    excess = None
    valid = malformed = active = 0
    reasons = Counter()
    for row in rows:
        if not in_window(row, start, end):
            continue
        data = row['data']
        if not data.get('valid'):
            reasons[str(data.get('reason', 'invalid'))] += 1
            continue
        try:
            v = np.asarray(data['safe_velocity'], float)
            if v.shape != lower.shape or not np.isfinite(v).all():
                raise ValueError('Invalid recorded velocity')
            over = np.maximum(0., np.maximum(lower-v, v-upper))
            peak = np.abs(v) if peak is None else np.maximum(peak, np.abs(v))
            excess = over if excess is None else np.maximum(excess, over)
            valid += 1
            active += int(data.get('active_bounds', 0) > 0)
        except (KeyError, ValueError, TypeError):
            malformed += 1
    return dict(lower=lower.tolist(), upper=upper.tolist(),
                ordering='base linear m/s, base yaw rad/s, then configured joints rad/s',
                valid_samples=valid, malformed_samples=malformed,
                peak_abs_safe_velocity=None if peak is None else peak.tolist(),
                max_bound_excess=None if excess is None else excess.tolist(),
                fraction_with_reported_active_bounds=active/valid if valid else None,
                invalid_reasons=dict(reasons),
                caveat='Sampled final commands, not physical speed acceptance or recomputed state-dependent optimization bounds')


def summarize(directory):
    directory = directory.expanduser().resolve()
    status = read(directory / 'status.json')
    resolved = read(directory / 'resolved_configuration.json')
    metadata = read(directory / 'metadata.json')
    if metadata['run_id'] != status['run_id']:
        raise ValueError('Run metadata/status identity mismatch')
    saved = read(directory / 'metrics.json')
    window = saved['evaluation_window']
    start, end = float(window['start']), float(window['end'])
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError('Invalid saved scoring window')
    context = resolved['context']
    config = configured_control(context['control'], context['description'], resolved['system']['strategy'])
    controls = records(directory, 'control')
    names = ('robot_position_error', 'robot_yaw_error', 'robot_joint_error', 'target_position_error',
             'tracking_distance', 'pointing_error', 'joint_speed_violation', 'joint_position_violation')
    metrics = {k: saved.get('metrics', {}).get(k, dict(available=False, reason='Not recorded')) for k in names}
    # Preserve original units and values; a separate degree display avoids changing stored metrics.
    degrees = {k: {stat: metrics[k][stat] * 180 / np.pi
                  for stat in ('mean', 'max', 'rmse') if metrics[k].get(stat) is not None}
               for k in ('robot_yaw_error', 'pointing_error') if metrics[k].get('unit') == 'rad'}
    return dict(directory=str(directory), run_id=status['run_id'],
                experiment=metadata.get('experiment_identity'), seed=metadata.get('seed'),
                git=metadata.get('git'), execution_status=status['execution_status'],
                authoritative_acceptance=status.get('acceptance'),
                authoritative_safety=status.get('safety_status'), cleanup=status.get('cleanup'),
                scoring_window=window, saved_metrics=metrics, angular_display_deg=degrees,
                robot_joint_error_semantics='RMSE of per-sample joint-error vector norm, not mean per-joint RMSE',
                observed_tracking=observed_errors(controls, config['controller'], start, end),
                localization=localization_diagnostics(records(directory, 'diagnostics'),
                    records(directory, 'localization_measurement'), start, end),
                controller_bounds=command_bounds(controls, config['safety'], start, end),
                wls_parameters=config['controller']['parameters'],
                physical_metric_basis='Existing Runner FK from base truth and measured joints; saved source-time matching contract',
                metric_contract=saved.get('contract'))


def normalized(value):
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        if '/inputs/' in value:
            return '<inputs>/' + value.split('/inputs/')[-1]
        if value.endswith('/physics'):
            return '<run>/physics'
    return value


def difference(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        output = []
        for key in sorted(a.keys() | b.keys()):
            at = path + '.' + key if path else key
            if key not in a or key not in b:
                output.append(dict(path=at, off=a.get(key), on=b.get(key)))
            else:
                output.extend(difference(a[key], b[key], at))
        return output
    return [] if a == b else [dict(path=path, off=a, on=b)]


def pair_check(off, on):
    def inputs(directory):
        return {p.name: normalized(yaml.safe_load(p.read_text()))
                for p in directory.joinpath('inputs').glob('*.yaml')}
    delta = difference(inputs(off), inputs(on))
    expected = {
        'estimation.yaml.estimation_node.ros__parameters.localization_enabled',
        'localization_sensor.yaml.localization_sensor.enabled',
    }
    differences_valid = ({r['path'] for r in delta} == expected
                         and all(r['off'] is False and r['on'] is True for r in delta))
    metadata = [read(p / 'metadata.json') for p in (off, on)]
    settings = []
    for m in metadata:
        study = m['experiment_definition']['definition']['experiment']
        settings.append({k: study.get(k) for k in ('duration', 'settling_time', 'seeds', 'execution', 'runtime')})
    seeds = [m.get('seed') for m in metadata]
    gates = dict(only_expected_input_differences=differences_valid,
                 same_execution_settings=settings[0] == settings[1],
                 same_seed=type(seeds[0]) is int and seeds[0] == seeds[1])
    return dict(matched_configuration=all(gates.values()), checks=gates, effective_diff=delta,
                limitation='Diagnostic ablation only; does not grant backend scientific ranking eligibility. Reactive target trajectories can differ.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--off', type=Path)
    parser.add_argument('--on', type=Path)
    parser.add_argument('--output', type=Path, help='New JSON file outside all input Run directories')
    args = parser.parse_args()
    if bool(args.run) == bool(args.off or args.on) or bool(args.off) != bool(args.on):
        parser.error('Supply --run PATH or both --off PATH --on PATH')
    paths = [args.run] if args.run else [args.off, args.on]
    paths = [p.expanduser().resolve() for p in paths]
    if args.output and any(args.output.expanduser().resolve().is_relative_to(p) for p in paths):
        parser.error('Output must be outside the immutable input Runs')
    result = dict(runs=[summarize(p) for p in paths],
                  verdict='Analysis only; localization effect requires matched completed Runs and adequate evidence')
    if args.off:
        result['pair_check'] = pair_check(*paths)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.expanduser().open('x') as handle:
            handle.write(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
