"""Small offline GP research helpers; canonical preparation and registry stay owners.

No ROS launch, production registry writes, held-out selection, or control policy.
"""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from adaptive_tracking_gp import GaussianProcess, IndependentGaussianProcess, MAX_TRAIN
from .datasets import load_run
from .features import build_causal_tracking_dataset
from .linear_baseline import FrozenLinear

NORMAL_95 = 1.959963984540054


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def check_splits(config):
    runs, seeds = set(), set()
    if set(config['runs']) != {'train', 'validation', 'test'}:
        raise ValueError('Explicit train/validation/test splits required')
    for split, entries in config['runs'].items():
        if not entries:
            raise ValueError('Empty split: ' + split)
        for entry in entries:
            if entry['run_id'] in runs or entry['seed'] in seeds:
                raise ValueError('Duplicate Run or seed across/within splits')
            runs.add(entry['run_id']); seeds.add(entry['seed'])


def load_config(path):
    config = json.loads(Path(path).read_text())
    check_splits(config)
    if not 0 < config['search']['max_train'] <= MAX_TRAIN:
        raise ValueError('Training budget exceeds existing exact GP limit')
    for case in config['cases'].values():
        if (not case['features'] or not case['outputs']
                or not set(case['features']) <= set(config['features'])
                or not set(case['outputs']) <= set(config['components'])):
            raise ValueError('Case feature/output selection outside declared research contract')
    return config


def audit_runs(config, raw_root):
    """Audit explicit independent exports through their existing integrity owner.

    Report recorded acceptance separately. No target family, localization sensor,
    physical actuation setting or Dynamics Library revision is prescribed here.
    """
    from robot_control.learning import context_contract
    check_splits(config)
    reports, signatures = [], []
    for split, entries in config['runs'].items():
        for entry in entries:
            run = load_run(entry['run_id'], raw_root=raw_root)
            meta, resolved = run.metadata, run.configuration
            if (meta['run_id'] != entry['run_id'] or meta['seed'] != entry['seed']
                    or meta['execution_status'] != 'completed' or meta['export_status'] != 'completed'):
                raise ValueError('Run identity/seed/execution/export mismatch: ' + entry['run_id'])
            for reference in meta['artifacts'].values():
                run._file(reference)
            counts = {name: len(run.records(name)) for name in meta['streams']}
            if run.issues or not counts.get('control') or run.scoring_window is None:
                raise ValueError('Incomplete required export evidence: ' + str(run.issues))
            start, end = run.scoring_window
            if end <= start:
                raise ValueError('Empty scoring window')
            status = run._artifact(meta['artifacts']['status.json'])
            metrics = run._artifact(meta['artifacts']['metrics.json'])
            if status['run_id'] != meta['run_id'] or status['execution_status'] != meta['execution_status']:
                raise ValueError('Status/manifest identity disagreement')
            contexts = [json.loads(record['data']['inference_context_json'])
                        for record in run.records('control') if record['data'].get('inference_context_json')]
            available = [c for c in contexts if c.get('available')]
            if not available:
                raise ValueError('Exact inference contexts unavailable')
            comparison = resolved['comparison_contract']
            signature = dict(dynamics=comparison['target_dynamics'], strategy=resolved['system']['strategy'],
                robot=meta['artifacts']['inputs/robot_description.yaml']['sha256'],
                task=asdict(context_contract(available[0],
                    horizon_s=config['preparation']['horizon_s'], components=config['components'])),
                frames=available[0]['frame_id'], physical_tolerance=comparison['physical_tolerance'])
            signatures.append(digest(signature))
            reports.append(dict(split=split, run_id=meta['run_id'], seed=meta['seed'],
                execution=meta['execution_status'], export=meta['export_status'],
                acceptance=meta['acceptance'], safety_status=status.get('safety_status'),
                acceptance_gates=status.get('acceptance_gates'), metrics=metrics.get('metrics'),
                window=[start, end], context_records=len(contexts), available_contexts=len(available),
                stream_counts=counts, missing_streams=[n for n, count in counts.items() if not count],
                comparison_contract_sha256=digest(signature),
                source_provenance=meta.get('source_provenance'),
                manifest_sha256=hashlib.sha256((run.path/'manifest.json').read_bytes()).hexdigest(),
                configuration_sha256=meta['configuration'].get('sha256'),
                input_hashes={k:v.get('sha256') for k,v in meta['artifacts'].items()},
                stream_hashes={k:v.get('sha256') for k,v in meta['streams'].items()}))
    if len(set(signatures)) != 1:
        raise ValueError('Effective target/controller/robot/task/frame/physical-limit contracts differ')
    return reports


def prepare_run(run, config):
    """Keep owner-defined gaps/barriers; never reconstruct from physical truth."""
    table = build_causal_tracking_dataset(run, features=config['features'],
        components=config['components'], scored=True, context_mode='context', **config['preparation'])
    complete = table.loc[table.sample_complete]
    features, labels = table.attrs['feature_columns'], table.attrs['label_columns']
    if complete.empty or not np.isfinite(complete[features+labels].to_numpy(float)).all():
        raise ValueError('No complete finite causal samples')
    h, tolerance = config['preparation']['horizon_s'], config['preparation']['match_tolerance_s']
    actual_h = complete.label_time - complete.source_time
    start, end = run.scoring_window
    if (not actual_h.between(h-1e-12, h+tolerance+1e-12).all()
            or not (complete.label_event_index > complete.event_index).all()
            or not (complete.label_arrival >= complete.inference_monotonic).all()
            or not complete.source_time.between(start, end).all()
            or not complete.label_time.between(start, end).all()):
        raise ValueError('Causal/forward-horizon/scoring-window invariant failed')
    return table


def case_spec(master, case):
    """Select features and outputs; retain the owner's frame/sign/chart/horizon."""
    from robot_control.learning import ModelSpec
    try:
        indices = [master.feature_names.index(n) for n in case['features']]
        outputs = [master.contract.components.index(n) for n in case['outputs']]
    except ValueError as error:
        raise ValueError('Case outside master contract') from error
    contract = replace(master.contract, components=tuple(case['outputs']),
                       units=tuple(master.contract.units[i] for i in outputs))
    return ModelSpec(contract, tuple(case['features']), tuple(master.feature_units[i] for i in indices),
        tuple(master.feature_contracts[i] for i in indices) if master.feature_contracts else ())


def runtime_readiness(run, config):
    """Exercise real feature/output contracts, not just a loader shape check."""
    from robot_control.residual_models import spec_from_dataset
    report = {}
    for name, case in config['cases'].items():
        try:
            data = build_causal_tracking_dataset(run, features=case['features'], components=case['outputs'],
                scored=True, context_mode='context', **config['preparation'])
            count = int(data.sample_complete.sum())
            report[name] = {'ready': count > 0, 'complete_rows': count,
                            'spec': spec_from_dataset(data), 'reason': None if count else 'No samples'}
        except ValueError as error:
            report[name] = {'ready': False, 'reason': str(error)}
    return report


def training_indices(frame, cap):
    """Deterministic per-Run equal budget, retaining each Run's time span."""
    if type(cap) is not int or not 0 < cap <= MAX_TRAIN:
        raise ValueError('Invalid GP training budget')
    groups = list(frame.groupby('run_id', sort=True).indices.values())
    if not groups or cap < len(groups):
        raise ValueError('Budget must represent each training Run')
    selected = []
    for j, indices in enumerate(groups):
        count = min(len(indices), cap//len(groups) + int(j < cap % len(groups)))
        selected.extend(indices[np.linspace(0, len(indices)-1, count, dtype=int)])
    return np.array(sorted(selected), dtype=int)


def _arrays(y, predicted):
    y, predicted = np.asarray(y, float), np.asarray(predicted, float)
    if (y.ndim != 2 or not len(y) or y.shape != predicted.shape
            or not np.isfinite(y).all() or not np.isfinite(predicted).all()):
        raise ValueError('Finite matching (N, outputs) arrays required')
    return y, predicted


def component_metrics(y, predicted, components, units):
    y, predicted = _arrays(y, predicted)
    if y.shape[1] != len(components) or len(components) != len(units):
        raise ValueError('Output component/unit dimensions disagree')
    rows = []
    for j, (component, unit) in enumerate(zip(components, units)):
        residual = predicted[:, j]-y[:, j]
        row = dict(component=component, unit=unit, sample_count=len(y),
                   rmse=float(np.sqrt(np.mean(residual**2))), mae=float(np.mean(abs(residual))))
        if unit == 'rad':
            row.update(rmse_deg=float(np.degrees(row['rmse'])), mae_deg=float(np.degrees(row['mae'])))
        rows.append(row)
    return rows


def interval_scale(y, predicted, std, probability=.95):
    y, predicted = _arrays(y, predicted)
    std = np.asarray(std, float)
    if std.shape != y.shape or not np.isfinite(std).all() or np.any(std <= 0) or probability != .95:
        raise ValueError('Positive finite observation std and declared 95% calibration required')
    return np.quantile(abs(y-predicted)/std, probability, axis=0)/NORMAL_95


def fit_linear(X, y):
    """Train-only standardization, folded back to existing raw-input FrozenLinear."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mean, scale = X.mean(0), X.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(X)), (X-mean)/scale]), y, rcond=None)[0]
    weights = beta[1:]/scale[:, None]
    return FrozenLinear(weights, beta[0]-mean@weights)


def fit_candidates(train, validation, cases, search):
    """Only train/validation accepted. Each output optimized in its own units."""
    indices = training_indices(train, search['max_train'])
    fitted, trials = {}, []
    for name, case in cases.items():
        X = train.iloc[indices][case['features']].to_numpy(float)
        labels = ['label_'+n for n in case['outputs']]
        y = train.iloc[indices][labels].to_numpy(float)
        V, truth = validation[case['features']].to_numpy(float), validation[labels].to_numpy(float)
        models, parameters = [], []
        for j, component in enumerate(case['outputs']):
            candidates = []
            for length in search['length_scales']:
                for noise in search['noise_stds']:
                    model = GaussianProcess.fit(X, y[:, [j]], length_scale=length, noise_std=noise)
                    rmse = float(np.sqrt(np.mean((model.predict(V)-truth[:, [j]])**2)))
                    trials.append(dict(model=name, component=component, length_scale=length,
                                       noise_std=noise, validation_rmse=rmse))
                    candidates.append((rmse, length, noise, model))
            _, length, noise, selected = min(candidates, key=lambda row: row[:3])
            models.append(selected); parameters.append(dict(length_scale=length, noise_std=noise))
        model = models[0] if len(models) == 1 else IndependentGaussianProcess(models)
        std = model.predict_std(V)
        if std.ndim == 1: std = std[:, None]
        fitted[name] = dict(model=model, linear=fit_linear(X, y), parameters=parameters,
            interval_scale=interval_scale(truth, model.predict(V), std), case=case)
    return fitted, pd.DataFrame(trials), indices


def evaluate(frame, fitted, components, units, horizon_s):
    """Common samples; pooled and per-Run component metrics, never mixed units."""
    predictions = {'Persistence': (components, frame[components].to_numpy(float))}
    predictions['Taylor'] = (components, frame[components].to_numpy(float)
        + horizon_s*frame[[n+'__rate' for n in components]].to_numpy(float))
    intervals = {}
    for name, item in fitted.items():
        X = frame[item['case']['features']].to_numpy(float)
        predicted = item['model'].predict(X)
        predictions[name] = (item['case']['outputs'], predicted)
        predictions['Linear-'+name] = (item['case']['outputs'], item['linear'].predict(X))
        std = item['model'].predict_std(X)
        if std.ndim == 1: std = std[:, None]
        intervals[name] = (std, item['interval_scale'])
    rows = []
    groups = [('pooled', np.arange(len(frame)))] + list(frame.groupby('run_id', sort=True).indices.items())
    for run_id, ix in groups:
        for name, (outputs, predicted) in predictions.items():
            truth = frame[['label_'+n for n in outputs]].to_numpy(float)
            result = component_metrics(truth[ix], predicted[ix], outputs,
                                       [units[components.index(n)] for n in outputs])
            if name in intervals:
                std, scale = intervals[name]
                for j, row in enumerate(result):
                    error = abs(truth[ix, j]-predicted[ix, j])
                    row['raw_95_coverage'] = float(np.mean(error <= NORMAL_95*std[ix, j]))
                    row['calibrated_95_coverage'] = float(np.mean(error <= NORMAL_95*std[ix, j]*scale[j]))
                    row['interval_scale'] = float(scale[j])
                    row['mean_calibrated_halfwidth'] = float(np.mean(NORMAL_95*std[ix, j]*scale[j]))
            rows.extend(dict(model=name, run_id=run_id, **row) for row in result)
    return pd.DataFrame(rows), predictions


def freeze_selection(path, payload):
    if any('test' in key.lower() or 'heldout' in key.lower() for key in payload):
        raise ValueError('Held-out scores cannot enter selection')
    with Path(path).open('x') as handle:
        handle.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)+'\n')


def prediction_latency(model, X, repeats=200):
    sample = np.asarray(X, float)[:1]
    for _ in range(10): model.predict(sample)
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns(); model.predict(sample)
        elapsed.append((time.perf_counter_ns()-start)/1e6)
    return dict(median_ms=float(np.median(elapsed)), p95_ms=float(np.quantile(elapsed, .95)),
                repeats=repeats, scope='local warmed mean-only N=1; excludes projection/ROS/safety')
