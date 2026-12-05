"""Read-only research access to schema-1 ML exports; no ROS runtime required.

Arrays retain their recorded order. State-to-position mappings are always supplied
by the caller from the frozen owner's contract, never inferred from vector length.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from robot_experiments.metrics.alignment import SourceIndex, finite_vector, prepare


WORKSPACE = Path(__file__).resolve().parents[1]
_RECORD_COLUMNS = ['schema_version', 'source_time', 'arrival_monotonic', 'clock',
                   'frame_id', 'data', 'raw_message', 'units', 'provenance']


def _json(path):
    try:
        return json.loads(path.read_text())
    except (ValueError, UnicodeError) as error:
        raise ValueError(f'invalid JSON: {path}') from error


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class Run:
    """One exported Run. Missing data is inspectable; corrupt data is an error."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.metadata = _json(self.path / 'manifest.json')
        if not isinstance(self.metadata, dict) or self.metadata.get('schema_version') != 1:
            raise ValueError('unsupported dataset manifest schema')
        if self.metadata.get('format') != 'normalized-telemetry-jsonl':
            raise ValueError('unsupported dataset format')
        if not isinstance(self.metadata.get('streams'), dict) or not self.metadata.get('run_id'):
            raise ValueError('invalid dataset manifest: streams and run_id required')
        self.issues = []
        self._cache = {}
        # Check paths eagerly, even for presently missing files.
        for reference in [self.metadata.get('configuration'),
                          *self.metadata['streams'].values(),
                          *self.metadata.get('artifacts', {}).values()]:
            if not isinstance(reference, dict):
                raise ValueError('invalid manifest file reference')
            if 'path' in reference:
                self._path(reference['path'])
        self.configuration = self._artifact(self.metadata.get('configuration'))

    def _path(self, relative):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError('dataset path must be relative')
        path = (self.path / relative).resolve()
        if not path.is_relative_to(self.path):
            raise ValueError('dataset path escapes source directory')
        return path

    def _file(self, reference):
        if not reference or not reference.get('path'):
            return None
        path = self._path(reference['path'])
        if not path.is_file():
            message = f'missing file: {reference["path"]}'
            if message not in self.issues:
                self.issues.append(message)
            return None
        if reference.get('sha256') and _sha(path) != reference['sha256']:
            raise ValueError(f'dataset checksum mismatch: {reference["path"]}')
        return path

    def _artifact(self, reference):
        path = self._file(reference)
        return _json(path) if path is not None else None

    @property
    def scoring_window(self):
        """Closed recorded scoring interval, or None; never guess a window."""
        window = self.metadata.get('window') or {}
        if window.get('window_start') is None or window.get('window_end') is None:
            return None
        return _window((window['window_start'], window['window_end']))

    def streams(self):
        """Manifest discovery plus actual file availability (no telemetry parsing)."""
        rows = []
        for name, reference in self.metadata['streams'].items():
            path = self._path(reference['path']) if reference.get('path') else None
            status = 'missing' if path is None or not path.is_file() else (
                'empty' if path.stat().st_size == 0 else 'available')
            rows.append({'stream': name, 'status': status,
                         'sample_count': reference.get('sample_count'),
                         'frames': reference.get('frames', []),
                         'state_dimensions': reference.get('state_dimensions', []),
                         'message_type': reference.get('message_type')})
        return pd.DataFrame(rows)

    def records(self, name):
        """Original records in arrival order; return independent nested objects."""
        if name not in self.metadata['streams']:
            raise KeyError(f'unknown stream: {name}')
        if name not in self._cache:
            reference = self.metadata['streams'][name]
            path = self._file(reference)
            records = []
            if path is not None:
                with path.open() as handle:
                    for line_number, line in enumerate(handle, 1):
                        try:
                            record = json.loads(line)
                            if (not isinstance(record, dict) or record.get('schema_version') != 1
                                    or not all(k in record for k in _RECORD_COLUMNS[:7])
                                    or not isinstance(record['data'], dict)):
                                raise ValueError('invalid normalized record schema')
                        except (ValueError, TypeError) as error:
                            raise ValueError(f'{name}: line {line_number}: {error}') from error
                        records.append(record)
                if reference.get('sample_count', len(records)) != len(records):
                    raise ValueError(f'{name}: record count differs from manifest')
            self._cache[name] = records
        return deepcopy(self._cache[name])

    def stream(self, name):
        """DataFrame with envelope columns and intact nested data/raw_message."""
        records = self.records(name)
        frame = pd.DataFrame(records) if records else pd.DataFrame(columns=_RECORD_COLUMNS)
        frame.attrs.update(run_id=self.metadata['run_id'], stream=name,
                           source_time_semantics='simulation source epoch, seconds',
                           manifest_reference=str(self.path / 'manifest.json'))
        return frame

    def tracking_errors(self):
        """Named signed controller errors and training context; no truth substitution."""
        from .features import tracking_errors
        return tracking_errors(self)

    def metric_series(self, name):
        """Recorded authoritative scored series, without recomputing definitions."""
        artifact = self._artifact(self.metadata.get('artifacts', {}).get('time_series.json'))
        entry = (artifact or {}).get('series', {}).get(name, {})
        frame = pd.DataFrame(entry.get('samples', []))
        frame.attrs = {key: value for key, value in entry.items() if key != 'samples'}
        frame.attrs['origin'] = 'recorded scored time_series artifact; not recomputed'
        return frame


def load_run(run_id_or_path, *, raw_root=None):
    """Load an explicit directory, or an ID under raw_root (workspace by default)."""
    value = Path(run_id_or_path).expanduser()
    explicit = value.is_absolute() or len(value.parts) > 1 or value.is_dir()
    return Run(value if explicit else Path(raw_root or WORKSPACE / 'data/raw') / value)


def _window(window):
    if window is None:
        return None
    if len(window) != 2 or not all(math.isfinite(float(v)) for v in window) or window[0] > window[1]:
        raise ValueError('window requires finite increasing simulation endpoints')
    return tuple(float(v) for v in window)


def _prepared(frame, max_skew, window=None):
    # Share timestamp sorting, duplicate policy and gap accounting with metrics.
    start, end = _window(window) or (-math.inf, math.inf)
    records = frame.to_dict('records')
    valid_times = [r['source_time'] for r in records if isinstance(r.get('source_time'), (int, float))
                   and not isinstance(r['source_time'], bool) and math.isfinite(r['source_time'])]
    if window is None:
        start, end = (min(valid_times), max(valid_times)) if valid_times else (0., 0.)
    # Non-numeric epochs are not converted or replaced by arrival clocks.
    invalid = [r for r in records if not isinstance(r.get('source_time'), (int, float))
               or isinstance(r.get('source_time'), bool)]
    safe = [r for r in records if isinstance(r.get('source_time'), (int, float))
            and not isinstance(r.get('source_time'), bool)]
    # Validate before de-duplication: repeated epochs must not conceal a frame change.
    _frame([r for r in safe if math.isfinite(r['source_time'])
            and start <= r['source_time'] <= end])
    all_records, selected, stats = prepare(safe, start, end, max_skew)
    stats['received'] += len(invalid)
    stats['invalid_timestamps'] += len(invalid)
    return all_records, selected, stats


def _options(max_skew, method):
    if not math.isfinite(max_skew) or max_skew <= 0:
        raise ValueError('max_skew must be finite and positive, seconds')
    if method not in ('nearest', 'linear_position'):
        raise ValueError('method must be nearest or linear_position')


def _frame(records):
    frames = {r.get('frame_id') for r in records}
    if not frames:
        return None
    if len(frames) != 1 or not next(iter(frames)):
        raise ValueError('explicit single nonempty frame required; filter mixed frames first')
    return next(iter(frames))


def _index(records, expected_frame):
    actual = _frame(records)
    if actual is not None and expected_frame != actual:
        raise ValueError(f'incompatible frames: {expected_frame!r} vs {actual!r}')
    return SourceIndex(records, actual)


def _position_units(records):
    if any(r.get('units', {}).get('position') != 'm' for r in records):
        raise ValueError('Cartesian position interpolation/comparison requires recorded metre units')


def _match(index, time, max_skew, method, field):
    if not index.times:
        return None, None, 'missing observations'
    if time < index.times[0] or time > index.times[-1]:
        return None, None, 'outside observations'
    try:
        if method == 'linear_position':
            value = index.interpolate_position(time, max_skew).tolist()
            return value, None, None  # interpolation is not a measured epoch
        record = index.nearest(time, max_skew)
        return deepcopy(record['data'][field]), record['source_time'], None
    except (ValueError, KeyError, TypeError, IndexError) as error:
        return None, None, str(error)


def _report(frame, left, right, **options):
    count = int(frame['matched'].sum()) if len(frame) else 0
    frame.attrs['alignment'] = {'requested': len(frame), 'matched': count,
        'unmatched': len(frame) - count, 'coverage': count / len(frame) if len(frame) else None,
        'left': left, 'right': right, **options,
        'duplicates_policy': 'first in recorded arrival order; original data unchanged',
        'coverage_semantics': 'matched/requested samples, not duration or scientific acceptance'}
    return frame


def align_streams(left, right, *, max_skew, left_field='position', right_field='position',
                  method='nearest', window=None):
    """Offline symmetric alignment, not a causal realtime feature join.

    Nearest matches arbitrary intact fields; linear_position interpolates only
    normalized Cartesian position in metres. No state/quaternion interpolation.
    Window limits both streams; no bracket is borrowed from outside that window.
    """
    _options(max_skew, method)
    if method == 'linear_position' and right_field != 'position':
        raise ValueError('linear_position supports only normalized Cartesian position')
    _, a, astats = _prepared(left, max_skew, window)
    _, b, bstats = _prepared(right, max_skew, window)
    frame = _frame(a)
    index = _index(b, frame) if a else SourceIndex([])
    if method == 'linear_position':
        _position_units(b)
    rows = []
    for record in a:
        value, epoch, reason = _match(index, record['source_time'], max_skew, method, right_field)
        left_value = record['data'].get(left_field)
        if left_value is None:
            reason = f'missing left field: {left_field}'
        rows.append({'source_time': record['source_time'], 'frame_id': frame,
                     'left_value': deepcopy(left_value), 'right_value': value,
                     'right_source_time': epoch, 'matched': reason is None, 'reason': reason})
    result = pd.DataFrame(rows, columns=['source_time', 'frame_id', 'left_value', 'right_value',
                                        'right_source_time', 'matched', 'reason'])
    return _report(result, astats, bstats, method=method, max_skew=max_skew,
                   window=_window(window), left_field=left_field, right_field=right_field)


def forecast_positions(predictions, truth, *, position_indices, max_skew,
                       method='linear_position', window=None):
    """Expand final forecasts and match truth at each absolute future target epoch.

    position_indices is an explicit XYZ projection of the frozen state contract.
    window restricts reference epochs AND future truth epochs, making end-window
    missing horizons visible. No final prediction is labelled a baseline residual.
    """
    _options(max_skew, method)
    if (len(position_indices) != 3 or len(set(position_indices)) != 3
            or any(type(i) is not int or i < 0 for i in position_indices)):
        raise ValueError('position_indices must explicitly map three distinct XYZ components')
    _, forecasts, pstats = _prepared(predictions, max_skew, window)
    _, observations, tstats = _prepared(truth, max_skew, window)
    frame = _frame(forecasts)
    index = _index(observations, frame) if forecasts else SourceIndex([])
    _position_units(observations)
    rows = []
    for record in forecasts:
        data, reference = record['data'], record['source_time']
        try:
            n, h = data['state_dimension'], data['horizon']
            times = np.asarray(data['timestamps'], dtype=float)
            states = np.asarray(data['states'], dtype=float)
            if (type(n) is not int or type(h) is not int or n < 1 or h < 1
                    or times.shape != (h,) or states.shape != (h, n)
                    or not np.isfinite(times).all() or not np.isfinite(states).all()
                    or np.any(np.diff(times) <= 0) or np.any(times < reference)
                    or max(position_indices) >= n):
                raise ValueError('invalid forecast dimensions, future epochs or position mapping')
        except (KeyError, TypeError) as error:
            raise ValueError('missing forecast dimensions/states/timestamps') from error
        for i, (time, state) in enumerate(zip(times, states)):
            predicted = state[position_indices]
            value, epoch, reason = _match(index, float(time), max_skew, method, 'position')
            if reason is None:
                try:
                    value = finite_vector(value, 3).tolist()
                except (ValueError, TypeError):
                    value, reason = None, 'truth position must be a finite Cartesian position'
            error = float(np.linalg.norm(predicted - value)) if reason is None else np.nan
            rows.append({'reference_time': reference, 'target_time': float(time),
                         'horizon_index': i, 'horizon_s': float(time - reference),
                         'state_dimension': n, 'model_name': data.get('model_name'),
                         'predicted_state': state.tolist(), 'predicted_position': predicted.tolist(),
                         'truth_position': value, 'truth_source_time': epoch, 'frame_id': frame,
                         'matched': reason is None, 'reason': reason, 'error_m': error})
    columns = ['reference_time', 'target_time', 'horizon_index', 'horizon_s', 'state_dimension',
               'model_name', 'predicted_state', 'predicted_position', 'truth_position',
               'truth_source_time', 'frame_id', 'matched', 'reason', 'error_m']
    result = pd.DataFrame(rows, columns=columns)
    result.attrs['reference_time_semantics'] = (
        'recorded forecast header/reference simulation epoch; not publication time')
    return _report(result, pstats, tstats, max_skew=max_skew, method=method,
                   position_indices=list(position_indices), window=_window(window))


def _csv_cell(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (dict, list, tuple)) and pd.isna(value):
        return None
    return json.dumps(value, allow_nan=False, separators=(',', ':'))


def save_processed(table, destination, *, sources, transformation, column_roles):
    """CSV + deterministic metadata in a new directory; never overwrite sources.

    roles: feature, future_label, offline_truth, derived, measured, estimated,
    metadata. This annotation is not a proof of causal feature availability.
    Nested values use JSON cells, not lossy Python repr. Missing cells stay empty.
    """
    destination = Path(destination).expanduser().resolve()
    if not sources or not transformation:
        raise ValueError('sources and explicit transformation configuration required')
    roots = [WORKSPACE / 'data/raw', *(run.path.parent for run in sources)]
    if any(destination.is_relative_to(root.resolve()) or root.resolve().is_relative_to(destination)
           for root in roots):
        raise ValueError('processed destination must be separate from raw source trees')
    if destination.exists():
        raise FileExistsError(destination)
    allowed = {'feature', 'future_label', 'offline_truth', 'derived', 'measured', 'estimated', 'metadata'}
    if set(column_roles) != set(table.columns) or any(role not in allowed for role in column_roles.values()):
        raise ValueError('column roles must cover every column with a documented leakage role')
    encoded = table.copy(deep=True)
    columns = {}
    for name in table:
        nested = any(isinstance(value, (dict, list, tuple, np.ndarray)) for value in table[name])
        columns[name] = {'dtype': str(table[name].dtype), 'encoding': 'json' if nested else 'csv_scalar'}
        if nested:
            encoded[name] = table[name].map(_csv_cell)
    source_info = []
    for run in sources:
        config_path = run._file(run.metadata.get('configuration'))
        source_info.append({'run_id': run.metadata['run_id'], 'dataset': str(run.path),
            'manifest_sha256': _sha(run.path / 'manifest.json'),
            'configuration_reference': run.metadata.get('configuration'),
            'configuration_sha256': _sha(config_path) if config_path else None,
            'source_provenance': run.metadata.get('source_provenance'),
            'execution_status': run.metadata.get('execution_status'),
            'acceptance': run.metadata.get('acceptance')})
    metadata = {'schema_version': 1, 'format': 'csv-with-json-cells',
        'sources': source_info, 'transformation': transformation, 'column_roles': column_roles,
        'columns': columns, 'rows': len(table), 'alignment': table.attrs,
        'preparation_code_sha256': _sha(Path(__file__)),
        'timestamp_semantics': {'source_time': 'simulation source epoch, seconds',
            'reference_time': 'forecast reference/header epoch, not actual publication time',
            'target_time': 'absolute future simulation epoch; label/evaluation only'},
        'leakage_warning': 'Offline alignment may use future observations. Split independent Runs/scenarios; never adjacent rows.'}
    # Serialize first, so invalid metadata leaves no partial dataset.
    metadata_json = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + '\n'
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-', dir=destination.parent))
    try:
        encoded.to_csv(temporary / 'data.csv', index=False, lineterminator='\n')
        (temporary / 'metadata.json').write_text(metadata_json)
        # mkdir is exclusive even when another writer targets the same name.
        destination.mkdir()
        for path in temporary.iterdir():
            path.rename(destination / path.name)
    finally:
        shutil.rmtree(temporary)
    return destination
