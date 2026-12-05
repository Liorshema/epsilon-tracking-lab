"""Optional, lossless export of closed Run artifacts; no recording or alignment."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .normalization import STREAM_TYPES
from ..reporting import write_json


def export_options(save_ml_dataset=False, output_root=None):
    """Validate the opt-in; resolve a destination only when export is enabled.

    A checkout uses its ML workspace, including symlink installs. A standalone
    installation uses the existing XDG data convention. Neither depends on cwd.
    """
    if type(save_ml_dataset) is not bool:
        raise ValueError('save_ml_dataset: expected boolean')
    if not save_ml_dataset:
        # An unused export destination must not affect normal experiment execution.
        return {'save_ml_dataset': False, 'output_root': None}
    if output_root is None:
        output_root = os.environ.get('ADAPTIVE_ML_DATA_ROOT')
    if output_root is None:
        workspace = next((p / 'ml_workspace' for p in Path(__file__).resolve().parents
                          if (p / 'ml_workspace/README.md').is_file()), None)
        if workspace is None:
            workspace = (Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share'))
                         / 'adaptive_tracking/ml_workspace')
        output_root = workspace / 'data/raw'
    if not isinstance(output_root, (str, os.PathLike)) or not str(output_root).strip():
        raise ValueError('ml_dataset_root: expected a nonempty filesystem path')
    return {'save_ml_dataset': save_ml_dataset,
            'output_root': str(Path(output_root).expanduser().resolve())}


def _copy(source, destination):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f'export source must be a regular file: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    digest = hashlib.sha256()
    with destination.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _stream(path, name):
    """Inspect one record at a time; arrays, epochs and file bytes stay unchanged."""
    count = 0
    frames, dimensions = set(), set()
    units = []
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if not isinstance(record, dict) or record.get('schema_version') != 1:
                raise ValueError(f'unsupported telemetry record schema: {name}')
            if name in STREAM_TYPES:
                for field in ('source_time', 'arrival_monotonic', 'frame_id', 'data', 'raw_message'):
                    if field not in record:
                        raise ValueError(f'missing telemetry field {field}: {name}')
                frames.add(record['frame_id'])
                if 'mean' in record['data']:
                    dimensions.add(len(record['data']['mean']))
                if 'state_dimension' in record['data']:
                    dimensions.add(record['data']['state_dimension'])
                if record.get('units') not in units:
                    units.append(record.get('units'))
            count += 1
    return {'available': count > 0, 'sample_count': count, 'frames': sorted(frames),
            'state_dimensions': sorted(dimensions), 'recorded_units': units}


def export_run(directory, output_root):
    """Publish a versioned dataset atomically, or return an explicit export failure.

    Called only after Runner closes its telemetry and finalizes scientific files.
    The result never changes execution, acceptance, or scores. Failed Runs may
    yield complete exports of partial observations; their status stays failed.
    """
    source = Path(directory).resolve()
    root = Path(output_root).expanduser().resolve()
    temporary = None
    lock = None
    result = {'status': 'failed', 'run_id': None, 'path': None, 'error': None}
    try:
        status = json.loads((source / 'status.json').read_text())
        metadata = json.loads((source / 'metadata.json').read_text())
        run_id = status['run_id']
        if str(uuid.UUID(run_id)) != run_id or metadata['run_id'] != run_id:
            raise ValueError('export requires matching canonical Run IDs')
        result['run_id'] = run_id
        if status['execution_status'] not in {'completed', 'failed'}:
            raise ValueError('Run is not finalized')
        if status.get('experiment_identity') != metadata.get('experiment_identity'):
            raise ValueError('Run experiment identities differ')
        if root.is_relative_to(source) or source.is_relative_to(root / run_id):
            raise ValueError('dataset output must be separate from original Run artifacts')
        target = root / run_id
        result['path'] = str(target)
        root.mkdir(parents=True, exist_ok=True)
        # Serialize cooperating exporters; never replace a pre-existing dataset.
        lock_path = root / f'.{run_id}.lock'
        lock = lock_path.open('x')
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'dataset already exists: {target}')
        temporary = Path(tempfile.mkdtemp(prefix=f'.{run_id}.partial-', dir=root))
        artifacts = {}
        required = ['metadata.json', 'status.json', 'resolved_configuration.json']
        optional = ['events.json', 'metrics.json', 'time_series.json', 'comparison.json',
                    'readiness.json']
        for name in required + [n for n in optional if (source / n).exists()]:
            artifacts[name] = {'path': 'artifacts/' + name,
                               'sha256': _copy(source / name, temporary / 'artifacts' / name)}
        # Preserve materialized owner files as well as embedded resource snapshots.
        if (source / 'inputs').is_symlink():
            raise ValueError('inputs must not be a symlink')
        for path in sorted((source / 'inputs').rglob('*')):
            if path.is_symlink():
                raise ValueError(f'symlink in materialized inputs: {path}')
            if path.is_file():
                name = str(path.relative_to(source))
                artifacts[name] = {'path': 'artifacts/' + name,
                                   'sha256': _copy(path, temporary / 'artifacts' / name)}
        telemetry = source / 'telemetry'
        if not telemetry.is_dir() or telemetry.is_symlink():
            raise ValueError('recorded telemetry directory unavailable')
        streams = {name: {'available': False, 'sample_count': 0,
                         'reason': 'no recorded observations',
                         'message_type': '.'.join(kind)} for name, kind in STREAM_TYPES.items()}
        for path in sorted(telemetry.glob('*.jsonl')):
            name = path.stem
            destination = temporary / 'telemetry' / path.name
            digest = _copy(path, destination)
            streams[name] = {**streams.get(name, {}), **_stream(destination, name),
                             'path': 'telemetry/' + path.name, 'sha256': digest}
            if streams[name]['available']:
                streams[name].pop('reason', None)
        manifest = {
            'schema_version': 1, 'format': 'normalized-telemetry-jsonl',
            'export_status': 'completed', 'errors': [],
            'exported_utc': datetime.now(timezone.utc).isoformat(),
            'run_id': run_id, 'experiment_identity': metadata.get('experiment_identity'),
            'variant': metadata['variant'], 'seed': metadata['seed'],
            'execution_status': status['execution_status'], 'acceptance': status.get('acceptance'),
            'source_run': str(source), 'window': metadata.get('window'),
            'configuration': artifacts['resolved_configuration.json'],
            'source_provenance': {key: metadata.get(key) for key in
                                  ('git', 'package_versions', 'environment', 'reproducibility')},
            'artifacts': artifacts, 'streams': streams,
            'record_contract': {
                'schema_version': 'existing Recorder normalized telemetry schema 1',
                'source_time': 'original ROS simulation/header epoch in seconds; null for unstamped diagnostics',
                'arrival_monotonic': 'Recorder host monotonic seconds, not simulation time',
                'clock': 'latest observed simulation clock at reception; not synchronized to source_time',
                'frame_id': 'original ROS header frame; empty means unspecified',
                'data': 'existing normalized fields; no alignment, interpolation or resampling',
                'raw_message': 'all original ROS fields, including sec/nanosec and array ordering',
                'units': 'original record units; vector-specific units/order follow selected owner model snapshots',
                'state_ordering': 'mean unchanged; covariance row-major n*n; prediction states horizon*n, absolute timestamps',
                'joint_ordering': 'joint names in record; command body velocities then named joints; context in configuration snapshot',
                'control': 'recorded actual/desired pose, target, task_error, raw/safe velocities and diagnostics',
            },
            'known_gaps': [
                'Target PointStamped truth/measurement contains position only; no measured velocity or orientation.',
                'Prediction is the published final trajectory; baseline and corrected forecasts are not separate streams.',
                'StateEstimate arrays do not carry per-element labels or units; interpret using frozen owner model contracts.',
                'Actuation telemetry is an adapter diagnostic, not a physics-step observation or proof of actuation.',
                'Raw records span startup/settling/shutdown; scored series and window are separate artifacts.',
                'Missing streams and missing frame identifiers are not inferred or filled.',
                'Legacy Runs may lack experiment identity or source provenance; null metadata remains unknown.',
                'Snapshot strings may reference original absolute resource paths; embedded resources and inputs are preserved.',
            ],
        }
        if 'residual_learning' in metadata:
            manifest['source_provenance']['residual_learning']=metadata['residual_learning']
        write_json(temporary / 'manifest.json', manifest)
        temporary.rename(target)
        temporary = None
        result.update(status='completed', manifest=str(target / 'manifest.json'))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    finally:
        try:
            if temporary is not None:
                shutil.rmtree(temporary)
            if lock is not None:
                lock.close()
                lock_path.unlink()
        except OSError as error:
            result['status'] = 'failed'
            result['error'] = (result['error'] or '') + f'; export cleanup failed: {error}'
    return result
