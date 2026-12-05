"""ROS-free, deterministic contracts for the research workspace."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def observation(t, data=None, frame='world'):
    return {'schema_version': 1, 'source_time': t, 'arrival_monotonic': 1000 + t,
            'clock': t - .02, 'frame_id': frame,
            'data': {'position': [t, 0., 0.]} if data is None else data,
            'raw_message': {'header': {'stamp': {'sec': int(t), 'nanosec': 0}}},
            'units': {'position': 'm'}, 'provenance': {'topic': '/test'}}


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'raw' / 'fixture-run'
    (root / 'telemetry').mkdir(parents=True)
    (root / 'artifacts').mkdir()
    streams = {'target_truth': [observation(t) for t in [0., .1, .3, .5]],
               'target_estimate': [observation(.1, {'mean': [.1, 9.], 'covariance': [1,0,0,1]})],
               'empty': []}
    manifest = {'schema_version': 1, 'format': 'normalized-telemetry-jsonl',
                'export_status': 'completed', 'run_id': 'fixture-run',
                'execution_status': 'completed', 'acceptance': False,
                'source_provenance': {'git': {'head': 'original', 'dirty': True}},
                'window': {'window_start': .1, 'window_end': .3},
                'configuration': {'path': 'artifacts/config.json'},
                'artifacts': {}, 'streams': {'missing': {'available': False, 'sample_count': 0}}}
    for name, records in streams.items():
        path = 'telemetry/' + name + '.jsonl'
        (root / path).write_text(''.join(json.dumps(r) + '\n' for r in records))
        manifest['streams'][name] = {'path': path, 'sample_count': len(records),
                                     'available': bool(records)}
    (root / 'artifacts/config.json').write_text(json.dumps({'model': {'state_order': ['p', 'v']}}))
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return root


def rewrite_manifest(root, update):
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    update(manifest)
    path.write_text(json.dumps(manifest))


def write_stream(root, name, records):
    path = 'telemetry/' + name + '.jsonl'
    (root / path).write_text(''.join(json.dumps(r) + '\n' for r in records))
    rewrite_manifest(root, lambda m: m['streams'].update({name: {
        'path': path, 'available': bool(records), 'sample_count': len(records)}}))


def test_load_run_by_id_and_path_preserves_contract(dataset):
    from ml_workspace.scripts.datasets import load_run
    run = load_run(dataset.name, raw_root=dataset.parent)
    assert run.metadata == json.loads((dataset / 'manifest.json').read_text())
    assert run.configuration == {'model': {'state_order': ['p', 'v']}}
    assert run.path == load_run(dataset).path
    frame = run.stream('target_estimate')
    assert frame.loc[0, 'source_time'] == .1
    assert frame.loc[0, 'arrival_monotonic'] == 1000.1
    assert frame.loc[0, 'data']['mean'] == [.1, 9.]
    assert len(frame.loc[0, 'data']['covariance']) == 4
    assert frame.loc[0, 'raw_message']['header']['stamp']['sec'] == 0
    assert frame.loc[0, 'provenance']['topic'] == '/test'
    frame.loc[0, 'data']['mean'][0] = 99
    assert run.records('target_estimate')[0]['data']['mean'][0] == .1


def test_stream_discovery_distinguishes_missing_empty_available(dataset):
    from ml_workspace.scripts.datasets import load_run
    run = load_run(dataset)
    info = run.streams().set_index('stream')
    assert info.loc['missing', 'status'] == 'missing'
    assert info.loc['empty', 'status'] == 'empty'
    assert info.loc['target_truth', 'status'] == 'available'
    assert run.stream('missing').empty
    assert run.stream('empty').empty
    with pytest.raises(KeyError):
        run.stream('typo')


@pytest.mark.parametrize('fault', ['missing', 'bad_json', 'schema', 'format', 'escape', 'absolute'])
def test_invalid_manifests_are_explicit(dataset, fault):
    from ml_workspace.scripts.datasets import load_run
    if fault == 'missing':
        (dataset / 'manifest.json').unlink()
    elif fault == 'bad_json':
        (dataset / 'manifest.json').write_text('{')
    else:
        def change(m):
            if fault == 'schema': m['schema_version'] = 99
            elif fault == 'format': m['format'] = 'other'
            else: m['configuration']['path'] = '../outside' if fault == 'escape' else '/tmp/outside'
        rewrite_manifest(dataset, change)
    with pytest.raises((ValueError, FileNotFoundError), match='manifest|schema|format|dataset|path'):
        load_run(dataset)


def test_partial_dataset_is_inspectable_without_fabricating_configuration(dataset):
    from ml_workspace.scripts.datasets import load_run
    (dataset / 'artifacts/config.json').unlink()
    (dataset / 'telemetry/target_truth.jsonl').unlink()
    run = load_run(dataset)
    assert run.configuration is None
    assert run.streams().set_index('stream').loc['target_truth', 'status'] == 'missing'
    assert run.stream('target_truth').empty
    assert run.issues


@pytest.mark.parametrize('content', ['{bad}\n', json.dumps({'schema_version': 1}) + '\n'])
def test_malformed_stream_rejected_with_line_diagnostic(dataset, content):
    from ml_workspace.scripts.datasets import load_run
    (dataset / 'telemetry/target_truth.jsonl').write_text(content)
    with pytest.raises(ValueError, match='target_truth.*line 1'):
        load_run(dataset).stream('target_truth')


def test_checksum_mismatch_is_not_silently_accepted(dataset):
    from ml_workspace.scripts.datasets import load_run
    rewrite_manifest(dataset, lambda m: m['configuration'].update({'sha256': '0' * 64}))
    with pytest.raises(ValueError, match='checksum'):
        load_run(dataset)


def test_record_count_mismatch_is_not_silently_accepted(dataset):
    from ml_workspace.scripts.datasets import load_run
    rewrite_manifest(dataset, lambda m: m['streams']['target_truth'].update({'sample_count': 40}))
    with pytest.raises(ValueError, match='count'):
        load_run(dataset).stream('target_truth')


def test_alignment_reuses_owner_preparation_and_retains_unmatched(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    left = [observation(t) for t in [.3, .1, .1, .2, .4, .6]]
    write_stream(dataset, 'left', left)
    run = load_run(dataset)
    result = align_streams(run.stream('left'), run.stream('target_truth'),
                           max_skew=.11, method='linear_position')
    assert result['source_time'].tolist() == [.1, .2, .3, .4, .6]
    assert result['matched'].tolist() == [True, True, True, True, False]
    assert result.iloc[1]['right_value'] == pytest.approx([.2, 0, 0])
    assert result.iloc[-1]['reason'] == 'outside observations'
    stats = result.attrs['alignment']
    assert stats['left']['duplicates'] == 1 and stats['left']['out_of_order'] == 1
    assert stats['matched'] == 4 and stats['coverage'] == .8
    assert run.stream('left')['source_time'].tolist() == [.3, .1, .1, .2, .4, .6]


def test_alignment_scoring_window_missing_and_skew(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    run = load_run(dataset)
    left = pd.DataFrame([observation(t) for t in [.1, .2, .3, .4]])
    result = align_streams(left, run.stream('target_truth'), max_skew=.01,
                           window=run.scoring_window)
    assert result.source_time.tolist() == [.1, .2, .3]
    assert result.matched.tolist() == [True, False, True]
    assert result.iloc[1].right_value is None
    empty = align_streams(left, run.stream('missing'), max_skew=.08)
    assert not empty.matched.any()
    assert empty.attrs['alignment']['coverage'] == 0


@pytest.mark.parametrize('frame', ['', 'odom'])
def test_alignment_rejects_unknown_or_different_frames(dataset, frame):
    from ml_workspace.scripts.datasets import align_streams, load_run
    run = load_run(dataset)
    with pytest.raises(ValueError, match='frame'):
        align_streams(pd.DataFrame([observation(.1, frame=frame)]),
                      run.stream('target_truth'), max_skew=.1)


def test_interpolation_never_applies_to_quaternions_or_arbitrary_state(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    run = load_run(dataset)
    with pytest.raises(ValueError, match='position'):
        align_streams(run.stream('target_truth'), run.stream('target_truth'),
                      max_skew=.1, method='linear_position', right_field='orientation')
    with pytest.raises(ValueError, match='method'):
        align_streams(run.stream('target_truth'), run.stream('target_truth'),
                      max_skew=.1, method='linear')


def test_nearest_outside_bounds_is_missing_even_with_large_skew(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    run = load_run(dataset)
    r = align_streams(pd.DataFrame([observation(1.)]), run.stream('target_truth'), max_skew=2.)
    assert not r.iloc[0].matched


def test_forecasts_use_absolute_future_times_and_explicit_state_mapping(dataset):
    from ml_workspace.scripts.datasets import forecast_positions, load_run
    data = {'horizon': 3, 'state_dimension': 4, 'timestamps': [.2, .4, .7],
            'states': [[99, .2, 0, 0], [99, .4, 0, 0], [99, .7, 0, 0]], 'model_name': 'final'}
    write_stream(dataset, 'prediction', [observation(.1, data)])
    run = load_run(dataset)
    r = forecast_positions(run.stream('prediction'), run.stream('target_truth'),
                           position_indices=[1, 2, 3], max_skew=.11)
    assert r.reference_time.tolist() == [.1] * 3
    assert r.target_time.tolist() == [.2, .4, .7]
    assert r.horizon_index.tolist() == [0, 1, 2]
    assert r.horizon_s.tolist() == pytest.approx([.1, .3, .6])
    assert r.matched.tolist() == [True, True, False]
    assert r.iloc[0].error_m == pytest.approx(0.)
    assert r.iloc[-1].reason == 'outside observations'
    assert r.iloc[-1].predicted_state == [99, .7, 0, 0]
    assert r.attrs['alignment']['coverage'] == pytest.approx(2/3)
    assert 'not publication time' in r.attrs['reference_time_semantics']


@pytest.mark.parametrize('fault', ['dimension', 'past', 'ordering', 'indices', 'frame'])
def test_forecast_invalid_semantics_are_rejected(dataset, fault):
    from ml_workspace.scripts.datasets import forecast_positions, load_run
    data = {'horizon': 2, 'state_dimension': 3, 'timestamps': [.2, .4],
            'states': [[.2,0,0], [.4,0,0]], 'model_name': 'test'}
    indices = [0,1,2]
    if fault == 'dimension': data['state_dimension'] = 4
    if fault == 'past': data['timestamps'][0] = .05
    if fault == 'ordering': data['timestamps'] = [.4,.2]
    if fault == 'indices': indices = [0,1,4]
    frame = 'odom' if fault == 'frame' else 'world'
    write_stream(dataset, 'prediction', [observation(.1, data, frame)])
    run = load_run(dataset)
    with pytest.raises(ValueError):
        forecast_positions(run.stream('prediction'), run.stream('target_truth'),
                           position_indices=indices, max_skew=.11)


def test_processed_export_preserves_provenance_is_repeatable_and_never_writes_raw(dataset, tmp_path):
    from ml_workspace.scripts.datasets import load_run, save_processed
    run = load_run(dataset)
    before = {str(p): p.read_bytes() for p in dataset.rglob('*') if p.is_file()}
    table = pd.DataFrame({'source_time': [.1], 'feature_position': [[.1,0,0]], 'label': [.2]})
    kwargs = dict(sources=[run], transformation={'method': 'explicit example', 'max_skew': .08},
                  column_roles={'source_time': 'metadata', 'feature_position': 'feature',
                                'label': 'future_label'})
    first = save_processed(table, tmp_path/'processed'/'one', **kwargs)
    second = save_processed(table, tmp_path/'processed'/'two', **kwargs)
    assert (first/'data.csv').read_bytes() == (second/'data.csv').read_bytes()
    metadata = json.loads((first/'metadata.json').read_text())
    assert metadata == json.loads((second/'metadata.json').read_text())
    assert metadata['sources'][0]['run_id'] == 'fixture-run'
    assert metadata['sources'][0]['manifest_sha256'] == hashlib.sha256(before[str(dataset/'manifest.json')]).hexdigest()
    assert metadata['sources'][0]['configuration_sha256']
    assert metadata['sources'][0]['source_provenance']['git']['head'] == 'original'
    assert metadata['column_roles']['label'] == 'future_label'
    assert metadata['timestamp_semantics']['source_time']
    assert metadata['columns']['feature_position']['encoding'] == 'json'
    assert json.loads(pd.read_csv(first/'data.csv').loc[0,'feature_position']) == [.1,0,0]
    with pytest.raises((ValueError, FileExistsError)):
        save_processed(table, first, **kwargs)
    with pytest.raises(ValueError, match='raw|source'):
        save_processed(table, dataset/'derived', **kwargs)
    assert before == {str(p): p.read_bytes() for p in dataset.rglob('*') if p.is_file()}


def test_processed_export_requires_explicit_leakage_roles(dataset, tmp_path):
    from ml_workspace.scripts.datasets import load_run, save_processed
    with pytest.raises(ValueError, match='roles'):
        save_processed(pd.DataFrame({'truth': [1]}), tmp_path/'output',
                       sources=[load_run(dataset)], transformation={'method': 'test'},
                       column_roles={'truth': 'realtime_truth'})


def test_recorded_metrics_preserve_semantics_without_recomputation(dataset):
    from ml_workspace.scripts.datasets import load_run
    path = 'artifacts/time_series.json'
    artifact = {'schema_version': 1, 'series': {'tracking_distance': {
        'unit': 'm', 'time_basis': 'simulation source time',
        'samples': [{'time': .1, 'value': .5}]}}}
    (dataset/path).write_text(json.dumps(artifact))
    rewrite_manifest(dataset, lambda m: m['artifacts'].update({'time_series.json': {'path': path}}))
    run = load_run(dataset)
    assert run.metric_series('tracking_distance').value.tolist() == [.5]
    assert run.metric_series('tracking_distance').attrs['unit'] == 'm'
    assert run.metric_series('unknown').empty


def test_pure_alignment_and_workspace_import_without_ros_or_robot_packages(dataset):
    # A separate interpreter starts without any ROS installation paths. Blocking
    # project model imports proves that pure alignment has no hidden dependencies.
    code = '''
import sys
from importlib.abc import MetaPathFinder
class NoROS(MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'rclpy','rosbag2_py','robot_bringup','robot_models','robot_description','robot_interfaces'}:
   raise AssertionError('unexpected scientific runtime import: ' + fullname)
sys.meta_path.insert(0, NoROS())
from ml_workspace.scripts.datasets import load_run, align_streams
r = load_run(sys.argv[1])
a = align_streams(r.stream('target_truth'), r.stream('target_truth'), max_skew=.08)
assert a.matched.all()
'''
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(repo),str(repo/'src/robot_experiments')])}
    result = subprocess.run([sys.executable, '-I', '-c',
                             'import sys; sys.path[:0] = ' + repr(env['PYTHONPATH'].split(os.pathsep)) + '\n' + code,
                             str(dataset)], cwd=dataset, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_window_and_skew_arguments_are_validated(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    frame = load_run(dataset).stream('target_truth')
    for skew in [0., -1., float('nan'), float('inf')]:
        with pytest.raises(ValueError, match='max_skew'):
            align_streams(frame, frame, max_skew=skew)
    for window in [(1.,0.), (0.,float('inf'))]:
        with pytest.raises(ValueError, match='window'):
            align_streams(frame, frame, max_skew=.08, window=window)


def test_invalid_or_unstamped_epochs_remain_raw_but_are_reported_unalignable(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    records = [observation(.1), observation(.2), observation(.3)]
    records[1]['source_time'] = None
    records[2]['source_time'] = 'not a simulation epoch'
    write_stream(dataset, 'partially_stamped', records)
    run = load_run(dataset)
    frame = run.stream('partially_stamped')
    assert frame.source_time.tolist() == [.1, None, 'not a simulation epoch']
    result = align_streams(frame, run.stream('target_truth'), max_skew=.1)
    assert result.source_time.tolist() == [.1]
    assert result.attrs['alignment']['left']['invalid_timestamps'] == 2


def test_empty_forecasts_and_invalid_mapping_are_explicit(dataset):
    from ml_workspace.scripts.datasets import forecast_positions, load_run
    run = load_run(dataset)
    empty = forecast_positions(run.stream('missing'), run.stream('target_truth'),
                               position_indices=[0,1,2], max_skew=.1)
    assert empty.empty
    assert empty.attrs['alignment']['coverage'] is None
    for indices in [[0,0,1], [0,1], [-1,1,2], [True,1,2]]:
        with pytest.raises(ValueError, match='position_indices'):
            forecast_positions(run.stream('missing'), run.stream('target_truth'),
                               position_indices=indices, max_skew=.1)


def test_scored_forecast_origins_do_not_borrow_future_truth_outside_window(dataset):
    from ml_workspace.scripts.datasets import forecast_positions, load_run
    data = {'horizon': 2, 'state_dimension': 3, 'timestamps': [.3,.5],
            'states': [[.3,0,0],[.5,0,0]]}
    write_stream(dataset, 'prediction', [observation(.1, data)])
    run = load_run(dataset)
    result = forecast_positions(run.stream('prediction'), run.stream('target_truth'),
                                position_indices=[0,1,2], max_skew=.11, window=run.scoring_window)
    assert result.matched.tolist() == [True,False]
    assert result.target_time.tolist() == [.3,.5]


def test_nested_csv_missing_cells_are_preserved(dataset, tmp_path):
    from ml_workspace.scripts.datasets import load_run, save_processed
    table = pd.DataFrame({'vector': [[1.,2.], np.nan]})
    path = save_processed(table, tmp_path/'processed', sources=[load_run(dataset)],
                          transformation={'method':'example'}, column_roles={'vector':'estimated'})
    reloaded = pd.read_csv(path/'data.csv')
    assert json.loads(reloaded.loc[0,'vector']) == [1.,2.]
    assert pd.isna(reloaded.loc[1,'vector'])


def test_nearest_forecast_truth_must_be_finite_cartesian_position(dataset):
    from ml_workspace.scripts.datasets import forecast_positions, load_run
    data = {'horizon': 1, 'state_dimension': 3, 'timestamps': [.2], 'states': [[.2,0,0]]}
    write_stream(dataset, 'prediction', [observation(.1, data)])
    write_stream(dataset, 'target_truth', [observation(.2, {'position': [0,0]})])
    run = load_run(dataset)
    result = forecast_positions(run.stream('prediction'), run.stream('target_truth'),
                               position_indices=[0,1,2], max_skew=.1, method='nearest')
    assert not result.iloc[0].matched
    assert pd.isna(result.iloc[0].error_m)
    assert 'position' in result.iloc[0].reason


def test_duplicate_epoch_cannot_hide_mixed_frame_identifiers(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    frame = pd.DataFrame([observation(.1), observation(.1, frame='odom')])
    with pytest.raises(ValueError, match='frame'):
        align_streams(frame, load_run(dataset).stream('target_truth'), max_skew=.08)


def test_linear_position_requires_recorded_metre_units(dataset):
    from ml_workspace.scripts.datasets import align_streams, load_run
    run = load_run(dataset)
    records = run.records('target_truth')
    for r in records: r['units']['position'] = 'cm'
    with pytest.raises(ValueError, match='unit'):
        align_streams(run.stream('target_truth'), pd.DataFrame(records),
                      method='linear_position', max_skew=.08)
