"""Isolated tests for the read-only ablation evidence utility."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import yaml

_spec = importlib.util.spec_from_file_location('localization_ablation', Path(__file__).with_name('localization_ablation.py'))
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)


def row(time, **data):
    return dict(source_time=time, data=data)


def test_observed_errors_use_recorded_distance_pointing_contract_and_window():
    rows = [row(1., valid=True, task_error=[-.2, .03, .04]),
            row(2., valid=False, task_error=[1., 2., 3.]),
            row(3., valid=True, task_error=[99., 99., 99.])]
    before = deepcopy(rows)
    result = analysis.observed_errors(rows, {'task': {'type': 'distance_pointing'}}, 1., 2.)
    assert result['distance_error']['rmse'] == pytest.approx(.2)
    assert result['pointing_error']['rmse'] == pytest.approx(.05*180/analysis.np.pi)
    assert result['excluded_records'] == 1
    assert rows == before
    assert not analysis.observed_errors(rows, {'task': {'type': 'cartesian'}}, 1., 2.)['available']


def test_localization_absence_is_unavailable_and_resets_are_visible():
    empty = analysis.localization_diagnostics([], [], 1., 2.)
    assert not empty['diagnostics_available']
    assert empty['last_cumulative_snapshot'] is None
    assert empty['measurement_count_scoring'] == 0
    rows = [row(None, parsed={'time': t, 'localization': {'updates': count, 'rejected': 2, 'nis': 1.}})
            for t, count in ((.9, 5), (1.2, 7), (1.8, 0))]
    result = analysis.localization_diagnostics(rows, [row(.9), row(1.5)], 1., 2.)
    assert result['counter_reset_detected']
    assert result['measurement_count_total'] == 2 and result['measurement_count_scoring'] == 1
    assert [r['time'] for r in result['scoring_counter_bracket']] == [.9, 1.8]
    assert result['sampled_nis']['sample_count'] == 2


def test_bounds_do_not_hide_excess_or_missing_commands():
    rows = [row(1., valid=True, safe_velocity=[.6, -.2], active_bounds=1),
            row(1.1, valid=False, reason='stale'), row(1.2, valid=True, safe_velocity=[])]
    result = analysis.command_bounds(rows, {'velocity': {'lower': [-.5, -.3], 'upper': [.5, .3]}}, 1., 2.)
    assert result['max_bound_excess'] == pytest.approx([.1, 0.])
    assert result['peak_abs_safe_velocity'] == [.6, .2]
    assert result['invalid_reasons'] == {'stale': 1}
    assert result['malformed_samples'] == 1
    assert analysis.command_bounds([], {'velocity': {'lower': [-1.], 'upper': [1.]}}, 1., 2.)['max_bound_excess'] is None


def test_pair_check_detects_only_treatment_and_rejects_controller_changes(tmp_path):
    paths = [tmp_path / name for name in ('off', 'on')]
    for path, enabled in zip(paths, (False, True)):
        (path / 'inputs').mkdir(parents=True)
        docs = {'estimation': {'estimation_node': {'ros__parameters': {'localization_enabled': enabled}}},
                'localization_sensor': {'localization_sensor': {'enabled': enabled}},
                'strategy': {'controller': {'parameters': {'gains': [2., 6., 6.]}}}}
        for name, data in docs.items():
            (path / 'inputs' / (name + '.yaml')).write_text(yaml.safe_dump(data))
        (path / 'metadata.json').write_text(json.dumps({'seed': 42, 'experiment_definition': {'definition': {
            'experiment': dict(duration=15., settling_time=3., seeds=[42], execution={}, runtime={})}}}))
    assert analysis.pair_check(*paths)['matched_configuration']
    (paths[1] / 'inputs/strategy.yaml').write_text(yaml.safe_dump({'controller': {'parameters': {'gains': [1., 3., 3.]}}}))
    assert not analysis.pair_check(*paths)['matched_configuration']


def test_cli_refuses_writing_inside_immutable_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['analysis', '--run', str(tmp_path), '--output', str(tmp_path / 'overwrite.json')])
    with pytest.raises(SystemExit) as exc:
        analysis.main()
    assert exc.value.code == 2
    assert not (tmp_path / 'overwrite.json').exists()
