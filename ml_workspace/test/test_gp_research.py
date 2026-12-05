"""Offline research isolation and metric contracts; no ROS/registry writes."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import pytest
from ml_workspace.scripts import gp_research as research
from ml_workspace.test.test_datasets import dataset


def config():
    return {'runs': {'train': [{'run_id': 'a', 'seed': 1}],
                     'validation': [{'run_id': 'b', 'seed': 2}],
                     'test': [{'run_id': 'c', 'seed': 3}]}}


def test_split_duplicates_are_rejected():
    research.check_splits(config())
    for field in ('run_id', 'seed'):
        value = config(); value['runs']['test'][0][field] = value['runs']['train'][0][field]
        with pytest.raises(ValueError, match='split|duplicate'):
            research.check_splits(value)


def test_balanced_training_selection_is_deterministic_and_bounded():
    frame = pd.DataFrame({'run_id': ['a']*10+['b']*20+['c']*30,
                          'source_time': list(range(10))+list(range(20))+list(range(30))})
    indices = research.training_indices(frame, 12)
    assert len(indices) == len(set(indices)) == 12
    assert frame.iloc[indices].groupby('run_id').size().to_dict() == {'a': 4, 'b': 4, 'c': 4}
    np.testing.assert_array_equal(indices, research.training_indices(frame, 12))
    assert frame.equals(frame.copy())


def test_metrics_separate_units_and_validate_shapes():
    rows = research.component_metrics(np.array([[1., 0., 0.], [3., 2., 4.]]),
        np.zeros((2, 3)), ['r', 'p1', 'p2'], ['m', 'rad', 'rad'])
    assert rows[0]['rmse'] == pytest.approx(np.sqrt(5)) and rows[0]['mae'] == 2
    assert rows[1]['rmse_deg'] == pytest.approx(np.degrees(np.sqrt(2)))
    assert rows[0]['unit'] == 'm' and 'rmse_deg' not in rows[0]
    with pytest.raises(ValueError):
        research.component_metrics(np.ones((2, 2)), np.ones((2, 1)), ['r'], ['m'])
    with pytest.raises(ValueError):
        research.component_metrics(np.array([[np.nan]]), np.zeros((1, 1)), ['r'], ['m'])


def test_calibration_uses_supplied_validation_residuals_only():
    truth = np.array([[0., 0.], [1., 2.], [2., 4.]])
    scale = research.interval_scale(truth, np.zeros_like(truth), np.ones_like(truth), .95)
    np.testing.assert_allclose(scale, np.quantile(abs(truth), .95, axis=0)/1.959963984540054)
    assert scale.shape == (2,)
    with pytest.raises(ValueError): research.interval_scale(truth, truth, np.zeros_like(truth), .95)


def test_case_spec_retains_chart_frame_and_exact_feature_order():
    from robot_control.learning import ModelSpec, ErrorContract
    spec = ModelSpec(ErrorContract('distance_pointing', ('r', 'p1', 'p2'), ('m', 'rad', 'rad'),
        'owner fixture', 'odom', .25, chart_id='forward fixture'),
        ('r', 'p1', 'r__rate'), ('m', 'rad', 'm/s'))
    selected = research.case_spec(spec, {'features': ['p1', 'r'], 'outputs': ['r']})
    assert selected.feature_names == ('p1', 'r') and selected.feature_units == ('rad', 'm')
    assert selected.contract.components == ('r',) and selected.contract.chart_id == spec.contract.chart_id
    assert selected.contract.frame_id == 'odom' and selected.contract.horizon_s == .25
    with pytest.raises(ValueError): research.case_spec(spec, {'features': ['future_label'], 'outputs': ['r']})


def test_linear_scaling_is_train_only_and_predictions_use_raw_features():
    X = np.array([[100., 2.], [110., 3.], [120., 1.], [130., 4.]])
    y = X @ np.array([[2.], [-3.]]) + 4.
    model = research.fit_linear(X, y)
    np.testing.assert_allclose(model.predict([[200., 10.]]), [[374.]], rtol=1e-12)


def test_freeze_is_explicit_immutable_and_contains_no_heldout_scores(tmp_path):
    payload = {'selection_basis': 'validation only', 'radial_model': 'GP-02', 'hyperparameters': [1., .1]}
    file = tmp_path/'selection.json'
    research.freeze_selection(file, payload)
    assert json.loads(file.read_text()) == payload
    with pytest.raises(FileExistsError): research.freeze_selection(file, payload)
    with pytest.raises(ValueError):
        research.freeze_selection(tmp_path/'bad.json', payload | {'test_metrics': {'rmse': 0.}})


def test_training_does_not_mutate_rows_or_accept_heldout_data():
    X = np.linspace(-1, 1, 20)
    train = pd.DataFrame({'run_id': ['a']*20, 'source_time': np.arange(20),
                          'r': X, 'label_r': 2*X+.1})
    validation = train.assign(run_id='b')
    saved = deepcopy(train)
    cases = {'GP-01': {'features': ['r'], 'outputs': ['r']}}
    options = {'length_scales': [.5, 1.], 'noise_stds': [.1], 'max_train': 12}
    fitted, search, indices = research.fit_candidates(train, validation, cases, options)
    assert len(search) == 2 and len(indices) == 12
    assert fitted['GP-01']['model'].X.shape == (12, 1)
    np.testing.assert_allclose(fitted['GP-01']['model'].x_mean,
                               train.iloc[indices][['r']].mean().to_numpy())
    pd.testing.assert_frame_equal(train, saved)
    again, _, _ = research.fit_candidates(train, validation, cases, options)
    np.testing.assert_array_equal(fitted['GP-01']['model'].predict([[.3]]),
                                  again['GP-01']['model'].predict([[.3]]))


def test_canonical_preparation_keeps_future_changes_out_of_features(dataset, monkeypatch):
    from ml_workspace.test.test_physical_features import contexts, exported
    cs = contexts(tuple(10.+.2*i for i in range(6)))
    options = {'features': ['position_x_error_m', 'position_x_error_m__rate'],
               'components': ['position_x_error_m'],
               'preparation': {'horizon_s': .19, 'match_tolerance_s': .02,
                               'pending_ttl_s': 10., 'max_pending': 128}}
    run = exported(dataset, cs)
    before = research.prepare_run(run, options)
    assert before.sample_complete.any()
    altered = deepcopy(cs)
    altered[-1]['features']['position_x_error_m'] += 99
    after = research.prepare_run(exported(dataset, altered), options)
    columns = options['features']
    pd.testing.assert_frame_equal(before.loc[before.source_time < 10.8, columns],
                                  after.loc[after.source_time < 10.8, columns])
    assert not before.label_position_x_error_m.equals(after.label_position_x_error_m)
    corrupted = before.copy(deep=True)
    row = corrupted.index[corrupted.sample_complete][0]
    corrupted.loc[row, 'label_time'] = corrupted.loc[row, 'source_time'] - 1.
    monkeypatch.setattr(research, 'build_causal_tracking_dataset', lambda *a, **k: corrupted)
    with pytest.raises(ValueError, match='Causal'):
        research.prepare_run(run, options)


def test_runtime_readiness_reports_scalar_angular_rate_incompatibility(dataset):
    from ml_workspace.test.test_physical_features import contexts, exported
    components = ['position_x_error_m', 'pointing_tangent_1_rad', 'pointing_tangent_2_rad']
    cs = contexts(tuple(10.+.2*i for i in range(6)))
    for c in cs:
        c['task'].update(components=components, units=['m', 'rad', 'rad'],
            chart={'definition': {'fixture': 'forward tangent chart'}, 'valid': True, 'reason': None})
        for name in components[1:]:
            c['features'][name] = .1; c['feature_units'][name] = 'rad'
    run = exported(dataset, cs)
    features = components + [n+'__rate' for n in components]
    options = {'preparation': {'horizon_s': .19, 'match_tolerance_s': .02,
                              'pending_ttl_s': 10., 'max_pending': 128},
               'cases': {'scalar': {'features': features, 'outputs': components[:1]},
                         'vector': {'features': features, 'outputs': components}}}
    result = research.runtime_readiness(run, options)
    assert not result['scalar']['ready']
    assert 'pointing_tangent_1_rad__rate' in result['scalar']['reason']
    assert result['vector']['ready'] and result['vector']['complete_rows'] > 0


def test_generic_export_audit_retains_integrity_without_bird_or_actuation_constraints(dataset, tmp_path):
    import hashlib
    import shutil
    from ml_workspace.test.test_physical_features import contexts, exported
    exported(dataset, contexts())
    runs = config()
    runs.update(preparation={'horizon_s': .25}, components=['position_x_error_m'])
    for split, entries in runs['runs'].items():
        for entry in entries:
            root = tmp_path/'independent'/entry['run_id']
            shutil.copytree(dataset, root)
            manifest = json.loads((root/'manifest.json').read_text())
            manifest.update(run_id=entry['run_id'], seed=entry['seed'])
            frozen = json.loads((root/'artifacts/config.json').read_text())
            frozen['comparison_contract'] = {'target_dynamics': {'type':'synthetic-generic'},
                                             'physical_tolerance': {'fixture': .01}}
            frozen['system']['runtime'] = {'enable_actuation':False, 'publish_commands':False}
            (root/'artifacts/config.json').write_text(json.dumps(frozen))
            manifest['configuration']['sha256'] = hashlib.sha256((root/'artifacts/config.json').read_bytes()).hexdigest()
            for name, content in {'status.json': {'run_id':entry['run_id'], 'execution_status':'completed',
                    'safety_status':{'accepted':False}, 'acceptance_gates':{}},
                    'metrics.json':{'metrics':{}}, 'inputs/robot_description.yaml': {'fixture':'generic'}}.items():
                path = root/'artifacts'/name;path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(content))
                manifest['artifacts'][name] = {'path':str(path.relative_to(root)),
                    'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            (root/'manifest.json').write_text(json.dumps(manifest))
    reports = research.audit_runs(runs, tmp_path/'independent')
    assert len(reports) == 3
    assert all(r['acceptance'] is False and r['safety_status']['accepted'] is False for r in reports)
    assert all(r['available_contexts'] == 4 for r in reports)
    assert len({r['comparison_contract_sha256'] for r in reports}) == 1
    (tmp_path/'independent/a/artifacts/metrics.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        research.audit_runs(runs, tmp_path/'independent')


def test_fit_candidates_does_not_accept_a_heldout_selection_input():
    with pytest.raises(TypeError):
        research.fit_candidates(None, None, None, None, test='forbidden')
