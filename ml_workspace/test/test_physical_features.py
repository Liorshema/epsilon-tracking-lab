"""Physical feature ownership, causal snapshots, continuity and Run discovery."""
import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from ml_workspace.scripts.datasets import load_run
from ml_workspace.scripts.features import build_causal_tracking_dataset, replay_tracking_events
from ml_workspace.test.test_datasets import dataset, write_stream, rewrite_manifest
from ml_workspace.test.test_tracking import configure, control_record
from ml_workspace.test.test_tracking_prediction import Learner
from robot_control.learning import ModelSpec, BoundModel, TrackingErrorSession, ContextShadow, context_contract
from test_physical_features import physical_pipeline, state, reference


def contexts(times=(10., 10.2, 10.4, 10.6)):
    pipeline = physical_pipeline()
    result = []
    for i, t in enumerate(times, 1):
        result.append(pipeline.compute(state(t), reference(t), t, capture_context=True,
            prediction_reference_time=t-.1, clock_session='one', context_sequence=i,
            inference_clock=lambda t=t: t+.01).inference_context)
    return result


def exported(dataset, cs):
    configure(dataset, controller='jacobian', task='cartesian', selection=np.eye(6)[[0]].tolist())
    records = []
    for c in cs:
        r = control_record(c['evaluation_time']+.02, [c['features']['position_x_error_m']],
                           arrival=100+c['evaluation_time'])
        r['data']['inference_context_json'] = json.dumps(c)
        records.append(r)
    write_stream(dataset, 'control', records)
    rewrite_manifest(dataset, lambda m: m.update(window={
        'window_start':min(c['evaluation_time'] for c in cs),
        'window_end':max(c['inference_time'] for c in cs)}))
    return load_run(dataset)


def options():
    return dict(features=['tracking_speed_m_s', 'reference_velocity_x_m_s', 'joint_position:hinge'],
        components=['position_x_error_m'], horizon_s=.19, match_tolerance_s=.02,
        pending_ttl_s=10, max_pending=16, scored=False, context_mode='context')


def test_physical_discovery_and_flat_dataset_match_injected_observer(dataset):
    from ml_workspace.scripts.features import causal_feature_dictionary
    cs = contexts()
    run = exported(dataset, cs)
    dictionary = causal_feature_dictionary(run, horizon_s=.19, components=['position_x_error_m'])
    assert dictionary['joint_position:hinge']['unit'] == 'rad'
    assert dictionary['joint_position:hinge']['available_records'] == 4
    table = build_causal_tracking_dataset(run, **options())
    contract = context_contract(cs[0], horizon_s=.19, components=['position_x_error_m'])
    names = tuple(options()['features'])
    spec = ModelSpec(contract, names, tuple(dictionary[n]['unit'] for n in names),
                     feature_contracts=tuple(dictionary[n].get('compatibility', '') for n in names))
    engine = TrackingErrorSession(spec, adaptation=BoundModel(Learner(1), spec), enabled=True,
        match_tolerance_s=.02, pending_ttl_s=10, max_pending=16)
    shadow = ContextShadow(engine)
    shadow.start_run(run.metadata['run_id'])
    reports = [shadow(c) for c in cs]
    forecasts = [r['prediction']['forecast'] for r in reports]
    from robot_control.learning import shadow_record
    assert shadow_record(reports[0])['forecast']['feature_contracts'] == list(spec.feature_contracts)
    np.testing.assert_array_equal(np.vstack([f.X for f in forecasts]), table[list(names)].values)
    assert table.label_available.tolist() == [True, True, True, False]
    assert [u['observation'].source_time for r in reports for u in r['updates']
            if u['status'] == 'updated'] == table.label_time.iloc[:3].tolist()
    assert table.attrs['context_completeness']['sequence_gaps'] == 0
    assert table.attrs['context_completeness']['status'] == 'contiguous_observed_interval'
    assert not table.attrs['runtime_parity_verified']


def test_robot_specific_features_require_binding_and_morphology_changes_reject(dataset):
    from ml_workspace.scripts.features import causal_feature_dictionary
    cs = contexts()
    run = exported(dataset, cs)
    dictionary = causal_feature_dictionary(run, horizon_s=.19, components=['position_x_error_m'])
    contract = context_contract(cs[0], horizon_s=.19, components=['position_x_error_m'])
    spec = ModelSpec(contract, ('joint_position:hinge',), ('rad',))
    session = TrackingErrorSession(spec, adaptation=BoundModel(Learner(1), spec), enabled=True,
        match_tolerance_s=.02, pending_ttl_s=10, max_pending=16)
    shadow = ContextShadow(session); shadow.start_run('run')
    assert 'compatibility' in shadow(cs[0])['prediction']['reason']
    bound = replace(spec, feature_contracts=(dictionary['joint_position:hinge']['compatibility'],))
    session = TrackingErrorSession(bound, adaptation=BoundModel(Learner(1), bound), enabled=True,
        match_tolerance_s=.02, pending_ttl_s=10, max_pending=16)
    shadow = ContextShadow(session); shadow.start_run('run')
    cs[0]['task']['chart']['valid'] = False  # a joint angle is not an angular task-chart component
    assert shadow(cs[0])['prediction']['forecast'] is not None
    changed = deepcopy(cs[1])
    changed['feature_definitions']['joint_position:hinge']['compatibility'] = 'different morphology'
    assert 'compatibility' in shadow(changed)['prediction']['reason']


def test_source_epochs_keep_prediction_availability_distinct_from_reference_epoch(dataset):
    cs = contexts()
    cs[0]['robot_state_time'] = 9.9
    cs[0]['prediction_reference_time'] = 9.8
    run = exported(dataset, cs)
    event = next(replay_tracking_events(run, **options()))
    forecast = event['prediction']['forecast']
    assert forecast is not None
    assert forecast.features.source_times == (9.9, 9.8, 9.9)
    assert cs[0]['reference_sample_time'] == 10.1 > forecast.features.anchor_time
    # Future prediction sample is causally available, not a future observation.
    cs[0]['robot_state_time'] = 10.5
    invalid = next(replay_tracking_events(exported(dataset, cs), **options()))
    assert invalid['prediction']['forecast'] is None
    assert 'future' in invalid['prediction']['reason']


def test_sequence_gap_clears_pending_and_history_before_label_matching(dataset):
    cs = contexts()
    cs[2]['context_sequence'] = 4
    cs[3]['context_sequence'] = 5
    run = exported(dataset, cs)
    config = options() | {'features': ['position_x_error_m', 'position_x_error_m__lag_1'], 'horizon_s': .39}
    table = build_causal_tracking_dataset(run, **config)
    assert table.features_complete.tolist() == [False, True, False, True]
    assert table.context_sequence.tolist() == [1, 2, 4, 5]
    assert table.continuity_status.iloc[2] == 'gap'
    assert table.missing_context_events.iloc[2] == 1
    assert not table.label_available.any()
    assert table.label_reason.iloc[1] == 'compatibility/continuity barrier'
    assert table.attrs['context_completeness']['sequence_gaps'] == 1
    assert table.attrs['context_completeness']['status'] == 'gaps_detected'


def test_duplicate_and_reordered_context_sequence_cannot_supervise_or_pollute_history(dataset):
    cs = contexts()
    cs[1]['context_sequence'] = 1
    run = exported(dataset, cs)
    table = build_causal_tracking_dataset(run, **options())
    assert table.continuity_status.iloc[1] == 'duplicate_or_reordered'
    assert not table.features_complete.iloc[1]
    assert not table.label_available.iloc[0]
    assert table.attrs['context_completeness']['duplicate_or_reordered'] == 1


def test_missing_historical_physical_features_are_explicit_and_not_zero_filled(dataset):
    from ml_workspace.scripts.features import causal_feature_dictionary
    cs = contexts()
    for c in cs:
        c['schema_version'] = 1
        c.pop('context_sequence', None)
        c.pop('feature_definitions')
        c['features'] = {'position_x_error_m': 1., 'relative_distance_m': 2.}
        c['feature_units'] = {'position_x_error_m': 'm', 'relative_distance_m': 'm'}
    run = exported(dataset, cs)
    discovery = causal_feature_dictionary(run, horizon_s=.19, components=['position_x_error_m'])
    assert 'tracking_speed_m_s' not in discovery
    with pytest.raises(ValueError, match='unsupported'):
        build_causal_tracking_dataset(run, **options())
    old = build_causal_tracking_dataset(run, **(options() | {'features': ['position_x_error_m']}))
    assert old.attrs['context_completeness']['status'] == 'unavailable'


def test_missing_and_nonfinite_physical_scalars_remain_explicit_without_zero_substitution(dataset):
    cs = contexts()
    del cs[1]['features']['tracking_speed_m_s']
    cs[2]['features']['tracking_speed_m_s'] = float('nan')
    table = build_causal_tracking_dataset(exported(dataset, cs), **options())
    assert table.features_complete.tolist() == [True, False, False, True]
    assert np.isnan(table.tracking_speed_m_s.iloc[1:3]).all()
    assert 'unavailable' in table.feature_reason.iloc[1]
    assert 'nonfinite' in table.feature_reason.iloc[2]


def test_context_session_reset_requires_explicit_run_reset_and_resets_sequences(dataset):
    cs = contexts()
    cs[1].update(clock_session='two', context_sequence=1)
    table = build_causal_tracking_dataset(exported(dataset, cs), **options())
    assert not table.features_complete.iloc[1]
    assert 'Run reset' in table.feature_reason.iloc[1]
    assert table.label_reason.iloc[0] == 'compatibility/continuity barrier'


def test_physical_feature_export_preserves_originals_and_availability(dataset, tmp_path):
    from ml_workspace.scripts.datasets import save_processed
    from ml_workspace.scripts.features import causal_feature_dictionary
    run = exported(dataset, contexts((10., 10.3, 10.6, 10.9)))
    before = {p:p.read_bytes() for p in run.path.rglob('*') if p.is_file()}
    dictionary = causal_feature_dictionary(run, horizon_s=.25)
    candidates = ['position_x_error_m', 'position_x_error_m__rate', 'relative_distance_m',
                  'tracking_speed_m_s', 'reference_radial_velocity_m_s',
                  'reference_relative_velocity_x_m_s']
    selected = [n for n in candidates if n in dictionary and dictionary[n].get('available') is not False]
    frame = build_causal_tracking_dataset(run, features=selected, components=['position_x_error_m'],
        horizon_s=.25, match_tolerance_s=.05, pending_ttl_s=10., max_pending=128, context_mode='context')
    save_processed(frame, tmp_path/'physical-export', sources=[run],
        transformation=frame.attrs['transformation'], column_roles=frame.attrs['column_roles'])
    metadata = json.loads((tmp_path/'physical-export/metadata.json').read_text())
    assert metadata['alignment']['context_mode'] == 'context'
    assert metadata['alignment']['context_completeness']['status'] == 'contiguous_observed_interval'
    assert metadata['alignment']['coverage']['issued'] > 0
    assert metadata['alignment']['coverage']['labels_available'] > 0
    assert 'reference_radial_velocity_m_s' not in metadata['alignment']['feature_columns']
    assert before == {p:p.read_bytes() for p in before}


def test_missing_sequence_after_sequenced_event_cannot_bridge_pending_or_history(dataset):
    cs = contexts()
    cs[1].pop('context_sequence')
    config = options() | {'features':['position_x_error_m', 'position_x_error_m__lag_1'],
                          'horizon_s':.39}
    table = build_causal_tracking_dataset(exported(dataset, cs), **config)
    assert not table.features_complete.iloc[1]
    assert 'sequence' in table.feature_reason.iloc[1]
    assert not table.features_complete.iloc[2]  # next known epoch starts fresh history
    assert table.features_complete.iloc[3]
    assert not table.label_available.any()
    assert table.continuity_segment.iloc[1] > table.continuity_segment.iloc[0]


@pytest.mark.parametrize('invalid_sequence', [0, 'bad', 1.5, True])
def test_malformed_sequence_never_certifies_contiguous_observed_interval(dataset, invalid_sequence):
    cs = contexts()
    cs[1]['context_sequence'] = invalid_sequence
    table = build_causal_tracking_dataset(exported(dataset, cs[:2]), **options())
    assert not table.features_complete.iloc[1]
    assert table.attrs['context_completeness']['status'] != 'contiguous_observed_interval'


def test_sequence_without_clock_session_cannot_certify_completeness(dataset):
    cs = contexts()
    for c in cs:c.pop('clock_session')
    table = build_causal_tracking_dataset(exported(dataset, cs), **options())
    assert not table.features_complete.any()
    assert table.attrs['context_completeness']['status'] == 'unavailable'


def scored_export(dataset, cs, *, window=(10.4, 10.81), invalid_initial=False):
    run = exported(dataset, cs)
    if invalid_initial:
        records = run.records('control')
        initial = json.loads(records[0]['data']['inference_context_json'])
        initial.update(available=False, inference_time=None, reason='waiting for inputs')
        records[0]['data']['inference_context_json'] = json.dumps(initial)
        write_stream(dataset, 'control', records)
    rewrite_manifest(dataset, lambda m: m.update(window={
        'window_start': window[0], 'window_end': window[1]}))
    return load_run(dataset)


@pytest.mark.parametrize('invalid_initial', [False, True])
def test_recording_continuity_uses_unfiltered_prefix_and_tail(dataset, invalid_initial):
    run = scored_export(dataset, contexts((10., 10.2, 10.4, 10.6, 10.8, 11.)),
                        invalid_initial=invalid_initial)
    config = options() | {'scored': True, 'features': [
        'position_x_error_m', 'position_x_error_m__lag_1']}
    table = build_causal_tracking_dataset(run, **config)
    assert table.context_sequence.tolist() == ([1, 3, 4, 5] if invalid_initial else [3, 4, 5])
    assert table.features_complete.tolist() == ([False, False, True, True] if invalid_initial else [False, True, True])
    assert table.label_available.tolist() == ([False, False, True, False] if invalid_initial else [False, True, False])
    diagnostic = table.attrs['context_completeness']
    assert diagnostic['sequence_gaps'] == 0
    assert diagnostic['status'] == 'contiguous_observed_interval'
    assert diagnostic['sequenced_records'] == 6
    assert diagnostic['sequence_fields_present'] == 6
    assert diagnostic['prefix_and_tail_complete'] is False
    assert table.attrs['coverage']['pending'] == 1  # excluded tail neither labels nor expires
    assert not table.missing_context_events.any()
    assert table.selection_boundary.tolist() == ([False, True, False, False] if invalid_initial else [True, False, False])
    assert {k: table.attrs['selection'][k] for k in (
        'retained_decisions', 'excluded_decisions', 'retained_unknown_epoch')} == {
        'retained_decisions': 4 if invalid_initial else 3,
        'excluded_decisions': 2 if invalid_initial else 3,
        'retained_unknown_epoch': int(invalid_initial)}
    events = list(replay_tracking_events(run, **config))
    forecasts = [e['prediction']['forecast'] for e in events if e['prediction'].get('forecast')]
    np.testing.assert_array_equal(np.vstack([f.X for f in forecasts]),
                                  table.loc[table.features_complete, config['features']].to_numpy())
    labels = {u['forecast'].ticket: (u['observation'], e) for e in events
              for u in e['updates'] if u['status'] == 'supervised'}
    for row in table.loc[table.label_available].to_dict('records'):
        obs, event = labels[row['ticket']]
        assert (obs.source_time, obs.delivered_at, event['event_index']) == (
            row['label_time'], row['label_arrival'], row['label_event_index'])
        np.testing.assert_array_equal(obs.values, [row[n] for n in table.attrs['label_columns']])
        assert run.scoring_window[0] <= event['source_time'] <= run.scoring_window[1]
    audit = list(replay_tracking_events(run, include_excluded=True, **config))
    assert len(audit) == 6
    assert [e['event_index'] for e in audit if e['selected']] == table.event_index.tolist()
    for event in audit:
        if not event['selected']:
            assert event['observation'] is None
            assert event['updates'] == []
            assert event['prediction'] == {'status': 'excluded', 'forecast': None}


@pytest.mark.parametrize('missing_index, window', [
    (1, (10.6, 10.81)),  # missing pre-score event, gap observed before selection
    (3, (10.4, 10.81)),  # missing in-score event
    (4, (10.4, 10.61)),  # missing post-score event
])
def test_actual_recording_gap_remains_visible_inside_or_outside_selection(dataset, missing_index, window):
    cs = contexts((10., 10.2, 10.4, 10.6, 10.8, 11.))
    del cs[missing_index]
    table = build_causal_tracking_dataset(scored_export(dataset, cs, window=window),
        **(options() | {'scored': True, 'features': ['position_x_error_m'], 'horizon_s': .39}))
    assert table.attrs['context_completeness']['status'] == 'gaps_detected'
    assert table.attrs['context_completeness']['sequence_gaps'] == 1
    if missing_index == 3:
        assert not table.label_available.any()  # actual gap clears pending before supervision
        assert table.label_reason.iloc[0] == 'compatibility/continuity barrier'
    else:
        assert not table.missing_context_events.any()  # recording audit is not the selected trace


@pytest.mark.parametrize('sequence', [1, 2])
def test_excluded_duplicate_or_reordered_decisions_are_still_reported(dataset, sequence):
    cs = contexts((10., 10.2, 10.4, 10.6, 10.8, 11.))
    cs[2]['context_sequence'] = sequence
    table = build_causal_tracking_dataset(scored_export(dataset, cs, window=(10.6, 10.81)),
        **(options() | {'scored': True}))
    assert table.attrs['context_completeness']['duplicate_or_reordered'] == 1
    assert table.attrs['context_completeness']['status'] != 'contiguous_observed_interval'


@pytest.mark.parametrize('field, value', [
    ('context_sequence', None), ('context_sequence', 'bad'), ('context_sequence', True),
    ('clock_session', None), ('clock_session', ''), ('clock_session', 42),
    ('clock_session', 'changed'),
])
def test_excluded_malformed_or_changed_sequence_session_cannot_certify_recording(dataset, field, value):
    cs = contexts((10., 10.2, 10.4, 10.6, 10.8, 11.))
    cs[1][field] = value
    table = build_causal_tracking_dataset(scored_export(dataset, cs),
        **(options() | {'scored': True}))
    assert table.attrs['context_completeness']['status'] != 'contiguous_observed_interval'
    assert table.attrs['context_completeness']['invalid_records'] >= 1


def test_selection_reentry_clears_history_and_pending_without_inventing_recording_gap(dataset):
    # Recorder order is authoritative; a source-time regression can leave and reenter selection.
    cs = contexts((10., 10.4, 10.6, 10.2, 10.8, 11., 11.2, 11.4))
    run = scored_export(dataset, cs, window=(10.4, 11.21))
    table = build_causal_tracking_dataset(run, **(options() | {'scored': True,
        'features': ['position_x_error_m', 'position_x_error_m__lag_1']}))
    assert table.context_sequence.tolist() == [2, 3, 5, 6, 7]
    assert table.features_complete.tolist() == [False, True, False, True, True]
    assert not table.label_available.iloc[1]
    assert table.label_reason.iloc[1] == 'compatibility/continuity barrier'
    assert table.continuity_segment.iloc[2] > table.continuity_segment.iloc[1]
    assert table.attrs['context_completeness']['sequence_gaps'] == 0


def test_selected_schema_one_does_not_claim_recording_completeness(dataset):
    cs = contexts((10., 10.2, 10.4, 10.6, 10.8, 11.))
    for c in cs:
        c['schema_version'] = 1
        c.pop('context_sequence')
    table = build_causal_tracking_dataset(scored_export(dataset, cs),
        **(options() | {'scored': True}))
    assert table.attrs['context_completeness']['status'] == 'unavailable'
    assert table.attrs['context_completeness']['sequence_fields_present'] == 0
