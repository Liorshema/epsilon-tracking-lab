"""Trajectory presentation preserves bounded recorded XYZ evidence and frame semantics."""

import os
from copy import deepcopy
from pathlib import Path

from dash import Dash, dcc, html

import pytest

from robot_dashboard import results

from robot_experiments.backend import ExperimentBackend


def actual_page(entries):
    """Synthetic recorded coordinates with explicit timing and gap evidence."""
    return {'records': [dict(schema_version=1, source_time=t, frame_id='world',
        units={'position': 'm', 'source_time': 's'}, data={'position': xyz},
        **({'display_segment': segment} if segment is not None else {}))
        for t, xyz, segment in entries],
        'coverage': {'frames': ['world'], 'max_skew': .08}}


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('detail,expected', [
    ('full', list(range(8))), ('medium', [0, 3, 6, 7]), ('low', [0, 5, 7])])
def test_actual_detail_keeps_original_samples_endpoints_and_other_traces(mode, detail, expected):
    entries = [(i*.01, [i, i+1, i+2], 1) for i in range(8)]
    pages = {s: actual_page(entries) for s in ('actual', 'target_truth', 'target_estimate')}
    for r in pages['target_estimate']['records']:
        r['data'] = {'mean': r['data']['position'] + [0., 0., 0.]}
    original = deepcopy(pages)
    figure, _ = results.trajectory_figure(pages, mode=mode, actual_detail=detail)
    assert list(figure.data[-1].x) == expected
    assert list(figure.data[-1].customdata) == [i*.01 for i in expected]
    assert list(figure.data[0].x) == list(range(8))
    assert list(figure.data[1].x) == list(range(8))
    assert figure.data[0].mode == 'lines' and figure.data[0].line.color == '#ffffff'
    assert figure.data[1].mode == 'markers' and figure.data[1].marker.color == '#49adff'
    assert figure.data[-1].line.dash == ('dash' if mode == '2d' else 'solid')
    assert figure.data[-1].line.width == figure.data[0].line.width == 2
    assert figure.data[-1].opacity == .75
    assert figure.data[-1].connectgaps is False
    assert pages == original
    assert results.trajectory_summary(pages, figure).endswith(
        f'Actual {len(expected)}/8 ({detail.capitalize()} · '
        + ('raw)' if detail == 'full' else 'display smoothed)'))


@pytest.mark.parametrize('detail,expected', [
    ('medium', [0, 3, 4, None, 5, 8, 9, None, 10, 11]),
    ('low', [0, 4, None, 5, 9, None, 10, 11])])
def test_actual_detail_restarts_stride_and_retains_each_segment_boundary(detail, expected):
    entries = [(i*.01, [i, 0., 0.], 1) for i in range(5)]
    entries += [(.05, None, 1)]
    entries += [(i*.01, [i, 0., 0.], 1) for i in range(5, 10)]
    entries += [(i*.01, [i, 0., 0.], 2) for i in range(10, 12)]
    pages = {'actual': actual_page(entries)}
    figure, _ = results.trajectory_figure(pages, actual_detail=detail)
    assert list(figure.data[-1].x) == expected
    full, _ = results.trajectory_figure(pages, actual_detail='full')
    assert [v for v in full.data[-1].x if v is not None] == list(range(12))
    assert full.layout.uirevision == figure.layout.uirevision
    assert full.layout.xaxis.range == figure.layout.xaxis.range


def test_actual_detail_preserves_timestamp_gaps_singletons_and_full_tail():
    entries = [(0., [0., 0., 0.], None), (.2, [1., 0., 0.], None)]
    figure, _ = results.trajectory_figure({'actual': actual_page(entries)})
    assert list(figure.data[-1].x) == [0., None, 1.]
    entries = [(i*.01, [i, 0., 0.], 1) for i in range(4005)]
    full, _ = results.trajectory_figure({'actual': actual_page(entries)}, actual_detail='full')
    assert list(full.data[-1].x) == list(range(4005))


def test_full_actual_reader_uses_existing_backend_to_restore_unthinned_segments():
    from unittest.mock import Mock
    all_rows = actual_page([(i*.01, [i, 0., 0.], 1) for i in range(12)])
    all_rows['coverage'].update(valid_count=12, invalid_count=0, sampled=False)
    limited = deepcopy(all_rows)
    limited['records'] = limited['records'][::4]
    limited['coverage']['sampled'] = True
    backend = Mock()
    backend.read_tracking_trajectory.side_effect = [limited, all_rows]
    backend.iter_telemetry.return_value = []
    pages, errors = results.read_trajectory_pages(backend, 'recorded', max_points=4)
    assert not errors and pages['actual']['records'] == all_rows['records']
    assert backend.read_tracking_trajectory.call_args_list[-1].kwargs == {
        'offset': 0, 'max_points': 12}


@pytest.fixture
def trajectory_evidence(tmp_path):
    """Read retained Run evidence through the existing bounded backend API."""
    source = os.environ.get('ROBOT_DASHBOARD_RECORDED_RUN')
    if not source:
        pytest.skip('Set ROBOT_DASHBOARD_RECORDED_RUN')
    path = Path(source).resolve()
    import json

    run_id = json.loads((path / 'status.json').read_text())['run_id']
    roots = [path.parent.parent]
    failed = os.environ.get('ROBOT_DASHBOARD_FAILED_RUN')
    if failed:
        roots.append(Path(failed).resolve().parent.parent)
    backend = ExperimentBackend(tmp_path, result_roots=roots)
    pages, errors = results.read_trajectory_pages(backend, run_id)
    assert not errors
    # Raw historical predictor access remains supported, but never plotted here.
    pages['prediction'] = backend.read_telemetry(run_id, 'prediction', limit=200)
    return backend, run_id, pages


def test_3d_uses_actual_physical_tracking_point_and_recorded_targets(trajectory_evidence):
    _,run_id,pages=trajectory_evidence
    figure,note=results.trajectory_figure(pages,mode='3d',run_id=run_id,actual_detail='full')
    assert [t.type for t in figure.data]==['scatter3d']*3
    assert [t.name for t in figure.data]==['Truth','Estimation','Actual']
    for trace,stream,field in zip(figure.data,('target_truth','target_estimate','actual'),('position','mean','position')):
        records=[r for r in pages[stream]['records'] if r['data'][field] is not None]
        for axis,i in (('x',0),('y',1),('z',2)):
            assert [v for v in getattr(trace,axis) if v is not None]==[r['data'][field][i] for r in records]
        assert [v for v in trace.customdata if v is not None]==[r['source_time'] for r in records]
    assert figure.layout.scene.aspectmode=='data'
    assert figure.layout.scene.zaxis.title.text=='Z [m]'
    assert figure.layout.scene.xaxis.title.text=='X [m]'
    assert any('world' in a.text for a in figure.layout.annotations)
    assert 'distance' in note and 'physical' in note



def test_2d_ranges_fit_recorded_points_and_equal_physical_scaling(trajectory_evidence):
    """Fixed or zero-anchored ranges waste space; an unconstrained aspect distorts paths."""
    _, run_id, pages = trajectory_evidence
    figure, _ = results.trajectory_figure(pages, mode='2d', run_id=run_id)
    assert figure.layout.yaxis.scaleanchor == 'x'
    assert figure.layout.yaxis.scaleratio == 1
    assert figure.layout.xaxis.constrain == 'domain'
    assert figure.layout.yaxis.constrain == 'domain'
    for axis in ('x', 'y'):
        samples = [value for trace in figure.data for value in getattr(trace, axis)]
        lower, upper = getattr(figure.layout, axis + 'axis').range
        assert lower < min(samples) <= max(samples) < upper
        assert upper - lower < 1.3 * (max(samples) - min(samples))
    again, _ = results.trajectory_figure(pages, mode='3d', run_id=run_id)
    other, _ = results.trajectory_figure(pages, mode='2d', run_id='different-run')
    assert (
        len({figure.layout.uirevision, again.layout.uirevision, other.layout.uirevision}) == 3
    )


@pytest.mark.parametrize(
    'bad', [None, [], [1, 2], [1, 2, float('nan')], [1, 2, float('inf')], [True, 2, 3]]
)
def test_missing_or_nonfinite_xyz_never_becomes_a_fabricated_3d_sample(
    trajectory_evidence, bad
):
    """Omit invalid XYZ samples without inventing coordinates."""
    _, run_id, original = trajectory_evidence
    pages = deepcopy(original)
    records = pages['target_truth']['records']
    records[0]['data']['position'] = bad
    figure, note = results.trajectory_figure(pages, mode='3d', run_id=run_id)
    assert list(figure.data[0].z) == [None] + [row['data']['position'][2] for row in records[1:]]
    assert 'invalid' in note.lower()


def test_mixed_frames_reject_entire_stream_instead_of_plotting_accepted_prefix(
    trajectory_evidence,
):
    """Reject a mixed-frame stream including its apparently valid prefix."""
    _, run_id, original = trajectory_evidence
    pages = deepcopy(original)
    pages['target_estimate']['records'][1]['frame_id'] = 'different-frame'
    figure, note = results.trajectory_figure(pages, mode='3d', run_id=run_id)
    assert [trace.name for trace in figure.data] == ['Truth', 'Estimation', 'Actual']
    assert all(v is None for v in figure.data[1].x)
    assert 'different-frame' in note


@pytest.mark.parametrize('mutation', ['frame', 'units', 'epochs', 'message'])
def test_historical_prediction_mutations_cannot_affect_primary_spatial_plot(trajectory_evidence,mutation):
    _,run_id,original=trajectory_evidence
    pages=deepcopy(original)
    before,_=results.trajectory_figure(original,mode='3d',run_id=run_id)
    prediction=pages['prediction']['records'][-1]
    if mutation=='frame':prediction['frame_id']=''
    elif mutation=='units':prediction['units']['position']='cm'
    elif mutation=='epochs':prediction['data']['timestamps']=[1]
    else:pages['prediction']['records'][-1]=None
    figure,_=results.trajectory_figure(pages,mode='3d',run_id=run_id)
    assert [t.name for t in figure.data]==['Truth','Estimation','Actual']
    assert figure.to_plotly_json()==before.to_plotly_json()



def _walk(component):
    yield component
    children = getattr(component, 'children', None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _walk(child)
    elif children is not None:
        yield from _walk(children)


def test_missing_data_keeps_graph_and_default_toggle_mounted(trajectory_evidence):
    """Keep mode and graph controls usable when recorded coordinates are unavailable."""
    backend, run_id, _ = trajectory_evidence
    view = results.results_view(backend, run_id, offset=100000)
    components = list(_walk(view))
    graph = next((c for c in components if getattr(c, 'id', None) == 'trajectory-graph'), None)
    toggle = next((c for c in components if getattr(c, 'id', None) == 'trajectory-mode'), None)
    assert isinstance(graph, dcc.Graph)
    assert len(graph.figure.data) == 0
    assert isinstance(toggle, dcc.RadioItems) and toggle.value == '2d'
    assert graph.config['displayModeBar'] is True
    assert 'zoomIn2d' in graph.config['modeBarButtonsToAdd']
    assert 'resetScale2d' in graph.config['modeBarButtonsToAdd']


@pytest.mark.parametrize('offset', [3, 3.0])
def test_mode_callback_scans_bounded_pages_and_resets_run_camera(trajectory_evidence, offset):
    """Reread the selected bounded page through the scoped mode callback."""
    backend, run_id, pages = trajectory_evidence
    assert callable(getattr(results, 'register_trajectory', None))
    app = Dash(__name__)
    app.layout = html.Div(
        [
            dcc.RadioItems(id='trajectory-mode', value='2d'),
            dcc.Dropdown(id='results-run', value=run_id),
            dcc.Input(id='result-offset', value=3),
            dcc.Graph(id='trajectory-graph'),
            html.H2(id='trajectory-panel-heading'),
        ]
    )
    # The real backend remains responsible for reads; log only the requested bounds.
    original_read = backend.iter_telemetry
    reads = []

    def recording_read(rid, stream, *, offset, limit):
        reads.append((rid, stream, offset, limit))
        return original_read(rid, stream, offset=offset, limit=limit)

    backend.iter_telemetry = recording_read
    results.register_trajectory(app, backend)
    key, callback = next(iter(app.callback_map.items()))
    response = app.server.test_client().post(
        '/_dash-update-component',
        json={
            'output': key,
            'outputs': [
                {'id': o.component_id, 'property': o.component_property}
                for o in callback['output']
            ],
            'inputs': [
                {'id': 'trajectory-mode', 'property': 'value', 'value': '3d'},
                {'id': 'trajectory-detail', 'property': 'value', 'value': 'medium'},
            ],
            'state': [
                {'id': 'results-run', 'property': 'value', 'value': run_id},
                {'id': 'result-offset', 'property': 'value', 'value': offset},
            ],
            'changedPropIds': ['trajectory-mode.value'],
        },
    )
    assert response.status_code == 200, response.get_data(as_text=True)
    graph = response.get_json()['response']['trajectory-graph']
    assert graph['figure']['data'][0]['type'] == 'scatter3d'
    assert (
        graph['figure']['data'][0]['z'][0]
        == pages['target_truth']['records'][3]['data']['position'][2]
    )
    assert reads == [
        (run_id, stream, 3, 1000)
        for stream in ('target_truth', 'target_estimate')
    ]
    assert graph['config']['displayModeBar'] is True
    assert 'resetCameraDefault3d' in graph['config']['modeBarButtonsToAdd']
    assert results.trajectory_figure({}, mode='3d', run_id='missing')[0] is None


@pytest.mark.parametrize(
    'page',
    [
        None,
        [],
        {'records': None},
        {'records': [None]},
        {'records': [{'units': None, 'data': None}]},
    ],
)
def test_malformed_pages_return_honest_unavailable_without_crashing(page):
    """Return unavailable evidence for malformed raw telemetry pages."""
    figure, note = results.trajectory_figure({'target_truth': page}, mode='3d', run_id='bad')
    assert figure is None
    assert 'Unavailable' in note


def test_trajectory_does_not_fabricate_stationary_span_or_discard_valid_source_points(trajectory_evidence):
    _,run_id,original=trajectory_evidence
    pages=deepcopy(original);records=pages['target_truth']['records']
    tail=records[-1]['source_time']
    for i,r in enumerate(deepcopy(records[:5]),1):
        r['source_time']=tail+i*.01;records.append(r)
    figure,_=results.trajectory_figure(pages,run_id=run_id)
    assert [v for v in figure.data[0].x if v is not None]==[r['data']['position'][0] for r in records]
    stationary=deepcopy(records[0]);stationary['data']['position']=[2,3,4]
    figure,_=results.trajectory_figure({'target_truth':{'records':[stationary]}},run_id=run_id)
    assert list(figure.data[0].x)==[2] and list(figure.data[0].y)==[3]
    assert figure.layout.xaxis.range[0]<2<figure.layout.xaxis.range[1]
    assert figure.layout.yaxis.range[0]<3<figure.layout.yaxis.range[1]



def test_scoped_mode_change_after_real_run_switch_clears_previous_coordinates(
    trajectory_evidence, monkeypatch,
):
    """Replace plotted coordinates and camera identity after genuine Run switches."""
    import json
    from types import SimpleNamespace

    monkeypatch.setattr(results, 'ctx', SimpleNamespace(triggered_id='trajectory-mode'))

    source = os.environ.get('ROBOT_DASHBOARD_FAILED_RUN')
    if not source:
        pytest.skip('Set ROBOT_DASHBOARD_FAILED_RUN')
    backend, good, _ = trajectory_evidence
    failed = json.loads((Path(source) / 'status.json').read_text())['run_id']
    assert backend.get_run_results(failed)['status']['execution_status'] == 'failed'
    app = Dash(__name__)
    app.layout = html.Div()
    results.register_trajectory(app, backend)
    callback = next(iter(app.callback_map.values()))['callback'].__wrapped__
    successful, _, _, _ = callback('3d', 'medium', good, 0)
    switched, _, _, _ = callback('3d', 'medium', failed, 0)
    recorded = [
        r for p in backend.iter_telemetry(failed, 'target_truth') for r in p['records']
    ]
    assert len(successful.data) == 3
    assert list(switched.data[0].z) == [row['data']['position'][2] for row in recorded]
    assert list(switched.data[0].customdata) == [row['source_time'] for row in recorded]
    assert switched.layout.uirevision != successful.layout.uirevision
    unavailable, _, _, _ = callback('3d', 'medium', failed, 100000)
    assert not unavailable.data
    restored, _, _, _ = callback('2d', 'medium', good, 0)
    assert [trace.type for trace in restored.data] == ['scatter'] * 3
    assert restored.layout.uirevision != successful.layout.uirevision
    for run_id in (good, failed):
        view = results.results_view(backend, run_id)
        toggle = next(c for c in _walk(view) if getattr(c, 'id', None) == 'trajectory-mode')
        assert toggle.value == '2d'


def test_expand_controls_preserve_the_four_result_panels(trajectory_evidence):
    """Expansion must be available without adding a permanent result panel."""
    backend, run_id, _ = trajectory_evidence
    components = list(_walk(results.results_view(backend, run_id)))
    expand = next(
        (c for c in components if getattr(c, 'id', None) == 'trajectory-expand'), None
    )
    assert isinstance(expand, html.Button)
    assert expand.title == 'Expand trajectory'
    overlay = next(c for c in components if getattr(c, 'id', None) == 'trajectory-overlay')
    assert overlay.hidden is True
    assert overlay.role == 'dialog'
    assert overlay.to_plotly_json()['props']['aria-modal'] == 'true'
    assert isinstance(
        next(c for c in components if getattr(c, 'id', None) == 'trajectory-close'),
        html.Button,
    )
    assert isinstance(
        next(c for c in components if getattr(c, 'id', None) == 'trajectory-expanded-mode'),
        dcc.RadioItems,
    )
    content = next(
        c for c in components if getattr(c, 'id', None) == 'trajectory-expanded-content'
    )
    assert not content.children
    assert (
        sum(
            'trajectory-panel' in (getattr(c, 'className', '') or '').split()
            for c in components
        )
        == 1
    )


def _expanded_request(
    app,
    *,
    trigger,
    run_id,
    panel_mode='2d',
    expanded_mode='2d',
    hidden=True,
    offset=0,
    detail='medium',
    origin=None,
    expanded_origin=None,
):
    key, callback = next(
        (key, callback)
        for key, callback in app.callback_map.items()
        if 'trajectory-overlay.hidden' in key
    )
    return app.server.test_client().post(
        '/_dash-update-component',
        json={
            'output': key,
            'outputs': [
                {'id': o.component_id, 'property': o.component_property}
                for o in callback['output']
            ],
            'inputs': [
                {'id': 'trajectory-expand', 'property': 'n_clicks', 'value': 1},
                {'id': 'trajectory-close', 'property': 'n_clicks', 'value': 1},
                {
                    'id': 'trajectory-expanded-mode',
                    'property': 'value',
                    'value': expanded_mode,
                },
                {'id': 'trajectory-expanded-detail', 'property': 'value', 'value': detail},
            ],
            'state': [
                {'id': 'results-run', 'property': 'value', 'value': run_id},
                {'id': 'result-offset', 'property': 'value', 'value': offset},
                {'id': 'trajectory-mode', 'property': 'value', 'value': panel_mode},
                {'id': 'trajectory-overlay', 'property': 'hidden', 'value': hidden},
            ],
            'changedPropIds': [trigger],
        },
    )


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_expanded_view_uses_selected_bounded_page_and_physical_geometry(
    trajectory_evidence, mode
):
    """Expansion must render the selected genuine page with the panel's physical scale."""
    backend, run_id, pages = trajectory_evidence
    app = Dash(__name__)
    app.layout = results.results_view(backend, run_id)
    results.register_trajectory(app, backend)
    response = _expanded_request(
        app,
        trigger='trajectory-expand.n_clicks',
        run_id=run_id,
        panel_mode=mode,
        offset=3,
    )
    assert response.status_code == 200, response.get_data(as_text=True)
    output = response.get_json()['response']
    assert output['trajectory-overlay']['hidden'] is False
    assert output['trajectory-expanded-mode']['value'] == mode
    graph = output['trajectory-expanded-content']['children']['props']
    assert graph['responsive'] is True and graph['config']['responsive'] is True
    assert graph['config']['scrollZoom'] is True
    figure = graph['figure']
    assert [t['mode'] for t in figure['data']]==['lines','markers','lines']
    if mode=='3d':
        assert figure['layout']['scene']['bgcolor']=='rgba(0,0,0,0)'
        assert all(figure['layout']['scene'][a]['showbackground'] is False
                   for a in ('xaxis','yaxis','zaxis'))
    assert (
        figure['data'][0]['x'][0] == pages['target_truth']['records'][3]['data']['position'][0]
    )
    assert len(figure['data'][0]['x']) == len(
        [
            r
            for p in backend.iter_telemetry(run_id, 'target_truth', offset=3)
            for r in p['records']
        ]
    )
    assert figure['layout']['uirevision']== f'{run_id}:trajectory:{mode}'
    if mode == '3d':
        assert [t['type'] for t in figure['data']] == ['scatter3d'] * 3
        assert figure['layout']['scene']['aspectmode'] == 'data'
        assert (
            figure['data'][0]['z'][0]
            == pages['target_truth']['records'][3]['data']['position'][2]
        )
    else:
        assert figure['layout']['yaxis']['scaleanchor'] == 'x'
        assert figure['layout']['yaxis']['scaleratio'] == 1


def test_expanded_mode_switch_clears_camera_identity_and_close_keeps_selection(
    trajectory_evidence,
):
    """Switching modes resets graph state; Close must not change the selected Run."""
    backend, run_id, _ = trajectory_evidence
    app = Dash(__name__)
    app.layout = results.results_view(backend, run_id)
    results.register_trajectory(app, backend)
    response = _expanded_request(
        app,
        trigger='trajectory-expanded-mode.value',
        run_id=run_id,
        expanded_mode='3d',
        hidden=False,
    )
    assert response.status_code == 200, response.get_data(as_text=True)
    graph = response.get_json()['response']['trajectory-expanded-content']['children']['props']
    assert graph['figure']['layout']['scene']['uirevision']== f'{run_id}:trajectory:3d'
    closed = _expanded_request(
        app, trigger='trajectory-close.n_clicks', run_id=run_id, hidden=False
    )
    assert closed.status_code == 200
    output = closed.get_json()['response']
    assert output['trajectory-overlay']['hidden'] is True
    assert output['trajectory-expanded-content']['children'] is None
    assert 'results-run' not in output
    restored = results.results_view(backend, run_id)
    overlay = next(
        c for c in _walk(restored) if getattr(c, 'id', None) == 'trajectory-overlay'
    )
    assert overlay.hidden is True


def test_full_reader_reaches_physical_tail_and_keeps_raw_prediction_access(trajectory_evidence):
    backend,run_id,_=trajectory_evidence
    import json
    source=Path(os.environ['ROBOT_DASHBOARD_RECORDED_RUN'])/'telemetry'
    pages,errors=results.read_trajectory_pages(backend,run_id)
    assert not errors and 'prediction' not in pages
    figure,_=results.trajectory_figure(pages,run_id=run_id)
    for trace,stream,field in zip(figure.data,('target_truth','target_estimate'),('position','mean')):
        original=[json.loads(line) for line in (source/(stream+'.jsonl')).open()]
        assert [v for v in trace.x if v is not None]==[r['data'][field][0] for r in original]
        assert [v for v in trace.customdata if v is not None]==[r['source_time'] for r in original]
    assert pages['actual']['coverage']['complete_scan']
    assert any(v is not None for v in figure.data[-1].x)
    original=json.loads(next((source/'prediction.jsonl').open()))
    assert backend.read_telemetry(run_id,'prediction',offset=0,limit=1)['records']==[original]



def test_display_sampling_is_bounded_and_retains_recorded_endpoints(trajectory_evidence):
    """Sample display points without losing the first or last recorded point."""
    backend, run_id, _ = trajectory_evidence
    pages, _ = results.read_trajectory_pages(backend, run_id, max_points=16)
    records = pages['target_truth']['records']
    assert len(records) <= 16
    assert pages['target_truth']['coverage']['valid_count'] > 200
    raw = list(backend.iter_telemetry(run_id, 'target_truth', limit=1000))
    assert {k:v for k,v in records[0].items() if k!='display_segment'} == raw[0]['records'][0]
    assert {k:v for k,v in records[-1].items() if k!='display_segment'} == raw[-1]['records'][-1]
    figure, note = results.trajectory_figure(pages, run_id=run_id)
    assert len(figure.data[0].x) <= 16
    assert 'sampled' in results.trajectory_summary(pages).lower()


def test_primary_coverage_has_three_paths_and_no_future_forecast_selector(trajectory_evidence):
    backend,run_id,_=trajectory_evidence
    pages,_=results.read_trajectory_pages(backend,run_id)
    controls=list(_walk(results.trajectory_coverage(pages)))
    assert not any(getattr(c,'id',None)=='trajectory-origin' for c in controls)
    summary=results.trajectory_summary(pages)
    assert all(name in summary for name in ('Truth','Estimation','Actual'))
    assert 'forecast' not in summary.lower()



def test_frame_mismatch_in_unsampled_tail_rejects_whole_stream(trajectory_evidence):
    """Validate frames even for points omitted by display sampling."""
    backend, run_id, _ = trajectory_evidence
    original = backend.iter_telemetry

    def changed(rid, stream, **kwargs):
        for page in original(rid, stream, **kwargs):
            if stream == 'target_truth':
                page['records'][-2]['frame_id'] = 'other-frame'
            yield page

    backend.iter_telemetry = changed
    pages, _ = results.read_trajectory_pages(backend, run_id, max_points=16)
    figure, note = results.trajectory_figure(pages, run_id=run_id)
    assert all(v is None for v in figure.data[0].x)
    assert 'other-frame' in note


def test_partial_scan_never_looks_like_complete_recording(trajectory_evidence):
    """Reject a partial scan instead of labeling its prefix complete."""
    backend, run_id, _ = trajectory_evidence
    original = backend.iter_telemetry

    def damaged(rid, stream, **kwargs):
        yield from original(rid, stream, **kwargs)
        if stream == 'target_truth':
            raise ValueError('bad recorded line')

    backend.iter_telemetry = damaged
    pages, errors = results.read_trajectory_pages(backend, run_id)
    assert errors and not pages['target_truth']['coverage']['complete_scan']
    figure, _ = results.trajectory_figure(pages, run_id=run_id)
    assert all(v is None for v in figure.data[0].x)
    assert 'Truth unavailable' in results.trajectory_summary(pages)


def test_expanded_mode_preserves_actual_geometry_without_forecast_controls(trajectory_evidence):
    backend,run_id,_=trajectory_evidence
    app=Dash(__name__);app.layout=results.results_view(backend,run_id)
    results.register_trajectory(app,backend)
    response=_expanded_request(app,trigger='trajectory-expanded-mode.value',run_id=run_id,
        hidden=False,expanded_mode='3d',detail='full')
    assert response.status_code==200,response.get_data(as_text=True)
    output=response.get_json()['response']
    assert 'trajectory-origin' not in output
    data=output['trajectory-expanded-content']['children']['props']['figure']['data']
    assert [t['name'] for t in data]==['Truth','Estimation','Actual']
    assert data[-1]['x']==[r['data']['position'][0] for r in backend.read_tracking_trajectory(run_id)['records']]


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_detail_callback_updates_only_actual_trace(trajectory_evidence, mode):
    backend, run_id, pages = trajectory_evidence
    app = Dash(__name__)
    app.layout = results.results_view(backend, run_id)
    results.register_trajectory(app, backend)
    key, callback = next(iter(app.callback_map.items()))
    response = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property}
                    for o in callback['output']],
        'inputs': [
            {'id': 'trajectory-mode', 'property': 'value', 'value': mode},
            {'id': 'trajectory-detail', 'property': 'value', 'value': 'low'}],
        'state': [
            {'id': 'results-run', 'property': 'value', 'value': run_id},
            {'id': 'result-offset', 'property': 'value', 'value': 0}],
        'changedPropIds': ['trajectory-detail.value'],
    })
    assert response.status_code == 200
    patch = response.get_json()['response']['trajectory-graph']['figure']
    expected, _ = results.trajectory_figure(pages, mode=mode, run_id=run_id, actual_detail='low')
    assert patch.get('__dash_patch_update') == '__dash_patch_update'
    assert patch['operations'] == [{
        'operation': 'Assign', 'location': ['data', 2],
        'params': {'value': expected.to_plotly_json()['data'][2]}}]


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_detail_callback_restores_full_recorded_trajectory_without_metric_changes(
    trajectory_evidence, mode
):
    backend, run_id, _ = trajectory_evidence
    original_result = deepcopy(backend.get_run_results(run_id))
    app = Dash(__name__)
    app.layout = results.results_view(backend, run_id)
    results.register_trajectory(app, backend)
    selector = next(c for c in _walk(app.layout)
                    if getattr(c, 'id', None) == 'trajectory-detail')
    assert selector.value == 'medium'
    figures = []
    for detail in ('full', 'low', 'medium', 'full'):
        response = _expanded_request(
            app, trigger=('trajectory-expanded-detail.value' if figures
                          else 'trajectory-expanded-mode.value'), run_id=run_id,
            hidden=False, expanded_mode=mode, detail=detail)
        assert response.status_code == 200, response.get_data(as_text=True)
        output = response.get_json()['response']
        content = output['trajectory-expanded-content']['children']
        if figures:
            assert content['__dash_patch_update'] == '__dash_patch_update'
            operations = content['operations']
            assert len(operations) == 1
            assert operations[0]['operation'] == 'Assign'
            assert operations[0]['location'] == ['props', 'figure', 'data', 2]
            figure = deepcopy(figures[-1])
            figure['data'][2] = operations[0]['params']['value']
        else:
            figure = content['props']['figure']
        assert detail.capitalize() in output['trajectory-expanded-summary']['children']
        figures.append(figure)
    assert figures[0] == figures[-1]
    for figure in figures[1:]:
        assert figure['data'][:2] == figures[0]['data'][:2]
        assert figure['layout'] == figures[0]['layout']
    raw = figures[0]['data'][-1]
    low = figures[1]['data'][-1]
    medium = figures[2]['data'][-1]

    assert (
        low['meta']['displayed_samples']
        < medium['meta']['displayed_samples']
        < raw['meta']['displayed_samples']
    )

    for detail, trace in [('low', low), ('medium', medium)]:
        indices = results._actual_display_indices(
            raw['x'], results.ACTUAL_DETAIL[detail]
        )
        expected = sum(raw['x'][i] is not None for i in indices)
        assert trace['meta']['displayed_samples'] == expected

        rendered = sum(x is not None for x in trace['x'])
        generated = sum(
            x is not None and t is None
            for x, t in zip(trace['x'], trace['customdata'])
        )
        assert len(trace['x']) == len(trace['customdata'])
        assert trace['meta']['rendered_vertices'] == rendered
        assert trace['meta']['generated_vertices'] == generated

        if mode == '2d':
            assert generated == 0
            assert rendered < raw['meta']['displayed_samples']
    assert backend.get_run_results(run_id) == original_result


@pytest.mark.parametrize('trigger,normal,expanded,changed', [
    ('trajectory-detail', 'low', 'medium', {'trajectory-expanded-detail': {'value': 'low'}}),
    ('trajectory-expanded-detail', 'medium', 'full', {'trajectory-detail': {'value': 'full'}}),
    ('trajectory-detail', 'medium', 'medium', {}),
])
def test_detail_selectors_synchronize_through_dash_callback(trigger, normal, expanded, changed):
    app = Dash(__name__)
    app.layout = html.Div([results.trajectory_coverage({}),
                           results.trajectory_coverage({}, expanded=True)])
    results.register_trajectory(app, None)
    key, callback = next((k, v) for k, v in app.callback_map.items()
                         if 'trajectory-detail.value' in k)
    response = app.server.test_client().post('/_dash-update-component', json={
        'output': key,
        'outputs': [{'id': o.component_id, 'property': o.component_property}
                    for o in callback['output']],
        'inputs': [
            {'id': 'trajectory-detail', 'property': 'value', 'value': normal},
            {'id': 'trajectory-expanded-detail', 'property': 'value', 'value': expanded}],
        'state': [], 'changedPropIds': [trigger + '.value'],
    })
    assert response.status_code == 200
    assert response.get_json()['response'] == changed



def test_oversized_future_horizon_never_adds_primary_spatial_samples(trajectory_evidence):
    _,run_id,original=trajectory_evidence
    pages=deepcopy(original)
    before,_=results.trajectory_figure(pages,run_id=run_id)
    record=pages['prediction']['records'][-1]
    record['data']['states']=[[999.,999.,999.]]*5000
    record['data']['timestamps']=[record['source_time']+i/10 for i in range(5000)]
    record['data']['horizon']=5000
    after,_=results.trajectory_figure(pages,run_id=run_id)
    assert after.to_plotly_json()==before.to_plotly_json()



def test_exact_display_budget_keeps_every_available_sample(trajectory_evidence):
    """Avoid unnecessary sampling when all recorded points fit the budget."""
    backend, run_id, _ = trajectory_evidence
    originals = [
        r for p in backend.iter_telemetry(run_id, 'target_truth') for r in p['records']
    ]
    pages, _ = results.read_trajectory_pages(backend, run_id, max_points=len(originals))
    assert [{k:v for k,v in r.items() if k!='display_segment'} for r in pages['target_truth']['records']] == originals
    assert not pages['target_truth']['coverage']['sampled']


def test_clock_reset_is_not_hidden_by_an_invalid_spatial_sample():
    def row(t,position):
        return dict(schema_version=1,source_time=t,frame_id='world',
            units={'position':'m','source_time':'s'},data={'position':position})
    records=[row(1.,[1.,2.,3.]),row(.5,None),row(.6,[2.,3.,4.])]
    figure,note=results.trajectory_figure({'target_truth':{'records':records}})
    assert figure is None and 'clock reset' in note.lower()
    class Recorded:
        def iter_telemetry(self,run_id,stream,**kwargs):
            if stream=='target_truth':yield {'source':'fixture','records':records}
    pages,_=results.read_trajectory_pages(Recorded(),'run')
    assert pages['target_truth']['records']==[]
    assert not pages['target_truth']['coverage']['complete_scan']


@pytest.mark.parametrize('mode',['2d','3d'])
def test_spatial_styles_and_transparent_3d_planes(mode):
    def page(field):
        return {'records':[dict(schema_version=1,source_time=1.,frame_id='world',
            units={'position':'m','source_time':'s'},data={field:[1.,2.,3.]})]}
    figure,_=results.trajectory_figure({'target_truth':page('position'),
        'target_estimate':page('mean'),'actual':page('position')},mode=mode)
    assert [t.name for t in figure.data]==['Truth','Estimation','Actual']
    assert [t.mode for t in figure.data]==['lines','markers','lines']
    assert figure.data[0].line.color=='#ffffff'
    assert figure.data[1].marker.color=='#49adff'
    assert figure.data[2].line.color=='#4de4a0'
    if mode=='3d':
        assert figure.layout.scene.bgcolor=='rgba(0,0,0,0)'
        assert figure.layout.scene.aspectmode=='data'
        for axis in ('xaxis','yaxis','zaxis'):
            a=getattr(figure.layout.scene,axis)
            assert a.showbackground is False
            assert a.backgroundcolor=='rgba(0,0,0,0)'
            assert a.gridcolor=='#294256'


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_actual_display_smoothing_is_bounded_before_selection_and_full_is_raw(mode):
    from math import dist

    entries = [(i*.01, [i*.1, .1 if i % 2 else -.1, .03 if i % 2 else 0.], 1)
               for i in range(12)]
    pages = {'actual': actual_page(entries)}
    original = deepcopy(pages)
    raw, _ = results.trajectory_figure(pages, mode=mode, actual_detail='full')
    assert list(raw.data[-1].y) == [p[1] for _, p, _ in entries]
    assert raw.data[-1].meta['display_smoothing'] == 'none'
    for detail, indices in [('medium', [0, 3, 6, 9, 11]), ('low', [0, 5, 10, 11])]:
        figure, note = results.trajectory_figure(pages, mode=mode, actual_detail=detail)
        trace = figure.data[-1]
        selected = [results._smooth_actual_display([p for _, p, _ in entries])[i]
                    for i in indices]
        epochs = [entries[i][0] for i in indices]
        assert trace.meta['display_smoothing'] == 'bounded_binomial'
        limit = results.ACTUAL_DISPLAY_MAX_DISPLACEMENT_M
        assert trace.meta['max_display_displacement_m'] == limit
        assert 'display-only' in note
        reference = [entries[i][1] for i in indices]
        assert all(dist(a, b) <= limit + 1e-12 for a, b in zip(selected, reference))
        assert all(abs(a[1]) < abs(b[1]) for a, b in zip(selected[1:-1], reference[1:-1]))
        axes = ('x', 'y', 'z') if mode == '3d' else ('x', 'y')
        plotted = list(zip(*(getattr(trace, a) for a in axes)))
        expected, stamps = (results._round_actual_display(selected, epochs)
                            if mode == '3d' else (selected, epochs))
        assert plotted == [tuple(p[:len(axes)]) for p in expected]
        assert list(trace.customdata) == stamps
        assert plotted[0] == tuple(reference[0][:len(axes)])
        assert plotted[-1] == tuple(reference[-1][:len(axes)])
        assert trace.meta['displayed_samples'] == len(indices)
        assert trace.meta['generated_vertices'] == sum(t is None for t in stamps)
        assert figure.layout == raw.layout
    assert pages == original
    restored, _ = results.trajectory_figure(pages, mode=mode, actual_detail='full')
    assert restored.to_plotly_json() == raw.to_plotly_json()


def test_smoothing_preserves_gaps_short_segments_and_does_not_mutate_input():
    points = [[0., 0., 0.], [1., 1., 0.], [2., 0., 0.], None,
              [10., 0., 0.], None, None, [20., 0., 0.], [21., 1., 0.]]
    original = deepcopy(points)
    result = results._smooth_actual_display(points)
    assert result[1][1] < points[1][1]
    assert result[:1] == points[:1] and result[2:] == points[2:]
    assert points == original
    assert results._smooth_actual_display([]) == []
    assert results._smooth_actual_display([None]) == [None]


def test_smoothing_preserves_affine_path_and_uses_original_neighbours():
    straight = [[float(i), float(2*i), float(-i)] for i in range(7)]
    assert results._smooth_actual_display(straight) == straight
    points = [[0., y, 0.] for y in (0., 0., .016, 0., 0., 0., 0.)]
    smooth = results._smooth_actual_display(points)
    assert smooth[2][1] == pytest.approx(.006)
    assert smooth[3][1] == pytest.approx(.004)
    assert smooth[4][1] == pytest.approx(.001)



def test_corner_rounding_is_local_tangential_and_does_not_invent_epochs():
    from math import dist

    points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], None,
              [3., 3., 3.], None, [5., 5., 5.], [6., 6., 6.]]
    epochs = [0., 1., 2., None, 3., None, 4., 5.]
    original = deepcopy(points)
    rounded, stamps = results._round_actual_display(points, epochs)
    n = results.ACTUAL_CORNER_STEPS + 1
    trim = results.ACTUAL_CORNER_MAX_TRIM_M
    assert rounded[0] == points[0] and rounded[n+1:] == points[2:]
    assert stamps == [0.] + [None]*n + epochs[2:]
    assert rounded[1] == pytest.approx([1-trim, 0., 0.])
    assert rounded[n] == pytest.approx([1., trim, 0.])
    for x, y, z in rounded[1:n+1]:
        assert 1-trim-1e-12 <= x <= 1+1e-12
        assert -1e-12 <= y <= trim+1e-12
        assert z == 0.
        assert dist((x,y,z), points[1]) <= trim + 1e-12
    assert rounded[1+n//2] == pytest.approx([1-trim/4, trim/4, 0.])
    assert points == original


@pytest.mark.parametrize('points', [[], [None], [[0.,0.,0.]],
    [[0.,0.,0.], [1.,0.,0.], [2.,0.,0.]],
    [[0.,0.,0.], [1.,0.,0.], [0.,0.,0.]],
    [[0.,0.,0.], [0.,0.,0.], [1.,0.,0.]]])
def test_corner_rounding_preserves_degenerate_or_straight_paths(points):
    epochs = [None if p is None else float(i) for i,p in enumerate(points)]
    assert results._round_actual_display(points, epochs) == (points, epochs)


def test_3d_rounded_display_labels_generated_vertices_and_keeps_raw_counts():
    entries = [(i*.01, [i*.1, 0. if i < 3 else (i-3)*.15, 0.], 1)
               for i in range(7)]
    pages = {'actual': actual_page(entries)}
    original = deepcopy(pages)
    raw, _ = results.trajectory_figure(pages, mode='3d', actual_detail='full')
    rounded, note = results.trajectory_figure(pages, mode='3d', actual_detail='medium')
    trace = rounded.data[-1]
    assert trace.meta['displayed_samples'] == 3
    assert trace.meta['available_samples'] == 7
    assert trace.meta['display_rounding'] == 'quadratic_bezier'
    assert trace.meta['generated_vertices'] == results.ACTUAL_CORNER_STEPS + 1
    assert trace.meta['rendered_vertices'] == len(trace.x)
    assert len(trace.x) == len(trace.customdata) == len(trace.hovertemplate)
    assert trace.customdata[0] == 0. and trace.customdata[-1] == .06
    assert all(t is None for t in trace.customdata[1:-1])
    assert all('not a recorded sample' in h for h in trace.hovertemplate[1:-1])
    assert 'corner rounding' in note and '3/7' in results.trajectory_summary(pages, rounded)
    assert 'rounded' in results.trajectory_summary(pages, rounded)
    assert rounded.layout == raw.layout
    assert pages == original
    assert list(raw.data[-1].customdata) == [t for t,_,_ in entries]
    assert raw.data[-1].meta['generated_vertices'] == 0
    assert list(raw.data[-1].x) == [p[0] for _,p,_ in entries]
