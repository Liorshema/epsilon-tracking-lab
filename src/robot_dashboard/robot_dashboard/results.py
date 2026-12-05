"""Present recorded Run evidence without calculating scientific metrics."""

import json
import math

from dash import Input, Output, Patch, State, ctx, dcc, no_update
from dash import html

import plotly.graph_objects as go

CHARTS = ('tracking_distance', 'pointing_error', 'control_compute_time')
TRAJECTORY_POINT_LIMIT = 4000
ACTUAL_DETAIL = {'full': 1, 'medium': 3, 'low': 5}
ACTUAL_DISPLAY_MAX_DISPLACEMENT_M = 0.10


def label(value):
    """Render stable metric keys as readable labels."""
    return ('Legacy target-motion prediction RMSE' if value == 'prediction_rmse'
            else value.replace('_', ' ').capitalize())


def display(value):
    """Preserve missing measurements instead of displaying them as zeros."""
    if value is None:
        return 'Unavailable'
    if isinstance(value, float):
        return f'{value:.6g}' if math.isfinite(value) else 'Unavailable (nonfinite)'
    return str(value)


def outcome(value):
    """Keep unknown recorded acceptance separate from accepted and rejected."""
    return 'Accepted' if value is True else 'Rejected' if value is False else 'Unknown'


def metric_rows(result):
    """Return existing metric values and availability, with no recomputation."""
    document = result.get('metrics') or {}
    if document.get('available') is False:
        return []
    return [
        {'metric': name, **detail}
        for name, detail in document.get('metrics', {}).items()
        if isinstance(detail, dict)
    ]


COLORS = {
    'tracking_distance': '#49adff',
    'pointing_error': '#c383ff',
    'control_compute_time': '#f5cf67',
}
KPIS = (
    ('tracking_distance', 'Mean Position Error', 'blue', 'mean'),
    ('pointing_error', 'Mean Orientation Error', 'violet', 'mean'),
    ('target_position_error', 'Estimator Accuracy', 'green', 'rmse'),
    ('residual_prediction', 'Prediction', 'yellow', 'rmse'),
)


def style_figure(figure, title, xaxis, yaxis):
    """Apply a consistent dark engineering presentation without changing samples."""
    figure.update_layout(
        title={'text': title, 'font': {'size': 17}},
        autosize=True,
        margin={'l': 58, 'r': 20, 't': 44, 'b': 46},
        paper_bgcolor='#0B1E2D',
        plot_bgcolor='#0B1E2D',
        font={'color': '#adc1d3', 'family': 'Inter, Segoe UI, sans-serif', 'size': 13},
        xaxis_title=xaxis,
        yaxis_title=yaxis,
        xaxis={
            'gridcolor': '#173246',
            'zerolinecolor': '#234358',
            'title_font_size': 14,
        },
        yaxis={
            'gridcolor': '#173246',
            'zerolinecolor': '#234358',
            'title_font_size': 14,
        },
        legend={'orientation': 'h', 'y': 1.02, 'x': 0, 'font': {'size': 13}},
    )
    return figure


def recorded_figures(result, page):
    """Plot exact scored samples as markers; no interpolation, alignment or smoothing."""
    metrics = {row['metric']: row for row in metric_rows(result)}
    figures = {}
    for name in CHARTS:
        detail = page.get('series', {}).get(name)
        if not detail or metrics.get(name, {}).get('available') is not True:
            continue
        samples = detail.get('samples', [])
        if not samples or any(
            not isinstance(s, dict) or any(not _finite(s.get(k)) for k in ('time', 'value'))
            for s in samples
        ):
            continue
        figure = go.Figure(
            go.Scatter(
                x=[s['time'] for s in samples],
                y=[s['value'] for s in samples],
                mode='markers',
                marker={'size': 3, 'color': COLORS[name]},
                name={
                    'tracking_distance': 'Radial error |eᵣ|',
                    'pointing_error': 'Pointing angle |eθ|',
                    'control_compute_time': 'Control compute time',
                }[name],
                connectgaps=False,
            )
        )
        style_figure(
            figure,
            '',
            f"{detail.get('time_basis', 'Time basis not recorded')} "
            f"[{detail.get('time_unit', '?')}]",
            {
                'tracking_distance': '|<i>e</i><sub>r</sub>|',
                'pointing_error': '|<i>e</i><sub>θ</sub>|',
                'control_compute_time': 'Control compute time',
            }[name]
            + f" [{detail.get('unit', 'unit not recorded')}]",
        )
        figure.update_layout(
            uirevision=f"{result.get('run_id')}:{name}",
            margin={'l': 64, 'r': 20, 't': 16, 'b': 52},
        )
        figures[name] = figure
    return figures


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _scalar(metric, statistic):
    """Accept genuine finite nonnegative stored errors, including recorded zero."""
    value = metric.get(statistic)
    return value if metric.get('available') is True and _finite(value) and value >= 0 else None


def _mean_symbol(subscript):
    """Render a mean absolute error using native HTML, with no remote math assets."""
    return html.Span(
        ['|', html.I('e'), html.Sub(subscript), '|'],
        className='math-mean',
        style={'textDecoration': 'overline'},
    )


def residual_values(summary):
    """Named final-forecast RMSE values; never pool metres and radians."""
    if not summary or not summary.get('available'):
        return [html.Strong('Unavailable'), html.Small((summary or {}).get('reason') or 'No residual forecast/label evidence')]
    rows=summary.get('components')
    if (not isinstance(rows,list) or not rows or any(not isinstance(row,dict)
            or not _finite(row.get('rmse')) or row['rmse']<0
            or not isinstance(row.get('name'),str) or not row['name']
            or not isinstance(row.get('unit'),str) or not row['unit'] for row in rows)):
        return [html.Strong('Unavailable'),html.Small('Invalid residual metric evidence')]
    return [html.Div([html.Strong(f"{row['rmse']:.3f}"),
            html.Small(f" {row['name']} [{row['unit']}]")],className='residual-value')
            for row in rows]


def residual_caption(summary):
    if not isinstance(summary,dict) or not summary.get('available'):
        return (summary or {}).get('reason') or 'No residual forecast/label evidence'
    coverage=summary.get('coverage') or {}
    return (f"Final error forecast · horizon {summary.get('horizon_s')} s · "
            f"{coverage.get('matched',0)} / {coverage.get('issued',0)} scored tickets matched")


def with_residual_prediction(backend, result):
    """Load read-only recorded supervision separately from legacy Run metrics."""
    try:
        reader=getattr(backend,'read_residual_prediction',None)
        summary=reader(result['run_id']) if reader else {'available':False,'reason':'Residual evidence unavailable'}
    except (ValueError,TypeError,KeyError,OSError) as error:
        summary={'available':False,'reason':str(error)}
    return {**result,'residual_prediction':summary}


def kpi_cards(result):
    """Present four recorded errors, keeping RMSE separate from the recorded mean."""
    metrics = {r['metric']: r for r in metric_rows(result)}
    cards = []
    for name, title, color, statistic in KPIS:
        if name == 'residual_prediction':
            summary=result.get(name) or {}
            cards.append(html.Div([html.Div('Prediction',className='kpi-label'),
                html.Div(residual_values(summary),className='kpi-value residual-values'),
                html.Small('Final error forecast · matched labels',className='kpi-caption')],
                className='kpi-card yellow', **{'data-metric':name},
                title=residual_caption(summary)))
            continue
        metric = metrics.get(name, {})
        if name == 'target_position_error' and _scalar(metric, 'rmse') is None:
            statistic = 'mean'
        value = _scalar(metric, statistic)
        available = value is not None
        symbol = (
            _mean_symbol('r')
            if name == 'tracking_distance'
            else (
                _mean_symbol('θ')
                if name == 'pointing_error'
                else html.Span(
                    'RMSE' if statistic == 'rmse' else 'Mean |e|', className='math-stat'
                )
            )
        )
        caption = {
            'tracking_distance': 'Recorded mean · radial distance-to-reference error',
            'pointing_error': 'Recorded mean · target pointing angle',
            'target_position_error': (
                f'Recorded {statistic.upper() if statistic == "rmse" else statistic}'
                ' · target estimate'
            ),
        }[name]
        cards.append(
            html.Div(
                [
                    html.Div(
                        [html.Span(title), html.Span(symbol, className='kpi-symbol')],
                        className='kpi-label',
                    ),
                    html.Div(
                        [
                            html.Strong(f'{value:.3f}' if available else 'Unavailable'),
                            html.Small(metric.get('unit', '') if available else ''),
                        ],
                        className='kpi-value',
                    ),
                    html.Small(
                        caption if available else 'No valid recorded scalar',
                        className='kpi-caption',
                    ),
                ],
                className='kpi-card ' + color,
                **{'data-metric': name},
            )
        )
    return cards


def scenario_names(backend, runs=()):
    """Use Catalog names, falling back to immutable metadata for external historical IDs."""
    from contextlib import nullcontext
    snapshot = getattr(getattr(backend, 'catalog', None), 'read_snapshot', nullcontext)
    with snapshot():
        names = {
            item['id']: item['name']
            for item in backend.list_experiments(include_deleted=True)
            if isinstance(item.get('name'), str) and item['name'].strip()
        }
        for item in backend.list_scenarios(include_deleted=True):
            origin = item.get('origin') or {}
            parent = item.get('source_id') or origin.get('id')
            if parent:
                names[parent, item['variant']] = item['name']
    for run in runs:
        identifier = run.get('experiment_id')
        if not isinstance(identifier, str) or identifier in names or not run.get('run_id'):
            continue
        try:
            name = scenario_label(backend.get_run_results(run['run_id']))
        except (ValueError, TypeError, KeyError, OSError):
            continue
        if name != 'Scenario unavailable':
            names[identifier] = name
    return names


def scenario_label(result, names=None):
    """Prefer authoritative display metadata; never invent model-specific scenario names."""
    identifier = result.get('experiment_id')
    if names and names.get((identifier, result.get('variant'))):
        return names[identifier, result['variant']]
    if names and names.get(identifier):
        return names[identifier]
    identity = result.get('experiment_identity') or {}
    configuration = result.get('configuration') or {}
    experiment = configuration.get('experiment') or {}
    if isinstance(experiment.get('experiment'), dict):
        experiment = experiment['experiment']
    for value in (
        result.get('experiment_name'),
        identity.get('name'),
        experiment.get('name'),
    ):
        if isinstance(value, str) and value.strip():
            return value.replace('_', ' ')
    return 'Scenario unavailable'


def header_view(result, names=None):
    """Show recorded robot/experiment identity and execution, not inferred success."""
    if not result:
        return html.Span('No recorded Run selected', className='muted')
    robot = (
        result.get('configuration', {}).get('system', {}).get('manifest', {}).get('robot', {})
    )
    return [
        html.Strong(
            robot.get('type', 'Robot identity unavailable').replace('_', ' ').capitalize()
        ),
        html.Span(scenario_label(result, names)),
        html.Span(
            result.get('status', {}).get('execution_status', 'unknown'),
            className='status-chip '
            + result.get('status', {}).get('execution_status', 'unknown'),
        ),
    ]


def _padded_range(values):
    """Fit genuine samples with a small margin, including stationary trajectories."""
    lower, upper = min(values), max(values)
    padding = (upper - lower) * 0.08 if upper > lower else max(abs(lower) * 0.02, 0.05)
    return [lower - padding, upper + padding]


def _actual_display_indices(points, stride):
    """Select original samples independently per segment, retaining endpoints and gaps."""
    selected = []
    start = 0
    for end in range(len(points) + 1):
        if end == len(points) or points[end] is None:
            if start < end:
                selected.extend(range(start, end, stride))
                if selected[-1] != end - 1:
                    selected.append(end - 1)
            if end < len(points):
                selected.append(end)
            start = end + 1
    return selected


def _smooth_actual_display(points, max_displacement=ACTUAL_DISPLAY_MAX_DISPLACEMENT_M):
    """Centered binomial smoothing for display only, independently within each segment.

    Use weights (1, 4, 6, 4, 1)/16, or (1, 2, 1)/4 near endpoints.
    Limit the Euclidean displacement from each original XYZ sample in metres.
    Never smooth across gaps or change endpoints; do not mutate the input.
    """
    smoothed = list(points)
    start = 0
    for end in range(len(points) + 1):
        if end != len(points) and points[end] is not None:
            continue
        for i in range(start + 1, end - 1):
            center = points[i]
            delta = [(points[i-1][axis] - center[axis]
                      + points[i+1][axis] - center[axis]) / 4
                     for axis in range(3)]
            if i - start >= 2 and end - i > 2:
                delta = [d + (points[i-2][axis] - center[axis]
                              + points[i+2][axis] - center[axis]) / 16
                         for axis, d in enumerate(delta)]
            length = math.hypot(*delta)
            if length > max_displacement:
                delta = [d * (max_displacement / length) for d in delta]
            smoothed[i] = [v + d for v, d in zip(center, delta)]
        start = end + 1
    return smoothed


# Display-only corner rounding; trim no more than this distance on either edge.
ACTUAL_CORNER_MAX_TRIM_M = 0.08
ACTUAL_CORNER_TRIM_FRACTION = 0.7
ACTUAL_CORNER_STEPS = 10


def _round_actual_display(points, epochs):
    """Round selected XYZ corners with local quadratic Bezier curves, without bridging gaps.

    Generated vertices have no recorded source epoch. Straight lines, reversals,
    duplicate points, short segments and segment endpoints are left intact.
    """
    rounded, stamps = [], []
    for i, (point, epoch) in enumerate(zip(points, epochs)):
        if (point is None or i == 0 or i == len(points) - 1
                or points[i-1] is None or points[i+1] is None):
            rounded.append(point); stamps.append(epoch)
            continue
        before = [point[j] - points[i-1][j] for j in range(3)]
        after = [points[i+1][j] - point[j] for j in range(3)]
        a, b = math.hypot(*before), math.hypot(*after)
        if min(a, b) <= 1e-12:
            rounded.append(point); stamps.append(epoch)
            continue
        u, v = [d/a for d in before], [d/b for d in after]
        cosine = sum(x*y for x, y in zip(u, v))
        if abs(cosine) >= 1 - 1e-10:
            rounded.append(point); stamps.append(epoch)
            continue
        trim = min(ACTUAL_CORNER_MAX_TRIM_M,
                   ACTUAL_CORNER_TRIM_FRACTION * min(a, b))
        # Equal trim distances keep the curve tangential to the two edges.
        entry = [x - trim*d for x, d in zip(point, u)]
        exit = [x + trim*d for x, d in zip(point, v)]
        for k in range(ACTUAL_CORNER_STEPS + 1):
            t = k / ACTUAL_CORNER_STEPS
            rounded.append([(1-t)**2*x + 2*t*(1-t)*y + t*t*z
                            for x, y, z in zip(entry, point, exit)])
            stamps.append(None)
    return rounded, stamps


def trajectory_figure(pages, mode='2d', run_id=None, actual_detail='medium'):
    """Recorded target paths and physically achieved Distance + Pointing endpoint."""
    mode='3d' if mode=='3d' else '2d'
    stride=ACTUAL_DETAIL[actual_detail]
    figure=go.Figure(); frame=None; values={axis:[] for axis in ('x','y','z')}
    notes=['Recorded samples; any display-only transformations are disclosed. Actual = physical tracking origin + radius × world optical axis.',
           'Ideal distance/pointing tracking makes Actual coincide with Truth; use tracking KPIs for evaluation.']
    if actual_detail != 'full':
        notes.append('Actual: display-only smoothing, up to 0.1 m per sample; Full shows raw samples.')
    pages=pages if isinstance(pages,dict) else {}
    for stream,title,color in [('target_truth','Truth','#ffffff'),
                               ('target_estimate','Estimation','#49adff'),('actual','Actual','#4de4a0')]:
        page=pages.get(stream)
        page=page if isinstance(page,dict) else {}
        coverage=page.get('coverage') or {}
        records=page.get('records')
        records=(records if stream=='actual' else records[:TRAJECTORY_POINT_LIMIT]) if isinstance(records,list) else []
        frames=set(coverage.get('frames',[]))
        for r in records:
            if isinstance(r,dict) and isinstance(r.get('frame_id'),str) and r['frame_id']:frames.add(r['frame_id'])
        compatible=len(frames)<=1 and (frame is None or not frames-{frame})
        points=[];epochs=[];previous=None;segment=None;invalid=0
        gap=coverage.get('max_skew')
        for r in records if compatible else []:
            source,samples,bad=_record_samples(r,stream)
            if not samples:
                points.append(None);epochs.append(None);invalid+=1;continue
            xyz,stamp,_=samples[0]
            if previous is not None and stamp<previous:
                points=[];epochs=[];invalid+=1;notes.append(f'{title} unavailable: source clock reset.');break
            current=r.get('display_segment')
            broken=(previous is not None and ((current is not None and segment is not None and current!=segment)
                or (current is None and _finite(gap) and stamp-previous>gap)))
            if broken:points.append(None);epochs.append(None)
            points.append(xyz);epochs.append(stamp);previous=stamp;segment=current
        if not compatible:notes.append(f'{title} unavailable: incompatible frames {sorted(frames)}.')
        if any(p is not None for p in points):
            frame=next(iter(frames))
        else:
            notes.append(f"{title} unavailable: {coverage.get('reason') or 'no compatible recorded spatial evidence'}.")
            points=[None];epochs=[None]
        if invalid:notes.append(f'{title}: {invalid} missing/invalid samples shown as gaps.')
        # Keep physical extents and uirevision stable when only display density changes.
        for point in points:
            if point is not None:
                for i,axis in enumerate(('x','y','z')):values[axis].append(point[i])
        available=sum(point is not None for point in points)
        smoothed = stream == 'actual' and actual_detail != 'full'
        if stream=='actual':
            if smoothed:
                points = _smooth_actual_display(points)
            indices=_actual_display_indices(points,stride)
            points=[points[i] for i in indices];epochs=[epochs[i] for i in indices]
        selected_samples = sum(p is not None for p in points)
        generated = 0
        if smoothed and mode == '3d':
            points, epochs = _round_actual_display(points, epochs)
            generated = sum(p is not None and t is None for p, t in zip(points, epochs))
            if generated:
                notes.append(f'Actual 3D: display-only corner rounding; trim at most '
                             f'{ACTUAL_CORNER_MAX_TRIM_M:g} m per edge. '
                             'Curve vertices are not measurements; counts refer to selected source samples.')
        coordinates={axis:[None if p is None else p[i] for p in points] for i,axis in enumerate(('x','y','z'))}
        xyz_hover = 'X %{x} m<br>Y %{y} m' + ('<br>Z %{z} m' if mode == '3d' else '')
        hover = ('Smoothed display only<br>' if smoothed else '') + xyz_hover + (
            '<br>source epoch %{customdata} s<extra>%{fullData.name}</extra>')
        if generated:
            curve_hover = ('Rounded display only · not a recorded sample<br>' + xyz_hover
                           + '<extra>%{fullData.name}</extra>')
            hover = [curve_hover if p is not None and t is None else hover
                     for p, t in zip(points, epochs)]
        trace=go.Scatter3d if mode=='3d' else go.Scatter
        figure.add_trace(trace(**{axis:v for axis,v in coordinates.items() if mode=='3d' or axis!='z'},
            customdata=epochs,mode='markers' if stream=='target_estimate' else 'lines',
            connectgaps=False,line={'color':color,'width':2,
                                   'dash':'dash' if stream=='actual' and mode=='2d' else 'solid'},
            opacity=.75 if stream=='actual' else 1.,
            marker={'color':color,'size':3},name=title,
            meta={'frame_id':frame,'position_unit':'m','coverage':coverage,'source_artifact':page.get('source'),
                  'available_samples':available,'displayed_samples':selected_samples,
                  'detail':actual_detail if stream=='actual' else 'full',
                  **({'display_smoothing': 'bounded_binomial' if smoothed else 'none',
                      'max_display_displacement_m': ACTUAL_DISPLAY_MAX_DISPLACEMENT_M if smoothed else 0.,
                      'display_rounding': 'quadratic_bezier' if generated else 'none',
                      'generated_vertices': generated,
                      'rendered_vertices': sum(p is not None for p in points)}
                     if stream=='actual' else {})},
            hovertemplate=hover))
    style_figure(figure,'',f'X [m] · {frame or "unavailable"}','Y [m]')
    revision=f'{run_id or "unselected"}:trajectory:{mode}'
    figure.update_layout(uirevision=revision,margin={'l':42,'r':8,'t':24,'b':32},
        legend={'orientation':'h','y':1.,'yanchor':'bottom','x':0,'font':{'size':12}})
    if mode!='3d':values.pop('z')
    if mode=='3d':
        figure.update_layout(scene={'uirevision':revision,'aspectmode':'data','dragmode':'orbit','bgcolor':'rgba(0,0,0,0)',
            **{axis+'axis':{'title':axis.upper()+' [m]','gridcolor':'#294256',
                'showbackground':False,'backgroundcolor':'rgba(0,0,0,0)',
                'showgrid':True,'color':'#adc1d3','zerolinecolor':'#294256',
                **({'range':_padded_range(v)} if v else {})} for axis,v in values.items()}},
            annotations=[{'text':f'Frame: {frame or "unavailable"} · m','xref':'paper','yref':'paper',
                'x':1,'y':1,'showarrow':False,'font':{'color':'#9bb6ca','size':12}}])
    else:
        figure.update_xaxes(**({'range':_padded_range(values['x'])} if values['x'] else {}),constrain='domain')
        figure.update_yaxes(**({'range':_padded_range(values['y'])} if values['y'] else {}),scaleanchor='x',scaleratio=1,constrain='domain')
    if not any(values.values()):
        return None, 'Unavailable: ' + ' '.join(notes)
    return figure,' '.join(notes)


def _record_samples(record, stream):
    """Validate original XYZ, source epochs and units without transforming any values."""
    if not isinstance(record, dict):
        return None, [], 1
    source, units, data = record.get('frame_id'), record.get('units'), record.get('data')
    if (
        record.get('schema_version') != 1
        or not isinstance(source, str)
        or not source.strip()
        or not isinstance(units, dict)
        or units.get('position') != 'm'
        or units.get('source_time') != 's'
        or not isinstance(data, dict)
        or not _finite(record.get('source_time'))
    ):
        return None, [], 1
    if stream == 'prediction':
        vectors, epochs = data.get('states'), data.get('timestamps')
    else:
        vectors = [data.get('position' if stream in ('target_truth','actual') else 'mean')]
        epochs = [record['source_time']]
    if (
        not isinstance(vectors, list)
        or not isinstance(epochs, list)
        or len(vectors) != len(epochs)
    ):
        return source, [], 1
    valid, invalid = [], 0
    for vector, epoch in zip(vectors, epochs):
        if (
            not isinstance(vector, list)
            or len(vector) < 3
            or not all(_finite(v) for v in vector[:3])
            or not _finite(epoch)
        ):
            invalid += 1
        else:
            valid.append((vector[:3], epoch, record))
    return source, valid, invalid


def read_trajectory_pages(backend, run_id, offset=0, *, max_points=TRAJECTORY_POINT_LIMIT):
    """Read target paths and derived physical FK; future predictions stay in raw evidence."""
    if type(max_points) is not int or not 2<=max_points<=TRAJECTORY_POINT_LIMIT:
        raise ValueError('trajectory display limit must be an integer in [2, 4000]')
    pages,errors={},[]
    if not run_id:return pages,errors
    offset=int(offset) if _finite(offset) and offset>=0 and int(offset)==offset else 0
    try:
        pages['actual']=backend.read_tracking_trajectory(run_id,offset=offset,max_points=max_points)
        coverage=pages['actual'].get('coverage',{})
        if coverage.get('sampled'):
            # Reuse the existing full-resolution API; density selection belongs to rendering.
            count=coverage['valid_count']+coverage['invalid_count']
            pages['actual']=backend.read_tracking_trajectory(run_id,offset=offset,max_points=max(2,count))
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as error:
        pages['actual']={'records':[],'coverage':{'valid_count':0,'reason':str(error),'complete_scan':False}}
    gap=pages['actual'].get('coverage',{}).get('max_skew')
    for stream in ('target_truth','target_estimate'):
        kept=[];last=None;stride=1;total=valid=invalid=segment=0
        frames=set();first=final=previous=None;source=None
        try:
            for page in backend.iter_telemetry(run_id,stream,offset=offset,limit=1000):
                source=page['source']
                for record in page['records']:
                    total+=1
                    frame,samples,bad=_record_samples(record,stream)
                    if frame:frames.add(frame)
                    if not samples:invalid+=1;segment+=1;continue
                    epoch=samples[0][1]
                    if previous is not None and epoch<previous:
                        raise ValueError('Source clock reset; split epochs before display')
                    if previous is not None and _finite(gap) and epoch-previous>gap:segment+=1
                    previous=epoch
                    if first is None:first=epoch
                    final=epoch
                    last=(valid,{**record,'display_segment':segment})
                    if valid%stride==0:kept.append(last)
                    valid+=1
                    if len(kept)>max_points:
                        stride*=2;kept=[(i,r) for i,r in kept if i%stride==0]
            if last is not None and (not kept or kept[-1][0]!=last[0]):
                if len(kept)==max_points:kept.pop()
                kept.append(last)
            pages[stream]={'records':[r for i,r in kept],'source':source,'offset':offset,
                'coverage':dict(record_count=total,valid_count=valid,invalid_count=invalid,frames=sorted(frames),
                    first_epoch=first,last_epoch=final,sampled=len(kept)<valid,complete_scan=True,max_skew=gap)}
        except (ValueError,KeyError,TypeError,OSError) as error:
            errors.append(f'{stream}: {error}')
            pages[stream]={'records':[],'coverage':{'complete_scan':False,'reason':str(error)}}
    return pages,errors


def trajectory_summary(pages, figure=None):
    parts=[]
    for stream,title in [('target_truth','Truth'),('target_estimate','Estimation'),('actual','Actual')]:
        page=pages.get(stream,{}) or {};coverage=page.get('coverage',{})
        shown=sum(bool(_record_samples(r,stream)[1]) for r in page.get('records',[]))
        valid=coverage.get('valid_count',shown)
        if not valid:parts.append(f"{title} unavailable: {coverage.get('reason') or 'no recorded evidence'}")
        else:
            if stream=='actual' and figure is not None:
                meta=figure.data[-1].meta
                appearance = 'raw' if meta['display_smoothing'] == 'none' else 'display smoothed'
                if meta.get('generated_vertices'):
                    appearance += ' + rounded'
                parts.append(f"Actual {meta['displayed_samples']:,}/{valid:,} ({meta['detail'].capitalize()} · {appearance})")
            else:
                parts.append(f'{title} {shown:,}/{valid:,}'+(' sampled' if coverage.get('sampled') else ''))
    return ' · '.join(parts)


def trajectory_config(mode='2d'):
    """Keep zoom/reset controls visible and label them through Plotly's native toolbar."""
    return {
        'displaylogo': False,
        'responsive': True,
        'displayModeBar': True,
        'scrollZoom': True,
        'modeBarButtonsToAdd': (
            ['orbitRotation', 'tableRotation', 'resetCameraDefault3d']
            if mode == '3d'
            else ['zoomIn2d', 'zoomOut2d', 'resetScale2d']
        ),
    }


def _trajectory_display(figure, run_id, mode='2d'):
    """Keep the scoped Graph mounted even when this Run has no usable telemetry."""
    if figure is not None:
        return figure
    figure = style_figure(go.Figure(), '', 'X [m]', 'Y [m]')
    figure.update_layout(
        uirevision=f'{run_id or "unselected"}:trajectory:{mode}',
        annotations=[
            {
                'text': 'Unavailable: no compatible recorded trajectory.',
                'xref': 'paper',
                'yref': 'paper',
                'x': 0.5,
                'y': 0.5,
                'showarrow': False,
                'font': {'size': 13},
            }
        ],
        xaxis={'visible': False},
        yaxis={'visible': False},
    )
    return figure


def trajectory_coverage(pages, figure=None, *, expanded=False):
    prefix='trajectory-expanded' if expanded else 'trajectory'
    return html.Div([
        html.Small(trajectory_summary(pages,figure),id=prefix+'-summary'),
        html.Label('Actual detail',htmlFor=prefix+'-detail'),
        dcc.Dropdown(id=prefix+'-detail',options=[{'label':s.capitalize(),'value':s} for s in ACTUAL_DETAIL],
            value='medium',clearable=False,searchable=False,className='actual-detail-selector'),
    ],className='trajectory-coverage')


def register_trajectory(app, backend):
    """Normal/expanded views share physical evidence and existing Plotly interactions."""
    @app.callback(Output('trajectory-graph','figure'),Output('trajectory-graph','config'),
        Output('trajectory-panel-heading','title'),Output('trajectory-summary','children'),
        Input('trajectory-mode','value'),Input('trajectory-detail','value'),
        State('results-run','value'),State('result-offset','value'),
        prevent_initial_call=True)
    def change_trajectory_mode(mode,detail,run_id,offset):
        mode='3d' if mode=='3d' else '2d'
        pages,errors=read_trajectory_pages(backend,run_id,offset)
        figure,note=trajectory_figure(pages,mode=mode,run_id=run_id,actual_detail=detail)
        display=_trajectory_display(figure,run_id,mode)
        if ctx.triggered_id=='trajectory-detail' and figure is not None:
            # Preserve the live Plotly layout/camera and both unaffected traces.
            display=Patch()
            display['data'][2]=figure.data[-1].to_plotly_json()
        return display,trajectory_config(mode),note+' '.join(errors),trajectory_summary(pages,figure)

    @app.callback(Output('trajectory-overlay','hidden'),Output('trajectory-expanded-content','children'),
        Output('trajectory-expanded-mode','value'),Output('trajectory-expanded-summary','children'),
        Input('trajectory-expand','n_clicks'),Input('trajectory-close','n_clicks'),
        Input('trajectory-expanded-mode','value'),Input('trajectory-expanded-detail','value'),
        State('results-run','value'),State('result-offset','value'),
        State('trajectory-mode','value'),State('trajectory-overlay','hidden'),prevent_initial_call=True)
    def expand_trajectory(_expand,_close,expanded_mode,detail,run_id,offset,mode,hidden):
        if ctx.triggered_id=='trajectory-close':return True,None,no_update,no_update
        if not run_id or (ctx.triggered_id!='trajectory-expand' and hidden):return (no_update,)*4
        mode=mode if ctx.triggered_id=='trajectory-expand' else expanded_mode
        mode='3d' if mode=='3d' else '2d'
        pages,_=read_trajectory_pages(backend,run_id,offset)
        figure,_=trajectory_figure(pages,mode=mode,run_id=run_id,actual_detail=detail)
        if ctx.triggered_id=='trajectory-expanded-detail' and figure is not None:
            content=Patch()
            content['props']['figure']['data'][2]=figure.data[-1].to_plotly_json()
            return False,content,no_update,trajectory_summary(pages,figure)
        graph=dcc.Graph(id='trajectory-expanded-graph',figure=_trajectory_display(figure,run_id,mode),
            config=trajectory_config(mode),responsive=True,className='trajectory-expanded-graph',
            style={'height':'100%','width':'100%','minHeight':0})
        return False,graph,mode,trajectory_summary(pages,figure)

    @app.callback(Output('trajectory-detail','value'),Output('trajectory-expanded-detail','value'),
        Input('trajectory-detail','value'),Input('trajectory-expanded-detail','value'),prevent_initial_call=True)
    def synchronize_detail(normal,expanded):
        if normal==expanded:return no_update,no_update
        return (expanded,no_update) if ctx.triggered_id=='trajectory-expanded-detail' else (no_update,normal)


def table(headers, rows):
    """Build a readable, horizontally scrollable engineering table."""
    return html.Div(
        html.Table(
            [
                html.Thead(html.Tr([html.Th(h) for h in headers])),
                html.Tbody([html.Tr([html.Td(v) for v in row]) for row in rows]),
            ]
        ),
        className='evidence-table',
    )


def results_view(backend, run_id, *, offset=0, result=None):
    """Present bounded original evidence in the compact results grid."""
    if not run_id:
        return html.P(
            'Select a recorded Run from the current Session.', className='empty-state'
        )
    result = result if result is not None else backend.get_run_results(run_id)
    result = with_residual_prediction(backend,result)
    status = result['status']
    safety = status.get('safety_status') or {}
    document = result.get('metrics') or {}
    rows = metric_rows(result)
    page = backend.read_time_series(run_id, offset=offset, limit=1000)
    figures = recorded_figures(result, page)
    telemetry, unavailable = read_trajectory_pages(backend, run_id, offset)
    try:
        telemetry['control'] = backend.read_telemetry(
            run_id, 'control', offset=offset, limit=20
        )
    except FileNotFoundError:
        pass
    except (ValueError, TypeError, OSError) as error:
        unavailable.append(f'control: {error}')
    trajectory, note = trajectory_figure(telemetry, run_id=run_id)

    def plot(figure, title):
        return (
            dcc.Graph(
                figure=figure,
                config={'displaylogo': False, 'responsive': True},
                responsive=True,
                className='result-graph',
                style={'height': '100%', 'minHeight': 0},
            )
            if figure
            else html.Div(
                html.P('Unavailable: no recorded numeric samples on this page.'),
                className='empty-state',
            )
        )

    return html.Div(
        [
            html.Div(kpi_cards(result), className='kpi-grid'),
            html.Section(
                [
                    html.H2('Position Error'),
                    plot(figures.get('tracking_distance'), 'Position Error'),
                ],
                className='panel position-panel',
                title=(
                    'Absolute radial distance-to-reference error; '
                    'not general 3D position error.'
                ),
            ),
            html.Section(
                [
                    html.H2('Orientation Error'),
                    plot(figures.get('pointing_error'), 'Orientation Error'),
                ],
                className='panel orientation-panel',
                title='Recorded target pointing angle; not full 3D attitude error.',
            ),
            html.Section(
                [
                    html.Div(
                        [
                            html.H2(
                                'Truth vs Estimation vs Actual',
                                id='trajectory-panel-heading',
                                title=note,
                            ),
                            dcc.RadioItems(
                                id='trajectory-mode',
                                options=[
                                    {'label': '2D', 'value': '2d'},
                                    {'label': '3D', 'value': '3d'},
                                ],
                                value='2d',
                                inline=True,
                                className='trajectory-controls',
                            ),
                            html.Button(
                                '⤢',
                                id='trajectory-expand',
                                n_clicks=0,
                                title='Expand trajectory',
                                className='trajectory-expand',
                                **{'aria-label': 'Expand trajectory'},
                            ),
                        ],
                        className='panel-title trajectory-heading',
                    ),
                    dcc.Graph(
                        id='trajectory-graph',
                        figure=_trajectory_display(trajectory, run_id),
                        config=trajectory_config(),
                        responsive=True,
                        className='result-graph',
                        style={'height': '100%', 'minHeight': 0},
                    ),
                    trajectory_coverage(telemetry,trajectory),
                ],
                className='panel trajectory-panel',
                title=note,
            ),
            html.Div(
                html.Section(
                    [
                        html.Div(
                            [
                                html.H2(
                                    'Truth vs Estimation vs Actual',
                                    id='trajectory-expanded-title',
                                ),
                                dcc.RadioItems(
                                    id='trajectory-expanded-mode',
                                    options=[
                                        {'label': '2D', 'value': '2d'},
                                        {'label': '3D', 'value': '3d'},
                                    ],
                                    value='2d',
                                    inline=True,
                                    className='trajectory-controls',
                                ),
                                html.Button(
                                    '×',
                                    id='trajectory-close',
                                    n_clicks=0,
                                    title='Close expanded trajectory',
                                    className='trajectory-close',
                                    **{'aria-label': 'Close expanded trajectory'},
                                ),
                            ],
                            className='trajectory-overlay-heading',
                        ),
                        html.Div(id='trajectory-expanded-content'),
                        trajectory_coverage(telemetry,trajectory,expanded=True),
                    ],
                    className='trajectory-overlay-panel',
                ),
                id='trajectory-overlay',
                className='trajectory-overlay',
                hidden=True,
                role='dialog',
                **{
                    'aria-modal': 'true',
                    'aria-labelledby': 'trajectory-expanded-title',
                },
            ),
            html.Div(
                [
                    html.Span('Execution: ' + str(status.get('execution_status', 'unknown'))),
                    html.Span('Run acceptance: ' + outcome(status.get('acceptance'))),
                    html.Span('Recorded safety: ' + outcome(safety.get('accepted'))),
                    (
                        html.Span(
                            status['error'].get('code', 'Recorded execution error'),
                            className='status-error',
                            title=json.dumps(status['error']),
                        )
                        if isinstance(status.get('error'), dict)
                        else None
                    ),
                    html.Details(
                        [
                            html.Summary('Advanced / Diagnostics'),
                            html.Div(
                                [
                                    html.P('Recorded Run ' + run_id),
                                    html.P(note),
                                    html.Details([html.Summary('Recorded residual forecast evidence'),
                                        html.Pre(json.dumps(result.get('residual_prediction'),indent=2,default=str))]),
                                    html.Details(
                                        [
                                            html.Summary('Control computation time'),
                                            plot(
                                                figures.get('control_compute_time'),
                                                'Control computation time',
                                            ),
                                            html.P(
                                                'Recorded computation time [s]. '
                                                'Base/arm allocation is not scored.'
                                            ),
                                        ]
                                    ),
                                    html.P(
                                        'Recorded evaluation window: '
                                        + json.dumps(document.get('evaluation_window'))
                                    ),
                                    html.P(
                                        'Scored page offset '
                                        + str(offset)
                                        + ': up to 1000 samples/series. '
                                        'Trajectories scan the full remaining recorded '
                                        'interval in 1000-message pages, with up to 4000 '
                                        'genuine Truth/Estimation samples and retained endpoints. '
                                        'Actual Medium/Low use bounded display-only smoothing before sample selection; '
                                        '3D corners may be rounded with generated drawing vertices, not measurements. '
                                        'Full restores all available raw physical samples. '
                                        'Visible counts disclose display sampling. '
                                        'Actual projects the physical tracking origin along its optical '
                                        'axis by the configured radius; missing evidence remains gaps.'
                                    ),
                                    html.P(
                                        json.dumps(status.get('error'))
                                        if status.get('error')
                                        else 'No recorded execution error.'
                                    ),
                                    html.P(
                                        'Unavailable: '
                                        + str(
                                            document.get(
                                                'reason',
                                                'metric/stream gaps remain explicit.',
                                            )
                                        )
                                    ),
                                    *[html.P(message) for message in unavailable],
                                    table(
                                        [
                                            'Recorded metric',
                                            'Availability',
                                            'Unit',
                                            'Mean',
                                            'Max',
                                            'Samples',
                                        ],
                                        [
                                            [
                                                label(r['metric']),
                                                (
                                                    'Available'
                                                    if r.get('available')
                                                    else 'Unavailable'
                                                ),
                                                r.get('unit', 'not recorded'),
                                                (
                                                    display(r.get('mean'))
                                                    if r.get('available')
                                                    else 'Unavailable'
                                                ),
                                                (
                                                    display(r.get('max'))
                                                    if r.get('available')
                                                    else 'Unavailable'
                                                ),
                                                display(r.get('sample_count')),
                                            ]
                                            for r in rows
                                        ],
                                    ),
                                    html.Details(
                                        [
                                            html.Summary(
                                                'Metric contracts, coverage, safety and cleanup'
                                            ),
                                            html.Pre(
                                                json.dumps(
                                                    {
                                                        'metrics': document,
                                                        'safety': safety,
                                                        'cleanup': status.get('cleanup'),
                                                    },
                                                    indent=2,
                                                ),
                                                className='json-preview',
                                            ),
                                        ]
                                    ),
                                    html.Details(
                                        [
                                            html.Summary(
                                                'Control telemetry page · '
                                                'unscored raw observations'
                                            ),
                                            html.Pre(
                                                json.dumps(
                                                    telemetry.get(
                                                        'control', {'available': False}
                                                    ),
                                                    indent=2,
                                                ),
                                                className='json-preview',
                                            ),
                                        ]
                                    ),
                                    html.Details(
                                        [
                                            html.Summary('Original evidence references'),
                                            html.Pre(
                                                json.dumps(result['artifacts'], indent=2),
                                                className='json-preview',
                                            ),
                                        ]
                                    ),
                                ],
                                className='evidence-popover',
                            ),
                        ]
                    ),
                ],
                className='result-statusbar',
            ),
        ],
        className='result-view',
    )


def _rmse(metric, *, angle=False):
    """Read RMSE only; convert declared radians to degrees without recomputing errors."""
    value = _scalar(metric, 'rmse')
    if value is None:
        return None
    unit = metric.get('unit')
    if angle:
        if unit == 'rad':
            return math.degrees(value)
        return value if unit in ('deg', '°') else None
    return value if unit == 'm' else None


def comparison_view(comparison, *, selected_run=None, names=None, backend=None):
    """Show each Run's recorded RMSE in Session order without ranking presentation."""
    rows = []
    visible = [r for r in comparison.get('runs', [])
               if r.get('execution_status', r.get('status', {}).get('execution_status')) != 'failed']
    variants = {}
    for run in comparison.get('runs', []):
        if run.get('variant'):
            variants.setdefault(run.get('experiment_id'), set()).add(run['variant'])
    for run in visible:
        if backend is not None:run=with_residual_prediction(backend,run)
        metrics = {row['metric']: row for row in metric_rows(run)}
        recorded = [
            _rmse(metrics.get(name, {}), angle=name == 'pointing_error')
            for name in (
                'tracking_distance',
                'pointing_error',
                'target_position_error',
            )
        ]
        label = scenario_label(run, names)
        named_variant = names and (run.get('experiment_id'), run.get('variant')) in names
        if len(variants.get(run.get('experiment_id'), ())) > 1 and not named_variant:
            suffix = ' · ' + str(run['variant'])
            if not label.casefold().endswith(suffix.casefold()):
                label += suffix
        rows.append(
            html.Tr(
                [
                    html.Td(
                        html.Button(
                            label,
                            id={'type': 'session-run', 'run_id': run['run_id']},
                            n_clicks=0,
                            className='run-link',
                            title='Inspect recorded Run.',
                        )
                    ),
                    *[
                        html.Td(f'{value:.3f}' if value is not None else 'Unavailable')
                        for value in recorded
                    ],
                    html.Td(residual_values(run.get('residual_prediction')),
                        title=residual_caption(run.get('residual_prediction'))),
                ],
                **{'data-run-id': run['run_id']},
                className='selected-run' if run['run_id'] == selected_run else '',
            )
        )
    headers = ['Scenario', 'R (m)', 'Angle (°)', 'Estimator (m)', 'Prediction']
    return html.Div(
        [
            html.Div(
                html.Table(
                    [
                        html.Thead(html.Tr([html.Th(text, title=text) for text in headers])),
                        html.Tbody(rows),
                    ]
                ),
                className='evidence-table session-table',
            )
            if rows
            else html.P('No eligible recorded Runs to display.', className='empty-state')
        ],
        className='comparison-view',
    )
