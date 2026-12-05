"""Residual research form; artifacts and control owners remain the authorities."""
from copy import deepcopy
import json

from dash import dcc, html


def pin_value(reference):
    return json.dumps(reference, sort_keys=True) if reference else None


def form_values(backend, state):
    if 'residual_form' in state:
        return deepcopy(state['residual_form'])
    settings = backend.residual_settings(state['preview'])
    policy = settings['compensation'].get('strategy') or {}
    return dict(mode=settings['mode'], operation=settings['operation'],
        offline=pin_value(settings['learning'].get('offline')),
        online=pin_value(settings['learning'].get('online')),
        strategy=policy.get('type'), **{name:json.dumps(value) for name,value in policy.get('parameters',{}).items()})


def residual_card(backend, state, *, expanded=False):
    values = form_values(backend, state)
    references = [json.loads(values[r]) for r in ('offline','online') if values.get(r)]
    models = backend.list_residual_models(references=references)
    strategies = backend.list_component_options('compensation')
    selected = next((s for s in strategies if s['id']==values.get('strategy')), None)
    selected = selected or (strategies[0] if strategies and not values.get('strategy') else None)
    if selected:
        values.setdefault('strategy', selected['id'])
        if values['strategy'] is None: values['strategy']=selected['id']
        for key, value in selected.get('defaults',{}).items():
            values.setdefault(key,json.dumps(value))
    state['residual_form'] = deepcopy(values)
    fields, advanced = [], []

    def select(key, label, options, *, value=None, multi=False):
        return html.Label([label, dcc.Dropdown(id={'type':'residual','key':key},
            options=options, value=values.get(key,value), multi=multi, clearable=key in ('offline','online'),
            disabled=(values['mode'] not in (key,'hybrid') if key in ('offline','online')
                      else values['mode']=='disabled' if key=='operation' else False),
            className='residual-select')])

    primary = dcc.Dropdown(id={'type':'residual','key':'mode'}, clearable=False,
        options=[dict(label=label,value=value) for value,label in (
            ('disabled','Disabled / Baseline'),('offline','Offline'),('online','Online'),('hybrid','Hybrid'))],
        value=values['mode'], className='residual-select')
    if values['mode'] != 'disabled':
        fields.append(select('operation', 'Command use', [
            dict(label='Shadow · observe only',value='shadow'),
            dict(label='Active compensation',value='active')]))
    else:
        fields.append(html.Small('Baseline uses no learned model or compensation. ML export can still collect causal training data.'))
    for role in ('offline','online'):
        if values['mode'] not in (role, 'hybrid'):
            continue
        choices = []
        for row in models:
            ref = row['reference']
            if row['valid'] and row['manifest']['role'] != role:
                continue
            if not row['valid'] and ref not in references:
                continue
            choices.append(dict(label=f"{ref.get('id','Invalid artifact')} · {ref.get('version','?')} · {ref.get('sha256','')[:12]}"
                + ('' if row['valid'] else ' · unavailable'), value=pin_value(ref), disabled=not row['valid']))
        fields.append(select(role, f'{role.title()} registered model', choices))
        reference = next((r for r in models if pin_value(r['reference'])==values.get(role)), None)
        if reference:
            metadata = reference['manifest'] if reference['valid'] else {'unavailable':reference['error']}
            advanced.append(html.Details([html.Summary(f'{role.title()} features, horizon, compatibility & provenance'),
                html.Pre(json.dumps(metadata, indent=2), className='residual-metadata')]))
    invalid = [row for row in models if not row['valid']]
    if invalid:
        advanced.append(html.Details([html.Summary(f'Unavailable artifacts ({len(invalid)})'),
            html.Pre(json.dumps(invalid,indent=2),className='residual-metadata')]))
    advanced.append(html.Small('Model folders: '+', '.join(str(p) for p in backend.residual_model_roots)))
    advanced.append(html.Small('Artifacts own features, units and horizon. Manifest integrity is inspected here; '
        'Validate checks environment and controller/task compatibility. Training stays in ml_workspace.'))
    policy_fields=[select('strategy','Compensation strategy',[
        dict(label=s['description'],value=s['id']) for s in strategies],
        value=selected['id'] if selected else None)]
    # Use registered strategy schemas; no duplicated gain/rate defaults or model horizons.
    for key, schema in (selected or {}).get('schema',{}).get('properties',{}).items():
        value = values.get(key,json.dumps((selected or {}).get('defaults',{}).get(key)))
        policy_fields.append(html.Label([key.replace('_',' ').capitalize() + (' ['+schema['unit']+']' if schema.get('unit') else ''),
            dcc.Input(id={'type':'residual','key':key}, type='text', value=value,
                      debounce=True, className='parameter-input'),
            html.Small(json.dumps(schema),className='hint')]))
    if values['mode'] != 'disabled' and values['operation'] == 'active':
        fields.extend(policy_fields)
    fields.append(html.Details([html.Summary('Advanced'), *advanced]))
    return html.Div([
        html.Div(html.Span('Residual Learning',className='component-role'),className='component-heading'),
        html.Div(primary,className='component-selector'),
        html.Details([html.Summary('Parameters'),
            html.Div(fields,className='component-body residual-fields')],className='component-parameters',open=expanded),
    ],className='component-card residual-card', **{'data-role':'residual_learning'})



def apply_residual_form(backend, state, specification, values):
    """Serialize UI values only; owner preflight decides mathematical compatibility."""
    parameters = {}
    strategies = backend.list_component_options('compensation')
    policy = next((s for s in strategies if s['id']==values.get('strategy')), None)
    if policy and values.get('operation')=='active':
        for key in policy['schema'].get('properties',{}):
            if key in values:
                parameters[key] = json.loads(values[key])
    strategy = dict(type=values.get('strategy'),parameters=parameters)
    return backend.draft_with_residual_learning(specification, mode=values.get('mode'),
        operation=values.get('operation'), offline=json.loads(values['offline']) if values.get('offline') else None,
        online=json.loads(values['online']) if values.get('online') else None, strategy=strategy)
