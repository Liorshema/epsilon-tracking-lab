"""Prepared callback work-count regressions, no experiments or numerical fixtures."""
import json

import pytest
from dash import Dash, html

from robot_dashboard.execution import register_execution


class Backend:
    """Control transport only; no fabricated scientific measurements."""
    def __init__(self):
        self.comparisons = self.names = self.results = 0
        self.rows = [{'run_id':'one', 'experiment_id':'EXP-ONE', 'execution_status':'completed'}]

    def get_session_comparison(self, session_id):
        self.comparisons += 1
        return {'runs':self.rows, 'comparability':{'comparable':False, 'reasons':[]}}

    def list_experiments(self, **kwargs):
        self.names += 1
        return [{'id':'EXP-ONE', 'name':'Recorded fixture'}]

    def list_scenarios(self, **kwargs):
        return []

    def get_run_results(self, run_id):
        self.results += 1
        return {'run_id':run_id, 'experiment_id':'EXP-ONE', 'status':{'execution_status':'completed'}}


def post(app, prefix, inputs, states, trigger):
    key, meta = next((k,v) for k,v in app.callback_map.items() if k.startswith(prefix))
    def supplied(item, source):
        return source.get(item['id']+'.'+item['property'], source.get(item['id'])) if isinstance(item['id'], str) else None
    response = app.server.test_client().post('/_dash-update-component', json={
        'output':key, 'outputs':[{'id':o.component_id, 'property':o.component_property} for o in meta['output']],
        'inputs':[{**i, 'value':supplied(i, inputs)} for i in meta['inputs']],
        'state':[{**i, 'value':supplied(i, states)} for i in meta['state']], 'changedPropIds':[trigger]})
    assert response.status_code in (200,204), response.get_data(as_text=True)
    return response.get_json()['response'] if response.status_code==200 else {}


@pytest.fixture
def client(monkeypatch):
    import robot_dashboard.execution as module
    backend = Backend()
    app = Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div('Callback fixture')
    register_execution(app, backend)
    monkeypatch.setattr(module, 'results_view', lambda *a, **k:html.Div('Original evidence view'))
    return app, backend


def test_comparison_resolves_names_once_and_does_not_reselect_same_run(client):
    app, backend = client
    result = post(app, '..session-comparison.children', {'current-session':'session'},
                  {'results-run':'one'}, 'current-session.value')
    assert backend.comparisons==1 and backend.names==1
    assert 'value' not in result['results-run']


def test_row_selection_does_not_recompute_comparison_or_names(client):
    app, backend = client
    identifier = {'type':'session-run', 'run_id':'two'}
    trigger = json.dumps(identifier, sort_keys=True, separators=(',',':'))+'.n_clicks'
    key, meta = next((k,v) for k,v in app.callback_map.items() if k.startswith('..session-comparison.children'))
    values = {'current-session':'session', 'execution-events':0, 'refresh-sessions':None, 'management-events':0}
    inputs = [{**i, 'value':[1] if 'session-run' in i['id'] else values.get(i['id'])} for i in meta['inputs']]
    states = {'results-run':'one', 'execution-state':None,
              'results-run.options':[{'value':'one'}, {'value':'two'}]}
    response = app.server.test_client().post('/_dash-update-component', json={
        'output':key, 'outputs':[{'id':o.component_id,'property':o.component_property} for o in meta['output']],
        'inputs':inputs, 'state':[{**s, 'value':states.get(s['id']+'.'+s['property'], states.get(s['id']))}
                                 for s in meta['state']], 'changedPropIds':[trigger]})
    assert response.status_code==200, response.get_data(as_text=True)
    assert response.get_json()['response']=={'results-run':{'value':'two'}}
    assert backend.comparisons==backend.names==0


def test_unrelated_execution_event_does_not_rebuild_historical_results(client):
    app, backend = client
    result = post(app, '..recorded-result-body.children',
        {'results-run':'one', 'execution-events':1},
        {'result-offset':0, 'execution-state':{'job':{'runs':[{'run_id':'other'}]}}}, 'execution-events.data')
    assert result=={} and backend.results==backend.names==0


def test_same_selected_run_status_does_not_rebuild_figures_twice(client):
    app, backend = client
    state = {'job':{'runs':backend.rows}, 'run_status':{'run_id':'one','execution_status':'completed'}}
    first = post(app, '..recorded-result-body.children', {'results-run':'one'},
                 {'result-offset':0, 'execution-state':state}, 'results-run.value')
    token = first['rendered-result']['data']
    result = post(app, '..recorded-result-body.children', {'results-run':'one','execution-events':2},
                 {'result-offset':0,'execution-state':state,'rendered-result':token}, 'execution-events.data')
    assert result=={} and backend.results==1


def test_new_run_becomes_selectable_and_completed_status_refreshes(client):
    app, backend = client
    backend.rows.append({'run_id':'two','experiment_id':'EXP-ONE','execution_status':'completed'})
    result = post(app, '..session-comparison.children',
        {'current-session':'session','execution-events':2}, {'results-run':'one'}, 'execution-events.data')
    assert [o['value'] for o in result['results-run']['options']]==['one','two']
    assert backend.comparisons==1 and backend.names==1
    state = {'job':{'runs':backend.rows}, 'run_status':{'run_id':'two','execution_status':'completed'}}
    result = post(app, '..recorded-result-body.children', {'results-run':'two','execution-events':2},
        {'result-offset':0, 'execution-state':state, 'rendered-result':{'run_id':'two','offset':0,'status':'preparing'}},
        'execution-events.data')
    assert 'recorded-result-body' in result and backend.results==1
