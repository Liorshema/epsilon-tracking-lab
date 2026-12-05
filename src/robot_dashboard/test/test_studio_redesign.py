"""The redesigned Studio replaces the technical default and unifies Lab selection."""
from test_support.catalog import historical_share
from pathlib import Path
from robot_experiments.backend import ExperimentBackend
from test_support.catalog import HistoricalCatalog as ExperimentCatalog


def test_default_studio_has_compact_generic_panels_and_no_source_apply_workflow(tmp_path):
    from robot_dashboard.app import create_app
    src=Path(__file__).resolve().parents[2]
    cat=ExperimentCatalog(tmp_path/'catalog.yaml',share=lambda p: historical_share(p, src));cat.initialize()
    app=create_app(ExperimentBackend(tmp_path/'data',catalog=cat))
    data=app.server.test_client().get('/_dash-layout').get_data(as_text=True)
    for text in ['State-Space Equations','Parameters','Physical Output Mapping','Mathematical Representation','Motion Preview','Validate & Save','New Model']:
        assert text in data,text
    assert 'lab-apply-dynamics' not in data
    assert 'lab-dynamics-source' not in data
    assert 'dyn-id' not in data
    assert 'Dynamics Studio' in data and 'Results & History' in data


def test_brand_and_builtin_templates_are_visible_without_opening_advanced(tmp_path):
    from robot_dashboard.app import create_app
    src = Path(__file__).resolve().parents[2]
    cat = ExperimentCatalog(tmp_path / 'catalog.yaml', share=lambda p: historical_share(p, src))
    cat.initialize()
    backend = ExperimentBackend(tmp_path / 'data', catalog=cat)
    app = create_app(backend)
    assert app.title == 'εpsilon · Experiment Lab'
    response = app.server.test_client().get('/_dash-layout')
    assert response.status_code == 200

    def walk(node, closed=False):
        if isinstance(node, list):
            for child in node:
                yield from walk(child, closed)
        elif isinstance(node, dict) and 'props' in node:
            props = node['props']
            closed = closed or (node.get('type') == 'Details' and not props.get('open'))
            yield props, closed
            yield from walk(props.get('children'), closed)

    nodes = list(walk(response.get_json()))
    assert any(p.get('children') == 'εpsilon' for p, _ in nodes)
    assert any(p.get('children') == 'Residual Learning Lab for Target Tracking' for p, _ in nodes)
    for identifier in ('dyn-template', 'dyn-template-new', 'dyn-library', 'dyn-new'):
        matches = [(p, closed) for p, closed in nodes if p.get('id') == identifier]
        assert len(matches) == 1 and not matches[0][1]
    selector = next(p for p, _ in nodes if p.get('id') == 'dyn-template')
    assert {item['value'] for item in selector['options']} == set(backend.dynamics.templates())
    assert selector['value'] == 'blank_state_space'
    assert any(p.get('id') == 'dyn-history' and closed for p, closed in nodes)
