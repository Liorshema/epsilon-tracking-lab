"""Prepared responsiveness regressions; isolated files, no ROS or Gazebo Runs."""
from test_support.catalog import historical_share
from copy import deepcopy
import json
from pathlib import Path
import uuid

import pytest
import yaml

from robot_experiments.catalog import definition_hash
from test_support.catalog import HistoricalCatalog as ExperimentCatalog
from robot_experiments.backend import ExperimentBackend

SRC = Path(__file__).resolve().parents[2]


@pytest.fixture
def api(tmp_path):
    definition = {'schema_version':1, 'experiment':{'name':'Fixture', 'seeds':[42],
        'variants':[{'name':'imm', 'system_config':'unused.yaml'}]}}
    revision = {'revision':1, 'created_utc':'fixture', 'definition':definition,
                'overrides':{}, 'sha256':definition_hash(definition, {})}
    state = {'schema_version':1, 'generation':0, 'retired_ids':[], 'experiments':{
        name:{'name':name, 'legacy_entry':None, 'deleted':False, 'revisions':[deepcopy(revision)]}
        for name in ('EXP-ONE', 'EXP-TWO', 'EXP-THREE')}}
    file = tmp_path/'catalog.yaml'
    file.write_text(yaml.safe_dump(state))
    catalog = ExperimentCatalog(file, share=lambda name: historical_share(name, SRC))
    return ExperimentBackend(tmp_path/'backend', catalog=catalog)


def reads(monkeypatch):
    import robot_experiments.catalog as module
    original, calls = module.load_yaml, []
    def load(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'load_yaml', load)
    return calls


@pytest.mark.parametrize('operation', ['list_experiments', 'list_scenarios', 'list_revisions'])
def test_nested_metadata_operations_parse_catalog_once(api, monkeypatch, operation):
    calls = reads(monkeypatch)
    method = getattr(api, operation)
    result = method('EXP-ONE') if operation=='list_revisions' else method()
    assert result
    assert len(calls)==1


def test_scenario_names_uses_one_snapshot_for_both_views(api, monkeypatch):
    from robot_dashboard.results import scenario_names
    calls = reads(monkeypatch)
    assert scenario_names(api)['EXP-ONE']=='EXP-ONE'
    assert len(calls)==1


def test_snapshot_returns_detached_values_and_expires_between_requests(api, monkeypatch):
    calls = reads(monkeypatch)
    with api.catalog.read_snapshot():
        first = api.catalog.get('EXP-ONE')
        first['definition']['experiment']['seeds']=[999]
        state = api.catalog._read()
        state['experiments']['EXP-ONE']['name']='mutated'
        assert api.catalog.get('EXP-ONE')['definition']['experiment']['seeds']==[42]
    assert len(calls)==1
    assert api.catalog.get('EXP-ONE')['name']=='EXP-ONE'
    assert len(calls)==2


def test_atomic_external_change_invalidates_snapshot_and_preserves_revision(api):
    other = ExperimentCatalog(api.catalog.path, share=lambda name: historical_share(name, SRC))
    with api.catalog.read_snapshot():
        recorded = api.catalog.get('EXP-ONE')
        other.rename_display('EXP-ONE', 'Renamed', expected_revision=1, expected_name='EXP-ONE')
        assert api.catalog.list()[0]['name']=='Renamed'
        assert api.catalog.get('EXP-ONE')==recorded


def test_tampered_revision_is_revalidated_inside_snapshot(api):
    with api.catalog.read_snapshot():
        api.catalog.get('EXP-ONE')
        state = yaml.safe_load(api.catalog.path.read_text())
        state['experiments']['EXP-ONE']['revisions'][0]['definition']['experiment']['seeds']=[43]
        api.catalog.path.write_text(yaml.safe_dump(state))
        with pytest.raises(ValueError, match='fingerprint'):
            api.catalog.get('EXP-ONE')


def test_snapshots_are_thread_local(api, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    calls = reads(monkeypatch)
    def request(_):
        with api.catalog.read_snapshot():
            for _ in range(2):
                assert api.catalog.get('EXP-ONE')['name']=='EXP-ONE'
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(request, range(2)))
    assert len(calls)==2


def test_session_resolves_registered_roots_once(api, monkeypatch):
    api.directory.mkdir()
    directory = api.directory/'sessions'
    directory.mkdir()
    identifier = str(uuid.uuid4())
    references = [{'run_id':str(uuid.uuid4()), 'directory':str(api.directory/'runs'/str(i))}
                  for i in range(4)]
    (directory/(identifier+'.json')).write_text(json.dumps({'schema_version':1,
        'session_id':identifier, 'created_utc':'fixture', 'metadata':{}, 'runs':references}))
    original, calls = api._roots, []
    def roots():
        calls.append(1)
        return original()
    monkeypatch.setattr(api, '_roots', roots)
    assert len(api.get_session(identifier)['session']['runs'])==4
    assert len(calls)==1


def test_job_study_listing_does_not_scan_unrelated_history(api, monkeypatch):
    from robot_experiments.reporting import write_json
    study = api.directory/'runs'/'study'
    run = study/'runs'/'one'
    run.mkdir(parents=True)
    write_json(run/'status.json', {'run_id':'run-one', 'execution_status':'preparing'})
    def scan():
        pytest.fail('known study must not traverse all historical roots')
    monkeypatch.setattr(api, '_run_paths', scan)
    assert api.list_runs({'study':str(study)})[0]['run_id']=='run-one'


def test_results_reuses_already_checked_header_documents(api, monkeypatch):
    from robot_experiments.reporting import write_json
    run = api.directory/'runs'/'study'/'runs'/'one'
    run.mkdir(parents=True)
    write_json(run/'status.json', {'run_id':'one', 'execution_status':'completed'})
    write_json(run/'metadata.json', {'run_id':'one', 'variant':'fixture'})
    original, calls = api._read, []
    def read(file, *args, **kwargs):
        calls.append(Path(file).name)
        return original(file, *args, **kwargs)
    monkeypatch.setattr(api, '_read', read)
    result = api._results(run, 'one')
    assert result['execution_status']==result['status']['execution_status']
    assert calls.count('status.json')==calls.count('metadata.json')==1


def test_component_snapshot_reuses_registry_but_rechecks_every_policy(monkeypatch):
    import robot_experiments.components as components
    from robot_experiments.comparison import validate_policy
    original, calls = components.create_project_registries, []
    def create():
        calls.append(1)
        return original()
    monkeypatch.setattr(components, 'create_project_registries', create)
    policy = {'schema_version':2, 'domain':'component_models', 'variables':[
        {'name':'predictor', 'path':'components.predictor', 'values':['imm', 'none']}]}
    with components.component_snapshot():
        assert validate_policy(policy)==policy
        assert validate_policy(policy)==policy
        bad = deepcopy(policy)
        bad['variables'][0]['values']=['not_registered']
        with pytest.raises(ValueError, match='unregistered'):
            validate_policy(bad)
    assert len(calls)==1
    with components.component_snapshot():
        assert validate_policy(policy)==policy
    assert len(calls)==2


def test_validated_preview_compiles_and_validates_once(tmp_path, monkeypatch):
    backend = ExperimentBackend(tmp_path/'backend', catalog=ExperimentCatalog(share=lambda name: historical_share(name, SRC)))
    draft = backend.new_draft('EXP-PERFORMANCE', 'Performance fixture', 'EXP-NOMINAL', base_revision=3)
    original_compile, original_validate = backend.author.compile, backend.author.validate
    calls = []
    def compile(source):
        calls.append('compile')
        return original_compile(source)
    def validate(compiled):
        calls.append('validate')
        return original_validate(compiled)
    monkeypatch.setattr(backend.author, 'compile', compile)
    monkeypatch.setattr(backend.author, 'validate', validate)
    checked = backend.validate_experiment(draft, include_preview=True)
    assert checked['valid'] is True and checked['preview']['valid'] is True
    assert checked['identities']==checked['preview']['identities']
    assert calls==['compile', 'validate']
    invalid = deepcopy(draft)
    invalid['experiment']['components']={'predictor':'not_registered'}
    assert backend.validate_experiment(invalid, include_preview=True)['valid'] is False
