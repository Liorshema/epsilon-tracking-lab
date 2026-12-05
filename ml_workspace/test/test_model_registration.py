"""Artifact-backed full-runtime replay, selection scope and export relocation."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from ml_workspace.scripts.datasets import load_run
from ml_workspace.scripts.features import build_causal_tracking_dataset
from ml_workspace.scripts.tracking_prediction import registered_replay
from ml_workspace.test.test_datasets import dataset, write_stream, rewrite_manifest
from ml_workspace.test.test_physical_features import contexts, exported
from robot_control.learning import shadow_record
from robot_control.residual_models import register_model, spec_from_dataset, build_shadow, snapshot_models
from test_residual_compensation import deployed


def test_prepare_five_compensation_modes_preserves_source_and_explicit_bounds(dataset,tmp_path,deployed):
    from dataclasses import replace
    from robot_experiments.catalog import ExperimentCatalog
    from adaptive_tracking_fixtures import shadow_example
    from ml_workspace.test.test_datasets import observation
    src=Path(__file__).resolve().parents[2]/'src'
    original=ExperimentCatalog(src/'robot_experiments/config/experiments.yaml', lambda name:src/name).get('EXP-SAMPLE')
    original['overrides'].setdefault('control',{})['residual_compensation_configuration']=json.dumps(
        {'enabled':True,'strategy':{'type':'forecast_increment','parameters':{
            'components':['radial_error_m'],'gains':[.1],'rate_limits':[.02],'rate_units':['m/s']}}})
    factory,config,state,prediction,_=deployed
    pipeline=factory.build(config)
    rows=[]
    for i,t in enumerate((10.,10.25,10.5),1):
        result=pipeline.compute(replace(state,timestamp=t),replace(prediction,timestamps=np.array([t+.1,t+1.])),
            t,dt=.05,capture_context=True,context_sequence=i,clock_session='fixture')
        rows.append(observation(t,{'inference_context_json':json.dumps(result.inference_context)},frame='odom'))
    write_stream(dataset,'control',rows)
    (dataset/'artifacts/config.json').write_text(json.dumps({'experiment':{'experiment_definition':original}}))
    rewrite_manifest(dataset,lambda m:m.update(variant='baseline',window={'window_start':10.,'window_end':10.5}))
    before={p:p.read_bytes() for p in dataset.rglob('*') if p.is_file()}
    assert hasattr(shadow_example,'prepare_compensation'), 'isolated compensation preparation is missing'
    result=shadow_example.prepare_compensation(dataset,tmp_path/'manual',features=['radial_error_m'],
        components=['radial_error_m'],gains=[.2],rate_limits=[.05],rate_units=['m/s'])
    catalog=ExperimentCatalog(result['catalog'])
    assert len(catalog.list())==5
    for mode,item in result['experiments'].items():
        prepared=catalog.prepare(item['id'],item['revision'])
        assert prepared['runtime']['enable_actuation'] is False
        from robot_experiments.configuration import materialize_run
        run=tmp_path/('run-'+mode);run.mkdir()
        effective=materialize_run(prepared['variants'][0],42,run,lambda name:src/name,
                                  prepared['runtime'],run_id=mode)
        parameters=effective['plan']['control_parameters']
        learning=json.loads(parameters['residual_learning_configuration'])
        compensation=json.loads(parameters['residual_compensation_configuration'])
        assert learning['enabled']==(mode!='baseline')
        assert compensation['enabled']==mode.startswith('active_')
        assert prepared['duration']==6. and prepared['settling_time']==3. and prepared['seeds']==[42]
        if compensation['enabled']:
            assert compensation['strategy']['parameters']['rate_limits']==[.05]
            assert compensation['strategy']['parameters']['gains']==[.2]
            assert bool(learning['offline'])==(mode!='active_online')
            assert bool(learning['online'])==(mode!='active_offline')
    assert before=={p:p.read_bytes() for p in before}


@pytest.mark.parametrize('unavailable_history',[False,True])
def test_full_recorded_registered_replay_and_exported_artifact_relocation(dataset,tmp_path,unavailable_history):
    cs=contexts((10.,10.2,10.4,10.6,10.8,11.))
    run=exported(dataset,cs)
    options=dict(features=['position_x_error_m'],components=['position_x_error_m'],
        horizon_s=.19,match_tolerance_s=.02,pending_ttl_s=10.,max_pending=16,scored=False)
    table=build_causal_tracking_dataset(run,**options)
    spec=spec_from_dataset(table)
    if unavailable_history:
        from dataclasses import replace
        spec=replace(spec,feature_names=('position_x_error_m__lag_999',))
    file=tmp_path/'model.npz';np.savez(file,weights=[[.25]],bias=[.1])
    offline=register_model(tmp_path/'models',identifier='offline',version='1',role='offline',
        spec=spec,implementation='frozen_linear_fixture',files={'model.npz':file},
        parameters={'file':'model.npz'},provenance={'kind':'integration_fixture'})
    online=register_model(tmp_path/'models',identifier='online',version='1',role='online',
        spec=spec,implementation='mean_residual_fixture',files={},parameters={},
        provenance={'kind':'online_initialization'})
    settings=dict(enabled=True,shadow=True,offline=offline,online=online,
        match_tolerance_s=.02,pending_ttl_s=10.,max_pending=16)
    live=build_shadow(settings,run_id=run.metadata['run_id'])
    expected=[]
    for c in cs:
        report=shadow_record(live(c));expected.append(report)
        c['shadow_report']=report
    run=exported(dataset,cs)
    replay=list(registered_replay(run,configuration=settings))
    assert len(replay)==6
    for event,want in zip(replay,expected):
        actual=shadow_record(event)
        for key in ('forecast','updates','continuity','models'):
            assert actual.get(key)==want.get(key)
    rewrite_manifest(dataset,lambda m:m.update(window={'window_start':10.4,'window_end':10.81}))
    run=load_run(dataset)
    selected=list(registered_replay(run,configuration=settings,scored=True))
    assert len(selected)==3
    if not unavailable_history:
        assert selected[0]['prediction']['forecast'].online.tolist()==[[0.]]
        assert selected[0]['prediction']['forecast'].online.tolist()!=expected[2]['forecast']['online']
    # Recreate the existing export mapping, then delete the original artifacts.
    source=tmp_path/'original-run'
    frozen=snapshot_models(settings,source/'inputs/residual_models',run_id=run.metadata['run_id'])
    paths={}
    for original in source.rglob('*'):
        if not original.is_file():continue
        relative=str(original.relative_to(source));target=dataset/'artifacts'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,target)
        paths[relative]={'path':str(target.relative_to(dataset))}
    (dataset/'artifacts/config.json').write_text(json.dumps({'system':{'control_parameters':{
        'residual_learning_configuration':json.dumps(frozen),'validation_rate':20.}}}))
    rewrite_manifest(dataset,lambda m:m.update(source_run=str(source),artifacts=paths))
    shutil.rmtree(source);shutil.rmtree(tmp_path/'models')
    relocated=list(registered_replay(load_run(dataset)))
    assert len(relocated)==6
    assert [shadow_record(e).get('forecast') for e in relocated]==[e.get('forecast') for e in expected]
    from adaptive_tracking_fixtures.shadow_example import verify
    verification=verify(dataset)
    assert verification['exact_full_trace_parity'] is (not unavailable_history)


def test_registered_full_replay_honors_only_explicit_recorded_reset(dataset,tmp_path):
    cs=contexts((10.,10.2,10.4,10.6))
    run=exported(dataset,cs)
    table=build_causal_tracking_dataset(run,features=['position_x_error_m'],components=['position_x_error_m'],
        horizon_s=.19,match_tolerance_s=.02,pending_ttl_s=10.,max_pending=16,scored=False)
    model=register_model(tmp_path/'models',identifier='online',version='1',role='online',
        spec=spec_from_dataset(table),implementation='mean_residual_fixture',files={},parameters={},
        provenance={'kind':'online_initialization'})
    settings=dict(enabled=True,shadow=True,offline=None,online=model,
        match_tolerance_s=.02,pending_ttl_s=10.,max_pending=16)
    cs[1].update(available=False,reason='clock reset',learning_reset_after=True)
    for i,c in enumerate(cs[2:],1):c.update(clock_session='new-clock',context_sequence=i)
    events=list(registered_replay(exported(dataset,cs),configuration=settings))
    assert events[1]['prediction']['forecast'] is None
    assert events[2]['prediction']['forecast'].ticket==1
    assert events[2]['prediction']['forecast'].online.tolist()==[[0.]]
    cs[1].pop('learning_reset_after')
    rejected=list(registered_replay(exported(dataset,cs),configuration=settings))
    assert rejected[2]['prediction']['forecast'] is None
    assert 'Run reset' in rejected[2]['prediction']['reason']


def test_preparation_preserves_before_and_after_safety_barrier_semantics(dataset):
    cs=contexts((10.,10.2,10.4,10.6))
    cs[1]['learning_barrier_after']='final safety rejected the computed command'
    table=build_causal_tracking_dataset(exported(dataset,cs),features=['position_x_error_m'],
        components=['position_x_error_m'],horizon_s=.19,match_tolerance_s=.02,
        pending_ttl_s=10.,max_pending=16,scored=False)
    # Current observation supervised ticket 1 before rejection; ticket 2 was then cancelled.
    assert table.label_available.tolist()==[True,False,True,False]
    assert table.label_reason.iloc[1]=='compatibility/continuity barrier'
    assert table.continuity_segment.iloc[0]==table.continuity_segment.iloc[1]
    assert table.continuity_segment.iloc[2]>table.continuity_segment.iloc[1]
