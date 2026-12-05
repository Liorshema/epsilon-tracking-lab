"""Prepare an isolated compute-only fixture experiment, or audit a real export.

No training and no simulator launch. The existing Catalog/Runner remains owner.
"""
import argparse
from copy import deepcopy
from importlib import metadata
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from ml_workspace.scripts.datasets import load_run
from ml_workspace.scripts.features import build_causal_tracking_dataset
from ml_workspace.scripts.linear_baseline import FrozenLinear
from ml_workspace.scripts.tracking_prediction import registered_replay
from robot_control.learning import shadow_record
from robot_control.residual_models import register_model, spec_from_dataset, load_model


def prepare(source_run, output, *, features=None, components=None):
    from robot_experiments.catalog import ExperimentCatalog
    run=load_run(source_run)
    options=dict(features=features,components=components,horizon_s=.25,
        match_tolerance_s=.05,pending_ttl_s=10.,max_pending=128,scored=False,context_mode='context')
    table=build_causal_tracking_dataset(run,**options)
    spec=spec_from_dataset(table)
    X=table.loc[table.features_complete,list(spec.feature_names)]
    if X.empty:raise ValueError('no issued source snapshots for fixture round-trip check')
    output=Path(output).expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
    weights=.05*np.eye(len(spec.feature_names),len(spec.contract.components))
    fixture=FrozenLinear(weights,np.zeros(len(spec.contract.components)))
    file=output/'fixture.npz';np.savez(file,weights=fixture.weights,bias=fixture.bias)
    provenance={'kind':'integration_fixture','note':'fixed coefficients, not scientifically trained',
        'source_dataset':{'run_id':run.metadata['run_id'],'path':str(run.path),
            'manifest_sha256':hashlib.sha256((run.path/'manifest.json').read_bytes()).hexdigest()}}
    dependencies={'adaptive-tracking-research-fixtures':metadata.version('adaptive-tracking-research-fixtures')}
    offline=register_model(output/'models',identifier='linear-fixture',version='1',role='offline',
        spec=spec,implementation='frozen_linear_fixture',files={'model.npz':file},
        parameters={'file':'model.npz'},provenance=provenance,dependencies=dependencies)
    online=register_model(output/'models',identifier='mean-fixture',version='1',role='online',
        spec=spec,implementation='mean_residual_fixture',files={},parameters={},
        provenance={'kind':'online_initialization','note':'existing integration fixture'},dependencies=dependencies)
    _,loaded=load_model(offline)
    np.testing.assert_array_equal(fixture.predict(spec.matrix(X)),loaded.predict(spec.matrix(X)))
    original=run.configuration['experiment'].get('experiment_definition')
    if not original:raise ValueError('source export has no immutable experiment definition to reuse')
    definition=deepcopy(original['definition'])
    definition['experiment']['variants']=[v for v in definition['experiment']['variants']
                                         if v['name']==run.metadata['variant']]
    if not definition['experiment']['variants']:raise ValueError('source variant missing from immutable definition')
    definition['experiment']['runtime'].update(enable_actuation=False,gui=False)
    overrides=deepcopy(original['overrides'])
    from robot_control.configuration import load_control_parameters
    settings=json.loads(load_control_parameters(group='parameters')['control_node']['ros__parameters'][
        'residual_learning_configuration'])
    settings.update(enabled=True,offline=offline,online=online)
    overrides.setdefault('control',{}).update(record_inference_context=True,
        residual_learning_configuration=json.dumps(settings,sort_keys=True),
        residual_compensation_configuration=json.dumps({'enabled':False}))
    catalog_path=output/'catalog.yaml'
    catalog_path.write_text(yaml.safe_dump(dict(schema_version=1,generation=0,retired_ids=[],experiments={})))
    catalog=ExperimentCatalog(catalog_path)
    saved=catalog.create('EXP-SHADOW-FIXTURE','Registered residual shadow fixture',definition,overrides)
    prepared=catalog.prepare(saved['id'],saved['revision'])
    assert prepared['runtime']['enable_actuation'] is False
    result=dict(catalog=str(catalog_path),experiment=saved['id'],revision=saved['revision'],
        models=settings,source_run=run.metadata['run_id'],source_acceptance=run.metadata.get('acceptance'),
        roundtrip_predictions_exact=True,preflight='valid',actuation=False,
        feature_count=len(spec.feature_names),error_dimension=len(spec.contract.components),
        live_verification='NOT VERIFIED; user must run the existing Runner')
    (output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def prepare_compensation(source_run, output, *, features, components, gains, rate_limits, rate_units):
    """Extend the same isolated fixture Catalog; all active policy values are explicit."""
    from robot_control.compensation import ForecastIncrementCompensation
    from robot_experiments.catalog import ExperimentCatalog
    parameters=dict(components=list(components),gains=list(gains),
                    rate_limits=list(rate_limits),rate_units=list(rate_units))
    ForecastIncrementCompensation(**parameters)
    result=prepare(source_run,output,features=features,components=components)
    catalog=ExperimentCatalog(result['catalog'])
    shadow=catalog.get(result['experiment'],result['revision'])
    experiments={'shadow':dict(id=result['experiment'],revision=result['revision'])}
    for mode in ('baseline','active_offline','active_online','active_hybrid'):
        overrides=deepcopy(shadow['overrides'])
        learning=deepcopy(result['models'])
        compensation={'enabled':False}
        if mode=='baseline':learning={'enabled':False}
        else:
            if mode=='active_offline':learning['online']=None
            if mode=='active_online':learning['offline']=None
            compensation=dict(enabled=True,strategy=dict(type='forecast_increment',parameters=parameters))
        overrides['control'].update(residual_learning_configuration=json.dumps(learning,sort_keys=True),
            residual_compensation_configuration=json.dumps(compensation,sort_keys=True))
        saved=catalog.create('EXP-'+mode.upper().replace('_','-'),mode.replace('_',' ').title(),
                             shadow['definition'],overrides)
        prepared=catalog.prepare(saved['id'],saved['revision'])
        if prepared['runtime']['enable_actuation'] or any(
                v['plan']['runtime']['publish_commands'] for v in prepared['variants']):
            raise ValueError('compute-only fixture must not publish motion commands')
        experiments[mode]=dict(id=saved['id'],revision=saved['revision'])
    result.update(experiments=experiments,compensation_policy=parameters,
        command_mapping='WLS Distance + Pointing; existing final safety',
        live_verification='NOT VERIFIED; no Gazebo launched')
    (Path(output)/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def verify(source_run):
    """Compare a real exported full trace against fresh registered fixture instances."""
    run=load_run(source_run)
    records=run.records('control')
    events=list(registered_replay(run,scored=False))
    if len(events)!=len(records):raise ValueError('full-runtime event count differs from recording')
    forecasts=labels=0
    total=[];phases={}; control=[]
    for event,record in zip(events,records):
        context=json.loads(record['data'].get('inference_context_json') or '{}')
        live=context.get('shadow_report')
        if not isinstance(live,dict) or live.get('invocation_kind')!='registered_model':
            raise ValueError('actual registered-model live evidence unavailable')
        replay=shadow_record(event)
        # Wall durations intentionally differ. Numerical fixture parity is exact.
        for name in ('forecast','updates','continuity','models','run_id','clock_session',
                     'context_sequence','discarded','status','reason','expired','evicted_ticket',
                     'post_inference_barrier','model_invoked'):
            if live.get(name)!=replay.get(name):
                raise ValueError(f'live/replay mismatch at event {event["event_index"]}: {name}')
        forecasts+=int('forecast' in live)
        labels+=sum(u['status'] in ('updated','supervised') for u in live.get('updates',[]))
        if context.get('shadow_seconds') is not None:total.append(context['shadow_seconds'])
        for phase,seconds in live.get('timing_seconds',{}).items():phases.setdefault(phase,[]).append(seconds)
        if record['data'].get('computation_time') is not None:control.append(record['data']['computation_time'])
    def summary(values):
        return dict(samples=len(values),mean=float(np.mean(values)),p95=float(np.percentile(values,95)),
                    maximum=float(np.max(values))) if values else {'available':False}
    rate=run.configuration['system']['control_parameters']['validation_rate']
    return dict(run_id=run.metadata['run_id'],execution=run.metadata['execution_status'],
        acceptance=run.metadata.get('acceptance'),recorded_events=len(events),forecasts=forecasts,labels=labels,
        trace_events_match=True,exact_full_trace_parity=bool(forecasts and labels),
        verdict='PASS' if forecasts and labels else 'NOT VERIFIED',
        shadow_seconds=summary(total),
        invocation_seconds={k:summary(v) for k,v in phases.items()},control_seconds=summary(control),
        nominal_control_period_s=1./rate,observed_compute_period_exceedances=sum(t>1./rate for t in control),
        command_equivalence='numerical/factory/node regressions only; no matched live baseline pair',
        limits='no prefix/tail, hard real-time, physical trajectory or safety acceptance claim')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    prepare_parser=commands.add_parser('prepare')
    prepare_parser.add_argument('--source-run',required=True,type=Path)
    prepare_parser.add_argument('--output',required=True,type=Path)
    prepare_parser.add_argument('--features',nargs='+')
    prepare_parser.add_argument('--components',nargs='+')
    compensation_parser=commands.add_parser('prepare-compensation')
    compensation_parser.add_argument('--source-run',required=True,type=Path)
    compensation_parser.add_argument('--output',required=True,type=Path)
    compensation_parser.add_argument('--features',nargs='+',required=True)
    compensation_parser.add_argument('--components',nargs='+',required=True)
    compensation_parser.add_argument('--gains',nargs='+',type=float,required=True,help='s^-1 by selected component')
    compensation_parser.add_argument('--rate-limits',nargs='+',type=float,required=True)
    compensation_parser.add_argument('--rate-units',nargs='+',required=True,help='m/s or rad/s by selected component')
    verify_parser=commands.add_parser('verify')
    verify_parser.add_argument('--source-run',required=True,type=Path)
    args=parser.parse_args(argv)
    if args.command=='prepare':
        result=prepare(args.source_run,args.output,features=args.features,components=args.components)
    elif args.command=='prepare-compensation':
        result=prepare_compensation(args.source_run,args.output,features=args.features,
            components=args.components,gains=args.gains,rate_limits=args.rate_limits,rate_units=args.rate_units)
    else:
        result=verify(args.source_run)
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.command=='verify' and result['verdict']!='PASS':raise SystemExit(3)


if __name__=='__main__':main()
