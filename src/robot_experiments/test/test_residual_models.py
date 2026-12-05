"""Existing materialization/export owns frozen residual artifacts and Run identity."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from robot_control.factory.control_factory import ControlFactory
from robot_control.factory.project_components import create_project_registries
from robot_control.factory.project_configuration import configured_control
from robot_control.interfaces.control_data import RobotState, PredictedTargetTrajectory
from robot_control.learning import ModelSpec, context_contract
from robot_control.residual_models import register_model, inspect_model
from robot_experiments.configuration import load_experiment, materialize_run
from test_configuration import document, SHARE


@pytest.mark.parametrize('active',[False,True])
def test_materialized_models_are_frozen_exported_and_not_comparison_path_differences(tmp_path,active):
    spec=load_experiment(document(tmp_path,runtime={'enable_actuation':False}),SHARE)
    variant=spec['variants'][0]; plan=variant['plan']
    import yaml
    description=yaml.safe_load(plan['description_path'].read_text())
    config=configured_control(plan['control_parameters'],description,plan['strategy'])
    pipeline=ControlFactory(create_project_registries()).build(config)
    state=RobotState(configuration=np.zeros(7),velocity=np.zeros(6),timestamp=10.,frame_id='odom')
    reference=PredictedTargetTrajectory(states=np.tile([4.,0.,1.,0.,0.,0.],(2,1)),
        timestamps=np.array([10.1,10.5]),frame_id='odom')
    context=pipeline.compute(state,reference,10.,dt=.05,capture_context=True).inference_context
    contract=context_contract(context,horizon_s=.25,components=[context['task']['components'][0]])
    model_spec=ModelSpec(contract,contract.components,contract.units)
    file=tmp_path/'model.npz';np.savez(file,weights=[[.1]],bias=[0.])
    model=register_model(tmp_path/'models',identifier='fixture',version='1',role='offline',
        implementation='frozen_linear_fixture',spec=model_spec,files={'model.npz':file},
        parameters={'file':'model.npz'},provenance={'kind':'integration_fixture'})
    settings=dict(enabled=True,shadow=True,offline=model,online=None,
                  match_tolerance_s=.05,pending_ttl_s=10.,max_pending=128)
    variant['owner_overrides']={'control':{'residual_learning_configuration':json.dumps(settings),
                                         'record_inference_context':True}}
    compensation={'enabled':active}
    if active:compensation['strategy']={'type':'forecast_increment','parameters':{
        'components':[contract.components[0]],'gains':[.2],'rate_limits':[.05],'rate_units':['m/s']}}
    variant['owner_overrides']['control']['residual_compensation_configuration']=json.dumps(compensation)
    before=deepcopy(variant)
    prepared=[]
    for name in ('one','two'):
        run=tmp_path/name;run.mkdir()
        prepared.append(materialize_run(variant,42,run,SHARE,spec['runtime'],run_id=name))
    for name,value in zip(('one','two'),prepared):
        resolved=json.loads(value['plan']['control_parameters']['residual_learning_configuration'])
        assert resolved['run_id']==name
        assert Path(resolved['offline']['path']).is_relative_to(tmp_path/name/'inputs')
        assert inspect_model(resolved['offline'])['spec']['feature_names']==list(model_spec.feature_names)
        assert value['plan']['runtime']['enable_actuation'] is False
        runtime_config=configured_control(value['plan']['control_parameters'],description,value['plan']['strategy'])
        loaded=ControlFactory(create_project_registries()).build(runtime_config)
        baseline=pipeline.compute(state,reference,10.,dt=.05)
        observed=loaded.compute(state,reference,10.,dt=.05,clock_session='actual-factory',context_sequence=1)
        assert observed.shadow_report['prediction']['forecast'] is not None
        if active:
            report=observed.inference_context['compensation_report']
            assert report['status']=='applied' and report['configuration']==compensation
            np.testing.assert_array_equal(report['baseline_command'],baseline.raw_output.command)
        else:
            np.testing.assert_array_equal(observed.raw_output.command,baseline.raw_output.command)
            np.testing.assert_array_equal(observed.safe_output.command,baseline.safe_output.command)
    assert prepared[0]['scientific_conditions']==prepared[1]['scientific_conditions']
    assert variant==before
    Path(model['path']).unlink()
    for value in prepared:
        inspect_model(json.loads(value['plan']['control_parameters']['residual_learning_configuration'])['offline'])


def test_export_retains_binary_models_and_model_provenance(tmp_path):
    from test_ml_dataset import recorded
    from robot_experiments.recording.dataset import export_run
    source=tmp_path/'run'; run_id=recorded(source)
    file=source/'inputs/model.npz'; np.savez(file,weights=[[1.]],bias=[0.])
    metadata=json.loads((source/'metadata.json').read_text())
    metadata['residual_learning']={'offline':{'id':'fixture','version':'1','sha256':'recorded-hash'}}
    (source/'metadata.json').write_text(json.dumps(metadata))
    exported=export_run(source,tmp_path/'raw')
    assert exported['status']=='completed'
    target=Path(exported['path'])
    assert (target/'artifacts/inputs/model.npz').read_bytes()==file.read_bytes()
    manifest=json.loads((target/'manifest.json').read_text())
    assert manifest['source_provenance']['residual_learning']==metadata['residual_learning']
