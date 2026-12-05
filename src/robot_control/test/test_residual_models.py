"""Registered researcher models: persistence, trust and the real factory seam."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from robot_configuration.components import ComponentRegistry, schema_for
from robot_control.learning import ErrorContract, ModelSpec


def api():
    from robot_control import residual_models
    return residual_models


def spec():
    return ModelSpec(ErrorContract('cartesian', ('position_x_error_m',), ('m',),
        'owner semantics', 'odom', .2), ('position_x_error_m',), ('m',))


def registry():
    result = ComponentRegistry()
    def build(files, spec, file):
        from ml_workspace.scripts.linear_baseline import FrozenLinear
        with np.load(files[file], allow_pickle=False) as data:
            return FrozenLinear(data['weights'], data['bias'])
    result.register('linear_fixture', build, defaults={'file': 'weights.npz'},
                    schema=schema_for({'file': 'weights.npz'}), dependencies=('files', 'spec'))
    return result


def artifact(tmp_path, *, model_spec=None, role='offline', implementation='linear_fixture'):
    source = tmp_path/'weights.npz'
    np.savez(source, weights=[[2.]], bias=[.5])
    return api().register_model(tmp_path/'models', identifier='research-fixture', version='1',
        role=role, implementation=implementation, spec=model_spec or spec(),
        parameters={'file': 'weights.npz'}, files={'weights.npz': source},
        provenance={'kind': 'integration_fixture', 'note': 'not a trained research result'},
        registry=registry())


def test_registration_roundtrip_is_immutable_and_prediction_equivalent(tmp_path):
    reference = artifact(tmp_path)
    metadata, loaded = api().load_model(reference, registry=registry())
    assert metadata['spec'] == json.loads(json.dumps(asdict(spec())))
    np.testing.assert_array_equal(loaded.predict([[1.], [3.]]), [[2.5], [6.5]])
    assert metadata['provenance']['kind'] == 'integration_fixture'
    before = {p: p.read_bytes() for p in (tmp_path/'models').rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):
        artifact(tmp_path)
    assert before == {p:p.read_bytes() for p in before}
    _, other = api().load_model(reference, registry=registry())
    assert loaded is not other


@pytest.mark.parametrize('fault', ['missing', 'corrupt_file', 'corrupt_manifest', 'identity', 'version', 'hash'])
def test_bad_artifacts_fail_before_loader(tmp_path, fault):
    reference = artifact(tmp_path)
    from pathlib import Path
    path = Path(reference['path'])
    if fault == 'missing': path.unlink()
    elif fault == 'corrupt_file': (path.parent/'weights.npz').write_bytes(b'corrupt')
    elif fault == 'corrupt_manifest': path.write_text('{}')
    else: reference[fault if fault != 'identity' else 'id'] = 'invalid'
    with pytest.raises((ValueError, FileNotFoundError)):
        api().load_model(reference, registry=registry())


@pytest.mark.parametrize('name', ['../weights.npz', '/tmp/model.npz', 'nested/../../escape', 'manifest.json', 'bad\\path'])
def test_registration_rejects_unsafe_artifact_paths(tmp_path, name):
    source=tmp_path/'data'; source.write_text('data')
    with pytest.raises(ValueError, match='path|reserved'):
        api().register_model(tmp_path/'models', identifier='fixture', version='1',
            role='offline', implementation='linear_fixture', spec=spec(),
            files={name:source}, parameters={}, provenance={'kind':'integration_fixture'},
            registry=registry())


def test_symlink_and_unavailable_loader_are_explicit(tmp_path):
    reference=artifact(tmp_path)
    from pathlib import Path
    path=Path(reference['path'])
    with pytest.raises(ValueError, match='unavailable|Unknown component'):
        api().load_model(reference, registry=ComponentRegistry())
    file=path.parent/'weights.npz'; file.unlink(); file.symlink_to(tmp_path/'weights.npz')
    with pytest.raises(ValueError, match='symlink'):
        api().inspect_model(reference)


def test_manifest_metadata_is_validated_even_with_a_matching_hash(tmp_path):
    import hashlib
    reference=artifact(tmp_path)
    from pathlib import Path
    path=Path(reference['path']); metadata=json.loads(path.read_text())
    metadata['spec']['feature_units']=[]
    path.write_text(json.dumps(metadata)); reference['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='feature'):
        api().inspect_model(reference)


def test_disabled_never_inspects_artifacts_or_discovers_code():
    assert api().build_shadow({'enabled':False, 'offline':{'path':'missing'}}) is None


def test_roles_and_shared_specs_cannot_silently_diverge(tmp_path):
    reference=artifact(tmp_path)
    config=dict(enabled=True, shadow=True, offline=None, online=reference,
                match_tolerance_s=.05, pending_ttl_s=10., max_pending=8)
    with pytest.raises(ValueError, match='role'):
        api().build_shadow(config, registry=registry())
    config.update(offline=reference, online=None)
    observer=api().build_shadow(config, registry=registry(), run_id='isolated-run')
    assert observer.session.mode == 'offline'
    assert observer.session.run_id == 'isolated-run'
    config['shadow']=False
    with pytest.raises(ValueError, match='shadow'):
        api().build_shadow(config, registry=registry())


def test_unsupported_serialization_and_bad_loader_parameters_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='unavailable|Unknown component'):
        artifact(tmp_path, implementation='pickle')
    reference=artifact(tmp_path)
    metadata,_=api().load_model(reference, registry=registry())
    assert 'python' in metadata['environment'] and 'numpy' in metadata['environment']['dependencies']


def test_spec_from_dataset_keeps_order_units_and_robot_bindings():
    class Prepared:
        attrs={'contract':asdict(spec().contract), 'feature_columns':['joint_position:arm','position_x_error_m'],
               'units':{'joint_position:arm':'rad', 'position_x_error_m':'m'},
               'feature_contracts':['robot-hash','']}
    value=api().spec_from_dataset(Prepared())
    assert value.feature_names == ('joint_position:arm','position_x_error_m')
    assert value.feature_units == ('rad','m')
    assert value.feature_contracts == ('robot-hash','')


def test_snapshot_pins_artifacts_and_portable_identity(tmp_path):
    reference=artifact(tmp_path)
    settings=dict(enabled=True,shadow=True,offline=reference,online=None,
                  match_tolerance_s=.05,pending_ttl_s=10.,max_pending=8)
    frozen=api().snapshot_models(settings,tmp_path/'inputs',run_id='run-A')
    assert frozen['run_id']=='run-A' and frozen['offline']['path'] != reference['path']
    assert frozen['offline']['sha256']==reference['sha256']
    assert api().model_identity(frozen)==api().model_identity(settings)
    from pathlib import Path
    Path(reference['path']).unlink()
    api().load_model(frozen['offline'], registry=registry())


def test_boolean_manifest_schema_does_not_impersonate_version_one(tmp_path):
    import hashlib
    from pathlib import Path
    reference=artifact(tmp_path);path=Path(reference['path'])
    value=json.loads(path.read_text());value['schema_version']=True
    path.write_text(json.dumps(value));reference['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='schema'):api().inspect_model(reference)


@pytest.mark.parametrize('enabled',[False,True])
def test_invocation_timing_is_optional_wall_seconds(tmp_path,monkeypatch,enabled):
    from robot_control import learning
    reference=artifact(tmp_path)
    _,model=api().load_model(reference,registry=registry())
    session=learning.TrackingErrorSession(spec(),predictor=learning.BoundModel(model,spec()),
        enabled=True,match_tolerance_s=.05,pending_ttl_s=10.,max_pending=8,measure_timing=enabled)
    session.start_run('timing')
    ticks=iter([100.,100.25])
    def clock():
        assert enabled, 'disabled instrumentation must not sample a clock'
        return next(ticks)
    monkeypatch.setattr(learning,'perf_counter',clock)
    snapshot=spec().capture(run_id='timing',anchor_time=0.,issued_at=0.,
        values={'position_x_error_m':1.},source_times={'position_x_error_m':0.},
        available_at={'position_x_error_m':0.})
    assert session.predict(snapshot)['forecast'].offline.tolist()==[[2.5]]
    assert session.timing==({'offline_predict':.25} if enabled else {})
