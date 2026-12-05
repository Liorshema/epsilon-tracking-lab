"""Local immutable researcher artifacts, using trusted ComponentRegistry loaders.

Manifests are data, never Python import paths. Installed entry-point providers are
trusted executable code, like the existing owner-local component declarations.
"""
from copy import deepcopy
from dataclasses import asdict
from importlib import metadata
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from uuid import uuid4

import numpy as np

from robot_configuration.components import ComponentRegistry
from robot_control.learning import BoundModel, ContextShadow, ErrorContract, ModelSpec, TrackingErrorSession


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('stable identity/version must be a filesystem-safe name')
    return value


def _file(root, name):
    if (not isinstance(name, str) or not name or '\\' in name or
            PurePosixPath(name).is_absolute() or any(p in ('..', '.') for p in name.split('/'))):
        raise ValueError('artifact path must be relative and contained')
    path = root / name
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('artifact path must not contain a symlink')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _spec(value):
    value = deepcopy(value)
    return ModelSpec(contract=ErrorContract(**value.pop('contract')), **value)


def spec_from_dataset(dataset):
    """Retain the prepared dataset's exact ordered mathematical contract."""
    attrs = dataset.attrs
    names = attrs['feature_columns']
    return ModelSpec(ErrorContract(**attrs['contract']), tuple(names),
        tuple(attrs['units'][n] for n in names), tuple(attrs.get('feature_contracts', ())))


def implementation_registry():
    """Discover explicitly installed, trusted loader extensions; never from YAML."""
    registry = ComponentRegistry()
    for provider in sorted(metadata.entry_points(group='adaptive_tracking.residual_models'), key=lambda p:p.name):
        try:
            provider.load()(registry)
        except (ImportError, AttributeError) as error:
            raise ValueError(f'residual implementation provider unavailable: {provider.name}: {error}') from error
    return registry


def inspect_model(reference):
    """Validate pinned identity, manifest, data hashes and mathematical metadata."""
    if not isinstance(reference, dict) or set(reference) != {'id', 'version', 'path', 'sha256'}:
        raise ValueError('model reference requires id, version, path and sha256')
    _name(reference['id']); _name(reference['version'])
    if not isinstance(reference['path'], str) or not Path(reference['path']).is_absolute():
        raise ValueError('model manifest path must be absolute')
    path = _file(Path(reference['path']).parent, Path(reference['path']).name)
    if path.name != 'manifest.json' or _hash(path) != reference['sha256']:
        raise ValueError('model manifest integrity hash mismatch')
    value = json.loads(path.read_text())
    required = {'schema_version','id','version','role','implementation','spec','parameters',
                'files','provenance','environment','preprocessing'}
    if (not isinstance(value, dict) or set(value) != required or type(value['schema_version']) is not int or value['schema_version'] != 1
            or value['id'] != reference['id'] or value['version'] != reference['version']
            or value['role'] not in ('offline','online')):
        raise ValueError('invalid artifact manifest identity/version/role/schema')
    spec = _spec(value['spec']); spec.contract.check_chart()
    if not isinstance(value['parameters'], dict) or not isinstance(value['files'], dict):
        raise ValueError('artifact parameters/files must be mappings')
    if (not isinstance(value['implementation'], str) or not value['implementation'] or
            not isinstance(value['preprocessing'], str) or not value['preprocessing']):
        raise ValueError('implementation and preprocessing ownership required')
    provenance = value['provenance']
    if not isinstance(provenance, dict) or provenance.get('kind') not in (
            'trained', 'integration_fixture', 'online_initialization'):
        raise ValueError('explicit training/fixture/online provenance required')
    if provenance['kind'] == 'trained' and not provenance.get('datasets'):
        raise ValueError('trained artifacts require dataset/Run provenance')
    if not isinstance(value['environment'], dict) or set(value['environment']) != {'python','dependencies'}:
        raise ValueError('explicit model environment required')
    if not isinstance(value['environment']['dependencies'], dict):
        raise ValueError('environment dependencies must be a version mapping')
    for name, digest in value['files'].items():
        if name == 'manifest.json':raise ValueError('reserved artifact path: manifest.json')
        if _hash(_file(path.parent, name)) != digest:
            raise ValueError('artifact integrity hash mismatch: ' + name)
    return value


def load_model(reference, *, registry=None):
    """Initialize a fresh model once. No numerical prediction is used for preflight."""
    value = inspect_model(reference)
    environment = value['environment']
    if environment['python'] != f'{sys.version_info.major}.{sys.version_info.minor}':
        raise ValueError('model Python environment mismatch')
    for name, version in environment['dependencies'].items():
        try: actual = metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise ValueError(f'model dependency unavailable: {name}') from error
        if actual != version:raise ValueError(f'model dependency version mismatch: {name}: {actual} != {version}')
    registry = registry if registry is not None else implementation_registry()
    spec = _spec(value['spec'])
    try:
        roles=registry.describe(value['implementation'])['capabilities'].get('roles')
        if roles is not None and value['role'] not in roles:
            raise ValueError('implementation does not support the declared artifact role')
        model = registry.create(value['implementation'], value['parameters'], use_defaults=False,
            spec=spec, files={n:_file(Path(reference['path']).parent,n) for n in value['files']})
    except (KeyError, ImportError) as error:
        raise ValueError(f'residual implementation unavailable: {error}') from error
    BoundModel(model, spec)
    if value['role'] == 'online' and any(not callable(getattr(model,n,None)) for n in ('update','reset')):
        raise ValueError('online model must implement predict, update and reset')
    return value, model


def register_model(root, *, identifier, version, role, implementation, spec, files, parameters,
                   provenance, registry=None, dependencies=None,
                   preprocessing='researcher-owned model; accepts raw declared features and returns physical error units'):
    """Publish one immutable version; researcher serializers supply ordinary files.

    No model object is pickled. A trusted installed loader owns reconstruction.
    Registration is integration metadata, never scientific approval.
    """
    _name(identifier); _name(version)
    if not isinstance(spec, ModelSpec):raise ValueError('ModelSpec required')
    parent = Path(root).expanduser().absolute() / identifier
    if any(p.is_symlink() for p in (parent,*parent.parents)):
        raise ValueError('artifact root must not contain a symlink')
    parent.mkdir(parents=True,exist_ok=True)
    target = parent/version
    lock = parent/f'.{version}.lock'
    with lock.open('x'):
        temporary = Path(tempfile.mkdtemp(prefix='.register-',dir=parent))
        try:
            if target.exists() or target.is_symlink():raise FileExistsError(target)
            hashes = {}
            for name, source in files.items():
                if name == 'manifest.json':raise ValueError('reserved artifact path: manifest.json')
                # Validate destination syntax before creating it, using a regular source.
                source = Path(source)
                _file(source.parent,source.name)
                if (not isinstance(name,str) or not name or '\\' in name or
                        PurePosixPath(name).is_absolute() or any(p in ('..','.') for p in name.split('/'))):
                    raise ValueError('artifact path must be relative and contained')
                destination=temporary/name; destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,destination); hashes[name]=_hash(destination)
            value=dict(schema_version=1,id=identifier,version=version,role=role,
                implementation=implementation,spec=asdict(spec),files=hashes,parameters=parameters,
                provenance=provenance,preprocessing=preprocessing,
                environment={'python':f'{sys.version_info.major}.{sys.version_info.minor}',
                    'dependencies':{'numpy':np.__version__, **(dependencies or {})}})
            path=temporary/'manifest.json'; path.write_text(_json(value)+'\n')
            reference=dict(id=identifier,version=version,path=str(path),sha256=_hash(path))
            load_model(reference,registry=registry)
            temporary.rename(target)
            return reference | {'path':str(target/'manifest.json')}
        finally:
            if temporary.exists():shutil.rmtree(temporary)
            lock.unlink()


def learning_configuration(value):
    """A single control-owner JSON parameter transports the residual settings."""
    if value in (None, ''):return {'enabled':False}
    config = json.loads(value) if isinstance(value,str) else deepcopy(value)
    if not isinstance(config,dict) or type(config.get('enabled')) is not bool:
        raise ValueError('residual learning requires a boolean enabled setting')
    if not config['enabled']:return config
    required={'enabled','shadow','offline','online','match_tolerance_s','pending_ttl_s','max_pending'}
    if not required <= set(config) or set(config)-required-{'run_id'}:
        raise ValueError('invalid/missing residual learning settings')
    if config['shadow'] is not True:raise ValueError('only shadow residual learning is supported')
    return config


def build_shadow(configuration, *, registry=None, run_id=None):
    config = learning_configuration(configuration)
    if not config['enabled']:return None
    models, identities, common = {}, {}, None
    for role,key in [('offline','offline'),('online','online')]:
        reference=config[key]
        if reference is None:continue
        value, model=load_model(reference,registry=registry)
        if value['role'] != role:raise ValueError(f'residual model role mismatch: expected {role}')
        spec=_spec(value['spec'])
        if common is not None and common != spec:raise ValueError('offline/online model contract mismatch')
        common=spec; models[key]=BoundModel(model,spec)
        identities[key]={k:reference[k] for k in ('id','version','sha256')} | {
            'implementation':value['implementation'], 'provenance':value['provenance'],
            'environment':value['environment'], 'preprocessing':value['preprocessing']}
    if common is None:
        # Baseline has no learned invocation; no synthetic mathematical contract.
        return None
    session=TrackingErrorSession(common,predictor=models.get('offline'),adaptation=models.get('online'),
        enabled=True,match_tolerance_s=config['match_tolerance_s'],pending_ttl_s=config['pending_ttl_s'],
        max_pending=config['max_pending'],measure_timing=True)
    shadow=ContextShadow(session,model_provenance=identities)
    shadow.start_run(run_id or config.get('run_id') or str(uuid4()))
    return shadow


def snapshot_models(configuration, destination, *, run_id=None):
    """Freeze verified data with the existing Runner's other immutable inputs."""
    config=learning_configuration(configuration)
    if not config['enabled']:return config
    for key in ('offline','online'):
        reference=config[key]
        if reference is None:continue
        value=inspect_model(reference)
        source=Path(reference['path']).parent
        target=Path(destination)/key/reference['id']/reference['version']
        target.mkdir(parents=True,exist_ok=False)
        for name in ('manifest.json',*value['files']):
            copied=target/name; copied.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(_file(source,name),copied)
        config[key]=reference | {'path':str(target/'manifest.json')}
        inspect_model(config[key])
    if run_id is not None:config['run_id']=run_id
    return config


def model_identity(configuration):
    """Paths and per-Run identity are provenance, not scientific differences."""
    config=learning_configuration(configuration)
    config.pop('run_id',None)
    if config['enabled']:
        for key in ('offline','online'):
            if config[key] is not None:config[key].pop('path',None)
    return config
