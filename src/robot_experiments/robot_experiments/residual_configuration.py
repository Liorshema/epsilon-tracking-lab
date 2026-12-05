"""Research artifact discovery and Author edits; control owners validate deployment."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from robot_control.configuration import load_control_parameters
from robot_control.residual_models import inspect_model, learning_configuration
from robot_control.compensation import compensation_configuration


def discover_models(roots, references=()):
    """Inspect existing immutable versions, without training or executing model code."""
    found = {str(Path(r['path']).expanduser()): deepcopy(r) for r in references if r}
    for root in roots:
        for path in sorted(Path(root).expanduser().glob('*/*/manifest.json')):
            if str(path.resolve()) in found:
                continue
            try:
                raw = path.read_bytes()
                manifest = json.loads(raw)
                reference = dict(id=manifest['id'], version=manifest['version'],
                    path=str(path.absolute()), sha256=hashlib.sha256(raw).hexdigest())
            except (OSError, ValueError, KeyError, TypeError) as error:
                found[str(path)] = dict(path=str(path), error=str(error))
            else:
                found[str(path)] = reference
    rows = []
    for reference in found.values():
        try:
            manifest = inspect_model(reference)
            rows.append(dict(reference=reference, manifest=manifest, valid=True, error=None,
                validation_scope='Manifest/data integrity only; deployment compatibility requires preflight'))
        except (OSError, ValueError, KeyError, TypeError) as error:
            rows.append(dict(reference=reference, manifest=None, valid=False, error=str(error)))
    return rows


def settings(preview):
    """Use original pinned references, never deleted temporary preflight snapshots."""
    values = preview['residual_control']
    learning = learning_configuration(values['residual_learning_configuration'])
    compensation = compensation_configuration(values['residual_compensation_configuration'])
    roles = [role for role in ('offline', 'online') if learning.get(role)]
    mode = ('hybrid' if len(roles)==2 else roles[0] if roles else 'disabled') if learning['enabled'] else 'disabled'
    return dict(mode=mode, operation='active' if compensation['enabled'] else 'shadow',
                learning=learning, compensation=compensation)


def edit_draft(catalog, specification, *, mode, operation, offline=None, online=None, strategy=None):
    """Write existing control-owner parameters; actual Author preflight remains mandatory."""
    if mode not in ('disabled', 'offline', 'online', 'hybrid') or operation not in ('shadow','active'):
        raise ValueError('Choose a supported residual learning mode and operation')
    for role, reference in (('offline', offline), ('online', online)):
        if mode in (role, 'hybrid') and reference is None:
            raise ValueError(f'{role.title()} registered artifact is required for {mode} mode')
    result = deepcopy(specification)
    ex = result['experiment']
    owners = ex.setdefault('advanced', {}).setdefault('overrides', {}).setdefault('control', {})
    defaults = load_control_parameters(group='parameters')['control_node']['ros__parameters']
    base = catalog.get(ex['base_case'], ex.get('base_revision'))['overrides'].get('control', {})
    learning = json.loads(defaults['residual_learning_configuration'])
    learning.update(json.loads(owners.get('residual_learning_configuration',
        base.get('residual_learning_configuration', defaults['residual_learning_configuration']))))
    learning.pop('run_id', None)
    learning.update(enabled=mode!='disabled', shadow=True,
        offline=deepcopy(offline) if mode in ('offline','hybrid') else None,
        online=deepcopy(online) if mode in ('online','hybrid') else None)
    compensation = dict(enabled=operation=='active')
    if operation=='active':compensation['strategy']=deepcopy(strategy)
    owners.update(residual_learning_configuration=json.dumps(learning, sort_keys=True, allow_nan=False),
                  residual_compensation_configuration=json.dumps(compensation, sort_keys=True, allow_nan=False))
    if mode!='disabled':owners['record_inference_context']=True
    return result
