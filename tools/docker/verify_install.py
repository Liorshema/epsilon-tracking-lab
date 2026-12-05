"""Verify installed interfaces, native plugin loading and real Catalog discovery.

This build/diagnostic check never launches an experiment or fabricates telemetry.
Run after sourcing ROS and the installed workspace.
"""

import argparse
import hashlib
import importlib.metadata
import shutil
import sys
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_share_directory
from rclpy.type_support import check_for_type_support
from robot_interfaces.msg import (
    ActuationTelemetry, ControlTelemetry, PredictedTrajectory, SafeVelocityCommand,
    StateEstimate,
)
from robot_experiments.backend import ExperimentBackend
from robot_experiments.catalog import ExperimentCatalog
from robot_experiments.runner import _git
from robot_dashboard.app import create_app
from robot_simulation.gazebo.physics_engine import physics_engine_library
from robot_simulation.gazebo.robot_builder import actuator_library


def gp_inference_probe(payload):
    """Load immutable numeric artifacts via installed trusted entry points."""
    import numpy as np
    from robot_control.learning import BoundModel, ErrorContract, ModelSpec
    from robot_control.residual_models import load_model

    result = {}
    for identifier, reference in payload['references'].items():
        manifest, model = load_model(reference)
        value = manifest['spec']
        spec = ModelSpec(ErrorContract(**value['contract']), value['feature_names'],
                         value['feature_units'])
        prediction = BoundModel(model, spec).predict(payload['X'])
        np.testing.assert_array_equal(prediction, payload['expected'][identifier])
        result[identifier] = prediction.tolist()
    return dict(python=sys.executable, predictions=result)


def verify_gp(root):
    """Self-test fixtures are temporary, not physical-robot compatibility evidence."""
    import numpy as np
    import adaptive_tracking_gp as gp
    from robot_control.learning import ErrorContract, ModelSpec
    from robot_control.residual_models import implementation_registry, register_model

    registry = implementation_registry()  # Do not manually register a provider.
    X = np.linspace(-1., 1., 12)[:, None]
    Y = np.column_stack([np.sin(X[:, 0]), X[:, 0]**2, -.3 * X[:, 0]])
    scalar = gp.GaussianProcess.fit(X, Y[:, :1])
    vector = gp.IndependentGaussianProcess.fit(X, Y)
    payload = dict(X=X.tolist(), references={}, expected={})
    components = ('radial_error_m', 'pointing_tangent_1_rad', 'pointing_tangent_2_rad')
    for identifier, model, count in [(gp.IMPLEMENTATION, scalar, 1),
                                    (gp.INDEPENDENT_IMPLEMENTATION, vector, 3)]:
        registry.describe(identifier)
        path = root / (identifier + '.npz')
        model.save(path)
        contract = ErrorContract('distance_pointing', components[:count],
            ('m', 'rad', 'rad')[:count], 'synthetic deployment self-test only',
            'odom', .25, chart_id='synthetic self-test chart, not a physical context')
        spec = ModelSpec(contract, ('radial_error_m',), ('m',))
        payload['references'][identifier] = register_model(root / 'models',
            identifier=identifier, version='self-test', role='offline',
            implementation=identifier, spec=spec, files={'model.npz': path},
            parameters={'file': 'model.npz'}, provenance={'kind': 'integration_fixture'},
            dependencies={'adaptive-tracking-gp': importlib.metadata.version('adaptive-tracking-gp')})
        payload['expected'][identifier] = model.predict(X).tolist()
    invalid = ModelSpec(ErrorContract('distance_pointing', ('radial_error_m',),
        ('m/s',), 'intentionally incompatible self-test', 'odom', .25),
        ('radial_error_m',), ('m',))
    try:
        registry.create(gp.IMPLEMENTATION, {'file': 'model.npz'}, use_defaults=False,
            spec=invalid, files={'model.npz': root / (gp.IMPLEMENTATION + '.npz')})
    except ValueError:
        pass
    else:
        raise RuntimeError('GP loader accepted incompatible output units')
    parent = gp_inference_probe(payload)
    # Run the actual ROS CLI in the same interpreter as Runner preflight. This
    # launch description starts no nodes and never launches a simulator.
    cli = shutil.which('ros2')
    if cli is None:
        raise RuntimeError('ROS CLI unavailable')
    request = root / 'probe.json'
    response = root / 'child.json'
    request.write_text(json.dumps(payload))
    launch = root / 'gp_probe.launch.py'
    launch.write_text(
        'import json, runpy\nfrom pathlib import Path\nfrom launch import LaunchDescription\n'
        'def generate_launch_description():\n'
        f'    probe = runpy.run_path({str(Path(__file__).resolve())!r})["gp_inference_probe"]\n'
        f'    payload = json.loads(Path({str(request)!r}).read_text())\n'
        f'    Path({str(response)!r}).write_text(json.dumps(probe(payload)))\n'
        '    return LaunchDescription()\n')
    child = subprocess.run([sys.executable, cli, 'launch', str(launch)],
        text=True, capture_output=True, timeout=60)
    if child.returncode:
        raise RuntimeError('ROS CLI GP probe failed: ' + child.stdout + child.stderr)
    actual = json.loads(response.read_text())
    if actual != parent:
        raise RuntimeError('Launch child inference/interpreter differs from parent')
    return dict(implementations=list(payload['references']), **parent, child=actual,
        compatibility_rejection_verified=True,
        scope='temporary synthetic artifact roundtrip; no physical compatibility claimed')


def production_dependencies():
    """Fail rather than silently ship an optional notebook/test provider stack."""
    forbidden = []
    for distribution in ('jupyterlab', 'notebook', 'pandas', 'matplotlib',
                         'adaptive-tracking-research-fixtures'):
        try:
            forbidden.append((distribution, importlib.metadata.version(distribution)))
        except importlib.metadata.PackageNotFoundError:
            pass
    providers = importlib.metadata.entry_points(group='adaptive_tracking.residual_models')
    if forbidden or {p.dist.metadata['Name'] for p in providers} != {'adaptive-tracking-gp'}:
        raise RuntimeError(f'Unexpected research runtime: {forbidden}, providers={providers}')
    return dict(gp=importlib.metadata.version('adaptive-tracking-gp'),
                forbidden_distributions_present=forbidden)


def verify(*, production=False):
    """Fail on missing libraries/symbols, registration, interfaces or configuration."""
    import xml.etree.ElementTree as ET

    packages = {}
    source = Path(__file__).resolve().parents[2] / 'src'
    for manifest in sorted(source.glob('*/package.xml')):
        name = ET.parse(manifest).getroot().findtext('name')
        packages[name] = get_package_share_directory(name)
    if not packages:
        raise RuntimeError('No source package manifests found')
    for message in [ActuationTelemetry, ControlTelemetry, PredictedTrajectory,
                    SafeVelocityCommand, StateEstimate]:
        check_for_type_support(message)
    libraries = {}
    for name, library, registration in [
        ('actuator', actuator_library(), 'robot_simulation::ArmActuator'),
        ('physics', physics_engine_library('dartsim_recovery'),
         'gz::physics::robot_simulation_dartsim::Plugin'),
    ]:
        linked = subprocess.run(['ldd', library], check=True, text=True,
                                capture_output=True, timeout=30)
        if 'not found' in linked.stdout + linked.stderr:
            raise RuntimeError(f'{name}: unresolved dependency: {linked.stdout}')
        loaded = subprocess.run(['gz', 'plugin', '--info', '--plugin', library],
                                check=True, text=True, capture_output=True, timeout=30)
        if registration not in loaded.stdout:
            raise RuntimeError(f'{name}: registration missing: {loaded.stdout}')
        libraries[name] = {'path': library, 'registration': registration,
                           'sha256': hashlib.sha256(Path(library).read_bytes()).hexdigest(),
                           'ldd': linked.stdout, 'plugin_info': loaded.stdout}
    with TemporaryDirectory(prefix='testbed-install-check-') as temporary:
        root = Path(temporary)
        catalog = ExperimentCatalog(root / 'catalog.yaml')
        backend = ExperimentBackend(root, catalog=catalog)
        backend.initialize()
        if (len(backend.list_sessions()) != 1 or len(backend.list_experiments()) != 1
                or backend.list_runs() or backend.list_residual_models()):
            raise RuntimeError('Fresh initialization must create only one sample Session/Experiment')
        draft = backend.new_draft('EXP-VERIFY', 'Deployment self-test', 'EXP-SAMPLE')
        preview = backend.preview_experiment(draft)
        if not backend.validate_experiment(draft)['valid']:
            raise RuntimeError('Sample validation failed')
        gp = verify_gp(root)
        if production:
            dependencies = production_dependencies()
        else:
            dependencies = {'production_absence_check': 'not requested'}
        components = {role: [m['id'] for m in backend.list_component_options(role)]
                      for role in ['predictor', 'adaptation', 'fusion', 'controller',
                                   'robot_estimator', 'target_estimator', 'target_dynamics']}
        nominal = catalog.prepare('EXP-SAMPLE')
        client = create_app(backend).server.test_client()
        dashboard_status = client.get('/_dash-layout').status_code
        for resource in (Path(packages['robot_simulation']) / 'models').rglob('*.sdf'):
            ET.parse(resource)
        interpreters = {}
        for package, share in packages.items():
            for script in (Path(share).parents[1] / 'lib' / package).glob('*'):
                if script.is_file() and script.read_bytes().startswith(b'#!'):
                    shebang = script.read_text().splitlines()[0][2:]
                    if shebang != sys.executable:
                        raise RuntimeError(f'Installed node interpreter mismatch: {script}: {shebang} != {sys.executable}')
                    interpreters[str(script)] = shebang
        if not interpreters:
            raise RuntimeError('No installed Python entrypoints found')
        if dashboard_status != 200:
            raise RuntimeError(f'Dashboard layout failed: HTTP {dashboard_status}')
        return {'packages': packages, 'interfaces_checked': 5, 'libraries': libraries,
                'components': components, 'experiments': backend.list_experiments(),
                'dashboard_layout_status': dashboard_status,
                'nominal_variants': [v['name'] for v in nominal['variants']], 'git': _git(),
                'gp': gp, 'dependencies': dependencies, 'interpreters': interpreters,
                'sessions': backend.list_sessions(),
                'sample_preview_components': preview['components']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', action='store_true')
    print(json.dumps(verify(production=parser.parse_args().production), indent=2))
