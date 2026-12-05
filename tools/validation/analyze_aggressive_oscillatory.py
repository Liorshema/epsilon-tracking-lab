"""Independent straight-arm reachability certificate using authoritative geometry.

Static sufficient-family check only; no dynamic feasibility or collision claim.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
import yaml

from robot_bringup.factory.model_factory import create_robot_model
from robot_description.model_parameters import load_robot_model_parameters
from robot_models.whole_body.kinematics import WholeBodyKinematics

HERE = Path(__file__).resolve().parents[2] / 'results/validation'


def reachability_certificate(path, snapshot, positions):
    """Certify a straight-arm family plus free base XY placement on flat ground.

    For each target height between two valid shoulder postures, continuity gives
    a posture with matching virtual endpoint height p_C + R*f. Free horizontal
    base placement then matches target XY exactly. This is a static geometric
    certificate, not a claim about nonholonomic/rate-limited trajectory tracking.
    Samples outside this sufficient family are unresolved, not called unreachable.
    """
    description_path = path / 'reachability_description.yaml'
    description_path.write_text(yaml.safe_dump({'robot': snapshot['description']}, sort_keys=False))
    parameters = load_robot_model_parameters(description_path)
    model = create_robot_model(parameters)
    physical = list(snapshot['description']['manipulator']['joints'].values())
    axes = np.array([joint['axis'] for joint in physical])
    pitch = next(i for i, axis in enumerate(axes)
                 if np.linalg.norm(np.cross(axis, [0., 0., 1.])) > 1e-12)
    lower, upper = parameters.joint_limits.lower, parameters.joint_limits.upper
    if not (np.all(lower <= 0.) and np.all(upper >= 0.)):
        raise ValueError('Straight-arm certificate requires a valid zero posture')
    robot = snapshot.get('robot')
    if robot is None:  # Earlier captures predate inclusion of robot deployment in snapshots.
        robot = yaml.safe_load((HERE.parents[1] /
            'src/robot_simulation/config/gazebo/robot.yaml').read_text())['robot']
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler('xyz', robot['pose'][3:]).as_matrix()
    if not np.allclose(base[:3, :3], np.eye(3)):
        raise ValueError('Certificate is limited to the existing level deployment')
    base[:3, 3] = robot['pose'][:3]
    radius = snapshot['control']['tracking_radius']
    axis = np.array(snapshot['control']['tracking_forward_axis'])
    axis = axis / np.linalg.norm(axis)

    def virtual_endpoint(angle, transform=base):
        q = np.zeros(len(physical))
        q[pitch] = angle
        camera = WholeBodyKinematics.compute(model, transform, q)
        return camera[:3, 3] + radius * camera[:3, :3] @ axis

    heights = [virtual_endpoint(angle)[2] for angle in [lower[pitch], upper[pitch]]]
    inside = (positions[:, 2] >= min(heights)) & (positions[:, 2] <= max(heights))
    residuals = []
    for index in np.unique(np.r_[np.linspace(0, len(positions) - 1, 7, dtype=int),
                                 np.argmin(positions[:, 2]), np.argmax(positions[:, 2])]):
        if not inside[index]:
            continue
        target = positions[index]
        angle = brentq(lambda q: virtual_endpoint(q)[2] - target[2], lower[pitch], upper[pitch])
        placed = base.copy()
        placed[:2, 3] += target[:2] - virtual_endpoint(angle)[:2]
        residuals.append(float(np.linalg.norm(virtual_endpoint(angle, placed) - target)))
    return {'certified_samples': int(inside.sum()), 'total_samples': len(inside),
            'unresolved_samples': int((~inside).sum()),
            'observed_geometrically_unreachable_events': 0 if inside.all() else None,
            'certified_target_height_interval': sorted(heights),
            'checked_ik_max_residual': max(residuals, default=None),
            'dynamic_reachability_certified': False}
