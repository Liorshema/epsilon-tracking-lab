"""Describe optional physical observations at the existing pre-safety boundary.

No state estimator, kinematics, temporal join, command execution or learning lives
here. Tracking twist is the actual ModelData value computed for the controller.
"""
import hashlib
import json

import numpy as np


def physical_features(*, model, robot_state, transform_world_base, joint_positions,
                      model_data, joint_names, reference_state, reference_layout,
                      task_metadata, robot_identity, previous_commands=None):
    """Return named scalars and owner descriptors; unavailable values stay absent."""
    features, units, definitions, unsupported = {}, {}, {}, {}
    frame = robot_state.frame_id

    def scalar(name, value, unit, meaning, *, point='tracking_origin',
               source='robot_state_time', coordinate_frame=None, compatibility='', **metadata):
        valid = value is not None and bool(np.isfinite(value))
        missing_reason = metadata.pop('reason', 'required owner value unavailable')
        definitions[name] = {'unit': unit, 'shape': [], 'meaning': meaning,
            'frame': coordinate_frame or frame, 'reference_point': point,
            'source_epoch': source, 'reference_epoch': 'robot_state_time',
            'inference_availability': 'after baseline, before final safety',
            'source_state':'consumed_robot_estimate',
            'validity_conditions':'finite owner value and compatible declared sources/frames',
            'owner_contract': 'ModelData geometric twist [linear, angular]; consumed RobotState',
            'compatibility': compatibility, 'available': valid,
            'reason': None if valid else missing_reason,
            **metadata}
        units[name] = unit
        if valid:
            features[name] = float(value)

    def vector(prefix, value, unit, suffix, meaning, **kwargs):
        for i, axis in enumerate('xyz'):
            scalar(f'{prefix}_{axis}_{suffix}', None if value is None else value[i],
                   unit, meaning + f' ({axis} component)', **kwargs)

    twist = np.asarray(model_data.end_effector_twist_world)
    if twist.shape != (6,) or not np.isfinite(twist).all():
        raise ValueError('actual controlled-frame twist unavailable/nonfinite')
    base_dim = model.base.velocity_dimension
    rotation = transform_world_base[:3, :3]
    base_local = model.base.spatial_jacobian(np.zeros(3)) @ robot_state.velocity[:base_dim]
    base_twist = np.concatenate([rotation @ base_local[:3], rotation @ base_local[3:]])
    vector('base_linear_velocity', base_twist[:3], 'm/s', 'm_s',
           'estimated base-origin linear velocity', point='base_origin')
    vector('base_angular_velocity', base_twist[3:], 'rad/s', 'rad_s',
           'estimated base angular velocity', point='base_origin')
    vector('tracking_linear_velocity', twist[:3], 'm/s', 'm_s',
           'estimated tracking-origin velocity = mounted geometric Jacobian @ consumed generalized velocity')
    vector('tracking_angular_velocity', twist[3:], 'rad/s', 'rad_s',
           'estimated tracking-frame angular velocity = angular Jacobian @ consumed generalized velocity')
    scalar('tracking_speed_m_s', np.linalg.norm(twist[:3]), 'm/s',
           'norm of estimated tracking-origin linear velocity')

    # The state layout is supplied by the producer contract, never guessed from length.
    reference_ok = reference_layout == 'position_velocity' and len(reference_state) == 6
    reference_velocity = np.asarray(reference_state[3:6]) if reference_ok else None
    reason = 'explicit position_velocity producer layout with six original components required'
    common = dict(source='prediction_reference_time', reference_epoch='reference_sample_time',
        owner_contract='declared predicted position_velocity; same selection as reference position',
        compatibility=json.dumps({'layout': 'position_velocity', 'velocity': 'selected_prediction'}, sort_keys=True),
        simultaneous_physical_state=False, source_state='selected_predicted_reference', reason=reason)
    vector('reference_velocity', reference_velocity, 'm/s', 'm_s',
           'selected predicted reference velocity before optional feedforward gating; not latest target estimate',
           point='predicted_target', **common)
    relative_velocity = None if reference_velocity is None else reference_velocity - twist[:3]
    mixed = dict(common, source='relative_state_source_time', source_state='selected_prediction_and_consumed_robot_estimate')
    vector('reference_relative_velocity', relative_velocity, 'm/s', 'm_s',
           'selected predicted reference velocity minus estimated tracking-origin velocity; mixed source epochs',
           **mixed)
    scalar('reference_relative_speed_m_s', None if relative_velocity is None else np.linalg.norm(relative_velocity),
           'm/s', 'norm of lookahead-reference relative velocity', **mixed)

    # Exact selected target position is supplied separately from the desired tracking pose.
    relative = np.asarray(reference_state[:3]) - model_data.end_effector_transform_world[:3, 3]
    distance = float(np.linalg.norm(relative))
    minimum = task_metadata.get('chart', {}).get('definition', {}).get('minimum_distance_m')
    geometry_ok = (reference_velocity is not None and minimum is not None
                   and distance >= minimum and distance > 0)
    radial = tangential_speed = los = None
    if geometry_ok:
        n = relative / distance
        radial = float(n @ relative_velocity)
        tangential = relative_velocity - n * radial
        tangential_speed, los = np.linalg.norm(tangential), tangential / distance
    geometric = dict(mixed, reason=(reason if not reference_ok else
        'distance below owner minimum or task has no declared range-validity contract'),
        minimum_distance_m=minimum)
    scalar('reference_radial_velocity_m_s', radial, 'm/s',
           'n dot (selected predicted reference velocity - tracking velocity)', **geometric)
    scalar('reference_tangential_speed_m_s', tangential_speed, 'm/s',
           'norm of reference-relative velocity minus its radial component', **geometric)
    vector('reference_los_direction_rate', los, '1/s', 's_inv',
           'reference-relative tangential velocity / reference range; direction-rate proxy, not physical angular velocity',
           **geometric)

    joint_types = tuple(getattr(model.manipulator, 'joint_types', ()))
    joint_units = {'revolute': ('rad', 'rad/s'), 'continuous': ('rad', 'rad/s'),
                   'prismatic': ('m', 'm/s')}
    joints_ok = (len(joint_names) == len(joint_types) == model.manipulator.dof
                 and all(t in joint_units for t in joint_types) and robot_identity is not None)
    command_components = []
    base_components = tuple(getattr(model.base, 'velocity_components', ()))
    if len(base_components) == base_dim:
        command_components.extend((f'base:{n}', u, i) for i, (n, u) in enumerate(base_components))
    if joints_ok:
        identity = {'robot': robot_identity, 'joint_names': list(joint_names),
                    'joint_types': list(joint_types), 'base_velocity_components': base_components}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        for i, (name, kind) in enumerate(zip(joint_names, joint_types)):
            position_unit, velocity_unit = joint_units[kind]
            binding = json.dumps({'robot_sha256': signature, 'joint': name, 'type': kind}, sort_keys=True)
            for quantity, value, unit in [('position', joint_positions[i], position_unit),
                    ('velocity', robot_state.velocity[base_dim+i], velocity_unit)]:
                scalar(f'joint_{quantity}:{name}', value, unit, f'estimated named joint {quantity}',
                       point=f'joint:{name}', coordinate_frame='joint_coordinate',
                       compatibility=binding, owner_contract='description joint order + manipulator joint_types',
                       joint_name=name, joint_type=kind)
            command_components.append((f'joint:{name}', velocity_unit, base_dim+i))
    else:
        unsupported['joint'] = 'named joint order, supported model joint_types and robot identity are required'
        signature = None
    if len(command_components) == model.generalized_velocity_dimension and signature:
        for kind in ('raw', 'safe'):
            for component, unit, index in command_components:
                value = None if previous_commands is None else previous_commands[kind][index]
                scalar(f'previous_{kind}_command:{component}', value, unit,
                       f'previous successfully computed {kind} velocity command; not published/applied/accepted actuation',
                       point=component, coordinate_frame='generalized_body_and_joint_coordinates',
                       source='previous_command_time', reference_epoch='previous_command_time',
                       compatibility=json.dumps({'robot_sha256': signature, 'component': component,
                                                 'command': kind}, sort_keys=True),
                       owner_contract='previous successful ControlOutput, velocity mode only',
                       source_state='previous_successful_computed_command',
                       reason='no consecutive prior successful computed velocity command in this clock session')
    else:
        unsupported['previous_commands'] = 'complete named generalized velocity components and robot identity required'
    return features, units, definitions, unsupported
