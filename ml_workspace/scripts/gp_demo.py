"""Synthetic observed errors and a thin table adapter over the causal owner API.

These sequences are not physical Runs, sensor measurements or deployment contracts.
No Catalog, filesystem, ROS, registry or plotting side effects occur on import.
"""
import numpy as np
import pandas as pd

from robot_control.learning import (
    ErrorContract, ModelSpec, ErrorObservation, CausalErrorFeatures,
    BoundModel, TrackingErrorSession, feature_dictionary,
)
from .linear_baseline import FrozenLinear

COMPONENTS = ('radial_error_m', 'pointing_tangent_1_rad', 'pointing_tangent_2_rad')
UNITS = ('m', 'rad', 'rad')


def synthetic_contract(horizon_s=.25):
    return ErrorContract('distance_pointing', COMPONENTS, UNITS,
        'Synthetic signed observed errors only; no physical tracking or mounting evidence',
        'synthetic_tracking_frame', horizon_s,
        chart_id='synthetic fixed tangent-plane chart; not a deployed robot chart')


def synthetic_observations(seed, *, samples=200, dt=.05):
    """Independent noisy periodic trajectories, with nonlinear harmonic coupling.

    Correlation comes from smooth oscillations; independent additive measurement
    noise has std 0.004 m / 0.002 rad / 0.002 rad. No hidden truth is returned.
    """
    if type(samples) is not int or samples < 2 or not np.isfinite(dt) or dt <= 0:
        raise ValueError('At least two samples and positive finite dt required')
    rng = np.random.default_rng(seed)
    t = np.arange(samples)*dt
    phase = rng.uniform(-np.pi, np.pi, 3)
    frequency = rng.uniform(.65, 1.05)
    u = frequency*t+phase[0]
    v = .8*frequency*t+phase[1]
    w = 1.2*frequency*t+phase[2]
    values = np.column_stack([
        .22*np.sin(u)+.05*np.sin(2*u)+.025*np.sin(v)**2,
        .08*np.sin(v)+.02*np.sin(u)*np.cos(v),
        .07*np.cos(w)+.015*np.sin(u+v),
    ]) + rng.normal(size=(samples, 3))*[.004, .002, .002]
    result = pd.DataFrame(values, columns=COMPONENTS)
    result.insert(0, 'time', t)
    result.attrs = dict(kind='synthetic_observed_errors', seed=seed, dt=dt,
                        units=dict(zip(COMPONENTS, UNITS)))
    return result


def prepare_observations(observations, *, trajectory_id, contract, features,
                         match_tolerance_s=.01):
    """Flatten canonical snapshots/tickets into X/y; no feature or label equations.

    The synthetic delivery clock is explicitly 1000 + source seconds. Each
    observation is delivered before issuing that epoch's forecast. Missing initial
    history and unmatched recording tails remain explicit. Real exports should use
    build_causal_tracking_dataset instead, which also honors capture barriers.
    """
    values = observations[['time', *contract.components]].to_numpy(float)
    if (not len(values) or not np.isfinite(values).all()
            or np.any(np.diff(values[:, 0]) <= 0)):
        raise ValueError('Finite observations with strictly increasing epochs required')
    dictionary = feature_dictionary(contract, history_steps=1)
    spec = ModelSpec(contract, tuple(features), tuple(dictionary[n]['unit'] for n in features))
    projector = CausalErrorFeatures(spec); projector.start_run(trajectory_id)
    collector = FrozenLinear(np.zeros((len(features), len(contract.components))),
                             np.zeros(len(contract.components)))
    session = TrackingErrorSession(spec, predictor=BoundModel(collector, spec), enabled=True,
        match_tolerance_s=match_tolerance_s, pending_ttl_s=10., max_pending=128)
    session.start_run(trajectory_id)
    labels = ['label_'+n for n in contract.components]
    rows, tickets = [], {}
    for i, value in enumerate(values):
        t = value[0]
        obs = ErrorObservation(trajectory_id, contract, t, 1000+t, value[1:])
        for update in session.observe(obs):
            if update['status'] != 'supervised':
                continue
            row = tickets[update['forecast'].ticket]
            row.update(label_available=True, label_time=t, label_event_index=i)
            row.update(zip(labels, obs.values))
        row = dict(run_id=trajectory_id, source_time=t, event_index=i,
            label_time=np.nan, label_event_index=np.nan, features_complete=False,
            label_available=False, feature_reason=None)
        row.update({n:np.nan for n in [*features, *labels]})
        try:
            snapshot = projector.capture(obs)
        except ValueError as error:
            row['feature_reason'] = str(error)
        else:
            result = session.predict(snapshot)
            forecast = result['forecast']
            if forecast is None:
                raise ValueError(result['reason'])
            row.update(zip(features, snapshot.X[0]))
            row['features_complete'] = True
            tickets[forecast.ticket] = row
        rows.append(row)
    result = pd.DataFrame(rows)
    result['sample_complete'] = result.features_complete & result.label_available
    result.attrs = dict(kind='synthetic_causal_table', feature_columns=list(features),
        label_columns=labels, contract=vars(contract), units={n:dictionary[n]['unit'] for n in features},
        label_policy='first_forward_on_delivery', source='synthetic observations; no physical feedback')
    return result
