"""Model-independent error-increment policy; command mapping stays with WLS."""
from copy import deepcopy
import json
from typing import Protocol

import numpy as np

from robot_configuration.components import validate_schema
from robot_control.learning import context_contract


POLICY_SCHEMA = {
    'type':'object', 'additionalProperties':False,
    'required':['components','gains','rate_limits','rate_units'],
    'properties':{
        'components':{'type':'array','items':{'type':'string'}},
        'gains':{'type':'array','unit':'s^-1',
                 'items':{'type':'number','minimum':0.}},
        'rate_limits':{'type':'array','unit':'declared by rate_units',
                       'items':{'type':'number','exclusiveMinimum':0.}},
        'rate_units':{'type':'array','items':{'type':'string','enum':['m/s','rad/s']}},
    },
}


class CompensationStrategy(Protocol):
    """A policy returns named, bounded task rates, never actuator commands."""

    def validate_contract(self, contract):
        """Reject static component/unit mismatches before deployment."""

    def evaluate(self, context, forecast, now):
        """Return serializable policy evidence and the full owner-task rate vector."""


def compensation_configuration(value):
    """One owner parameter; disabled requires no strategy or model loading."""
    if value in (None, ''):
        return {'enabled':False}
    config = json.loads(value) if isinstance(value,str) else deepcopy(value)
    if not isinstance(config,dict) or type(config.get('enabled')) is not bool:
        raise ValueError('residual compensation requires boolean enabled')
    allowed = {'enabled','strategy'}
    if set(config)-allowed:
        raise ValueError('unknown residual compensation configuration')
    if config['enabled']:
        strategy = config.get('strategy')
        if (not isinstance(strategy,dict) or set(strategy)!={'type','parameters'}
                or not isinstance(strategy['type'],str) or not isinstance(strategy['parameters'],dict)):
            raise ValueError('enabled compensation requires explicit strategy type and parameters')
    elif 'strategy' in config:
        raise ValueError('disabled compensation must not select an active strategy')
    return config


class ForecastIncrementCompensation:
    """delta_rate = clip(-gain * (future_error - current_error), +/- limit)."""

    def __init__(self, components, gains, rate_limits, rate_units):
        parameters = validate_schema(dict(components=components,gains=gains,
            rate_limits=rate_limits,rate_units=rate_units), POLICY_SCHEMA)
        self.components = tuple(parameters['components'])
        if (not self.components or len(set(self.components))!=len(self.components)
                or any(not n for n in self.components)
                or any(len(parameters[n])!=len(self.components) for n in ('gains','rate_limits','rate_units'))):
            raise ValueError('unique named components and equal parameter dimensions required')
        self.gains = np.array(parameters['gains'],dtype=float)
        self.limits = np.array(parameters['rate_limits'],dtype=float)
        self.rate_units = tuple(parameters['rate_units'])

    def validate_contract(self, contract):
        units = dict(zip(contract.components,contract.units))
        if any(n not in units for n in self.components):
            raise ValueError('compensation components must be forecast error components')
        if tuple(units[n]+'/s' for n in self.components)!=self.rate_units:
            raise ValueError('compensation rate units disagree with model error units')

    def evaluate(self, context, forecast, now):
        spec = forecast.features.spec
        contract = spec.contract
        self.validate_contract(contract)
        if context_contract(context,horizon_s=contract.horizon_s,components=contract.components)!=contract:
            raise ValueError('compensation task/frame/chart contract mismatch')
        if any(u=='rad' for u in contract.units) and not context['task']['chart']['valid']:
            raise ValueError('compensation angular chart is invalid')
        anchor = context['inference_time']
        if (not np.isfinite(now) or forecast.features.anchor_time!=anchor
                or now<anchor or now>=forecast.target_time
                or forecast.target_time!=anchor+contract.horizon_s):
            raise ValueError('compensation forecast is stale or belongs to a different event')
        current = np.array([context['features'][n] for n in self.components],dtype=float)
        future = np.asarray(forecast.fused,dtype=float)
        if future.shape!=(1,len(contract.components)) or not np.isfinite(future).all() or not np.isfinite(current).all():
            raise ValueError('invalid compensation error values or dimensions')
        selected = future[0,[contract.components.index(n) for n in self.components]]
        with np.errstate(over='raise',invalid='raise'):
            increment = selected-current
            requested = -self.gains*increment
        bounded = np.clip(requested,-self.limits,self.limits)
        names = context['task']['components']
        full_requested = np.zeros(len(names)); full_bounded = full_requested.copy()
        for i,name in enumerate(self.components):
            full_requested[names.index(name)] = requested[i]
            full_bounded[names.index(name)] = bounded[i]
        return dict(components=list(self.components), current_error=current.tolist(),
            future_error=selected.tolist(), error_increment=increment.tolist(),
            requested_task_rate=full_requested.tolist(),bounded_task_rate=full_bounded.tolist(),
            rate_units=[u+'/s' for u in context['task']['units']],forecast_ticket=forecast.ticket,
            forecast_anchor=anchor, forecast_target=forecast.target_time, used_at=float(now))


def register_compensations(registry):
    """Reuse the shared trusted registry and schema validation machinery."""
    # Empty metadata defaults cannot instantiate a policy: the constructor
    # requires a nonempty, dimensionally consistent explicit selection.
    registry.register('forecast_increment',ForecastIncrementCompensation,
        defaults={n:[] for n in POLICY_SCHEMA['required']},schema=POLICY_SCHEMA,
        description='Bounded future observed-error increment; gains in s^-1',
        capabilities={'task_rate_correction':True,'command_mapping':'existing WLS solver'})
