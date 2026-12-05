"""ROS-independent observed-error forecasts; no command compensation or model loading.

Model predict: (N,F) -> (N,D). Adaptation update: (N,F),(N,D).
Simulation source epochs and monotonic delivery epochs are separate clock domains.
"""
from dataclasses import dataclass
import json
import math
from time import perf_counter

import numpy as np


def _positive(value, name):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _frozen(values, shape=None):
    a = np.asarray(values, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f'invalid/nonfinite shape: expected {shape}, got {a.shape}')
    # Immutable bytes backing, not merely an owned array with a reversible flag.
    return np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape)


@dataclass(frozen=True)
class ErrorContract:
    task_id: str
    components: tuple
    units: tuple
    semantics: str
    frame_id: str
    horizon_s: float
    chart_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'components', tuple(self.components))
        object.__setattr__(self, 'units', tuple(self.units))
        if (not self.task_id or not self.frame_id or not self.semantics
                or not self.components or len(set(self.components)) != len(self.components)
                or len(self.components) != len(self.units)
                or any(not isinstance(x,str) or not x for x in (*self.components,*self.units))):
            raise ValueError('explicit task/components/units/convention/frame required')
        _positive(self.horizon_s, 'horizon_s')
        if self.chart_id is not None and (not isinstance(self.chart_id,str) or not self.chart_id):
            raise ValueError('chart_id must be explicit or None (unknown)')

    def check_chart(self):
        if 'rad' in self.units and self.chart_id is None:
            raise ValueError('angular chart identity unavailable; cannot certify compatible errors')


@dataclass(frozen=True)
class ModelSpec:
    contract: ErrorContract
    feature_names: tuple
    feature_units: tuple
    feature_contracts: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'feature_names', tuple(self.feature_names))
        object.__setattr__(self, 'feature_units', tuple(self.feature_units))
        object.__setattr__(self, 'feature_contracts', tuple(self.feature_contracts))
        if self.feature_contracts and (len(self.feature_contracts) != len(self.feature_names)
                or any(not isinstance(x, str) for x in self.feature_contracts)):
            raise ValueError('feature compatibility declarations must follow feature order')
        forbidden = {'run_id','experiment_id','scenario_id','seed','source_time','elapsed_time',
                     'target_dynamics','target_parameters','ground_truth','future_error'}
        if (not self.feature_names or len(set(self.feature_names)) != len(self.feature_names)
                or len(self.feature_names) != len(self.feature_units)
                or any(not isinstance(x,str) or not x for x in (*self.feature_names,*self.feature_units))
                or any(n in forbidden or n.startswith(('label_','truth_')) for n in self.feature_names)):
            raise ValueError('unique predictive feature names/units required; metadata/labels forbidden')

    def matrix(self, X):
        if hasattr(X, "columns") and hasattr(X, "loc"):
            if len(X.columns) != len(set(X.columns)) or set(X.columns) != set(self.feature_names):
                raise ValueError('feature names must match the declared selection')
            X = X.loc[:,list(self.feature_names)].to_numpy()
        a = np.asarray(X,dtype=float)
        if a.ndim != 2 or a.shape[1] != len(self.feature_names) or not len(a) or not np.isfinite(a).all():
            raise ValueError('feature shape must be finite (N,F) in declared order')
        return np.array(a,copy=True)

    def capture(self, *, run_id, anchor_time, issued_at, values, source_times, available_at):
        if any(set(mapping) != set(self.feature_names) for mapping in (values,source_times,available_at)):
            raise ValueError('feature names do not match snapshot specification')
        return FeatureSnapshot(self,run_id,anchor_time,issued_at,
            [[values[n] for n in self.feature_names]],
            tuple(source_times[n] for n in self.feature_names),
            tuple(available_at[n] for n in self.feature_names))


@dataclass(frozen=True)
class FeatureSnapshot:
    spec: ModelSpec
    run_id: str
    anchor_time: float
    issued_at: float
    X: np.ndarray
    source_times: tuple
    available_at: tuple

    def __post_init__(self):
        if not self.run_id or not all(math.isfinite(t) for t in [self.anchor_time,self.issued_at]):
            raise ValueError('Run and finite anchor/delivery times required')
        count = len(self.spec.feature_names)
        if (len(self.source_times) != count or len(self.available_at) != count
                or any(not math.isfinite(t) or t > self.anchor_time for t in self.source_times)
                or any(not math.isfinite(t) or t > self.issued_at for t in self.available_at)):
            raise ValueError('future/unavailable features or incompatible timestamp shape')
        object.__setattr__(self,'X',_frozen(self.X,(1,count)))
        object.__setattr__(self,'source_times',tuple(self.source_times))
        object.__setattr__(self,'available_at',tuple(self.available_at))


@dataclass(frozen=True)
class ErrorObservation:
    run_id: str
    contract: ErrorContract
    source_time: float
    delivered_at: float
    values: np.ndarray

    def __post_init__(self):
        if not self.run_id or not all(math.isfinite(t) for t in [self.source_time,self.delivered_at]):
            raise ValueError('Run and finite source/delivery times required')
        object.__setattr__(self,'values',_frozen(self.values,(len(self.contract.components),)))


@dataclass(frozen=True)
class BoundModel:
    """Metadata binding; custom models implement predict(X), no inheritance needed."""
    model: object
    spec: ModelSpec

    def __post_init__(self):
        if not callable(getattr(self.model,'predict',None)):
            raise ValueError('model must implement predict(X)')

    def predict(self, X):
        features = self.spec.matrix(X)
        with np.errstate(over='raise',invalid='raise'):
            output = self.model.predict(features)
        return _frozen(output,(len(features),len(self.spec.contract.components)))


@dataclass(frozen=True)
class Forecast:
    ticket: int
    features: FeatureSnapshot
    target_time: float
    offline: np.ndarray
    online: np.ndarray
    fused: np.ndarray

    @property
    def X(self): return self.features.X

    def __post_init__(self):
        if not math.isfinite(self.target_time) or self.target_time <= self.features.anchor_time:
            raise ValueError('forecast target epoch must be finite and strictly future')
        shape = (1,len(self.features.spec.contract.components))
        for name in ('offline','online','fused'):
            object.__setattr__(self,name,_frozen(getattr(self,name),shape))


class TrackingErrorSession:
    """Bounded single-Run prediction/supervision lifecycle; disabled by default.

    No wall-clock reads, background threads or subscriptions. The integration owner
    supplies a nondecreasing monotonic delivery clock. Source epochs may reorder.
    """
    def __init__(self,spec,*,predictor=None,adaptation=None,enabled=False,
                 match_tolerance_s,pending_ttl_s,max_pending,measure_timing=False):
        for value,name in [(match_tolerance_s,'match_tolerance_s'),(pending_ttl_s,'pending_ttl_s')]:
            _positive(value,name)
        if type(enabled) is not bool or type(max_pending) is not int or max_pending < 1:
            raise ValueError('boolean enable and positive integer max_pending required')
        if predictor is not None and adaptation is not None and predictor.model is adaptation.model:
            raise ValueError('same model instance cannot occupy offline and online lifecycle roles')
        for model in (predictor,adaptation):
            if model is not None and model.spec != spec:
                raise ValueError('model contract/features/units/horizon mismatch')
        if adaptation is not None and any(not callable(getattr(adaptation.model,n,None)) for n in ('update','reset')):
            raise ValueError('online adaptation must implement update(X,y) and reset()')
        self.spec,self.predictor,self.adaptation = spec,predictor,adaptation
        if type(measure_timing) is not bool:raise ValueError('measure_timing must be boolean')
        self.measure_timing,self.timing = measure_timing,{}
        self.enabled,self.tolerance,self.ttl,self.capacity = enabled,match_tolerance_s,pending_ttl_s,max_pending
        self.run_id = None
        self._pending = []
        self.faulted = False
        self._clock = self._latest_source = self._last_anchor = -math.inf
        self.stats = dict(issued=0,updated=0,supervised=0,rejected=0,expired=0,evicted=0)

    @property
    def mode(self):
        return ('hybrid' if self.predictor else 'online') if self.adaptation else (
            'offline' if self.predictor else 'baseline')

    @property
    def pending(self): return tuple(self._pending)

    def start_run(self,run_id):
        if not isinstance(run_id,str) or not run_id:
            raise ValueError('nonempty independent Run ID required')
        discarded = len(self._pending)
        self.run_id,self._pending,self.faulted = run_id,[],False
        self._clock = self._latest_source = self._last_anchor = -math.inf
        self.stats = dict(issued=0,updated=0,supervised=0,rejected=0,expired=0,evicted=0)
        self.timing.clear()
        if self.enabled and self.adaptation:
            try: self._invoke('reset',self.adaptation.model.reset)
            except Exception as error:
                self.faulted = True
                return {'status':'failed','reason':f'online reset failed: {error}','discarded':discarded}
        return {'status':'started','discarded':discarded}

    def _invoke(self,phase,function,*args):
        if not self.measure_timing:return function(*args)
        started=perf_counter()
        try:return function(*args)
        finally:self.timing[phase]=self.timing.get(phase,0.)+perf_counter()-started

    def _at(self,now):
        if not math.isfinite(now) or now < self._clock:
            raise ValueError('delivery clock regressed or nonfinite; explicit Run reset required')
        self._clock = now

    def advance(self,delivered_at):
        self._at(delivered_at)
        expired = [p for p in self._pending if delivered_at-p.features.issued_at >= self.ttl]
        self._pending = [p for p in self._pending if delivered_at-p.features.issued_at < self.ttl]
        self.stats['expired'] += len(expired)
        return [{'status':'expired','reason':'monotonic pending TTL','forecast':p} for p in expired]

    def predict(self,snapshot):
        base = {'status':'disabled','forecast':None,'reason':None,'mode':self.mode,'evicted':None}
        if not self.enabled:return base
        if self.faulted:return base | {'status':'failed','reason':'model quarantined; reset required'}
        if self.mode == 'baseline':return base | {'status':'baseline'}
        try:
            if self.run_id is None or snapshot.run_id != self.run_id or snapshot.spec != self.spec:
                raise ValueError('Run or model/feature contract mismatch')
            self.spec.contract.check_chart()
            if snapshot.anchor_time < self._latest_source or snapshot.anchor_time <= self._last_anchor:
                raise ValueError('out-of-order/duplicate anchor cannot issue a retrospective forecast')
            self._at(snapshot.issued_at)
        except Exception as error:
            self.stats['rejected'] += 1
            return base | {'status':'failed','reason':str(error)}
        expired = self.advance(snapshot.issued_at)
        try:
            zero = np.zeros((1,len(self.spec.contract.components)))
            offline = self._invoke('offline_predict',self.predictor.predict,snapshot.X) if self.predictor else zero
            online = self._invoke('online_predict',self.adaptation.predict,snapshot.X) if self.adaptation else zero
            with np.errstate(over='raise',invalid='raise'):
                fused = offline+online
            forecast = Forecast(self.stats['issued']+1,snapshot,snapshot.anchor_time+self.spec.contract.horizon_s,
                                offline,online,fused)
        except Exception as error:
            self.faulted = True
            discarded = len(self._pending)
            self._pending.clear()
            return base | {'status':'failed','reason':f'model prediction failed: {error}',
                           'discarded':discarded,'expired':expired}
        evicted = self._pending.pop(0) if len(self._pending) >= self.capacity else None
        self.stats['evicted'] += int(evicted is not None)
        self._pending.append(forecast)
        self._last_anchor = snapshot.anchor_time
        self.stats['issued'] += 1
        return base | {'status':'predicted','forecast':forecast,'evicted':evicted,'expired':expired}

    def observe(self,observation):
        if not self.enabled:return []
        try:
            if self.run_id is None or observation.run_id != self.run_id or observation.contract != self.spec.contract:
                raise ValueError('observation Run/task/frame/chart/unit/horizon contract mismatch')
            self.spec.contract.check_chart()
            self._at(observation.delivered_at)
        except Exception as error:
            self.stats['rejected'] += 1
            return [{'status':'rejected','reason':str(error)}]
        results = self.advance(observation.delivered_at)
        if self.faulted:return results + [{'status':'failed','reason':'model quarantined; reset required'}]
        self._latest_source = max(self._latest_source,observation.source_time)
        for forecast in tuple(self._pending):
            delta = observation.source_time-forecast.target_time
            if (delta < -1e-12 or delta > self.tolerance+1e-12
                    or observation.source_time <= forecast.features.anchor_time
                    or observation.delivered_at <= forecast.features.issued_at):
                continue
            self._pending = [p for p in self._pending if p.ticket != forecast.ticket]
            result = {'status':'supervised','reason':None,'forecast':forecast,
                      'observation':observation,'residual':None}
            try:
                with np.errstate(over='raise',invalid='raise'):
                    residual = _frozen(observation.values[None,:]-forecast.offline)
                result['residual'] = residual
                if self.adaptation:
                    # Copies isolate historical snapshots from custom model side effects.
                    self._invoke('online_update',self.adaptation.model.update,
                        np.array(forecast.X,copy=True),np.array(residual,copy=True))
                    result['status'] = 'updated'
                    self.stats['updated'] += 1
                self.stats['supervised'] += 1
            except Exception as error:
                self.faulted = True
                result.update(status='failed',reason=f'online update failed: {error}',discarded=len(self._pending))
                self._pending.clear()
            results.append(result)
            if self.faulted:break
        return results


def error_features(observation,spec):
    """Shared projection of an observed error event; never a current-cycle command."""
    if observation.contract != spec.contract:
        raise ValueError('error feature contract mismatch')
    values = dict(zip(observation.contract.components,observation.values))
    if any(n not in values for n in spec.feature_names):
        raise ValueError('initial error-event adapter supports only named current error components')
    units = dict(zip(observation.contract.components,observation.contract.units))
    if tuple(units[n] for n in spec.feature_names) != spec.feature_units:
        raise ValueError('feature units incompatible with error components')
    return spec.capture(run_id=observation.run_id,anchor_time=observation.source_time,
        issued_at=observation.delivered_at,values={n:values[n] for n in spec.feature_names},
        source_times={n:observation.source_time for n in spec.feature_names},
        available_at={n:observation.delivered_at for n in spec.feature_names})


def shadow_step(baseline_command,session,observation):
    """Deterministic harness: baseline is copied, never passed to learning or changed."""
    command = np.array(baseline_command,copy=True)
    if not session.enabled:
        return command,{'updates':[],'prediction':{'status':'disabled','forecast':None}}
    updates = session.observe(observation)
    try: prediction = session.predict(error_features(observation,session.spec))
    except Exception as error: prediction = {'status':'failed','forecast':None,'reason':str(error)}
    return command,{'updates':updates,'prediction':prediction}



def context_contract(context, *, horizon_s, components=None):
    """Read an owner-produced exact context; never certify a legacy publication."""
    if context.get('schema_version') not in (1, 2) or not context.get('available'):
        raise ValueError(context.get('reason') or 'inference context unavailable')
    task = context['task']
    names = tuple(task['components']) if components is None else tuple(components)
    all_units = dict(zip(task['components'],task['units']))
    if not names or any(n not in all_units for n in names):
        raise ValueError('unsupported requested error components')
    chart = task.get('chart',{})
    definition = chart.get('definition')
    stable_task = {k:v for k,v in task.items() if k != 'chart'}
    stable_task['chart_definition'] = definition
    semantics = {'task':stable_task,'stage':context['stage'],
                 'prediction_sampling':context['prediction_sampling'],
                 'reference_lookahead_s':context['lookahead_s']}
    return ErrorContract(task['task_id'],names,tuple(all_units[n] for n in names),
                         json.dumps(semantics,sort_keys=True),context['frame_id'],horizon_s,
                         json.dumps(definition,sort_keys=True) if definition else None)


def feature_dictionary(contract, *, extra_units=None, history_steps=0, feature_definitions=None):
    """Finite named library; metadata/truth/commands are not default inputs."""
    if type(history_steps) is not int or history_steps < 0:
        raise ValueError('history_steps must be a nonnegative integer')
    units = dict(zip(contract.components,contract.units)) | dict(extra_units or {})
    result = {n:{'unit':u,'shape':[], 'frame':contract.frame_id, 'reference_point':'tracking_origin',
                 'source_epoch':'feature_source_time', 'reference_epoch':'evaluation_time',
                 'inference_availability':'exact controller boundary required for runtime claims',
                 'owner_contract':contract.task_id,
                 'meaning':'current owner-observed value; no independent Recorder join'}
              for n,u in units.items()}
    for name, definition in (feature_definitions or {}).items():
        if name not in units or definition.get('unit') != units[name]:
            raise ValueError('feature definition disagrees with owner units: ' + name)
        result[name].update(definition)
    for name,unit in zip(contract.components,contract.units):
        for lag in range(1,history_steps+1):
            result[f'{name}__lag_{lag}'] = dict(result[name], unit=unit, source_epoch='prior accepted error evaluation epoch',
                meaning=f'{lag} prior increasing-source delivered error(s)', derived_history=True)
        if history_steps:
            result[name+'__difference'] = dict(result[name], unit=unit,
                meaning='current minus previous accepted error', derived_history=True)
            result[name+'__rate'] = dict(result[name], unit=unit+'/s',
                meaning='backward error difference / actual source interval; may amplify noise', derived_history=True)
    return result


class CausalErrorFeatures:
    """Shared bounded causal projection; Run resets and chart barriers are explicit."""
    def __init__(self,spec):
        self.spec = spec
        self.lag = 0
        for name in spec.feature_names:
            if '__lag_' in name:
                lag = int(name.rsplit('__lag_',1)[1])
                if lag < 1:raise ValueError('history lag must be positive')
                self.lag = max(self.lag,lag)
            elif name.endswith(('__rate','__difference')):
                self.lag = max(self.lag,1)
        self.start_run(None)

    def start_run(self,run_id):
        self.run_id,self.history = run_id,[]

    def clear(self):
        self.history.clear()

    def capture(self,observation,*,extras=None,extra_units=None,anchor_time=None,
                extra_definitions=None,extra_source_times=None):
        if observation.run_id != self.run_id or observation.contract != self.spec.contract:
            raise ValueError('feature Run/task/frame/chart contract mismatch')
        if self.history and observation.source_time <= self.history[-1].source_time:
            raise ValueError('duplicate/out-of-order history anchor')
        past = tuple(self.history)
        self.history.append(observation)
        self.history = self.history[-max(self.lag,1):]
        current = dict(zip(observation.contract.components,observation.values)) | dict(extras or {})
        known_units = feature_dictionary(self.spec.contract,extra_units=extra_units,history_steps=self.lag,
                                         feature_definitions=extra_definitions)
        values,sources,available = {},{},{}
        for feature_index,(name,unit) in enumerate(zip(self.spec.feature_names,self.spec.feature_units)):
            if name not in known_units or known_units[name]['unit'] != unit:
                raise ValueError('unsupported feature or incompatible units: '+name)
            actual_contract = known_units[name].get('compatibility', '')
            expected_contract = self.spec.feature_contracts[feature_index] if self.spec.feature_contracts else ''
            if actual_contract != expected_contract:
                raise ValueError('feature compatibility declaration missing or mismatched: ' + name)
            source = observation
            if name in current:
                value = current[name]
            else:
                if name in (extra_units or {}):
                    raise ValueError('feature unavailable: ' + name + ': ' + str(known_units[name].get('reason')))
                base,operation = name.rsplit('__',1)
                lag = int(operation[4:]) if operation.startswith('lag_') else 1
                if len(past) < lag:raise ValueError('insufficient causal history: '+name)
                previous = past[-lag]
                index = observation.contract.components.index(base)
                if operation.startswith('lag_'):
                    source,value = previous,previous.values[index]
                else:
                    value = observation.values[index]-previous.values[index]
                    if operation == 'rate':value /= observation.source_time-previous.source_time
            values[name] = value
            source_time = (extra_source_times or {}).get(name, source.source_time)
            if source_time is None:
                raise ValueError('feature source epoch unavailable: ' + name)
            sources[name],available[name] = source_time,source.delivered_at
        return self.spec.capture(run_id=self.run_id,anchor_time=(observation.source_time if anchor_time is None else anchor_time),
            issued_at=observation.delivered_at,values=values,source_times=sources,available_at=available)


class ContextShadow:
    """Injected pre-safety observer; no commands, middleware or model loader access."""
    def __init__(self,session,*,model_provenance=None):
        self.session = session
        self.projector = CausalErrorFeatures(session.spec)
        self.clock_session = None
        self.last_sequence = None
        self.model_provenance = json.loads(json.dumps(model_provenance or {},allow_nan=False))
        self.initialization = None

    def start_run(self,run_id):
        self.clock_session = None
        self.last_sequence = None
        self.projector.start_run(run_id)
        self.initialization = self.session.start_run(run_id)
        if self.session.measure_timing:
            self.initialization['timing_seconds'] = dict(self.session.timing)
        return self.initialization

    def barrier(self,reason):
        discarded = len(self.session.pending)
        self.session._pending.clear()
        self.projector.clear()
        return {'updates':[], 'prediction':{'status':'failed','forecast':None,'reason':reason},
                'discarded':discarded, 'barrier':True}

    def event(self,observation,*,extras=None,extra_units=None,anchor_time=None,
              extra_definitions=None,extra_source_times=None):
        if not self.session.enabled:
            return {'updates':[],'prediction':{'status':'disabled','forecast':None}}
        updates = self.session.observe(observation)
        rejected = next((u for u in updates if u['status'] in ('rejected','failed')),None)
        if rejected is not None:
            return {'updates':updates,'prediction':{'status':'failed','forecast':None,
                                                    'reason':rejected['reason']},
                    'discarded':sum(u.get('discarded',0) for u in updates)}
        try:
            snapshot = self.projector.capture(observation,extras=extras,extra_units=extra_units,anchor_time=anchor_time,
                                              extra_definitions=extra_definitions,extra_source_times=extra_source_times)
            prediction = self.session.predict(snapshot)
        except Exception as error:
            prediction = {'status':'failed','forecast':None,'reason':str(error)}
        return {'updates':updates,'prediction':prediction,
                'discarded':prediction.get('discarded',0)+sum(u.get('discarded',0) for u in updates)}

    def observe_sequence(self,context):
        """Inspect a producer decision without observing errors or advancing learning.

        Replay also calls this for intentionally excluded decisions. Recording
        continuity is independent of feature/label selection and availability.
        """
        continuity = {'status':'unavailable', 'missing_events':0}
        try:
            clock_session = context.get('clock_session')
            if clock_session is not None and (not isinstance(clock_session,str) or not clock_session):
                raise ValueError('nonempty controller clock session required')
            if self.clock_session is not None and clock_session is not None and clock_session != self.clock_session:
                raise ValueError('controller clock session changed; explicit Run reset required')
            if clock_session is not None:
                self.clock_session = clock_session
            sequence = context.get('context_sequence')
            if sequence is None and self.last_sequence is not None:
                raise ValueError('producer context sequence unavailable; explicit continuity barrier')
            if context.get('schema_version') == 2 and sequence is not None:
                if type(sequence) is not int or sequence < 1 or clock_session is None:
                    raise ValueError('positive producer context sequence and clock session required')
                if self.last_sequence is not None and sequence <= self.last_sequence:
                    continuity['status'] = 'duplicate_or_reordered'
                    raise ValueError('duplicate/reordered producer context sequence')
                continuity['status'] = 'first_observed' if self.last_sequence is None else 'contiguous'
                if self.last_sequence is not None and sequence > self.last_sequence + 1:
                    continuity = {'status':'gap','missing_events':sequence-self.last_sequence-1}
                self.last_sequence = sequence
        except Exception as error:
            continuity['reason'] = str(error)
        return continuity

    def __call__(self,context):
        if not self.session.enabled:
            return {'updates':[],'prediction':{'status':'disabled','forecast':None}}
        continuity = self.observe_sequence(context)
        if self.session.measure_timing:self.session.timing.clear()
        discarded = 0
        try:
            if continuity.get('reason'):
                raise ValueError(continuity['reason'])
            if continuity['status'] == 'gap':
                discarded = self.barrier('missing producer context events')['discarded']
            spec = self.session.spec
            expected = context_contract(context,horizon_s=spec.contract.horizon_s,
                                        components=spec.contract.components)
            if expected != spec.contract:raise ValueError('owner context task/frame/chart mismatch')
            # Joint angles and physical angular velocities are not task-chart coordinates.
            angular = any(u == 'rad' for u in spec.contract.units) or any(
                unit.startswith('rad') and name.split('__',1)[0] in context['task']['components']
                for name,unit in zip(spec.feature_names,spec.feature_units))
            if angular and not context['task']['chart']['valid']:
                raise ValueError(context['task']['chart']['reason'])
            definitions = context.get('feature_definitions', {})
            sources = {name:context.get(d['source_epoch']) for name,d in definitions.items()}
            for i,name in enumerate(spec.feature_names):
                expected_binding = spec.feature_contracts[i] if spec.feature_contracts else ''
                if definitions.get(name, {}).get('compatibility', '') != expected_binding:
                    raise ValueError('feature compatibility declaration missing or mismatched: ' + name)
                if name in context['features'] and name in sources:
                    source_time = sources[name]
                    if source_time is None or not math.isfinite(source_time) or source_time > context['inference_time']:
                        raise ValueError('future/unavailable physical feature source epoch: ' + name)
            obs = ErrorObservation(self.session.run_id,spec.contract,context['evaluation_time'],
                context['inference_monotonic'],[context['features'][n] for n in spec.contract.components])
            report = self.event(obs,extras=context['features'],extra_units=context['feature_units'],
                anchor_time=context['inference_time'],extra_definitions=definitions,extra_source_times=sources)
        except Exception as error:
            report = self.barrier(str(error))
        report['discarded'] = report.get('discarded', 0) + discarded
        report['continuity'] = continuity
        if self.model_provenance:
            report.update(models=self.model_provenance,run_id=self.session.run_id,
                clock_session=context.get('clock_session'),context_sequence=context.get('context_sequence'),
                evaluation_time=context.get('evaluation_time'),inference_time=context.get('inference_time'),
                prediction_reference_time=context.get('prediction_reference_time'),initialization=self.initialization)
        if self.session.measure_timing:report['timing_seconds']=dict(self.session.timing)
        if context.get('learning_barrier_after'):
            report['post_inference_barrier']=self.barrier(context['learning_barrier_after'])
        return report


def shadow_record(report):
    """Serializable diagnostic projection; no forecasts are rewritten or substituted."""
    if report is None:return None
    if 'prediction' not in report:return report
    prediction = report['prediction']
    result = {'schema_version':1,'status':prediction['status'],'reason':prediction.get('reason'),
              'discarded':report.get('discarded',0),'continuity':report.get('continuity'),'updates':[]}
    for name in ('models','run_id','clock_session','context_sequence','evaluation_time','inference_time',
                 'prediction_reference_time','timing_seconds','initialization','barrier','selection_boundary'):
        if name in report:result[name]=report[name]
    result['invocation_kind']='registered_model' if report.get('models') else 'unregistered_model_or_collector'
    result['model_invoked']=bool(report['timing_seconds']) if 'timing_seconds' in report else None
    if report.get('post_inference_barrier') is not None:
        result['post_inference_barrier']=shadow_record(report['post_inference_barrier'])
    result['expired']=[{'ticket':u['forecast'].ticket,'reason':u.get('reason')}
                       for u in prediction.get('expired',[])]
    if prediction.get('evicted') is not None:result['evicted_ticket']=prediction['evicted'].ticket
    forecast = prediction.get('forecast')
    if forecast is not None:
        result['forecast'] = {'ticket':forecast.ticket,'anchor_time':forecast.features.anchor_time,
            'target_time':forecast.target_time,'feature_names':list(forecast.features.spec.feature_names),
            'feature_units':list(forecast.features.spec.feature_units),
            'feature_contracts':list(forecast.features.spec.feature_contracts),
            'components':list(forecast.features.spec.contract.components),
            'units':list(forecast.features.spec.contract.units),
            'horizon_s':forecast.features.spec.contract.horizon_s,
            'frame_id':forecast.features.spec.contract.frame_id,
            'task_semantics':forecast.features.spec.contract.semantics,
            'chart_id':forecast.features.spec.contract.chart_id,
            'X':forecast.X.tolist(),'offline':forecast.offline.tolist(),
            'online':forecast.online.tolist(),'fused':forecast.fused.tolist(),
            'feature_source_times':list(forecast.features.source_times),
            'feature_available_at':list(forecast.features.available_at),
            'issued_at':forecast.features.issued_at}
    for update in report['updates']:
        row = {'status':update['status'],'reason':update.get('reason')}
        if 'discarded' in update:row['discarded']=update['discarded']
        f = update.get('forecast')
        if f is not None:row['ticket'] = f.ticket
        if update.get('observation') is not None:
            row['label_time'] = update['observation'].source_time
            row['label_delivered_at'] = update['observation'].delivered_at
            row['label_values'] = update['observation'].values.tolist()
        if update.get('residual') is not None:row['residual'] = update['residual'].tolist()
        result['updates'].append(row)
    return result
