"""Independent scalar posteriors; no cross-output covariance or pickle artifacts."""
from pathlib import Path
import numpy as np

from . import GaussianProcess

FIELDS = ('X', 'alpha', 'L', 'x_mean', 'x_scale', 'y_mean', 'y_scale',
          'length_scale', 'noise_std')
IMPLEMENTATION = 'research_independent_rbf_gp_v1'


class IndependentGaussianProcess:
    """One existing exact GP per output; predict/std both return (N, outputs)."""

    def __init__(self, models):
        self.models = tuple(models)
        if (not self.models or any(not isinstance(m, GaussianProcess) for m in self.models)
                or len({m.X.shape[1] for m in self.models}) != 1):
            raise ValueError('Independent GP requires scalar models with common feature dimension')

    @classmethod
    def fit(cls, X, y, *, length_scale=1., noise_std=.1):
        y = np.asarray(y, dtype=float)
        if y.ndim != 2 or y.shape[1] == 0:
            raise ValueError('Expected y (N, outputs) with at least one output')
        def parameters(value):
            a = np.asarray(value, dtype=float)
            if a.ndim == 0:
                a = np.full(y.shape[1], a)
            if a.shape != (y.shape[1],) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError('Expected positive scalar or one parameter per output')
            return a
        lengths, noises = parameters(length_scale), parameters(noise_std)
        return cls(GaussianProcess.fit(X, y[:, [j]], length_scale=lengths[j],
                   noise_std=noises[j]) for j in range(y.shape[1]))

    def predict(self, X):
        return np.column_stack([model.predict(X)[:, 0] for model in self.models])

    def predict_std(self, X, *, observation=True):
        return np.column_stack([model.predict_std(X, observation=observation)
                                for model in self.models])

    def save(self, path):
        arrays = {'schema_version': np.array(1), 'outputs': np.array(len(self.models))}
        for j, model in enumerate(self.models):
            arrays.update({f'output_{j}_{name}': getattr(model, name) for name in FIELDS})
        with Path(path).open('xb') as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if not {'schema_version', 'outputs'} <= set(data.files):
                raise ValueError('Independent GP schema/output count missing')
            version, count = data['schema_version'], data['outputs']
            if (version.shape != () or version.dtype.kind not in 'iu' or int(version) != 1
                    or count.shape != () or count.dtype.kind not in 'iu' or int(count) <= 0):
                raise ValueError('Invalid independent GP schema/output count')
            # Bound work by actual archive entries before constructing any posteriors.
            if len(data.files) != 2 + int(count)*len(FIELDS):
                raise ValueError('Independent GP artifact fields/count mismatch')
            expected = {'schema_version', 'outputs'} | {
                f'output_{j}_{name}' for j in range(int(count)) for name in FIELDS}
            if set(data.files) != expected:
                raise ValueError('Independent GP artifact fields mismatch')
            return cls(GaussianProcess(**{name: data[f'output_{j}_{name}'] for name in FIELDS})
                       for j in range(int(count)))
