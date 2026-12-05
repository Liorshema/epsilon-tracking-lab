"""Exact scalar-output Gaussian process with RBF kernel and numeric artifacts."""
from pathlib import Path
import numpy as np

MAX_TRAIN = 500
IMPLEMENTATION = 'research_rbf_gp_v1'


def rbf(X, Z, length_scale):
    """Unit signal variance in standardized output space."""
    distances = np.sum((X[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    return np.exp(-0.5 * distances / length_scale**2)


class GaussianProcess:
    """Frozen posterior. predict returns (N,1) in physical error units."""

    def __init__(self, X, alpha, L, x_mean, x_scale, y_mean, y_scale,
                 length_scale, noise_std):
        self.X, self.alpha, self.L, self.x_mean, self.x_scale = (
            np.array(v, dtype=float, copy=True) for v in (X, alpha, L, x_mean, x_scale))
        self.y_mean, self.y_scale, self.length_scale, self.noise_std = (
            float(v) for v in (y_mean, y_scale, length_scale, noise_std))
        n, f = self.X.shape
        if not (0 < n <= MAX_TRAIN and f > 0 and self.alpha.shape == (n, 1)
                and self.L.shape == (n, n) and self.x_mean.shape == (f,)
                and self.x_scale.shape == (f,)):
            raise ValueError('Invalid GP artifact dimensions')
        if not all(np.isfinite(v).all() for v in (self.X, self.alpha, self.L,
                   self.x_mean, self.x_scale, [self.y_mean, self.y_scale,
                   self.length_scale, self.noise_std])):
            raise ValueError('Nonfinite GP artifact')
        if (np.any(self.x_scale <= 0) or min(self.y_scale, self.length_scale,
                self.noise_std) <= 0 or np.any(np.diag(self.L) <= 0)
                or not np.allclose(self.L, np.tril(self.L))):
            raise ValueError('Invalid GP scales or Cholesky factor')
        for a in (self.X, self.alpha, self.L, self.x_mean, self.x_scale):
            a.flags.writeable = False

    @classmethod
    def fit(cls, X, y, *, length_scale=1., noise_std=.1):
        """Fit only on supplied training rows; hyperparameters are dimensionless."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        if (X.ndim != 2 or not 0 < len(X) <= MAX_TRAIN or X.shape[1] == 0
                or y.shape != (len(X), 1) or not np.isfinite(X).all()
                or not np.isfinite(y).all() or not np.isfinite([length_scale, noise_std]).all()
                or min(length_scale, noise_std) <= 0):
            raise ValueError('Expected finite X (N,F), y (N,1), positive parameters and N <= 500')
        xm, xs = X.mean(0), X.std(0)
        xs = np.where(xs > 1e-12, xs, 1.)
        ym, ys = float(y.mean()), float(y.std())
        ys = ys if ys > 1e-12 else 1.
        Z, target = (X-xm)/xs, (y-ym)/ys
        K = rbf(Z, Z, length_scale) + (noise_std**2 + 1e-8)*np.eye(len(Z))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, target))
        return cls(Z, alpha, L, xm, xs, ym, ys, length_scale, noise_std)

    def _cross(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.X.shape[1] or not np.isfinite(X).all():
            raise ValueError('Expected finite X (N,F) in declared feature order')
        return rbf((X-self.x_mean)/self.x_scale, self.X, self.length_scale)

    def predict(self, X):
        return self.y_mean + self.y_scale*(self._cross(X) @ self.alpha)

    def predict_std(self, X, *, observation=True):
        """Research only: predictive standard deviation, not used by control."""
        v = np.linalg.solve(self.L, self._cross(X).T)
        variance = np.maximum(0., 1. - np.sum(v*v, axis=0))
        if observation:
            variance += self.noise_std**2
        return self.y_scale*np.sqrt(variance)

    def save(self, path):
        with Path(path).open('xb') as handle:
            np.savez_compressed(handle, **{k: getattr(self,k) for k in (
                'X','alpha','L','x_mean','x_scale','y_mean','y_scale','length_scale','noise_std')})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: data[k] for k in data.files})


def register_implementations(registry):
    """Use the existing trusted entry-point contract, not a second registry."""
    def load(files, spec, file):
        model = GaussianProcess.load(files[file])
        if (model.X.shape[1] != len(spec.feature_names)
                or tuple(spec.contract.components) != ('radial_error_m',)
                or tuple(spec.contract.units) != ('m',)):
            raise ValueError('GP artifact incompatible with radial-error ModelSpec')
        return model
    registry.register(IMPLEMENTATION, load, defaults={'file':'model.npz'},
        schema={'type':'object','properties':{'file':{'type':'string'}},
                'required':['file'],'additionalProperties':False},
        dependencies=('files','spec'), capabilities={'roles':['offline']},
        description='Trained scalar RBF Gaussian process; radial tracking error forecast')
    def load_independent(files, spec, file):
        model = IndependentGaussianProcess.load(files[file])
        if (model.models[0].X.shape[1] != len(spec.feature_names)
                or len(model.models) != len(spec.contract.components)):
            raise ValueError('Independent GP dimensions incompatible with ModelSpec')
        return model
    registry.register(INDEPENDENT_IMPLEMENTATION, load_independent,
        defaults={'file':'model.npz'},
        schema={'type':'object','properties':{'file':{'type':'string'}},
                'required':['file'],'additionalProperties':False},
        dependencies=('files','spec'), capabilities={'roles':['offline']},
        description='Independent scalar RBF GPs in declared physical output units; no cross-output covariance')


from .independent import IndependentGaussianProcess, IMPLEMENTATION as INDEPENDENT_IMPLEMENTATION
