"""Fixed-coefficient linear prediction for scientific baselines; no model provider."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FrozenLinear:
    """predict(X[N,F]) -> X @ weights[F,D] + bias[D]; no training methods."""
    weights: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        weights,bias = np.asarray(self.weights,dtype=float),np.asarray(self.bias,dtype=float)
        if (weights.ndim != 2 or not all(weights.shape) or bias.shape != (weights.shape[1],)
                or not np.isfinite(weights).all() or not np.isfinite(bias).all()):
            raise ValueError('finite weights[F,D] and bias[D] required')
        object.__setattr__(self,'weights',np.frombuffer(weights.tobytes(),dtype=float).reshape(weights.shape))
        object.__setattr__(self,'bias',np.frombuffer(bias.tobytes(),dtype=float))

    def predict(self,X):
        X = np.asarray(X,dtype=float)
        if X.ndim != 2 or X.shape[1] != self.weights.shape[0] or not np.isfinite(X).all():
            raise ValueError('finite X[N,F] required')
        return X @ self.weights+self.bias
