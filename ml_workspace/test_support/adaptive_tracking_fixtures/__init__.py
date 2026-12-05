"""Optional trusted loaders for the existing numerical integration fixtures.

Researchers provide their own installed entry-point provider with this signature;
production control imports no research workspace or training library directly.
"""
import numpy as np

from ml_workspace.scripts.linear_baseline import FrozenLinear
from .mean_residual import MeanResidual


def register_implementations(registry):
    def linear(files, spec, file):
        if file not in files:raise ValueError('linear fixture requires a declared artifact file')
        with np.load(files[file], allow_pickle=False) as data:
            model=FrozenLinear(data['weights'],data['bias'])
        if model.weights.shape != (len(spec.feature_names),len(spec.contract.components)):
            raise ValueError('linear fixture artifact dimensions disagree with ModelSpec')
        return model

    registry.register('frozen_linear_fixture',linear,defaults={'file':'model.npz'},
        schema={'type':'object','properties':{'file':{'type':'string'}},
                'required':['file'],'additionalProperties':False},
        dependencies=('files','spec'),capabilities={'roles':['offline']},
        description='Fixed coefficients; integration fixture, not trained research evidence')
    registry.register('mean_residual_fixture',
        lambda files,spec:MeanResidual(len(spec.contract.components)),defaults={},
        schema={'type':'object','properties':{},'additionalProperties':False},
        dependencies=('files','spec'),capabilities={'roles':['online']},
        description='Existing cumulative residual mean; online integration fixture')
