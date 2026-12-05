# Residual Gaussian Process provider

`GaussianProcess` is the existing exact scalar RBF posterior; `IndependentGaussianProcess`
contains independent scalar posteriors, without cross-output covariance. Their
trusted entry-point implementation IDs remain `research_rbf_gp_v1` and
`research_independent_rbf_gp_v1`.

The scalar posterior standardizes training inputs/outputs, uses a unit signal
variance RBF kernel, Cholesky solves, positive noise and existing numerical guards.
The maximum is 500 training rows per scalar. Predictions return `(N,1)` or
`(N,outputs)` in original physical units. `predict_std(observation=True)` includes
observation noise; `observation=False` excludes it. These intervals are research
outputs, never safety confidence. Numeric NPZ artifacts load without pickle and
cannot overwrite an existing artifact path.

Runtime dependencies are NumPy and the existing control/configuration registry
owners. No pandas, Jupyter, Matplotlib, scikit-learn or ROS import is needed by this
provider. Install it into the actual deployment Python without changing that
runtime's NumPy; exact model compatibility is validated by the authoritative
registry. Trusted third-party providers remain supported.

See the [workspace guide](../../README.md) for installation, the single synthetic
notebook, real-data preparation, ModelSpec and immutable registration/replay.
The provider is distinct from the target-motion GP in `robot_prediction`.

```bash
python -m pytest -q ml_workspace/research_models/gaussian_process
```

Tests retain scalar/independent numerical, dimension, uncertainty, integrity and
registry assertions. No demonstration data or trained model ships in this package.
