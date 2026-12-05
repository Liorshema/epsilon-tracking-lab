# Optional test providers

This package is **test support only**. Ordinary runtime and research requirements
must not install it. It retains the integration-only `frozen_linear_fixture` and
`mean_residual_fixture` loaders plus isolated compute-only shadow/compensation
fixture preparation. Their identifiers and mathematics are unchanged.

In a dedicated test environment with the research/ROS owner packages available:

```bash
python -m pip install --no-deps --no-build-isolation ./ml_workspace/test_support
python -m pytest -q ml_workspace/test src/robot_control/test/test_residual_models.py src/robot_control/test/test_residual_compensation.py
```

The distribution remains `adaptive-tracking-research-fixtures` for dependency
checks; its entry point now lives exclusively in `adaptive_tracking_fixtures`.
Use `python -m adaptive_tracking_fixtures.shadow_example --help` for the optional
fixture harness. It never launches a simulator. Scientific linear-regression
baselines use `scripts/linear_baseline.py`, which is not a model provider.
