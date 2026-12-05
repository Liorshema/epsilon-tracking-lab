# Gaussian Process research workspace

This optional Python workspace prepares causal observed tracking-error datasets,
trains and evaluates the existing Gaussian Processes, and registers immutable
artifacts through the control owner's registry. It is independent of the separate
GP **target-motion predictor** in `robot_prediction`.

## Install and run

From the repository root, use Python 3.12 and a **new**, isolated environment:

```bash
python3 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r ml_workspace/requirements.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name tracking-ml --display-name 'Tracking ML'
python -m jupyter lab ml_workspace/notebooks/gaussian_process_demo.ipynb
```

Choose the Tracking ML kernel. The single notebook runs with no ROS, Gazebo,
recorded datasets or existing model store. Default data is explicitly synthetic.
Artifacts and registration use a temporary directory removed at kernel shutdown.
For durable output set `ML_DEMO_OUTPUT` to a **new** directory outside the checkout
before starting Jupyter. No existing artifact version can be overwritten.

Pinned direct research dependencies are in `requirements.txt`; owner packages and
GP source come from the same checkout. Record `git rev-parse HEAD`, dirty status
and `python -m pip freeze` with an experiment to reproduce transitive versions.
A fresh resolution of transitive Jupyter dependencies is not a fully locked OS
image. Do not apply these research pins to an existing ROS interpreter or silently
change its NumPy version.

### Runtime, research and test dependencies

- **Deployed GP inference:** the `adaptive-tracking-gp` provider, NumPy and the
  existing `robot_control` / `robot_configuration` owner packages. GP fitting,
  prediction and NPZ loading use NumPy only; no scikit-learn, pandas or Jupyter.
- **Research:** `adaptive-tracking-ml` uses pandas for dataset tables; the optional
  notebook uses Matplotlib, Jupyter and IPython. `robot_experiments` supplies the
  existing timestamp alignment helpers. None is a new runner or model registry.
- **Tests only:** [test_support](test_support/README.md) contains optional linear /
  mean-residual providers and compute-only fixture orchestration. It is not
  installed by the research requirements or ordinary runtime.

For deployment, install the provider in the **actual Runner/Launch/control Python**
with its existing compatible NumPy, setuptools and wheel, without changing those
versions:

```bash
python -m pip install --no-deps --no-build-isolation ./ml_workspace/research_models/gaussian_process
python -c 'import sys; from importlib.metadata import version; from robot_control.residual_models import implementation_registry; print(sys.executable, version("adaptive-tracking-gp"), implementation_registry().names())'
```

Use that interpreter explicitly. Models pin Python/NumPy/provider compatibility;
a notebook's successful preflight does not prove a different child interpreter has
the provider. Install trusted third-party entry-point providers through the same
contract; manifests never specify arbitrary executable import paths.

**B4 contract:** install only the GP provider plus existing owners/NumPy into the
runtime, using the deployed interpreter; do not install this research requirements
file or test support in the production image. Mount the existing model/data roots,
preserve hashes and provenance, and verify entry-point discovery there. B2 makes
no Docker packaging changes.

## One demonstration

[gaussian_process_demo.ipynb](notebooks/gaussian_process_demo.ipynb) includes training
EDA, causal feature ablations, persistence/Taylor/linear baselines, validation-only
selection, independent held-out evaluation, observation intervals, per-trajectory
metrics, timestamp-aligned forecast/error plots, NPZ round-trips and registered
runtime replay. The 180-row deterministic training-only budget respects the scalar
GP's 500-row limit. Independent output GPs have **no cross-output covariance**.
Metres and radians are evaluated separately; no superiority is guaranteed.

Synthetic contracts are explicitly synthetic, not real robot mounting/frame
contracts. Offline forecast improvement does not establish closed-loop tracking
improvement. The notebook never launches an experiment or enables compensation or
actuation. Active-store registration requires BOTH an explicit code opt-in and an
explicit destination; default registration is isolated.

## Real data and causal preparation

Use the ordinary Dashboard Run option **Save Time-Series Data for ML**, or the
existing CLI `--save-ml-dataset --ml-dataset-root /absolute/new/raw-root` option.
Export enables exact inference-context capture even in Baseline mode, without
learning or a registered model. Physical actuation remains a separate opt-in.
Use a saved sample or your own experiment; do not assume historical experiment IDs.
Normal Runs and their acceptance, immutable revisions and telemetry remain owned
by the existing Runner. A successful export does not certify safety acceptance.

```python
from ml_workspace.scripts.datasets import load_run, save_processed
from ml_workspace.scripts.features import causal_feature_dictionary, build_causal_tracking_dataset
from robot_control.residual_models import spec_from_dataset

run = load_run('/absolute/new/raw-root/<run-id>')
print(run.streams(), run.metadata.get('acceptance'))
library = causal_feature_dictionary(run, horizon_s=.25, history_steps=2, context_mode='context')
# Inspect actual names, units, availability/reasons, frames and compatibility first.
features = ['radial_error_m', 'radial_error_m__rate']
data = build_causal_tracking_dataset(run, features=features, components=['radial_error_m'],
    horizon_s=.25, match_tolerance_s=.05, pending_ttl_s=10., max_pending=128,
    context_mode='context', scored=True)
X = data.loc[data.sample_complete, data.attrs['feature_columns']]
y = data.loc[data.sample_complete, data.attrs['label_columns']]
spec = spec_from_dataset(data)  # retain exact order, frame, chart, units and horizon
save_processed(data, '/absolute/new/processed', sources=[run],
    transformation=data.attrs['transformation'], column_roles=data.attrs['column_roles'])
```

Setting `ML_DEMO_REAL_RUN` before opening the notebook exercises this real export
inspection path. One real Run cannot replace independent train/validation/test
Runs. The default notebook continues training only on synthetic trajectories;
it never silently mixes real and synthetic data. Unsupported/missing exact
contexts fail explicitly. Legacy publication-based analysis remains available
through the existing API and is labeled as lacking verified runtime availability.

The export contains unchanged `telemetry/*.jsonl`, a checksummed manifest, frozen
configuration and original artifacts. Source/header simulation epochs and
Recorder/producer monotonic arrival epochs are separate domains. Source ordering,
frame identities, unavailable fields and context gaps remain explicit. Labels
use first-forward matching on delivery, not nearest interpolation. Scoring
boundaries and history/reset barriers prevent excluded observations supplying
features or labels. Do not train on truth, future labels, IDs, seeds or timestamps.

Split independent trajectories/Runs **before** training or preprocessing. Choose
features/hyperparameters using validation only; evaluate the final test afterward.
Keep failed/incomplete evidence and quality/acceptance diagnostics.

## Complete feature library

The unchanged authority is `robot_control.learning` together with the controller's
physical-feature capture and task metadata. `causal_feature_dictionary` discovers
what an exact export can actually support; it never zero-fills absent physical
quantities. Every feature is scalar (`shape: []`); model feature order is explicit.

| Names / family | Units | Availability / semantics |
|---|---|---|
| `radial_error_m` | m | Owner's signed range minus radius |
| `pointing_tangent_{1,2}_rad` | rad | Owner's exact valid tangent chart |
| Cartesian selected `position_{x,y,z}_error_m`, `rotation_{x,y,z}_error_rad` | m, rad | Only task-selected axes; mixed axes remain owner-defined |
| `<error>__lag_<k>`, `__difference`, `__rate` | original, original, original/s | Accepted causal history; increasing source epochs; resets/gaps clear history |
| `relative_position_{x,y,z}_m`, `relative_distance_m` | m | Selected predicted reference relative to estimated tracking origin |
| `base_linear_velocity_{x,y,z}_m_s`, `base_angular_velocity_{x,y,z}_rad_s` | m/s, rad/s | Consumed estimate; base origin, external frame |
| `tracking_linear_velocity_{x,y,z}_m_s`, `tracking_angular_velocity_{x,y,z}_rad_s`, `tracking_speed_m_s` | m/s, rad/s, m/s | Mounted tracking Jacobian and consumed generalized velocity |
| `reference_velocity_{x,y,z}_m_s` | m/s | Selected predicted sample; explicit velocity layout required |
| `reference_relative_velocity_{x,y,z}_m_s`, `reference_relative_speed_m_s` | m/s | Reference velocity minus estimated tracking velocity |
| `reference_radial_velocity_m_s`, `reference_tangential_speed_m_s` | m/s | Valid owner range and compatible reference/robot frames |
| `reference_los_direction_rate_{x,y,z}_s_inv` | 1/s | Tangential relative velocity divided by range |
| `joint_position:<name>`, `joint_velocity:<name>` | rad or m; rad/s or m/s | Description names/order/types and robot identity binding |
| `previous_raw_command:<component>`, `previous_safe_command:<component>` | component velocity units | Prior consecutive successful computation, not actuator acceptance |

Joint/command dimensions depend on the robot, not this notebook. Definitions retain
source/reference epochs and compatibility strings; the inference projector rejects
future, unavailable, mismatched or nonfinite inputs. Angular chart validity is
required for angular task values; joint angles do not become chart coordinates.

## Artifacts and tests

Use `register_model`, `load_model`, `spec_from_dataset`, `build_shadow` and
`registered_replay` from their existing owners/adapters. GP artifacts are numeric
NPZ with `allow_pickle=False`; trust comes from installed entry-point code and
verified immutable manifests, not from an arbitrary data path. In Dashboard select
the compatible registered version in Offline/Shadow, Preview/Validate and save a
new revision. Actual physical compensation requires separate controlled validation.

From the repository root in the research environment:

```bash
python -m pip install pytest==8.3.5
python -m pytest -q ml_workspace/research_models/gaussian_process ml_workspace/test/test_datasets.py ml_workspace/test/test_tracking.py ml_workspace/test/test_gp_demo.py
```

Notebook fixture, owner/physical/registration/compensation tests require the normal built
ROS package shares and the explicitly installed test-only provider; see
[test_support/README.md](test_support/README.md). Source notebook outputs and
execution counts stay cleared. Keep executed notebooks, datasets, models and test
logs outside source control. Generic raw/processed directories are writable
scaffolding, not shipped scientific data or trained artifacts.
