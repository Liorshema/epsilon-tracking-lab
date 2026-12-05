# εpsilon — Residual Learning Lab for Target Tracking

**A modular research testbed for robotic tracking, dynamic systems, state estimation, control and learning-based error compensation.**

Python · ROS 2 Jazzy · Gazebo Harmonic · Docker · Dash · Gaussian Processes

## Research motivation

How can a robot anticipate future tracking errors and compensate for them?
εpsilon provides a configurable experimental environment for investigating which
models, algorithms and parameters improve tracking, under what conditions, and why.
The objective is not to optimize a single robot for a single scenario, but to
support controlled comparisons and reproducible research.

The central research workflow learns future tracking errors from causal
observations and evaluates learned compensation against a baseline controller.
Target-motion prediction (including CV, CA, CT and IMM) remains a complementary
backend capability, distinct from tracking-error prediction.

## Key capabilities

- **Experiment Lab:** configure dynamics, estimators, controllers, tasks, seeds
  and run settings; save experiment revisions and compare results.
- **Dynamics Studio:** define state-space equations and explore built-in motion
  templates, including attractors, fight/flight dynamics and bounded flight.
- **Estimation and control:** KF, EKF, Jacobian, WLS and MPC, subject to the
  supported task and component compatibility contracts.
- **Residual learning:** causal feature preparation, Gaussian Process training,
  artifact registration, compatibility checks and offline/shadow inference.
- **Scientific recording:** time-aligned telemetry, metrics, safety observations,
  dataset export and source/configuration provenance.

## Quick start — Docker

Prerequisites: Docker Engine with Docker Compose and support for Linux amd64
containers. No host ROS or Gazebo installation is required.

Clone the repository and start the lab:

```bash
git clone https://github.com/Liorshema/epsilon-tracking-lab.git
cd epsilon-tracking-lab
docker compose up --build -d
```

Open [http://localhost:8050](http://localhost:8050).

The first build downloads dependencies and compiles native Gazebo plugins.
Builds default to sequential ROS packages and one native compilation job. On a
machine with sufficient resources, set `TESTBED_BUILD_JOBS` to a positive integer
(e.g. `TESTBED_BUILD_JOBS=2 docker compose build`).

A fresh data volume initializes one sample session (`session_sample`) and one
sample experiment (`experiment_sample`), with no recorded runs or trained
models. The current sample explicitly selects IMM motion prediction, which is
optional and distinct from residual learning. Learned tracking-error compensation
and physical actuation are disabled in the sample.

The container runs headless as a non-root user (UID/GID 10001), with the Dashboard
published on localhost only. Gazebo GUI is outside this deployment.

To stop or restart without rebuilding:

```bash
docker compose stop
docker compose up -d --no-build
```

`docker compose down` removes the containers but retains the named data volume.
**Do not use `docker compose down -v` if you want to preserve your data.**
The default volume `adaptive-target-tracking-data` owns `/data`, including the
catalog, sessions, dynamics library, runs, models, logs and exported datasets.
Back up the volume before upgrades. For isolated deployments, configure
`TESTBED_IMAGE`, `TESTBED_DATA_VOLUME` and `TESTBED_PORT` separately.

## Experiment workflow

1. Open Experiment Lab and select or create an experiment.
2. Configure the target dynamics, estimators, controller, task and run parameters.
3. Preview and validate the configuration. Start with compute-only execution;
   physical actuation requires an explicit opt-in.
4. Run the experiment and inspect Results & History, including acceptance gates,
   tracking and estimation metrics, telemetry and safety observations.
5. Change one experimental factor at a time, keeping comparison conditions
   explicit (including seeds, duration and evaluation windows).

In Dynamics Studio, choose a **Built-in Templates** entry and select
**New from template**. Built-in starting templates are distinct from user-saved
models.

## Residual learning workflow

```mermaid
flowchart TD
    A[Configure baseline experiment] --> B[Run and export time-series data]
    B --> C[Prepare causal features and future-error labels]
    C --> D[Train and validate residual model]
    D --> E[Evaluate on independent held-out runs]
    E --> F[Register compatible artifact]
    F --> G[Offline or shadow inference]
    G --> H[Controlled baseline vs compensation experiment]
```

Use **Save Time-Series Data for ML** when collecting data. The Docker export root
is `/data/ml_workspace/data/raw` inside the persistent volume. The optional
research workspace runs outside the deployed Dashboard environment. To copy a
completed export to a new local directory (replace `RUN_ID` with its actual ID):

```bash
mkdir -p "$HOME/epsilon-exports"
docker compose cp testbed:/data/ml_workspace/data/raw/RUN_ID "$HOME/epsilon-exports/"
```

Use a new destination for each export and retain its manifest. See the
[ML workspace guide](ml_workspace/README.md) for installation, real-data access
requirements, causal dataset preparation, model compatibility and registration.

To explore the self-contained GP demonstration, use Python 3.12 from the
repository root (Linux/WSL shell):

```bash
python3 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r ml_workspace/requirements.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name tracking-ml --display-name 'Tracking ML'
python -m jupyter lab ml_workspace/notebooks/gaussian_process_demo.ipynb
```

Select the Tracking ML kernel. The [notebook](ml_workspace/notebooks/gaussian_process_demo.ipynb)
uses synthetic data by default and isolated artifacts; it does not train on real
robot data automatically or deploy a model into the Dashboard's active store.
Real experiments require independent training, validation and test runs,
compatible feature/task contracts and an explicit artifact destination.
The deployed GP provider is already installed in Docker; the optional research
requirements must not be installed into the runtime interpreter.

### Reproducible synthetic benchmark

The GP demonstration forecasts the signed radial tracking error 250 ms ahead.
Six independent synthetic trajectories are split by trajectory (two each for
training, validation and testing); model selection uses validation only. The
following results use the same 388 eligible held-out observations per model.

| Model | Radial RMSE (m) |
| --- | ---: |
| Persistence | 0.04138 |
| First-order Taylor | 0.03132 |
| Matched linear regression (radial error + rate) | 0.02672 |
| Validation-selected scalar GP (radial error + rate) | **0.02021** |
| Validation-selected independent-output GP (three errors; radial component) | 0.07289 |

![Held-out radial RMSE for frozen models and feature ablations](docs/images/gp-radial-rmse.png)

The scalar GP reduces radial forecast RMSE by 51.2% relative to persistence.
The selected independent-output GP performs worse than persistence on the
radial component; the negative result and other ablations remain in the
notebook. The figure is an output of the synthetic demonstration, not a
Gazebo experiment or a physical tracking result.

Offline prediction improvement is not evidence of closed-loop tracking
improvement. Active compensation requires separate controlled validation.

## Architecture

The simulation, estimation, prediction, control and experiment layers have
separate responsibilities. Component selection and parameters are configuration
driven; mathematical owners are separate from ROS adapters and the Dashboard.

| Package | Responsibility |
| --- | --- |
| `robot_description`, `robot_models` | Robot descriptions and mathematical models |
| `robot_simulation`, `robot_bringup` | Dynamics, Gazebo physics and ROS launch |
| `robot_estimation` | Robot and target state estimation |
| `robot_prediction` | Optional target-motion prediction, adaptation and fusion |
| `robot_control` | Task-space control, residual inference and safety projection |
| `robot_configuration`, `robot_interfaces` | Configuration and message contracts |
| `robot_experiments` | Experiment execution, telemetry, metrics and provenance |
| `robot_dashboard` | Interactive experiment authoring and analysis |
| `ml_workspace` | Optional causal dataset preparation and GP research |

## Native development and documentation

For development with Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 and Gazebo Harmonic,
with the required package dependencies already installed:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 run robot_dashboard dashboard --data-dir /path/to/writable/testbed-data --port 8060
```

Open [http://localhost:8060](http://localhost:8060).

- [ML workspace guide](ml_workspace/README.md)
- [GP provider](ml_workspace/research_models/gaussian_process/README.md)
- [Validation tools](tools/validation/README.md)
- [Source packages](src/)
- `python3 tools/show_architecture.py` — inspect the package structure.
- `ros2 run robot_experiments run --help` — native CLI reference.

## Verification and limitations

During development, all 21 deployment acceptance gates passed for a Linux
amd64 deployment checkpoint on Docker Desktop with WSL2. Worktree, normal-clone
and Git-free source archive builds were verified at that checkpoint. Checks covered ROS packages, native Gazebo plugins,
Dashboard startup, compute-only experiment execution, metrics, ML export,
persistent storage, fresh initialization and GP runtime inference parity and
compatibility rejection. All 16 built-in dynamics template entries were discovered
in the installed backend.

The final compute-only Run completed with zero invalid scored controller
evaluations. Scientific acceptance remains unknown because physical actuation
was disabled. Earlier intermittent stale robot-state observations remain an
unresolved reliability finding; this Run does not establish that the freshness
issue is resolved. Full actuated tracking and learned-compensation acceptance
remain unverified. CLI Runs require explicit Session association to appear in
Dashboard history. Deployment verification does not establish scientific
validation.

The Dockerfile pins the base image and signed package snapshots; Dashboard wheel
hashes are pinned as well. Rosdep mapping resolution is not fully frozen.
Source fingerprints and installed dependency evidence are recorded in the image.
Git history is excluded; an optional `TESTBED_SOURCE_REVISION` is explicitly
labeled supplied/unverified. Keep research datasets, trained artifacts and
executed notebook outputs outside source control.

## License

Project-owned code is licensed under the [Apache License 2.0](LICENSE).
Third-party code retains its original license and attribution notices. See the
[Gazebo Physics DART recovery backend](src/robot_simulation/robot_simulation/gazebo/native/dartsim_recovery/README.md)
for its upstream provenance, local modifications and license.
