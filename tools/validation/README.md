# Validation utilities

These checkout-only tools are independent diagnostics, scientific regression
checks and bounded live probes. Production algorithms, configuration and metrics
remain in their owning `src/` packages. Historical campaign drivers and milestone
report generators are excluded from the release.

After sourcing ROS and the built workspace, run the offline regressions:

```bash
python3 -m pytest -q -p no:launch_testing -p no:launch_ros tools/validation
```

Tests use isolated fixtures and current authoritative owner models. Optional
before/after replay in `m03_replay.py` requires external
`results/validation/m03_before_source/` evidence, which does not ship. Missing
historical source is not a scientific PASS for that optional comparison.

Examples of reusable tools (write evidence outside the checkout):

```bash
python3 tools/validation/dashboard_performance.py --help
python3 tools/validation/localization_ablation.py --help
python3 tools/validation/m06_verify_instrumentation.py --output /tmp/current-probes
python3 tools/docker/verify_install.py
```

Native installation checks inspect real libraries/interfaces and never launch
experiments. Instrumentation verification defaults to current code; `--archived`
requires separately supplied historical source. No archived models or recordings
are bundled. Sibling YAMLs are test/diagnostic fixtures, never installed defaults.

Live probes such as `compute_only_gazebo.py`, `closed_loop_safety.py`,
`joint_limit_recovery_authority_probe.py` and `v2_orientation_probe.py` explicitly
launch simulations. Read their CLI help before use. The independent reset
(`m02_resolution_reset.py`) and visualization (`m09_live.py`) probes accept
`--experiment` and default to the shipped `EXP-SAMPLE`. Reset requires explicit
`--enable-actuation`; visualization requires either `--compute-only` or
`--enable-actuation`. Other probes may deliberately exercise physical actuation.
They are not automatic safety certification.
