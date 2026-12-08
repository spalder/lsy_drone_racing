# Testing the Crazyflie lab timing workflow

Run these commands from the repository root. The focused tests and rehearsals below use simulated motion and a fake radio. For flights on the lab rig, use the [operator runbook](../docs/hardware_timing/operations.md).

## Run the focused tests

Enter the Pixi tests shell and run the following suite. It checks all four controller filenames, both shuttle axes, clearance through landing, disarmed bench behavior, interrupted recordings, and offline replay. Battery cases cover both telemetry profiles, the V and mV sources, and missing data.

```bash
pixi shell -e tests
python -m pytest -q \
  tests/unit/test_lab_clearance.py \
  tests/unit/hardware_timing \
  tests/unit/utils/test_hardware_timing_analysis.py \
  tests/integration/test_hardware_timing_controllers.py \
  tests/integration/test_hardware_timing_launcher.py
```

To exercise the moving aircraft in Crazyflow, run the shuttle and interrupt it nine seconds into simulated flight. A successful rehearsal reports the phase and speed at the abort, then the landing time and minimum flown clearance.

```bash
python scripts/sim.py --config=hardware_timing.toml --controller=straight_line_shuttle.py \
  --axis=x --render=False --abort_at=9.0
```

## Rehearse recording through ROS

Open a second terminal at the repository root and enter the Linux deployment shell. The launcher starts its own synthetic publishers and records their topics in a real ROS bag. Use a Kilted environment with `pytest` installed for the test command. The `-rs` option prints the reason if a ROS dependency is missing and a test skips.

```bash
pixi shell -e deploy
python -m pytest -q -rs tests/integration/test_hardware_timing_ros.py
python scripts/hardware_timing.py bench-command --fake-ros --telemetry timing --duration 60
```

Open the run directory printed by the launcher under `logs/hardware_timing/`. In `manifest.json`, check that `fake_radio.arming_requests` is zero. In `summary.json`, check the decision count, missed deadlines, bag topic counts, and battery sample rate. To inspect a particular decision, rerun the analyzer with that directory and decision ID.

```bash
python scripts/analyze_hardware_timing.py logs/hardware_timing/RUN_ID --decision 100
```

## Rehearsal results at `01fff07`

| Check | Observed result |
| --- | --- |
| Focused suite and Kilted integration tests | 36 focused tests passed. Both Kilted tests passed, including recovery through the registered deployment environment. |
| 60-second ROS command bench | 3,000 command sends, zero arming requests, six bag topics reopened, and 605 battery samples at 9.90 Hz. An interrupted run also reopened. |
| Maneuvers | Hover, vertical steps, both shuttle axes, and the figure-eight landed. The shuttle abort at 0.203 m/s landed at 16.78 s with 0.238 m minimum simulated clearance. |
| Race laps | Both frozen controllers completed the simulated course. Both preflights rejected the recorded laps on braking clearance with the example limits. |

Physical motor inhibition, Vicon frame lineage on the installed services, yaw mode and signs, loaded battery and RPM channels, and stopping distance at each pace still require the lab rig. The [operator runbook](../docs/hardware_timing/operations.md) lists the survey and preflight steps.
