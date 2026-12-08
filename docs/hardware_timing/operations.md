# Recorded Crazyflie lab runs

Use the repository root in the deployment shell. Start the lab's mocap bridge and estimator. For bridge-arrival ages and corrected-frame identity, load the [versioned timing probes](../../tools/hardware_timing/README.md). The host trace also works with the stock services and records unknown lineage explicitly.

## Props-off bench

Power on disarmed, remove the props and verify physical motor inhibition. The real sender clips collective to the aircraft's PWM minimum. The confirmation flag records the operator's bench setup. Each command opens one radio link and starts one external-pose updater.

```bash
python scripts/hardware_timing.py bench-command --motors-inhibited --duration 20 --pack pack-A
python scripts/hardware_timing.py bench-motion --motors-inhibited --duration 60 --pack pack-A
python scripts/hardware_timing.py bench-command --motors-inhibited --duration 60 --telemetry timing --seed 42
```

In motion mode, keep the rig stationary for the first 20 s, then translate or rotate one axis at a time with identifiable reversals. In command mode the bench emits seeded roll/pitch edges. Repeat with `--telemetry minimal`, `timing`, then `minimal` and the same seed. Check the installed yaw mode, decoded axis signs, estimator and controller parameters in the manifest and trace.

## Preflight and flight

Copy `config/hardware_timing.toml` to a rig-specific TOML. Enter surveyed gate, support, foot, pole and aircraft dimensions, pad radius, physical ceiling, limits on tracking error and lag, and the demonstrated braking bound. Verify the maneuver feedback law, tolerances, physical motor stop procedure and battery cutoff with the lab operator. Set `lab.survey_verified = true` only after that survey. Set the center offset, axis and heights to match the measured clear lane. Each flight reads a fresh full layout and checks the plan again before arm. A track change requires another accepted plan.

```bash
python scripts/hardware_timing.py preflight --config lab_rig.toml --controller straight_line_shuttle.py --axis x
python scripts/hardware_timing.py flight --config lab_rig.toml --controller hover_hold.py --telemetry timing --pack pack-A
python scripts/hardware_timing.py flight --config lab_rig.toml --controller straight_line_shuttle.py --axis x --pack pack-A
```

`vertical_step_response.py`, `straight_line_shuttle.py --axis y` and `figure_eight_tracking.py` run independently. Keep the figure-eight sortie for validation. Use `--notes` to save the weighed configuration, firmware/ESC versions, marker setup and any interventions.

The flight command starts the host trace and waits for rosbag subscriptions, connects the radio and starts supported onboard blocks before it arms. A successful preflight writes the clearance report and its top and side views. The controller brakes, returns within the checked route and descends on the measured pad. Ctrl-C during excitation requests that same recovery while ROS is still available. If fresh tracking or a checked recovery is unavailable, the launcher exits to the wrapper's emergency stop. Use the lab's physical recovery procedure on link loss. Recording continues until teardown.

## Race laps

The two frozen Level 2 variants are `attitude_mpcc_v3_safe.py` and `attitude_mpcc_v3.py`. Identify which variant and pace the rig has previously demonstrated. Set `race.qualification_id`, `race.qualified_controller`, the qualified motion limits and the recovery height separately for each run. Supply a planned or previously flown lap at decision cadence. The NPZ contains `pos`, `vel`, `t` (seconds), `n_gates_passed`, the controller filename and `source` (`flight` or `simulation`). The simulator's `--race_tape` option writes this format.

```bash
python scripts/hardware_timing.py preflight --config lab_rig.toml --controller attitude_mpcc_v3_safe.py --race-tape moderate.npz --telemetry racing
python scripts/hardware_timing.py flight --config lab_rig.toml --controller attitude_mpcc_v3_safe.py --race-tape moderate.npz --telemetry racing --pack pack-A
```

A complete tape must fit the current layout, including braking, return and descent. Only the scheduled opening is available during its crossing. Skip a rejected pace or omit both if all openings must remain closed. Use a separate launch per lap and the same telemetry profile at comparable loaded pack voltage. With the example stopping bound, both rehearsed race laps were rejected on braking clearance.

## Rehearse and reopen

```bash
python scripts/hardware_timing.py bench-command --fake --duration 60
python scripts/hardware_timing.py bench-command --fake-ros --duration 60
python scripts/hardware_timing.py flight --fake --controller hover_hold.py
python scripts/sim.py --config=hardware_timing.toml --controller=straight_line_shuttle.py --axis=y --render=False
python scripts/sim.py --config=hardware_timing.toml --controller=straight_line_shuttle.py --render=False --axis=x --abort_at=9.0
python scripts/sim.py --config=hardware_timing.toml --controller=attitude_mpcc_v3_safe.py --render=False --race_tape=moderate.npz
python -m benchmarks.hardware_timing --duration 60
python scripts/analyze_hardware_timing.py logs/hardware_timing/RUN_ID
```

`--fake` replaces radio and motion with an in-process fixture. Fake flight follows the reference exactly. Crazyflow exercises the feedback law against simulated dynamics. `--fake-ros` uses synthetic ROS publishers, the production connector, a real ROS bag and fake radio on isolated topics.

The launcher prints its unique run directory under `logs/hardware_timing/`. Inspect `manifest.json`, `summary.json`, `reversal.svg` and the decision-aligned `replay.jsonl`. Raw files retain per-producer events, both observation snapshots, host issue and return, raw device ticks, units, clock anchors and missing channels. Each timing and racing profile requests a separate 100 ms battery block, preferring `pm.vbat` (V) and falling back to `pm.vbatMV` (mV). The summary reports valid volts and achieved intervals. Missing or silent battery telemetry precludes voltage-matched comparison. A sampled decoded target with clock anchors can bracket an edge. Exact onboard first use and independently measured mechanical RPM need corresponding device evidence.
