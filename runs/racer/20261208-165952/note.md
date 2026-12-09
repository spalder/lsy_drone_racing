# Run 20261208-165952

Run 20 (level 3): from scratch, like 19c (2 nearest poles, original scratch reward: crash -10, height weight 4, no hover cutoff, 80% mid-air starts) but with two changes: observations and roll/pitch actions in the target-gate frame (origin at the drone, x through the target gate in its pass direction, z up; racer_core.frame_yaw), and 2x256 networks instead of 2x128. Compare with 19c's evals at the same iterations (19c: it100 3.5%, it200 5.5%, it300 9.2% at 7.36 s).

- Started: 2026-12-08 16:59
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, gate_frame=True, hidden=256, nearest_poles=2, air_start_frac=0.8, total_timesteps=150000000
- Continued: 2026-12-08 23:19 from iteration 170
- Continued: 2026-12-08 23:31 from iteration 170
