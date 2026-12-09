# Run 20261208-211652

Run 22 (level 3): from scratch, run 20 (target-gate frame, 2x256, original scratch reward: crash -10, height weight 4, no hover cutoff, 80% mid-air starts) with all obstacles and the last command as inputs: target + next gate blocks, the 3 other gate blocks by distance (all gates; on non-final passes the 3rd slot repeats the target or next gate), all 4 poles sorted by distance, and the previous command [a_c, roll, pitch] in the gate frame (92 inputs). Crash check of run 20 (~it130): poles 54%, the gate just passed 33%. Replaces run 21 (it100: 18.0% vs run 20's 22.3%).

- Started: 2026-12-08 21:16
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, gate_frame=True, hidden=256, nearest_poles=4, nearest_gates=3, last_action=True, air_start_frac=0.8, total_timesteps=150000000
- Continued: 2026-12-08 23:19 from iteration 20
- Continued: 2026-12-08 23:31 from iteration 20
