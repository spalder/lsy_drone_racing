# Run 20261208-175131

Run 21 (level 3): from scratch, exactly run 20 (target-gate frame, 2x256, 2 nearest poles, original scratch reward: crash -10, height weight 4, no hover cutoff, 80% mid-air starts) plus the 2 nearest other gates (not target or next) as obstacle inputs: 4 inner corners + unrevealed flag each, nearest first (70 inputs). Goal: fewer crashes into gates the drone could not see. Compare with run 20 at the same iterations.

- Started: 2026-12-08 17:51
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, gate_frame=True, hidden=256, nearest_poles=2, nearest_gates=2, air_start_frac=0.8, total_timesteps=150000000

## Stopped (2026-12-08 21:16, iteration 103)
Replaced by run 22 (all gates and poles + last action), at the user's request. Level-3 evals (512 courses): it50 6.8% (8.32 s), it100 18.0% (7.66 s); run 20 at the same iterations: 16.0%, 22.3%. Slower start than run 20, but catching up.
