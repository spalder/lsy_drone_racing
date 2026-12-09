# Run 20261208-153024

Run 19d (level 3): from run 19c (scratch, 2 nearest poles; checkpoint of iteration 180; 4.5% finished at 7.52 s median on level 3 at it150, 95% of courses end in a crash). Switch to the 17b reward: crash -30 (also gate wall), hover cutoff 5 s at -30, plain L2 progress (height weight 1). As on level 2 run 14 -> 15a (44% -> 92%). 19c keeps running unchanged as the control. Replaces 19a (fine-tune of 17b), stopped at 0.4%.

- Started: 2026-12-08 15:30
- Resumed from: runs/racer/20261208-125410
- Config: level3.toml
- Settings changed on the command line: resume=runs/racer/20261208-125410, config=level3.toml, nearest_poles=2, air_start_frac=0.8, crash_penalty=30, stall_time=5, stall_penalty=30, height_weight=1, total_timesteps=100000000
- Continued: 2026-12-08 16:03 from iteration 40

## Stopped (2026-12-08 16:59, iteration 115)
Stopped by the user to free cores for run 20 (target-gate frame, 2x256). Level-3 evals (512 courses): it50 7.0% (7.94 s), it100 10.5% (8.53 s). 19c at it300: 9.2% (7.36 s), so the stricter reward was about even on completion and ~1 s slower.
