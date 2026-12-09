# Run 20261208-122621

Run 19a (level 3): fine-tune of run 17b (final; 96.0% at 5.08 s on level 2) on fully random layouts (level3.toml). Zero-shot 18b on level 3: 0% finished, 84% of courses fail before the first gate. Normal noise (17b's sigma 0.75/0.17/0.17, ent_coef 0.01). Reward as 17b: crash -30, hover cutoff 5 s at -30, plain L2 progress. Pole inputs unchanged (all 4 in ID order). Mid-air route starts now follow each world's own layout (fixed in racer_env). Parallel to 19b (from scratch): does the level-2 policy help as a start?

- Started: 2026-12-08 12:26
- Resumed from: runs/racer/20261125-112343
- Config: level3.toml
- Settings changed on the command line: resume=runs/racer/20261125-112343, config=level3.toml, air_start_frac=0.8, crash_penalty=30, stall_time=5, stall_penalty=30, height_weight=1, total_timesteps=150000000
- Continued: 2026-12-08 14:12 from iteration 110

## Stopped (2026-12-08 15:31, iteration 194)
Stopped to free cores for run 19d. Level-3 evals (512 courses): it50 0%, it100 0%, it150 0.4% (median 9.94 s); thrust noise grew 0.76 -> ~1.5. Starting from the level-2 policy did not help; 19c (from scratch) was at 4.5% / 7.52 s at it150.
