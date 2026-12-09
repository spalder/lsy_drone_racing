# Run 20261208-122624

Run 19b (level 3): from scratch on fully random layouts (level3.toml), no fixed-track stage. New pole input: the 2 nearest poles by xy distance, nearest first, each with its unrevealed flag (44 inputs instead of 50). Reward and starts as 19a (17b recipe: crash -30, hover cutoff 5 s at -30, plain L2 progress, 80% mid-air starts). Parallel to 19a (fine-tune of 17b). If it only hovers early on, fall back to the original scratch reward (crash -10, height weight 4, no cutoff).

- Started: 2026-12-08 12:26
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, nearest_poles=2, air_start_frac=0.8, crash_penalty=30, stall_time=5, stall_penalty=30, height_weight=1, total_timesteps=150000000

## Stopped (2026-12-08, iteration ~10)
Hover trap: gates 0.00, stall rate 0.15 -> 0.59 while crashes fell 0.93 -> 0.32. At gamma 0.99 the -30 cutoff 5 s ahead is worth ~-2.4 now, an immediate crash -30. Restarted as run 19c with the original scratch reward (crash -10, height weight 4, no cutoff).
