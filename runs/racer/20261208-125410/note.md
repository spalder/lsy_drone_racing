# Run 20261208-125410

Run 19c (level 3): from scratch on fully random layouts (level3.toml), no fixed-track stage. Pole input: the 2 nearest poles by xy distance, nearest first, each with its unrevealed flag (44 inputs). Original scratch reward (defaults: crash -10, height weight 4, no hover cutoff, wall on, +10 per gate), 80% mid-air starts. Replaces 19b, which used the 17b reward from scratch and fell into hovering within 10 iterations. Plan: switch to the 17b reward (crash/cutoff -30, height weight 1) once it passes gates reliably, as on level 2 (run 14 -> 15a). Parallel to 19a (fine-tune of 17b).

- Started: 2026-12-08 12:54
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, nearest_poles=2, air_start_frac=0.8, total_timesteps=150000000
- Continued: 2026-12-08 14:12 from iteration 100

## Stopped (2026-12-08 17:51, iteration 372)
Stopped by the user to run 21. Level-3 evals (512 courses): it50 1.0%, it100 3.5%, it150 4.5%, it200 5.5%, it250 7.0%, it300 9.2% (7.36 s), it350 9.0% (7.03 s); progress had stalled. Run 20 (target-gate frame, 2x256) reached its ground-finish rate by iteration ~45.
