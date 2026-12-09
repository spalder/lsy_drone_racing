# Run 20261125-153836

Run 18a: from run 17b (final, iteration 190; 96.0% at 5.08 s on level 2). Only change: failure costs halved, crash penalty -30 -> -15 (also invisible gate wall) and hover cutoff penalty -30 -> -15 (still equal, so waiting is not safer than crashing). Goal: faster laps (target < 4 s) by trading some success; 17b keeps wide margins near poles and flies the gate 2 -> 3 leg almost flat. Parallel to 18b (low-noise fine-tune).

- Started: 2026-11-25 15:38
- Resumed from: runs/racer/20261125-112343
- Config: level2.toml
- Settings changed on the command line: resume=runs/racer/20261125-112343, config=level2.toml, air_start_frac=0.8, stall_time=5, height_weight=1, crash_penalty=15, stall_penalty=15

## Result (2026-11-25)
Level 2, ground start, 1024 courses (seeds 0-3), final checkpoint (iteration 190, 109 min, parallel to 18b):
93.1% finished, median lap 4.70 s, best 4.30 s. Failures: pass 0: 2, 1: 20, 2: 14, 3: 19, 4: 16.
Snapshots (512 courses, seeds 0-1): actor_it50.npz 88.1% at 4.76 s, actor_it100.npz 90.5% at 4.71 s.
Halving the crash penalty is the weaker lever: slower and less safe than 18b (low noise).
