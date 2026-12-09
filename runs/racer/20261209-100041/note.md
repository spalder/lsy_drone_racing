# Run 20261209-100041

Run 24 (level 3, v2 design, from scratch): run 20's inputs (target-gate frame, target + next gate, 2 nearest poles, 2x256) plus a fixed previous-gate block (gate passed last, with a present flag) and body rates; virtual exit gate 1.5 m behind the last gate on the last pass (61 inputs). Reward: plain L2 progress (height weight 1); after each pass, progress counts toward a point 0.1 m behind the passed gate until the drone is 0.1 m past its plane (exit shaping); crash/wall and 5 s hover cutoff penalties ramp from -10 to -30 over iterations 100-250. Training: entropy bonus 0.001, noise std capped at 0.5/0.25/0.25, asymmetric critic with privileged inputs (true gate/pole poses, pass index, hover timer, exit phase, penalty; 98 inputs), mid-air starts move toward the target gate at U(0, 3) m/s, half of the start legs weighted by recent failure rate per pass. Baseline: run 20 final 49.2 pct at 6.30 s.

- Started: 2026-12-09 10:00
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, gate_frame=True, hidden=256, nearest_poles=2, prev_gate=True, body_rates=True, exit_gate=1.5, exit_dist=0.1, height_weight=1, crash_penalty=30, stall_time=5, stall_penalty=30, penalty_start=10, penalty_ramp=(100, 250), ent_coef=0.001, sigma_max=(0.5, 0.25, 0.25), privileged_critic=True, air_start_speed=3, failure_starts=0.5, air_start_frac=0.8, total_timesteps=150000000
- Continued: 2026-12-09 11:38 from iteration 100
- Continued: 2026-12-09 12:16 from iteration 140

## Stopped (2026-12-09 12:34, iteration 160)
Stalled: level-3 evals it50 0%, it100 4.9%, it150 4.9% (run 20: 16, 22, 35%). Exploration noise collapsed (sigma 0.20/0.08/0.09 with entropy 0.001), height weight 1 hurt the ground takeoff (140 of 487 failures before gate 1 at it150), fast starts made episodes short. The architecture parts (privileged critic, previous gate, body rates, exit shaping, weighted legs) are kept in run 25 with run 20's from-scratch settings.
