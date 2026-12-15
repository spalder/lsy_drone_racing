# Run 20261211-100337

Run 26h: reward experiment, fine-tune of 26g (final). Less reward for closing distance (progress 2 instead of 5), crash -60 (was -30), hover cutoff 5 s at -60 (as costly as a crash, so hovering never pays), gate and finish bonus 20 (were 10); heading, velocity heading and smoothness terms scaled x0.4 with progress; pole penalty 1.0 from 0.5 m kept. 26g's starts (approach 0.5). 40M steps, learning rate 1e-4. Pair: 26i (stronger).

- Started: 2026-12-11 10:03
- Resumed from: runs/racer/20261210-222737
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, device=cpu, num_envs=4096, num_steps=64, heading_frame=True, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True, body_rates=True, exit_gate=1.5, shared_encoders=True, hidden=256, privileged_critic=True, height_weight=4, any_gate_crash=True, ceiling=1.55, exit_dist=0.1, ent_coef=0.01, sigma_max=(0.5, 0.25, 0.25, 0.25), failure_starts=0.5, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.008, velocity_heading_coef=0.04, pole_start_frac=0.1, pass_start_frac=0.15, resume=runs/racer/20261210-222737, total_timesteps=40000000, crash_penalty=60, stall_time=5, stall_penalty=60, sigma_scale=1.0, learning_rate=0.0001, pole_coef=1.0, pole_margin=0.5, approach_start_frac=0.5, front_start_frac=0.2, progress_coef=2, gate_bonus=20, finish_bonus=20, rate_coef=0.004

- Stopped by the user 2026-12-11 12:58 at iteration 85/152. Eval it 50: finished 41.2% crashed 58.2% illegal gate 0.4% timeout 0.2% | lap median 7.12 s, best 5.80 s . Last checkpoint kept.
