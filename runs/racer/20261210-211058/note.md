# Run 20261210-211058

Run 27 (level 3, from scratch): run 26 in WORLD axes. Inputs (112) as run 26 but in world x/y/z, and the target gate's ID slot switched off (corners 10 m on every axis, flag -1, left out of the normalization statistics), so the target is only the target block and never also an obstacle slot. Yaw as run 26: yaw-rate output (setpoint offset as input); roll/pitch outputs are world tilts, turned into the commanded heading. Reward and rules as run 26 incl. nose toward the target 0.02 and nose along the velocity 0.1. Starts as run 26's final setup: 80% mid-air, random headings, failure-weighted legs; of the mid-air starts 30% front, 15% pass, 30% pole.

- Started: 2026-12-10 21:10
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, device=cpu, num_envs=4096, num_steps=64, total_timesteps=150000000, heading_frame=False, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True, body_rates=True, exit_gate=1.5, shared_encoders=True, hidden=256, privileged_critic=True, height_weight=4, crash_penalty=10, any_gate_crash=True, ceiling=1.55, exit_dist=0.1, ent_coef=0.01, sigma_max=(0.5, 0.25, 0.25, 0.25), failure_starts=0.5, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.02, velocity_heading_coef=0.1, pole_start_frac=0.3, pass_start_frac=0.15, skip_target_slot=True

- Stopped by the user's call 2026-12-11 09:52 at iteration 479/572 (evals: it 300 1.0%, it 350 4.3%, it 400 5.9%, it 450 9.8%; ~150 iterations behind run 26). Last checkpoint kept.
