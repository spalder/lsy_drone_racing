# Run 20261210-175801

Run 26f: fine-tune of run 26 (final, it 572; see its note.md for the design and the supervision log). Same inputs, reward, rules and starts (velocity heading 0.1, pole starts 0.3, pass starts 0.15) with crash -30, hover cutoff 5 s / -30, action noise x 0.5, learning rate 1e-4, 50M steps, and a POLE CLEARANCE penalty: 0.2 per step x linear from 0.35 m (drone to pole axis, xy) down to contact (0.085 m).

- Started: 2026-12-10 17:58
- Resumed from: runs/racer/20261209-192847
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, device=cpu, num_envs=4096, num_steps=64, heading_frame=True, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True, body_rates=True, exit_gate=1.5, shared_encoders=True, hidden=256, privileged_critic=True, height_weight=4, any_gate_crash=True, ceiling=1.55, exit_dist=0.1, ent_coef=0.01, sigma_max=(0.5, 0.25, 0.25, 0.25), failure_starts=0.5, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.02, velocity_heading_coef=0.1, pole_start_frac=0.3, pass_start_frac=0.15, resume=runs/racer/20261209-192847, total_timesteps=50000000, crash_penalty=30, stall_time=5, stall_penalty=30, sigma_scale=0.5, learning_rate=0.0001, pole_coef=0.2, pole_margin=0.35
