# Run 20261210-222737

Run 26g: fine-tune of 26f (final, it 190) with a much stronger POLE CLEARANCE penalty: 1.0 per step x linear from 0.5 m (drone to pole axis, xy) down to contact (0.085 m); 26f had 0.2 from 0.35 m and did not reduce pole crashes (70% of crashes, mostly flying at known poles at ~3 m/s). Otherwise 26f's settings: crash -30, hover cutoff 5 s / -30, learning rate 1e-4, 50M steps; 26f's action noise kept (sigma_scale 1).

- Started: 2026-12-10 22:27
- Resumed from: runs/racer/20261210-175801
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, device=cpu, num_envs=4096, num_steps=64, heading_frame=True, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True, body_rates=True, exit_gate=1.5, shared_encoders=True, hidden=256, privileged_critic=True, height_weight=4, any_gate_crash=True, ceiling=1.55, exit_dist=0.1, ent_coef=0.01, sigma_max=(0.5, 0.25, 0.25, 0.25), failure_starts=0.5, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.02, velocity_heading_coef=0.1, pole_start_frac=0.3, pass_start_frac=0.15, resume=runs/racer/20261210-175801, total_timesteps=50000000, crash_penalty=30, stall_time=5, stall_penalty=30, sigma_scale=1.0, learning_rate=0.0001, pole_coef=1.0, pole_margin=0.5

## Supervision (requested by the user, 2026-12-11 01:15): from it 100, change rewards and/or training
## as fits the current crashes
Prepared before the it-100 data: --approach_start_frac (commit above), starts on a leg 1-2.5 m
before its pole flying at the target. Analysis so far (26f final vs 26g it 50, 512 eval courses):
pole crashes 244 / 239, 179 on the same course; crashed-on poles a median 1.0 m before the target
gate and 0.5 m off its axis; neither pole penalty (0.2, 1.0) moved them.
Rules set before seeing it 100: if poles are still > 200 crashes -> approach starts 0.3 of the
mid-air starts and pole starts down to 0.1 (the old ones are partly undodgeable), and extend to 75M
steps (286 its) so the change gets training time before the learning rate reaches 0. If pole
crashes fall below 200 -> no change (the penalty works, let it run).

### Checkpoint it 100 (2026-12-11 02:05)
Eval: finished 37.9% (it 50: 36.5%), crashed 60.7%, illegal 1.0%, median lap 6.70 s, best 5.52 s.
Failures by pass: 42 / 83 / 78 / 51 / 64. Crash check: poles 233 of 312 crashes (74.7%; it 50: 239),
target gate side posts 45, next gate stand 9.
Rule: poles > 200 -> --approach_start_frac 0.3 --pole_start_frac 0.1 --total_timesteps 75000000
(286 its; learning rate at it 111: 6.2e-5 instead of 4.2e-5). Mid-air mix: front 30%, pass 15%,
pole 10%, approach 30%, route 15%. Applied from the it 110 checkpoint (runs/racer/restart_26g_it110.sh).
- Continued: 2026-12-11 02:09 from iteration 110, changed: approach_start_frac=0.3, pole_start_frac=0.1, total_timesteps=75000000
Rules for it 150, set before its data (approach starts have had 40 iterations): pole crashes
< 200 -> no change (approach starts work); 200-230 or completion up >= 2 points -> no change, more
time (next check it 200); > 230 and completion not up -> approach starts 0.5 (front 0.2, pass 0.15,
pole 0.1, route 0.05).

### Checkpoint it 150 (2026-12-11 03:50)
Crash check: finished 36.1% (1 with an illegal crossing), crashed 63.7%; poles 247 of 326 crashes
(75.8%; it 100: 233), target gate side posts 51. Failures by pass: 51 / 82 / 84 / 53 / 56.
Rule: poles > 230 and completion not up (37.9% -> ~36%) -> approach starts 0.5, front starts 0.2
(pass 0.15, pole 0.1, route 0.05). Applied from the it 160 checkpoint (runs/racer/restart_26g_it160.sh).
Note: three pole interventions (penalty 0.2, penalty 1.0, approach starts 0.3) have not moved pole
crashes (~230-250 per 512 courses since run 26 it 300).
Pole sensitivity (2026-12-11 04:00): in states with a pole 0.3-1.2 m ahead within 0.25 m of the flight
line, moving that pole 3 m behind the drone changes the roll/pitch command by a median 2.8 deg (90%:
5.4 deg); shifting the target gate 0.3 m sideways changes it by 22.8 deg. Run 20: 2.6 / 6.2 vs 20.6 deg;
run 25: 1.6 / 3.4 vs 23.3 deg. No policy has learned to react to poles; pole crashes (~230-250 per 512
courses) are the courses where a pole stands on the flown line. Proposed: an avoidance waypoint
(geometric detour target beside a pole on the line to the gate) as the target input.
- Continued: 2026-12-11 03:50 from iteration 160, changed: approach_start_frac=0.5, front_start_frac=0.2
Rules for it 200, set before its data: pole crashes < 220 or pole sensitivity clearly up (median
> 6 deg, from 2.8) -> no change, the approach starts work; otherwise no further start changes either
(starts are at their useful maximum) and the run finishes as is; the next lever is an avoidance
waypoint (needs the user's go-ahead).

### Checkpoint it 200 (2026-12-11 05:35)
Eval: finished 39.1% (best of the run 26 line; it 150: 35.9%), illegal 0.0%, median lap 6.80 s,
best 5.68 s. Failures by pass: 41 / 88 / 89 / 43 / 51. Crash check: poles 230 of 311 crashes (74%;
it 150: 247), target gate side posts 40. Pole sensitivity: median 2.6 deg (90%: 5.4) vs 24.1 deg for
the gate shift -> unchanged.
Rule: poles >= 220 and sensitivity not up -> no change; 26g finishes as is (it 286). Next lever:
avoidance waypoint (awaiting the user).

### Final (it 286, 2026-12-11 08:00)
Evals: it 50 36.5%, it 100 37.9%, it 150 35.9%, it 200 39.1%, it 250 41.6% (best), final 39.1% (median
lap 6.87 s, best 5.46 s, illegal 0.0%). The run 26 line's best: it 250 snapshot (actor_it250.npz).
Run 20: 42.8%. Pole crashes stayed ~230-250 per 512 courses throughout; the policy does not react to
poles (sensitivity ~2.6 deg).
