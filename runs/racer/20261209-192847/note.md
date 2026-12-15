# Run 20261209-192847

Run 26 (level 3, from scratch, GPU): run 25's design (111 inputs + yaw setpoint offset = 112: velocity, attitude, body rates, target corners, next gate relative to the target with a virtual exit gate on the last pass, 4 gates and 4 poles in ID slots, pass one-hot; shared gate/pole encoders; privileged critic) in the drone's HEADING frame (x along the nose, z up). Outputs [thrust, roll, pitch, yaw rate]: attitude command whose yaw setpoint moves at up to pi rad/s (yaw over the full circle). Reward: run 20's from-scratch settings (progress 5, height weight 4, crash -10, gate wall) + nose toward the target gate (0.02 per step x (cos - 1)) + exit shaping 0.1 m; crashes also for flying through any gate other than the target's pass and for flying above the poles (1.55 m). Mid-air starts face a random direction. Pair: 26b (body rates).

- Started: 2026-12-09 19:28
- Resumed from: scratch
- Config: level3.toml
- Settings changed on the command line: config=level3.toml, device=cpu, num_envs=4096, num_steps=64, total_timesteps=150000000, heading_frame=True, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True, body_rates=True, exit_gate=1.5, shared_encoders=True, hidden=256, privileged_critic=True, height_weight=4, crash_penalty=10, any_gate_crash=True, ceiling=1.55, exit_dist=0.1, ent_coef=0.01, sigma_max=(0.5, 0.25, 0.25, 0.25), failure_starts=0.5, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.02

## Supervision (requested by the user, 2026-12-09)
Run 26 on this machine's CPU (rl3 settings, CPU batch 4096 x 64, 572 iterations). At iterations
200, 300, 400 and 500: evaluate the snapshot (eval_loop) and run scripts/crash_check.py, identify the
most common failure modes, then decide whether to change the training and record the decision and
the reasons here. Changes are applied by restarting from the latest checkpoint with --continue_run.
Prepared (off unless enabled): --pass_start_frac (starts just behind the gate just passed, moving on
along its axis) and --pole_start_frac (starts with the target leg's pole in the way), both at
U(--targeted_start_speed) m/s.
Decision criteria, fixed before seeing data (at most two changes per checkpoint, so effects stay
attributable):
- Poles cause > 40% of crashes, or > 30% on one leg: add pole starts (--pole_start_frac 0.15).
- The gate just passed (frame, stand) or illegal crossings make up > 15% of failed courses, or one
  leg holds > 35% of all failures: add pass starts (--pass_start_frac 0.15).
- Completion gains < 3 points over the last 100 iterations while > 60% of courses crash: from it 300
  on, ramp crash/wall/rule penalties toward -30 with a 5 s hover cutoff (as run 14 -> 15a on level 2).
- Laps reliable but slow (median > 7 s at >= 40% completion): no change to starts; consider lower
  noise (--sigma_scale 0.5 on a resume) only near the end.
- Otherwise: no change.
- Continued: 2026-12-09 22:52 from iteration 110, changed: velocity_heading_coef=0.02

### Checkpoint it 200 (2026-12-10 11:30)
Eval (crash_check, 512 courses, seed 0): finished 4.5% (23; 2 with an illegal crossing -> ~4.1%
under the gate rule), crashed 94.1%. Crashes (482): poles 37.8% (leg to gate 2: 68 = 55% of that
leg), target gate side posts 44.4% (all legs, 58 right after takeoff), gate just passed 15.6%
(bottom bar / stand after gate 2 on the descent, frame on the return to gate 2), illegal crossings
in 1.6% of courses. Failures by pass: 92 / 123 / 137 / 73 / 57.
Criteria: pole starts triggered (> 30% on one leg); pass starts triggered (15.6% > 15%); penalty
ramp not checked before it 300. Side-post crashes are not covered by a criterion; in runs 20/25
they shrank with training, poles stayed (62-64% of final crashes), so no extra change for them.
Decision: --pole_start_frac 0.15 --pass_start_frac 0.15 (targeted speed U(1, 3) m/s). Mid-air
mix: front 30%, pass 15%, pole 15%, route 40%. Applied from the it 210 checkpoint.
- Continued: 2026-12-10 11:41 from iteration 210, changed: pole_start_frac=0.15, pass_start_frac=0.15

### User request (2026-12-10, between checkpoints)
Yaw check of the it ~210 actor on the eval courses: the yaw-rate output never saturates (|a3| median
0.13, 90% 0.41; setpoint lead never at the 29 deg cap; actual yaw rate median 23 deg/s), and the
nose is a median 45 deg off the horizontal velocity (> 90 deg 36% of the time). The policy chooses
not to turn: 0.02 per step for flying backwards is small next to ~0.2 per step of progress.
Decision (user): --velocity_heading_coef 0.1 from the it 220 checkpoint (backwards then costs about
half of the progress reward at 2 m/s). Note: applied 10 iterations after the pole/pass starts, so
the it 300 eval reflects both changes together.
- Continued: 2026-12-10 11:51 from iteration 220, changed: velocity_heading_coef=0.1

### Checkpoint it 300 (2026-12-10 13:10)
Eval: finished 14.1% (it 200: 4.1%, it 250: 9.4%), crashed 83.2%, illegal 1.6%, median lap 6.87 s,
best 4.96 s. Failures by pass: 66 / 104 / 119 / 65 / 86.
Crash check (428 crashes): poles 51.2% (219, it 200: 182; legs to gates 2 and 3: 61 + 70), target
gate side posts 30.2% (129, it 200: 214), gate just passed 17.1% (73, it 200: 75; on the return to
gate 2: side posts of gate 4 right after the turn, 23).
Yaw (eval courses, airborne): nose vs horizontal velocity median 26 deg (it ~210: 45), > 90 deg
24.8% (36%); yaw-rate output 90% 0.61, never saturated; actual yaw rate 90% 109 deg/s (73).
Criteria: poles > 40% and gate just passed > 15% -> both start types are already on (since it 210);
completion +10 points in 100 iterations -> no penalty ramp. Decision: no change. Everything is
improving, and a change now would muddle the effect of the it 210/220 changes.
Watch at it 400: if poles are still > 50% of crashes, raise --pole_start_frac to 0.3.

### Checkpoint it 400 (2026-12-10 15:00)
Eval: finished 23.6% (it 300: 14.1%, it 350: 20.5%), crashed 75.8%, illegal 0.6%, median lap
6.76 s, best 5.14 s. Failures by pass: 52 / 102 / 102 / 64 / 71 (it 350: return leg 95).
Crash check (389 crashes): poles 57.1% (222; it 200/300: 182/219, flat while the rest fall; legs
to gates 2 and 3: 67 + 66, descending at -0.2 m/s), target gate side posts 28.5% (111; it 300:
129), gate just passed 11.3% (44; it 300: 73 -> pass starts work).
Yaw: nose vs velocity median 22 deg, > 90 deg 20.7% (it 300: 26 deg, 24.8%); yaw-rate output 90%
0.78, >= 0.9 2.6%, never saturated; actual yaw rate 90% 137 deg/s.
Criteria: poles still > 50% (rule set at it 300) -> --pole_start_frac 0.3; gate just passed now
< 15%, pass starts kept at 0.15 (they work); completion +9.5 points in 100 iterations -> no penalty
ramp. Mid-air mix: front 30%, pass 15%, pole 30%, route 25%. Applied from the it 410 checkpoint.
- Continued: 2026-12-10 15:04 from iteration 410, changed: pole_start_frac=0.3

### Checkpoint it 500 (2026-12-10 16:45)
Eval: finished 26.8% (it 400: 23.6%, it 450: 28.1%), crashed 72.9%, illegal 0.4%, median lap
6.42 s (it 450: 6.64 s), best 5.26 s. Failures by pass: 57 / 90 / 103 / 54 / 71.
Crash check (373 crashes): poles 59.0% (220; it 200-400: 182 / 219 / 222 -> pole starts at 0.3
for 90 iterations did not reduce them), target gate side posts 24.7% (92), gate just passed 13.1%.
Yaw: nose vs velocity median 22 deg, > 90 deg 19.9%; yaw output >= 0.9 5.9%, never saturated.
Criteria: completion +3.2 points in 100 iterations (>= 3, but flat over the last 50, within the
eval's +-2 points) -> no penalty ramp inside this run; no further pole starts (no effect).
Decision: no change; finish the 572 iterations (learning rate anneals to 0). Then fine-tune 26f
from the final checkpoint: run 26's settings (incl. velocity heading 0.1, pole 0.3, pass 0.15)
with crash -30, hover cutoff 5 s / -30, sigma x 0.5, learning rate 1e-4, 50M steps (190 its).
Its full command line is in 26f's note.md (checked against this run's checkpoint args: only the
intended differences). Started automatically when this run finishes.

### 26f change (user request, 2026-12-10 17:00, before 26f started)
26f also gets a pole clearance penalty: --pole_coef 0.2 --pole_margin 0.35, i.e. per step 0.2 x
clip((0.35 - d) / (0.35 - 0.085), 0, 1) with d the xy distance from the drone to the nearest pole
axis (contact at ~0.085 m: pole radius 0.015 + drone reach ~0.07). Poles were 59% of crashes at it
500 and flat at ~220 since it 200; the only pole signal so far was the crash itself.

### Final (it 572, 2026-12-10 17:50)
Eval: finished 31.6% (it 550: 31.2%), crashed 68.0%, illegal 0.4%, median lap 6.52 s, best 5.42 s.
Failures by pass: 50 / 82 / 92 / 57 / 69. Run 25 final 27.9%, run 20 final 42.8% (gate rule).
26f and run 27 launch jobs were stopped by Claude Code under memory pressure (17:2x); not started.

### 26f result (2026-12-10 21:15)
26f (runs/racer/20261210-175801) evals: it 50 32.6%, it 100 35.4%, it 150 38.3%, final 36.5% (median
lap 6.64 s, best 5.20 s). +5 to +7 points over run 26 final; run 20 42.8%. Pole crashes at it 100: 231
(70% of crashes, not reduced by the clearance penalty 0.2); 59% within 0.3 s of the pole reveal at a
median 3.0 m/s, and in 55% the nominal pole was itself on the path (the policy flies at known poles).
Run 27 started 21:10 (runs/racer/20261210-211058), after 26f, via runs/racer/chain_26f_27.sh.
