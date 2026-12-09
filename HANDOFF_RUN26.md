# Handoff: runs 26 and 26b on the 4090

Branch `rl3`, written 2026-12-09. Everything below was tested on the CPU machine (Apple Silicon,
no CUDA). The GPU path has **not** run on a GPU yet. The first step is a benchmark that checks it.

## Quick start

```bash
git fetch origin && git checkout rl3
pixi install -e gpu-tests                                  # JAX with CUDA 12 + PyTorch 2.8 + sim
.pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py       # 1. GPU used? how fast?
scripts/train_run26.sh                                     # 2. start runs 26 and 26b (detached)
setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 &       # 3. evaluate snapshots as they appear
tail -f runs/racer/level3_evals.txt                        # 4. results
```

## What runs 26 and 26b are

Both train from scratch on `config/level3.toml` (random layouts). They differ only in the control
interface:

| | Run 26 | Run 26b |
|---|---|---|
| Control | attitude `[roll, pitch, yaw, thrust]` (the real drone's interface) | body rates `[wx, wy, wz, thrust]` (sim only) |
| Policy outputs | thrust, roll, pitch, **yaw rate** (up to π rad/s; the controller integrates a yaw setpoint) | thrust, roll rate, pitch rate (up to 10 rad/s), yaw rate (π rad/s) |
| Policy rate | 50 Hz | 100 Hz (γ 0.995, GAE λ 0.975, per-step costs halved) |
| Inputs | 112 (111 + the yaw setpoint's offset from the heading) | 111 |

Shared design:

- **Frame:** the drone's **heading frame** (x along the nose, projected horizontal; z up). It turns
  with the drone, so nothing jumps at gate passes. The drone can now face any direction: the env's
  yaw command range was widened from ±90° to ±180° (`envs/race_core.py`).
- **Inputs** (run 25's design): velocity, attitude, body rates; target gate corners relative to the
  drone; the next gate's corners **relative to the target's** (a virtual exit gate 1.5 m behind the
  last gate on the last pass); **all 4 gates and all 4 poles in fixed ID slots**; the pass index
  (one-hot).
- **Policy:** one shared encoder for the 4 gate slots and one for the 4 pole slots
  (13 or 3 → 64 → 32, same weights per slot, kept in slot order), then 2×256. The critic is a
  plain 2×256 with privileged inputs (true gate/pole poses, pass index, hover timer, exit phase,
  penalty).
- **Reward** (run 20's from-scratch settings): progress toward the target gate ×5 (height ×2),
  +10 per gate, crash −10. Additions:
  - a reward for the nose pointing at the target gate (0.02 per step × (cos − 1));
  - exit shaping: right after a pass, progress counts toward a point 0.1 m behind the passed gate.
- **Rules that end an episode as a crash:**
  - collisions;
  - crossing the target gate's plane outside the opening (the gate wall);
  - **flying through any gate except as the target's pass** (backwards, or a gate that isn't the
    target yet);
  - **flying above the poles (1.55 m)**.
- **Training:**
  - 16,384 worlds × 32 steps = 524,288 samples per iteration, 500M steps (about 950 iterations);
  - entropy bonus 0.01 with a σ cap (0.5/0.25/0.25/0.25);
  - 80% mid-air starts, facing a random direction, half of the start legs weighted by recent
    failure rate.

The exact command lines are in `scripts/train_run26.sh`. Each run's `note.md` lists them too.

## 1. Machine setup

- Linux x86-64 with an NVIDIA driver for CUDA 12: `nvidia-smi` shows "CUDA Version: 12.x" or newer.
- [pixi](https://pixi.sh). `pixi install -e gpu-tests` installs everything from `pixi.lock`:
  `jax[cuda12]`, `torch==2.8.0` (CUDA wheels from PyPI), crazyflow and the rest.
- Check: `.pixi/envs/gpu-tests/bin/python -c "import jax, torch; print(jax.devices(), torch.cuda.is_available())"`
  should print a CUDA device and `True`.
- JAX (simulation) and PyTorch (PPO) share the GPU. `train_racer.py` sets
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so JAX doesn't reserve 75% of the memory up front.

## 2. Benchmark (a few minutes)

```bash
.pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py                       # 4,096 and 16,384 worlds
.pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py --envs "(16384,32768)"
```

It prints the JAX and PyTorch devices (they must be the GPU; otherwise it warns and times the CPU).
It then prints the simulation speed per batch size, the PPO update time, and the estimated hours for
500M steps. I couldn't measure GPU numbers, so **write them into the runs' `note.md`**. For
comparison, the CPU machine reached about 4,700 steps/s with 4,096 worlds.

- If 32,768 worlds are clearly faster per step, train with `EXTRA="--num_envs 32768" scripts/train_run26.sh`.
- Running 26 and 26b at the same time splits the GPU. If one run already keeps the GPU busy, start
  them one after another (`scripts/train_run26.sh 26`, later `... 26b`).

## 3. Start training

```bash
scripts/train_run26.sh          # both; or: scripts/train_run26.sh 26 / scripts/train_run26.sh 26b
```

- **Detached:** the runs keep going when the terminal closes. The script prints each log and run
  folder, and adds the run to `runs/racer/level3_eval_runs.txt` (the evaluator's list).
- **Other settings:** `EXTRA="--total_timesteps 300000000"`, `DEVICE=cpu`, `PY=<python>`. Later
  flags override earlier ones.
- **After a crash or reboot,** continue where the last checkpoint left off (every 10 iterations):
  ```bash
  setsid nohup .pixi/envs/gpu-tests/bin/python lsy_drone_racing/control/train_racer.py \
      --continue_run runs/racer/<run dir> >> runs/racer/<its log> 2>&1 < /dev/null &
  ```
  Changed settings can be added to that command (for example `--any_gate_crash True`); they're
  recorded in `note.md`.

## 4. Follow progress

```bash
tail -f runs/racer/train_*_26.log | grep --line-buffered "^it\|Traceback"
tail -f runs/racer/level3_evals.txt | grep --line-buffered "^26"
```

Log columns:

| Column | Meaning |
|---|---|
| `lap` | ground-start finish rate (comparable to the evals) |
| `fin` | finish rate including mid-air starts (about 3× higher) |
| `crash`, `wall`, `high`, `illegal` | episodes ended by a collision, the gate wall, flying above the poles, or an illegal gate crossing |
| `sig` | exploration noise per output |

Judge runs by the **evals**, not the training log. `scripts/eval_loop.sh` evaluates every
50-iteration snapshot and the final checkpoint on 512 ground-start courses. Since 2026-12-09 an
illegal gate crossing counts as a failed course there.

**Comparing with earlier runs:** one iteration is now 524,288 samples instead of 262,144. So run 26
at iteration N corresponds to runs 20–25 at iteration 2N.

## 5. Look at a policy

| Command | What it does |
|---|---|
| `.pixi/envs/gpu-tests/bin/python scripts/eval_racer.py --run runs/racer/<dir> --start ground --config level3.toml --n 512` | the 512-course eval |
| `.pixi/envs/gpu-tests/bin/python scripts/crash_check.py --run runs/racer/<dir>` | what crashes hit, illegal gate crossings |
| `.pixi/envs/gpu-tests/bin/python scripts/replay_racer.py find --runs '("runs/racer/<a>","runs/racer/<b>")' --labels '("26","26b")'` | find crash seeds (written to `runs/racer/crash_seeds.txt`) |
| `.pixi/envs/gpu-tests/bin/python scripts/replay_racer.py show --run runs/racer/<dir> --seed 7` | replay one course (needs a display) |
| `.pixi/envs/gpu-tests/bin/python scripts/watch_racer.py --run runs/racer/<dir> --config level3.toml --air_start_frac 0 --speed 0.5` | watch with training starts (needs a display) |

Checkpoints trained on the GPU load on CPU-only machines too. These scripts (and `eval_loop.sh`) run
on the CPU (`JAX_PLATFORMS=cpu`), so they can run next to training without touching GPU memory.
`scripts/sim.py` is the course's own script: if you run it while training, start it with
`JAX_PLATFORMS=cpu` too.

## Baselines (level-3 eval, 512 courses, ground start)

| Run | Design | Finished | Median lap |
|---|---|---|---|
| 20 final | gate frame, 44 inputs | 49.2% (**42.8%** counting illegal gate crossings) | 6.30 s |
| 22 final | gate frame, 92 inputs (all obstacles sorted, last command) | 48.8% | 6.65 s |
| 25 it 200 (still training on the CPU machine) | run 26's inputs in the gate frame, attitude, yaw 0 | 19.5% (+4.5% illegal) | 6.98 s |

Runs 20 and 22 lose about half their failed courses on the way to gate 3, the only descending leg
(1.2 m → 0.7 m). More than half of those are pole crashes.

## Deployment

- **Run 26** flies the real attitude interface. `lsy_drone_racing/control/racer_rl.py` reads the
  run's options from `actor.npz` and keeps the yaw setpoint itself. In sim:
  `RACER_ACTOR=runs/racer/<dir>/actor.npz .pixi/envs/gpu-tests/bin/python scripts/sim.py --config level3_racer.toml`
  (50 Hz, attitude). The controller refuses actors trained at a different rate.
- **Run 26b** is sim only. `racer_rl.py` refuses body-rate actors.

## Code changes on rl3 (beyond rl)

| File | Changes |
|---|---|
| `envs/race_core.py` | yaw command ±180°; new control mode `body_rate` |
| `control/racer_core.py` | heading frame (`heading_yaw`), yaw-setpoint input, `ActionMap.attitude_yaw_rate`, `ActionMap.body_rates` |
| `control/racer_env.py` | `control`, `yaw_rate`, `heading_frame`, `heading_coef`, `air_start_yaw` options; the yaw setpoint per world |
| `control/train_racer.py` | `--device cuda` (simulation and PPO on the GPU, buffers on the device, per-episode counting vectorized, checkpoints loadable on CPU); `--freq`; the options above; `actor.npz` stores the control mode, rate and frame |
| `eval_racer.py`, `crash_check.py`, `replay_racer.py`, `watch_racer.py` | use each actor's own options and rate |
| new | `scripts/bench_gpu.py`, `scripts/train_run26.sh`, this file |

Verified on the CPU:
- training, `--continue_run` and resume for both runs;
- eval, watch, the crash check, replay and `sim.py` with both actors;
- the deployed controller vs the env for run 26: 1.2·10⁻⁶ over 80 steps with episode resets;
- the heading frame unchanged under a world rotation: 1·10⁻⁶;
- yaw rate π/2 rad/s for 1 s → 82° (controller lag);
- body rates: holds level at zero rates;
- old actors (runs 20–25) still evaluate.

## Risks and what to watch

- **The GPU code is untested on a GPU.** If something fails only on CUDA, run the same command with
  `DEVICE=cpu` (and small `EXTRA="--num_envs 512"`) to separate GPU problems from code problems.
- **A slow start is likely.** Run 26 changes a lot at once (heading frame, yaw control, gate rules
  on top of run 25's design, which itself started slowly: 2.5% at 13M steps). Judge it at about
  50–100M steps, not earlier.
- **Ceiling crashes** (`high`) are about 15% at the start and should fall to about 0 within a few
  dozen iterations, as in run 25.
- **Next steps once a run plateaus:** a fine-tune with crash −30, a 5 s hover cutoff and less noise
  (`--resume <dir> --crash_penalty 30 --stall_time 5 --stall_penalty 30 --sigma_scale 0.5 --learning_rate 1e-4`).
  That combination gave the biggest late gains on level 2.
