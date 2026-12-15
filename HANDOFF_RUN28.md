# Handoff: run 28 (simple inputs, two seeds) on a GPU machine

Branch `rl3`, written 2026-12-15. Everything below was tested on the CPU machine (no CUDA): the
input checks, a 2-iteration training smoke test, evaluation, the pole test, the viewer and the
deployed controller in `scripts/sim.py`. The CUDA path (`--device cuda`) has not run on a GPU yet,
so step 2 below checks it.

## Quick start

```bash
git fetch origin && git checkout rl3 && git pull
pixi install -e gpu-tests                                  # JAX with CUDA 12 + PyTorch + sim
.pixi/envs/gpu-tests/bin/python scripts/check_simple_obs.py   # 1. inputs and policy correct? (~1 min)
scripts/train_run28.sh smoke                               # 2. 2 iterations on the GPU, foreground
scripts/train_run28.sh                                     # 3. start 28a and 28b (detached)
setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 &       # 4. evaluate snapshots as they appear
setsid nohup scripts/train_run28.sh sens > runs/racer/sens28.log 2>&1 &   # 5. pole test on snapshots
tail -f runs/racer/level3_evals.txt runs/racer/pole_sensitivity.txt       # 6. results
```

Step 1 must end with `All checks passed.` Step 2 must print two `it` lines and the run dir
(`runs/racer_smoke/...`, ignored by git). If either fails, don't start the runs.

## What run 28 is

Run 26's final setup with only the inputs and the policy changed. The runs are identical except
the seed: 28a uses seed 42, 28b seed 43 (GPU machine); 28c (seed 44) and 28d (seed 45) are for the
CPU machine (`DEVICE=cpu scripts/train_run28.sh 28c`). Two seeds show how much of a result is luck. Every episode
already gets a new random level-3 layout either way.

**Inputs** (`racer_core.simple_obs_input`; everything relative to the drone, heading frame, except
the poles):

| Block | Numbers | Count |
|---|---|---|
| Velocity | vx, vy, vz | 3 |
| Attitude | body z axis (with the heading frame it fixes the whole rotation) | 3 |
| Body rates | ωx, ωy, ωz | 3 |
| Yaw setpoint offset | setpoint − heading | 1 |
| Waypoint 1 (target gate) | center (3), pass direction (3), unrevealed flag | 7 |
| Waypoint 2 (next gate; last pass: virtual exit gate 1.5 m behind) | same | 7 |
| Active gate | 4 inner corners × 3, unrevealed flag | 13 |
| Pole field | Σ over poles of unit(drone − pole) · exp(−(d / 1 m)²), heading frame | 2 |
| Gate slots by ID | 4 × (corners 12 + flag) → one shared encoder 13→64→32, **summed** | 52 |
| Slot flags | 1 = obstacle, 0 = target gate (its code is multiplied by 0) | 4 |
| Poles | 4 × (s, l, unrevealed): along / across the line drone → target gate center → one shared encoder 3→64→32, **summed** | 12 |

107 numbers in the input vector; the MLP (2×256, tanh) gets 39 direct + 32 + 32 = 103. The slot
flags are only used as masks and are never normalized. Outputs as run 26: thrust, roll, pitch, yaw
rate → attitude command.

**Reward, rules and starts**: run 26's final setup from the start (see `scripts/train_run28.sh`):
run 20's from-scratch reward (progress 5, height weight 4, crash −10, gate wall), nose toward the
target 0.02, nose along the velocity 0.1, any-gate crash, ceiling 1.55 m, exit shaping 0.1 m; 80%
mid-air starts (random heading, failure-weighted legs; of them 30% front, 15% pass, 30% pole).

**Batch**: 4096 worlds × 64 steps = 262,144 samples per iteration, 572 iterations for 150M steps,
the same as run 26, so iteration numbers compare 1:1 with run 26's evals.

## Baselines (run 26, from scratch, same evaluator)

| | it 200 | it 300 | final (it 572) |
|---|---|---|---|
| Finished (512 courses, `level3_evals.txt`) | 4.1% | 14.1% | 31.6% at 6.52 s |
| Pole test, tilt change for a pole on the line (`pole_sensitivity.txt`) | | | 1.8° median (gate shift: 40.7°) |

The pole test (`scripts/pole_sensitivity.py`) puts one pole on the line from the drone to its target
1, 2 or 3 m ahead and compares the tilt command with the pole 2 m to the side. Run 26 changes its
tilt by 1.8° whatever the distance: it doesn't see poles. A policy that avoids poles should react
by tens of degrees at 1-2 m.

**Stop rule** (agreed before training): at it 300, stop a run if its completion is below 14.1%
**and** its pole test is still around 2°.

## Machine setup

- Linux x86-64 with an NVIDIA driver for CUDA 12 (`nvidia-smi` shows "CUDA Version: 12.x" or newer).
- [pixi](https://pixi.sh). `pixi install -e gpu-tests` installs everything from `pixi.lock`.
- Check: `.pixi/envs/gpu-tests/bin/python -c "import jax, torch; print(jax.devices(), torch.cuda.is_available())"`
  must print a CUDA device and `True`.
- JAX (simulation) and PyTorch (PPO) share the GPU; `train_racer.py` stops JAX from reserving most
  of its memory up front.
- Optional speed check: `.pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py` (written for run
  26's inputs; the simulation cost is the same).
- No GPU: `DEVICE=cpu scripts/train_run28.sh`. On the 10-core CPU machine one run takes about 9 h;
  two in parallel about 20 h, and they nearly filled its 16 GB of memory (run 26g/27, Dec 10).

## Running

```bash
scripts/train_run28.sh            # both seeds; or: scripts/train_run28.sh 28a / 28b
tail -f runs/racer/train_*_28a.log | grep --line-buffered "^it\|Traceback"
```

- The script prints each log and run dir and adds the runs to `runs/racer/level3_eval_runs.txt`.
- Other settings: `EXTRA="--total_timesteps 300000000" scripts/train_run28.sh`. Later flags override
  earlier ones. Keep the batch (`--num_envs 4096 --num_steps 64`) unless the GPU is far too slow
  with it; a different batch breaks the 1:1 comparison with run 26.
- Log columns: see `HANDOFF_RUN26.md` (§4). `lap` is the ground-start finish rate. Judge runs by the
  evals, not the training log.
- **After a crash or reboot**, continue from the last checkpoint (every 10 iterations):
  ```bash
  setsid nohup .pixi/envs/gpu-tests/bin/python lsy_drone_racing/control/train_racer.py \
      --continue_run runs/racer/<run dir> >> runs/racer/<its log> 2>&1 < /dev/null &
  ```
- `eval_loop.sh` evaluates every new snapshot (`actor_it<n>.npz`, every 50 iterations) on 512
  ground-start courses and appends a line to `runs/racer/level3_evals.txt`. It doesn't exit by
  itself; stop it when both runs are final. `train_run28.sh sens` does the same with the pole test
  and stops when both runs are final.

## Bringing results back

Commit the run dirs, logs and result files on `rl3` and push:

```bash
git add runs/racer/<28a dir> runs/racer/<28b dir> runs/racer/train_*_28a.log runs/racer/train_*_28b.log \
        runs/racer/level3_evals.txt runs/racer/level3_eval_runs.txt runs/racer/pole_sensitivity.txt
git commit -m "Run 28a/28b: checkpoints, snapshots, logs, evals" && git push origin rl3
```

Run dirs are a few MB each (checkpoint, actor exports, progress.csv, note.md). Both machines
append to `level3_evals.txt`, `level3_eval_runs.txt` and `pole_sensitivity.txt`; `.gitattributes`
merges them by keeping the lines of both sides, so `git pull` doesn't conflict on them.

## Files

- `lsy_drone_racing/control/racer_core.py`: `simple_obs_input`, `simple_layout`, `pole_line_block`,
  `pole_field_input`; `actor_forward` (numpy) handles masked, summed encoder groups.
- `lsy_drone_racing/control/racer_env.py`, `train_racer.py`: options `simple_obs`, `pole_field`.
- `lsy_drone_racing/control/racer_rl.py`: the deployed controller reads both from `actor.npz`.
  Fly a run-28 actor in the competition sim with the attitude config:
  `RACER_ACTOR=runs/racer/<dir>/actor.npz .pixi/envs/tests/bin/python scripts/sim.py --config level3_racer.toml`.
- `scripts/check_simple_obs.py`: layout and policy checks. `scripts/pole_sensitivity.py`: pole test.
  `scripts/train_run28.sh`: launcher.
