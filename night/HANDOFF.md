# Night racer: handoff

A neural-network controller for levels 2 and 3 (attitude commands, 50 Hz, NumPy only). Two networks are included. **Neither has flown on a real drone; all numbers are from simulation.**

| | **b1** (default) | **v7** |
|---|---|---|
| Use it for | first real flights, after the checks below | simulation and comparison only |
| Level 3 finished (official simulator) | 99.84 % (13 crashes in 8,192) | 99.88 % (15 crashes in 12,288) |
| Level 2 finished (official simulator) | 99.93 % (3 crashes in 4,096) | 92.5 % (2,048 flights) |
| Median lap, level 3 / level 2 | 6.3 s / 5.4 s | 6.1 s / 5.8 s |
| Median speed at the finish, level 3 | 0.7 m/s (max 1.2) | 4.1 m/s (max 8.3) |

**Do not fly v7 on the real drone.** It crosses the finish too fast to stop inside the safety box, and the controller gets no command after the last gate.

## Files

- `lsy_drone_racing/control/night_racer.py`: the controller
- `lsy_drone_racing/control/night_racer_b1.npz`, `night_racer_v7.npz`: the networks
- `config/level3_night.toml`, `level2_night.toml`: the course's levels with this controller
- `config/level2_night_nogates.toml`: level 2 practice without gates and poles

## Choosing a network

Set `network = "b1"` or `"v7"` under `[controller]` in the config. The environment variable `NIGHT_RACER=v7` overrides the config, so make sure it is not set in the lab. The controller logs the network it loads; under `deploy.py`, check for `Night racer network: night_racer_b1.npz`.

## Simulator

    pixi shell -e gpu        # or the default environment
    python scripts/sim.py --config level3_night.toml
    NIGHT_RACER=v7 python scripts/sim.py --config level3_night.toml

## Before the first real flight

1. **Free space past the finish.** After the last gate, `deploy.py` steers to a point 1 m further along the flight direction, at 1.75 m height, however slowly the drone arrives. Estimated from the planned path (`handover.py`), b1 then leaves the safety box in 44 % of level-2 flights (up to 0.4 m) and 49 % of level-3 flights (up to 0.7 m). Under 1 % of the paths touch a gate or pole. Confirm that the lab has this space.
2. **Drone.** Set `id` and `channel` under `[[deploy.drones]]` in all three night configs (now 10 and 100). The model must be `cf21B_500`.
3. **Environment.** Check that `pixi shell -e deploy` works on the lab computer. It has not been tried with this controller.

## Flying

Three terminals, as in `docs/challenge/deployment.md`:

    pixi run mocap
    pixi run estimator --drone_name cf10       # your drone's name
    pixi shell -e deploy                       # then, in this order:
    python scripts/deploy.py --config level2_night_nogates.toml     # remove gates and poles first
    python scripts/deploy.py --config level2_night.toml
    python scripts/deploy.py --config level3_night.toml

Be ready to stop with Ctrl+C. Move on only after clean flights at the previous step.

## Known weak spots (b1)

- Gusts: 99 % finish at 30 mN, 82 % at 60 mN, 25 % at 100 mN.
- Very tight random layouts: 98 %.
- Gates and poles twice as far from their nominal position as the rules allow: 87 %.

Delay (60 ms), steady wind (60 mN), thrust errors (±20 %) and three times the training sensor noise all stay at 98 % or better.

## Retraining

The training code, tests and log are in this folder; start with `REPORT.md`. `writeup/controller.pdf` describes v7 only and predates b1. Training checkpoints (`bank/`, `runs/`) are not in git; they are on the training computer.
