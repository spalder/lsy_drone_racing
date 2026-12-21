# Night run: level-3 controller, goal > 95 % completion

**Result: 99.83 % on the official level-3 environment (goal: > 95 %), but that network (v7) must not fly on a real drone; b1 replaces it, see the last entry and `HANDOFF.md`.** Started 2026-12-19 02:20, newest entries at the bottom. New files: `night/`, `config/level3_night.toml` and `lsy_drone_racing/control/night_racer*`. The `bank/` files named below stay on the training computer.

**Safety:** `watchdog.py` samples CPU/GPU temperature twice a second, freezes all training at CPU 85 °C / GPU 82 °C, resumes only after a sustained cool-down (doubles each time), kills at 88.5 / 87 °C. Freeze, resume and kill were each tested on purpose. Jobs are capped at 4.5 CPU cores and 20 GB RAM. The GPU's *memory* temperature can't be read on this card, only the core's.

## Log

**02:27 – Setup.** Wrote a pure-JAX level-3 simulator (`fastenv.py`), since the official one rebuilds all random tracks whenever one world resets. Checked against the official env on 2,048 worlds: one-step errors at float precision, 1,431 crashes identical, 9 cases where mine is slightly stricter, none it missed. The trainer (`ppo.py`) runs entirely on the GPU.

**02:47 – First lessons.**
- My simulator runs 42 M steps/s (official 0.9 M); training runs at 2.5 M steps/s, about 12× the old trainer. The NumPy controller on the **official env** scores the same as in my simulator (39.4 % vs 39.7 %).
- 20,000 random tracks checked: all are flyable, so ~100 % is possible in principle. Hardest part: on 22 % of tracks the last leg starts *behind* the target gate.
- Blew up: policy learned to hover (smoothness cost too high); NaN crash; then a collapse from 40 % to 7 % that wasn't value clipping or exploding weights (both tested) but a bug in how clipped actions were scored. Fixed.
- **48 % after 1.6 minutes of training** (best earlier run: 39–49 % after ~9 h on CPU).

**03:02 – Scaling beats tuning so far** (3-minute runs, deterministic policy, 4,096 unseen tracks)

| Change | Finished |
|---|---|
| bigger network (512-512-256, bf16 for speed) | 73 % |
| + strong "keep clear of obstacles" penalty | 61 % |
| + crash penalty 5 → 20 | 75 % |
| + soft speed limit 0.8 m/s | 69 % |
| + 65,536 worlds, one pass over the data (idea from arXiv 2603.06009) | **79–81 %** |

**03:15 – More 3-minute ablations** (base 73 %): learning from mirrored copies of every situation **84 %**; longer horizon (γ 0.998) 80 %; weight averaging 62 % (lags behind while learning is fast); *telling the policy the true drone mass* 68 %, so the ±11 % mass uncertainty is not what limits us and needs no adaptation trick.

**03:30 – Goal reached in my simulator.** Combining the winners (mirroring, γ 0.998, crash 20, 65,536 worlds): **94.1 %**; adding pole-miss-distance inputs 95.4 %; two passes over the data instead of one **96.4 %**, after 3 minutes of training (487 M steps). Official-env confirmation is running. Next: long runs, then stricter safety limits and speed.

**03:34 – GOAL MET on the official environment: 96.19 % ± 0.42 %** (2,048 unseen tracks, unmodified level-3 rules, NumPy controller, median lap 7.84 s). Banked as `bank/v1_h4` and installed as the default network of `lsy_drone_racing/control/night_racer.py`. Fly it: `python scripts/sim.py --config level3_night.toml`.

**But it isn't good enough yet.** Only **36 %** of its flights stay inside the lab's safety box from the config (|x| ≤ 2.5, |y| ≤ 1.5 m), which the simulator doesn't enforce: real runs would be aborted. With realistic imperfections (±10 % thrust, 20 ms delay, sensor noise) it drops to 94 %. New target: > 95 % *inside* the box and robust.

**03:47 – The safety box costs nothing.** Training with "leaving |x| 2.5 / |y| 1.5 m = failure" gives 96.4 % finished and **95.8 % inside the box** after 4 minutes, and faster laps too (7.2 s). Bigger network (1024) and 131k worlds: worse per minute. Imperfections (±10 % thrust, 20 ms delay, noise) still cost about 2 points. Started the first long run (35 min, learning rate and exploration fading out at the end).

**04:00 – Why does it still crash?** Tested instead of guessed (policy k1, 96 %):
- Late information? No. Revealing every true position from the start changes nothing (95.7 %).
- Bad luck? No. 3.4 % of the tracks cause 83 % of the failures, and repeats crash within 1.5 cm of the same spot.
- Impossible tracks? No. Five policies fail on *different* tracks: the best of 5 per track finishes 99.9 %.

So each policy has fixed blind spots. Remedies: (1) **mining**: every ~75 s fly 65,536 fresh tracks, keep the ones the policy fails, train on those; (2) choosing among several policies by simulating ahead: before take-off this gives 97.6 % instead of 96.0 % (bonus idea, parked).

**04:13 – Mining blind spots works.** Same start, same number of steps: 98.0 % without mining, **99.3 % with** (8,192 tracks, fastenv). Mined failure rate fell from 4.7 % to 0.8 % in 10 minutes. The run ends around 04:33.

Official environment, v3 (plain long run, now installed): **98.54 % ± 0.27 % finished, 98.29 % also inside the safety box**, 0 illegal crossings, median lap 6.52 s. Queued next: the same training with imperfect thrust, delay and sensor noise.

**04:34 – 99.78 % ± 0.07 % on the official environment** (v4, 4,096 unseen tracks, 9 crashes; 99.76 % inside the safety box; 0 illegal crossings; median lap 6.16 s). Through the course's own `scripts/sim.py`: **100 of 100** finished. Installed as default. With imperfect thrust/delay/noise it has not trained on: 99.2 % (level 1), 96.0 % (level 2, i.e. doubled). Next: robustness training, other dynamics models, then speed.

**04:38 – Trying to break v4** (completion inside all rules, one disturbance at a time, `stress.py`)

| Shrugs off | | Breaks | |
|---|---|---|---|
| 20 % weaker / stronger motors | 98 / 99 % | 40 ms delay | 89 % |
| 3x sensor noise | 99 % | 60 ms delay | 35 % |
| 0.1 rad tilt error | 99 % | wind 60 / 100 mN | 87 / 36 % |
| three other dynamics models (official env) | 99.5–99.7 % | gusts 60 mN | 57 % |

Now training (45 min) with random delay up to 60 ms, wind, gusts and ±20 % thrust, plus a memory of its last commands. After that: speed.

**05:23 – v5: robust** (45 min of training with delay, wind, gusts, weak/strong motors, noise)

| Completion inside all rules | v4 | v5 |
|---|---|---|
| normal conditions | 99.9 % | 99.7 % |
| delay 40 / 60 ms | 89 / 35 % | **99.8 / 99.1 %** |
| steady wind 60 / 100 mN | 87 / 36 % | **99.6 / 95 %** |
| gusts 60 mN | 57 % | **84 %** |
| objects hidden twice as far from nominal | 77 % | **90 %** |

Cost: median lap 6.6 s instead of 6.1 s. This is the one I would take to the real drone. Next: how fast can it go without crashing more?

**05:51 – v5 official: 99.83 % ± 0.06 % finished, all of them inside the safety box** (4,096 tracks, 7 crashes); 99.6–99.7 % under two other dynamics models. Installed as default.

**Speed is partly free:** a small cost per second (14 min of training) cuts the median lap from 6.14 to **5.72 s** at unchanged completion (99.6 % in fastenv, 8,192 tracks). Now trying 3x and 10x that time pressure to see where it starts to hurt.

**06:28 – How fast is too fast?**

| Time pressure | Median lap | Finished |
|---|---|---|
| none (v4) | 6.16 s | 99.78 % (official) |
| mild (v6) | **5.74 s** | 99.68 % (official) |
| 3x | 5.10 s | 95.0 % |
| 10x | – | 0 %: it learned that crashing at once is cheaper than flying |

Running until about 07:45: long run combining v5's robustness with mild time pressure. Then a 60-minute run from scratch with another seed, to check the recipe is not a lucky draw.

**07:46 – v7, the final candidate: 99.88 % on the official environment** (8,192 unseen tracks, two seeds, 10 crashes), every finish inside the safety box and without illegal crossings, median lap **6.08 s**. 100 of 100 in `scripts/sim.py`. As robust as v5 (delay 60 ms: 99.5 %, wind 60 mN: 99.8 %) but 0.6 s faster. Installed as default. Still running until about 08:45: the same recipe from scratch with another seed.

**09:07 – From scratch, other seed: the recipe is reproducible.** 60 minutes from random weights: passes 95 % in the box after 12 minutes and ends at **99.46 % ± 0.16 %** on the official environment (2,048 tracks, lap 6.06 s). Below v7 (99.88 %), which had about 2.6 hours of training behind it (4 + 30 + 45 + 75 min). The repo's own tests pass when the acados library path is set. Peak temperatures of the night: CPU 86 °C (02:23, jobs were frozen for 69 s), GPU 71 °C. No training is running now.

**09:15 – Correction: not ready for a real flight.** Found while writing the two-pager (`writeup/controller.pdf`):
- **No braking at the finish.** "Inside the safety box" only counted until the last gate. v7 crosses it at 4.1 m/s (median, max 8.3). `deploy.py` then hands over at once to a routine that steers for a point 1 m ahead; estimated travel 2.7 m, typical room 0.9 m. The controller has to arrive slowly (`finish.py`).
- **Level 2: 90.5 %** (2,048 flights, official env, `CFG=level2.toml`). Never trained on; tighter than my random tracks, and hand-built level-3 tracks may be too.
- Fine: course rules, 0.3 ms latency, rotation-rate convention of the lab estimator, tumble cut-off (`lowthrust.py`).
- Fresh official test of v7, used only once: **99.83 %** (14 crashes in 8,192). This replaces 99.88 % as the headline.

**21 Dec – b1: slow finish and tight layouts.** 60 more minutes of training from v7 (on 19 Dec), with 15 % level-2 and 25 % tight layouts and a cost on finish speed above 1 m/s.

| | v7 | b1 |
|---|---|---|
| Level 3, official env, same 4,096 fresh tracks | 99.98 % | 99.88 % |
| Level 3, all fresh official tests together | 99.88 % (12,288) | 99.84 % (8,192) |
| Level 2, official env | 92.5 % (2,048) | 99.93 % (4,096) |
| Finish speed, median / max | 4.1 / 8.3 m/s | 0.7 / 1.2 m/s |
| Median lap, level 3 | 6.08 s | 6.30 s |

- Robustness is about the same as v7 (`stress.py`).
- Measured body rates hardly matter (`rates.py`): 99.6 % with them set to zero, 99.9 % with them 40 ms late. Body-rate *commands* are not needed.
- Still open: the lab script always steers 1 m past the finish, so about half of b1's flights would leave the safety box, by up to 0.7 m (`handover.py`, an estimate).
- Both networks now ship with the controller; b1 is the default.
