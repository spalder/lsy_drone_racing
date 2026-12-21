"""Step-by-step comparison of fastenv with the official env (same states, actions; noise off)."""
import os, sys; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax, jax.numpy as jp, numpy as np, time, copy
from pathlib import Path
import fastenv as fe
from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
from lsy_drone_racing.utils import load_config
c = load_config(Path(__file__).parents[1] / ("config/" + __import__("os").environ.get("CFG", "level3.toml"))); N = 2048
env = VecDroneRaceEnv(num_envs=N, freq=50, sim_config=c.sim, track=c.env.track, sensor_range=.7, control_mode="attitude",
                      disturbances=None, randomizations=c.env.get("randomizations"), seed=3, device="gpu")
env.reset(seed=3); d = env.data
def conv(d):
    x = d.sim_data.states; P = d.sim_data.params; att = d.sim_data.controls.attitude
    return dict(pos=x.pos[:, 0], quat=x.quat[:, 0], vel=x.vel[:, 0], w=x.ang_vel[:, 0], rotor=x.rotor_vel[:, 0], ri=att.r_int_error[:, 0],
        pw=att.prev_ang_vel[:, 0], mass=P.mass[:, 0, 0], J=P.J[:, 0], Ji=P.J_inv[:, 0], gpos=d.gates_pos, gR=fe.q2m(d.gates_quat),
        ngpos=d.nominal_gates_pos, ngR=fe.q2m(d.nominal_gates_quat), opos=d.obstacles_pos, nopos=d.nominal_obstacles_pos,
        gv=d.gates_visited[:, 0], ov=d.obstacles_visited[:, 0], k=d.n_gates_passed[:, 0], t=d.steps, take=d.takeoff_pos[:, 0],
        air=jp.zeros(N, bool), act=jp.zeros((N, 3)), since=jp.zeros(N, jp.int32))
print("shapes", d.sim_data.params.mass.shape, d.sim_data.params.J.shape)
s = conv(d); adv = jax.jit(fe.advance); rng = np.random.default_rng(0); zf = jp.zeros((fe.SUB, N, 3))
alive = np.ones(N, bool); agree = both = only_f = only_o = passes = 0; err = []
goal = np.array(s["gpos"])[np.arange(N), rng.integers(0, 4, N)]; tilt = np.zeros((N, 2))
for t in range(220):
    # fly roughly at random gates/poles so that collisions and passes actually happen
    p, v = np.array(s["pos"]), np.array(s["vel"])
    if t % 55 == 54:
        pick = rng.integers(0, 8, N); allp = np.concatenate([np.array(s["gpos"]), np.array(s["opos"]) * [1, 1, .6]], 1)
        goal = allp[np.arange(N), pick] + rng.normal(0, .12, (N, 3))
    acc = np.clip(3.0 * (goal - p) - 2.2 * v, -5, 5) + rng.normal(0, 1.0, (N, 3)); f = acc + [0, 0, 9.81]
    cmd = np.stack([np.arctan2(-f[:, 1], np.hypot(f[:, 0], f[:, 2])), np.arctan2(f[:, 0], f[:, 2]), rng.normal(0, .2, N), .0434 * np.linalg.norm(f, axis=1)], -1).astype(np.float32)
    cmd = np.clip(cmd, [-1.5, -1.5, -3, .0855], [1.5, 1.5, 3, .8])
    s2, ev = adv(s, jp.asarray(cmd), zf)
    env.step(cmd); d = env.data; o = conv(d)
    cr_o = np.array(d.disabled_drones[:, 0]) & (np.array(s["k"]) < 5); cr_f = np.array(ev["crash"]); ok = alive & ~cr_o & ~cr_f
    for key in ("pos", "vel", "w", "rotor", "quat"): err.append((key, float(np.abs(np.array(s2[key]) - np.array(o[key]))[ok].max())))
    assert (np.array(s2["k"])[ok] == np.array(o["k"])[ok]).all(), "pass mismatch"
    assert (np.array(s2["gv"])[ok] == np.array(o["gv"])[ok]).all() and (np.array(s2["ov"])[ok] == np.array(o["ov"])[ok]).all(), "visited mismatch"
    both += (alive & cr_o & cr_f).sum(); only_f += (alive & cr_f & ~cr_o).sum(); only_o += (alive & cr_o & ~cr_f).sum()
    passes += (np.array(s2["k"]) > np.array(s["k"]))[ok].sum()
    alive &= ~(cr_o | cr_f) & (np.array(o["k"]) < 5); s = o  # re-sync every step: one-step errors
    if t == 60: s_roll = {k: v for k, v in s.items()}
for key in ("pos", "vel", "w", "rotor", "quat"): print(f"max one-step error {key}: {max(e for k, e in err if k == key):.2e}")
print(f"crashes: both {both}, only fast {only_f}, only official {only_o}; gate passes {passes}; still alive {alive.sum()}")
