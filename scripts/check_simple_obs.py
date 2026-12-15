"""Checks of run 28's input layout and policy (racer_core.simple_obs_input, pooled shared encoders).

Builds a small level-3 RacerEnv with simple_obs, flies a few random steps and checks:
- input size and layout (105 inputs incl. the 4 slot flags, 107 with the pole field; the MLP gets
  101 / 103); every row has one masked gate slot, the target gate's;
- the pole inputs (s, l) against a direct numpy computation, and the body z axis: with the heading
  it rebuilds the full attitude;
- the policy: the target's slot has no effect on the action, swapping two poles or two obstacle
  gates changes nothing, and the numpy export (actor.npz, racer_core.actor_forward, used by
  racer_rl.py and eval_racer.py) gives the torch actor's actions.
Exits with an error at the first failed check.
    .pixi/envs/gpu-tests/bin/python scripts/check_simple_obs.py     (or .pixi/envs/tests/bin/python)
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from lsy_drone_racing.control.racer_core import (  # noqa: E402
    actor_forward,
    build_obs,
    heading_yaw,
    quat2mat,
    simple_layout,
)
from lsy_drone_racing.control.train_racer import (  # noqa: E402
    Agent,
    Args,
    RunningMeanStd,
    make_env,
    save_checkpoint,
    tie_statistics,
)
from lsy_drone_racing.envs.race_core import obs as race_obs  # noqa: E402


def check(ok: bool, what: str):
    """Print a passed check or stop with the failed one."""
    if not ok:
        sys.exit(f"FAIL: {what}")
    print(f"ok    {what}")


def raw_obs(env) -> dict:  # noqa: ANN001
    """Race observations of the first drone of every world, as numpy arrays."""
    return {k: np.asarray(v[:, 0]) for k, v in race_obs(env.data).items()}


def main(pole_field: float = 1.0, n: int = 64, steps: int = 40):
    """Run every check on n worlds after `steps` random steps."""
    args = Args.create(
        config="level3.toml", num_envs=n, simple_obs=True, pole_field=pole_field,
        heading_frame=True, yaw_rate=True, exit_gate=1.5, hidden=256, privileged_critic=True,
        air_start_frac=0.8, air_start_yaw=True,
    )
    envs = make_env(args)
    env = envs.unwrapped
    n_gates, n_poles = len(env.track.gates), len(env.track.obstacles)
    n_obs, groups = simple_layout(n_gates, n_poles, pole_field > 0)
    (g_start, _, _, g_mask), (p_start, _, _, _) = groups
    check(envs.single_observation_space.shape[0] == n_obs == 105 + 2 * (pole_field > 0),
          f"input size {n_obs} (with the {n_gates} slot flags)")

    x, _ = envs.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(steps):  # Random flying: varied attitudes, some passes and crashes
        a = torch.as_tensor(rng.uniform(-0.3, 0.3, (n, 4)), dtype=torch.float32)
        a[:, 0] += 0.05
        x, *_ = envs.step(a)
    x = x.cpu().numpy()
    obs = raw_obs(env)
    check(np.isfinite(x).all(), "inputs are finite")

    # Slot flags: 1 for obstacles, 0 for the target gate's slot
    flags = x[:, g_mask : g_mask + n_gates]
    n_pass = obs["gate_sequence"].shape[-1]
    target = np.clip(obs["n_gates_passed"], 0, n_pass - 1)
    target_id = obs["gate_sequence"][np.arange(n), target]
    expected = (np.arange(n_gates)[None] != target_id[:, None]).astype(flags.dtype)
    check(np.array_equal(flags, expected), "slot flags: exactly the target gate's slot is 0")

    # Poles (s, l) from the line drone -> target gate center
    center = obs["gates_pos"][np.arange(n), target_id]
    d = center[:, :2] - obs["pos"][:, :2]
    u = d / np.linalg.norm(d, axis=-1, keepdims=True)
    rel = obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2]
    s = np.sum(rel * u[:, None], -1)
    lat = u[:, None, 0] * rel[..., 1] - u[:, None, 1] * rel[..., 0]
    poles = x[:, p_start:].reshape(n, n_poles, 3)
    check(np.allclose(poles[..., 0], s, atol=1e-4) and np.allclose(poles[..., 1], lat, atol=1e-4),
          "pole inputs (s, l) match the direct computation")

    # Body z axis + heading rebuild the attitude: body x lies in the heading frame's x-z plane
    z = x[:, 3:6].astype(np.float64)
    bx = np.stack([z[:, 2], np.zeros(n), -z[:, 0]], -1)
    bx /= np.linalg.norm(bx, axis=-1, keepdims=True)
    r_h = np.stack([bx, np.cross(z, bx), z], -1)  # Columns: body axes in the heading frame
    yaw = np.asarray(heading_yaw(obs))
    c, sn = np.cos(yaw), np.sin(yaw)
    rz = np.stack([np.stack([c, -sn, 0 * c], -1), np.stack([sn, c, 0 * c], -1),
                   np.stack([0 * c, 0 * c, 1 + 0 * c], -1)], -2)
    check(np.allclose(rz @ r_h, np.asarray(quat2mat(obs["quat"])), atol=1e-4),
          "body z axis and heading rebuild the full attitude")

    # Deployment builds the same input from a single observation (racer_rl.py)
    one = {k: v[:1] for k, v in obs.items()}
    x_one = np.asarray(build_obs(one, exit_gate=1.5, yaw_sp=np.asarray(env._yaw_sp)[:1],
                                 simple_obs=True, pole_field=pole_field))
    check(np.allclose(x_one[0], x[0], atol=1e-5), "single-observation build_obs = env input")

    # Policy with random weights and statistics from this batch
    torch.manual_seed(0)
    agent = Agent(n_obs, 4, 256, (-1.0, -1.5, -1.5, -1.5), env.critic_obs_dim, groups, 64, 32,
                  pool=True)
    for p in agent.actor_mean.parameters():  # Larger than the init so that every input matters
        p.data.normal_(0, 0.5)
    rms = RunningMeanStd(n_obs, 5.0)
    rms.update(torch.as_tensor(x))
    tie_statistics(rms, groups)
    raw = env.raw_obs_cols
    rms.mean[raw], rms.var[raw] = 0.0, 1.0
    def act(v: np.ndarray) -> np.ndarray:
        return agent.actor_mean(rms(torch.as_tensor(v, dtype=torch.float32))).detach().numpy()

    a0 = act(x)
    n_mlp = agent.actor_mean.mlp[0].in_features
    check(n_mlp == 101 + 2 * (pole_field > 0), f"MLP input {n_mlp} (direct + 32 + 32 codes)")

    x_t = x.copy()  # Overwrite every target slot with junk
    for i, g in enumerate(target_id):
        x_t[i, g_start + 13 * g : g_start + 13 * (g + 1)] = rng.normal(0, 3, 13)
    check(np.allclose(act(x_t), a0, atol=1e-6), "the target gate's slot has no effect")
    x_o = x.copy()  # Change an obstacle slot: must have an effect
    other = (target_id + 1) % n_gates
    for i, g in enumerate(other):
        x_o[i, g_start + 13 * g : g_start + 13 * (g + 1)] += 1.0
    check(np.abs(act(x_o) - a0).max() > 1e-3, "an obstacle gate's slot has an effect")

    x_p = x.copy()  # Swap poles 0 and 1
    p0, p1 = slice(p_start, p_start + 3), slice(p_start + 3, p_start + 6)
    x_p[:, p0], x_p[:, p1] = x[:, p1], x[:, p0]
    check(np.allclose(act(x_p), a0, atol=1e-5), "swapping two poles changes nothing")
    x_g = x.copy()  # Swap two gate slots with their flags
    s0, s1 = slice(g_start, g_start + 13), slice(g_start + 13, g_start + 26)
    x_g[:, s0], x_g[:, s1] = x[:, s1], x[:, s0]
    x_g[:, g_mask], x_g[:, g_mask + 1] = x[:, g_mask + 1], x[:, g_mask]
    check(np.allclose(act(x_g), a0, atol=1e-5), "swapping two gate slots and flags changes nothing")

    # Numpy export used in deployment and evaluation
    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(Path(tmp), agent, rms, args, 0)
        npz = dict(np.load(Path(tmp) / "actor.npz"))
    # In float64 on both sides, so that only a real difference shows (float32 rounding is ~1e-5)
    npz64 = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in npz.items()}
    h = np.clip((x - npz64["obs_mean"]) / npz64["obs_std"], -npz64["obs_clip"], npz64["obs_clip"])
    a64 = agent.actor_mean.double()(torch.as_tensor(h, dtype=torch.float64)).detach().numpy()
    diff = np.abs(actor_forward(npz64, h) - a64).max()
    check(diff < 1e-9, f"numpy export = torch actor (max difference {diff:.1e})")
    check(bool(npz["simple_obs"]) and float(npz["pole_field"]) == pole_field,
          "export records simple_obs and pole_field")
    envs.close()
    print("All checks passed.")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
