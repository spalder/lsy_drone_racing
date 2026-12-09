"""Check that training will use the GPU and measure its speed before starting run 26.

Prints the JAX and PyTorch devices, times the simulation (run 26's env, 4 actions) for several batch
sizes and one PPO update of run 26's policy, and estimates the time of a full run.

    .pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py
    .pixi/envs/gpu-tests/bin/python scripts/bench_gpu.py --envs "(4096,16384,32768)"
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # As in train_racer.py

import time
from pathlib import Path

import fire
import jax
import jax.numpy as jp
import numpy as np
import torch

from lsy_drone_racing.control.racer_env import RacerEnv
from lsy_drone_racing.control.train_racer import Agent
from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).parents[1]
RUN26 = dict(  # Run 26's env options (scripts/train_run26.sh)
    heading_frame=True, next_rel_target=True, id_gates=True, nearest_poles=0, pass_onehot=True,
    body_rates=True, exit_gate=1.5, privileged_critic=True, exit_dist=0.1, ceiling=1.55,
    any_gate_crash=True, air_start_frac=0.8, air_start_yaw=True, yaw_rate=True, heading_coef=0.02,
)


def bench(
    envs: tuple[int, ...] = (4096, 16384),
    steps: int = 64,
    num_steps: int = 32,
    total_timesteps: int = 500_000_000,
    device: str = "cuda",
):
    """Time the simulation and the PPO update on this machine.

    Args:
        envs: Batch sizes (parallel worlds) to time.
        steps: Simulation steps per timing.
        num_steps: Rollout length per iteration (as in training).
        total_timesteps: Run length for the time estimate.
        device: Torch device; "cuda" also runs the simulation on the GPU.
    """
    print(f"JAX {jax.__version__}: devices {jax.devices()}, default backend {jax.default_backend()}")
    print(f"PyTorch {torch.__version__}: CUDA available {torch.cuda.is_available()}"
          + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print(f"XLA_PYTHON_CLIENT_PREALLOCATE={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}")
    if device.startswith("cuda") and (jax.default_backend() != "gpu" or not torch.cuda.is_available()):
        print("WARNING: no GPU for JAX or PyTorch. Install with `pixi install -e gpu-tests` and check "
              "the NVIDIA driver (nvidia-smi). Timing on the CPU instead.")
        device = "cpu"
    env_device = "gpu" if device.startswith("cuda") else "cpu"
    cfg = load_config(ROOT / "config" / "level3.toml")
    results = {}
    for n in envs:
        env = RacerEnv(num_envs=n, freq=cfg.env.freq, sim_config=cfg.sim, track=cfg.env.track,
                       sensor_range=cfg.env.sensor_range, disturbances=cfg.env.get("disturbances"),
                       randomizations=cfg.env.get("randomizations"), seed=0, device=env_device,
                       **RUN26)
        env.reset(seed=0)
        action = jp.zeros((n, 4))
        for _ in range(5):  # Compile
            obs, *_ = env.step(action)
        jax.block_until_ready(obs)
        t0 = time.perf_counter()
        for _ in range(steps):
            obs, *_ = env.step(action)
        jax.block_until_ready(obs)
        sps = n * steps / (time.perf_counter() - t0)
        results[n] = sps
        print(f"  simulation, {n:6d} worlds: {sps:10,.0f} steps/s")
        obs_dim, critic_dim, groups = obs.shape[1], env.critic_obs_dim, env.obs_groups
        env.close()

    torch.set_default_device(device)
    agent = Agent(obs_dim, 4, 256, (-1.0, -1.5, -1.5, -1.5), critic_dim, groups)
    opt = torch.optim.AdamW(agent.parameters(), lr=3e-4)
    for n in envs:
        batch = n * num_steps
        x, cx, a = torch.randn(batch, obs_dim), torch.randn(batch, critic_dim), torch.randn(batch, 4)

        def update(epochs: int = 10, minibatches: int = 8):
            for _ in range(epochs):
                for idx in torch.randperm(batch).chunk(minibatches):
                    _, logp, ent, v = agent.get_action_and_value(x[idx], a[idx], cx=cx[idx])
                    loss = -(logp.mean() + 0.01 * ent.mean()) + v.pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

        update(1, 2)  # Warm up
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        update()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t_update = time.perf_counter() - t0
        t_rollout = batch / results[n]
        t_iter = t_rollout + t_update
        hours = total_timesteps / batch * t_iter / 3600
        print(f"  PPO update, {batch:8,d} samples (10 epochs): {t_update:6.2f} s | iteration "
              f"~{t_iter:5.1f} s (rollout {t_rollout:.1f} s) -> {total_timesteps / 1e6:.0f}M steps "
              f"in ~{hours:.1f} h")


if __name__ == "__main__":
    fire.Fire(bench)
