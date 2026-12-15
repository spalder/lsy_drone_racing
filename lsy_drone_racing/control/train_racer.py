"""PPO training for the RL racer (gate-progress reward, Song et al. 2023).

Adapted from train_rl.py (CleanRL PPO). Differences: RacerEnv instead of the random-trajectory env,
2x128 networks, running observation normalization, and correct episode boundaries for the race env:
crashes and finishes cut the value, time limits bootstrap it, and the junk auto-reset step after
every termination is masked out of the update and the normalization statistics.

Run with the tests env (has torch):
    .pixi/envs/tests/bin/python lsy_drone_racing/control/train_racer.py --total_timesteps 50_000_000
"""

from __future__ import annotations

import csv
import dataclasses
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# JAX (the simulation) must not grab most of the GPU memory up front: PyTorch (PPO) needs it too
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import fire
import jax
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium.wrappers.vector.jax_to_torch import JaxToTorch
from torch import Tensor
from torch.distributions.normal import Normal

from lsy_drone_racing.control.racer_core import C_OFFSET, C_SCALE
from lsy_drone_racing.control.racer_env import RacerEnv
from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).parents[2]


# region Arguments
@dataclass
class Args:
    """Training configuration."""

    seed: int = 42
    config: str = "level2_racer_train.toml"
    device: str = "cpu"  # "cuda" trains on the GPU: simulation (JAX) and PPO (PyTorch) stay there
    freq: int = 0  # Policy (env step) frequency in Hz; 0 uses the config's
    resume: str | None = None  # Run dir whose checkpoint.pt (weights, sigma, obs statistics) to continue
    continue_run: str | None = None  # Interrupted run dir to finish in place, with its own settings
    note: str = ""  # Short description of the run, written to note.md in the run dir
    run_dir: str = "runs/racer"

    # PPO
    total_timesteps: int = 50_000_000
    learning_rate: float = 3e-4
    num_envs: int = 4096
    num_steps: int = 64
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Network: action order is [c, roll, pitch]
    hidden: int = 128
    logstd_init: tuple[float, ...] = (-1.0, -1.5, -1.5)  # Per action; the last repeats if short
    sigma_scale: float = 1.0  # On resume, multiply the action noise std by this (low-noise fine-tune)
    obs_clip: float = 5.0
    # Pole inputs: 0 = all poles in ID order (runs up to 18), k = the k nearest poles, nearest first
    nearest_poles: int = 0
    # Observations and roll/pitch actions in the target-gate frame (x through the gate, z up)
    gate_frame: bool = False
    # Other gates (not target or next) as obstacle inputs: the k nearest, nearest first (0: none)
    nearest_gates: int = 0
    # With gate_frame: > 0 aims the frame's x from the drone at a point this far (m) behind the
    # target gate; 0 uses the gate's pass direction
    frame_waypoint: float = 0.0
    last_action: bool = False  # Previous command as input (turned into the gate frame if used)
    # Last pass: next-gate input is a virtual gate this far (m) behind the last gate (0: repeat it)
    exit_gate: float = 0.0
    all_gates: bool = False  # Obstacle gates: every gate nearest first (replaces nearest_gates)
    prev_gate: bool = False  # Input block for the gate passed last (fixed slot)
    body_rates: bool = False  # Body-frame angular velocity as input
    privileged_critic: bool = False  # Critic also gets privileged inputs (racer_env.privileged_obs)
    sigma_max: tuple[float, ...] = ()  # Cap on the action noise std per action (empty: none)
    frame_blend: float = 0.0  # Gate frame turns from the passed gate to the target over this (m)
    next_rel_target: bool = False  # Next gate corners relative to the target's corners
    id_gates: bool = False  # Every gate in a fixed input slot by ID
    pass_onehot: bool = False  # Which pass is flown (one-hot) as input
    # Policy: one shared encoder per object group (ID gates, poles), codes kept in slot order
    shared_encoders: bool = False
    enc_hidden: int = 64
    enc_out: int = 32
    ceiling: float = 0.0  # Flying higher than this (m, e.g. the pole tops) counts as a crash
    # Flying through any gate except as the target's pass (backwards, or not the target) is a crash
    any_gate_crash: bool = False
    # Control: "attitude" or "body_rate" ([wx, wy, wz, thrust], first-principles dynamics only)
    control: str = "attitude"
    yaw_rate: bool = False  # Attitude control with a 4th output: yaw rate (heading is controlled)
    heading_frame: bool = False  # Inputs in the drone's heading frame (x along the nose, z up)
    heading_coef: float = 0.0  # Reward for pointing the nose at the target gate (per step)
    # Penalty for the nose pointing away from the horizontal velocity, per step:
    # coef x angle / pi, faded out below 0.5 m/s
    velocity_heading_coef: float = 0.0
    # Pole clearance penalty per step: pole_coef x linear from pole_margin (m, drone to pole axis,
    # xy) down to contact
    pole_coef: float = 0.0
    pole_margin: float = 0.35
    # Switch off the target gate's ID slot (far placeholder, flag -1; left out of the normalization)
    skip_target_slot: bool = False
    air_start_yaw: bool = False  # Mid-air starts face a random direction
    # Targeted mid-air starts (fractions of the mid-air starts): just behind the gate just passed,
    # and with the target leg's pole in the way; both moving at U(targeted_start_speed) m/s
    pass_start_frac: float = 0.0
    pole_start_frac: float = 0.0
    # Approach starts: on a leg 1-2.5 m before the pole nearest to it, flying at the target gate
    approach_start_frac: float = 0.0
    targeted_start_speed: tuple[float, float] = (1.0, 3.0)
    # Run 28's input layout (racer_core.simple_obs_input, 101 inputs): needs heading_frame and
    # yaw_rate; implies shared encoders whose codes are summed per group, the target gate's slot
    # masked out. pole_field > 0 adds the pole field with that length (m) as 2 more inputs.
    simple_obs: bool = False
    pole_field: float = 0.0

    # Reward. progress_coef = 5 restores the paper's ratio of progress to the other terms for
    # this slower drone (progress per step ~0.02 here vs ~0.2 in the paper).
    progress_coef: float = 5.0
    height_weight: float = 4.0  # Progress distance sqrt(dx^2 + dy^2 + 4 dz^2): height error counts 2x
    approach_dist: float = 0.0  # Behind/beside the target gate, progress counts toward this point
    # Via-point curriculum: for pass k with via_pass_dist[k] > 0, progress first counts toward a
    # point that far in front of the gate (reached within via_radius, +via_bonus). Both passes into
    # gate 1 need it; pass 4 uses 0.6 m so the line from gate 3 clears pole 1 on the front side.
    # Empty tuple disables it (runs 11-12 used (0.0, 0.35, 0.0, 0.0, 0.6) with via_bonus 5).
    via_pass_dist: tuple[float, ...] = ()
    via_radius: float = 0.25
    via_bonus: float = 5.0
    wrong_way_crash: bool = False  # Flying backwards through the target gate is a crash
    # Invisible wall in the target gate's plane: reaching its far side without passing it is a crash
    wall_crash: bool = True
    # Progress per step is capped at this speed (m/s) while the target gate is not revealed (0: off)
    unrevealed_speed_cap: float = 0.0
    rate_coef: float = 0.01
    crash_penalty: float = 10.0
    gate_bonus: float = 10.0  # Every gate pass, including the last one
    finish_bonus: float = 10.0

    # Thrust mapping c = c_offset + c_scale * a_c (m/s^2); a_c = 0 is hover at the nominal mass
    c_offset: float = C_OFFSET
    c_scale: float = C_SCALE

    # Start states: fraction of mid-air starts (rest on the ground), route-start noise std in m, and
    # fraction of mid-air starts placed right in front of the target gate instead of along a leg
    air_start_frac: float = 1.0
    air_start_sigma: float = 0.283  # Half the inner gate diagonal
    front_start_frac: float = 0.3

    # Hover cutoff: episodes without a gate pass for stall_time s end with -stall_penalty
    stall_time: float = 0.0  # 0 disables the cutoff
    stall_penalty: float = 10.0
    # Penalty ramp: with penalty_start > 0, crash and hover penalties grow linearly from
    # penalty_start to crash_penalty / stall_penalty over the iterations in penalty_ramp
    penalty_start: float = 0.0
    penalty_ramp: tuple[int, int] = (100, 250)
    # Right after a gate pass, progress counts toward a point this far behind it until the drone is
    # that far past the gate's plane (0: off)
    exit_dist: float = 0.0
    air_start_speed: float = 0.0  # Mid-air starts move toward the target gate at U(0, this) m/s
    # Fraction of the mid-air start legs drawn by recent failure rate per pass (rest uniform)
    failure_starts: float = 0.0

    checkpoint_every: int = 10
    snapshot_every: int = 50  # Also keep the actor export of every n-th iteration as actor_it<n>.npz

    # Filled at runtime
    batch_size: int = 0
    num_iterations: int = 0

    @staticmethod
    def create(**kwargs: Any) -> Args:
        """Create arguments and derived sizes."""
        args = Args(**kwargs)
        args.batch_size = int(args.num_envs * args.num_steps)
        args.num_iterations = args.total_timesteps // args.batch_size
        return args


def set_seeds(seed: int):
    """Seed everything."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(args: Args) -> JaxToTorch:
    """Create the vectorized training env."""
    config = load_config(ROOT / "config" / args.config)
    env_device = "gpu" if args.device.startswith("cuda") else "cpu"
    # New JAX arrays (actions, weights) must live where the simulation runs
    jax.config.update("jax_default_device", jax.devices(env_device)[0])
    env = RacerEnv(
        num_envs=args.num_envs,
        freq=args.freq or config.env.freq,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.sensor_range,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=args.seed,
        device=env_device,
        progress_coef=args.progress_coef,
        height_weight=args.height_weight,
        approach_dist=args.approach_dist,
        via_pass_dist=tuple(args.via_pass_dist),
        via_radius=args.via_radius,
        via_bonus=args.via_bonus,
        wrong_way_crash=args.wrong_way_crash,
        wall_crash=args.wall_crash,
        unrevealed_speed_cap=args.unrevealed_speed_cap,
        rate_coef=args.rate_coef,
        crash_penalty=args.crash_penalty,
        gate_bonus=args.gate_bonus,
        finish_bonus=args.finish_bonus,
        air_start_frac=args.air_start_frac,
        air_start_sigma=args.air_start_sigma,
        front_start_frac=args.front_start_frac,
        stall_time=args.stall_time,
        stall_penalty=args.stall_penalty,
        c_offset=args.c_offset,
        c_scale=args.c_scale,
        nearest_poles=args.nearest_poles,
        gate_frame=args.gate_frame,
        nearest_gates=args.nearest_gates,
        frame_waypoint=args.frame_waypoint,
        last_action=args.last_action,
        exit_gate=args.exit_gate,
        all_gates=args.all_gates,
        prev_gate=args.prev_gate,
        body_rates=args.body_rates,
        exit_dist=args.exit_dist,
        air_start_speed=args.air_start_speed,
        privileged_critic=args.privileged_critic,
        frame_blend=args.frame_blend,
        next_rel_target=args.next_rel_target,
        id_gates=args.id_gates,
        pass_onehot=args.pass_onehot,
        ceiling=args.ceiling,
        any_gate_crash=args.any_gate_crash,
        control=args.control,
        yaw_rate=args.yaw_rate,
        heading_frame=args.heading_frame,
        heading_coef=args.heading_coef,
        velocity_heading_coef=args.velocity_heading_coef,
        pole_coef=args.pole_coef,
        pole_margin=args.pole_margin,
        skip_target_slot=args.skip_target_slot,
        air_start_yaw=args.air_start_yaw,
        pass_start_frac=args.pass_start_frac,
        pole_start_frac=args.pole_start_frac,
        approach_start_frac=args.approach_start_frac,
        targeted_start_speed=tuple(args.targeted_start_speed),
        simple_obs=args.simple_obs,
        pole_field=args.pole_field,
    )
    return JaxToTorch(env, torch.device(args.device))


def episode_start(envs: JaxToTorch) -> tuple[Tensor, Tensor]:
    """Gate index each world currently targets and whether it sits on the ground (z < 0.1 m).

    Read right after a reset, this is the start gate and start type of the new episode.
    """
    data = envs.unwrapped.data
    n0 = torch.as_tensor(np.asarray(data.n_gates_passed[:, 0]), device=envs.device)
    ground = torch.as_tensor(np.asarray(data.sim_data.states.pos[:, 0, 2]) < 0.1, device=envs.device)
    return n0, ground


# region Normalization
class RunningMeanStd:
    """Running mean and variance of the observations (parallel algorithm of Chan et al.)."""

    def __init__(self, dim: int, clip: float):
        """Start with zero mean and unit variance."""
        self.mean = torch.zeros(dim, dtype=torch.float64)
        self.var = torch.ones(dim, dtype=torch.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: Tensor, keep: Tensor | None = None):
        """Merge the statistics of a batch (n, dim) into the running statistics.

        keep (n, dim) marks the entries to count; the others (switched-off slots) are left out. A
        column without any kept entry keeps its statistics.
        """
        x = x.double()
        n = x.shape[0]
        if keep is None:
            batch_mean, batch_var = x.mean(0), x.var(0, unbiased=False)
        else:
            k = keep.double()
            m = k.sum(0)
            batch_mean = torch.where(m > 0, (x * k).sum(0) / m.clamp(min=1), self.mean)
            batch_var = torch.where(
                m > 0, ((x - batch_mean) ** 2 * k).sum(0) / m.clamp(min=1), self.var
            )
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        m2 = self.var * self.count + batch_var * n + delta**2 * self.count * n / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self) -> Tensor:
        """Standard deviation used for normalization."""
        return torch.sqrt(self.var + 1e-8)

    def __call__(self, x: Tensor) -> Tensor:
        """Normalize and clip observations."""
        return torch.clamp((x - self.mean.float()) / self.std.float(), -self.clip, self.clip)


# region Agent
def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal initialization."""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class StructuredActor(nn.Module):
    """Policy with shared per-object encoders.

    groups: (start, size, count) or (start, size, count, mask start) input blocks of identical
    objects (racer_core.object_groups, simple_layout). Each object of a group goes through the
    group's encoder (same weights for all of them). With a mask start >= 0, each object's code is
    multiplied by its mask input (count inputs from there, not normalized). The codes replace the
    object inputs after the remaining inputs: in slot order, or with pool summed per group. Then a
    2-layer MLP.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int,
        groups: list[tuple[int, ...]],
        enc_hidden: int,
        enc_out: int,
        pool: bool = False,
    ):
        """Build the encoders and the MLP; the small last layer makes the initial output ~0."""
        super().__init__()
        self.groups = [tuple(int(v) for v in g) + (-1,) * (4 - len(g)) for g in groups]
        self.pool = pool
        in_objects = set()
        for start, size, count, mask in self.groups:
            in_objects |= set(range(start, start + size * count))
            if mask >= 0:
                in_objects |= set(range(mask, mask + count))
        self.register_buffer(
            "rest_idx", torch.tensor([i for i in range(obs_dim) if i not in in_objects])
        )
        self.encoders = nn.ModuleList(
            nn.Sequential(
                layer_init(nn.Linear(size, enc_hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(enc_hidden, enc_out)),
                nn.Tanh(),
            )
            for _, size, _, _ in self.groups
        )
        n_codes = sum(enc_out if pool else count * enc_out for _, _, count, _ in self.groups)
        n_in = len(self.rest_idx) + n_codes
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(n_in, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Action means (B, act_dim) from normalized inputs (B, obs_dim)."""
        parts = [x[:, self.rest_idx]]
        for (start, size, count, mask), encoder in zip(self.groups, self.encoders):
            codes = encoder(x[:, start : start + size * count].reshape(-1, count, size))
            if mask >= 0:
                codes = codes * x[:, mask : mask + count, None]
            parts.append(codes.sum(1) if self.pool else codes.reshape(x.shape[0], -1))
        return self.mlp(torch.cat(parts, -1))


def off_slot_mask(x: Tensor, groups: list[tuple[int, int, int]]) -> Tensor:
    """Entries of x (n, dim) to count in the statistics: all but switched-off gate slots.

    A switched-off slot (skip_target_slot) is a 13-input gate slot whose flag (its last input) is -1.
    """
    keep = torch.ones_like(x, dtype=torch.bool)
    for start, size, count, *_ in groups:
        if size != 13:  # Gate slots only
            continue
        for k in range(count):
            sl = slice(start + k * size, start + (k + 1) * size)
            keep[:, sl] = (x[:, sl.stop - 1] != -1.0)[:, None]
    return keep


def tie_statistics(rms: RunningMeanStd, groups: list[tuple[int, int, int]]):
    """Give every object slot of a group the same normalization (pooled over the slots).

    A shared encoder must see every object scaled the same way.
    """
    for start, size, count, *_ in groups:
        sl = slice(start, start + size * count)
        mean, var = rms.mean[sl].view(count, size), rms.var[sl].view(count, size)
        pooled_mean = mean.mean(0)
        pooled_var = (var + mean**2).mean(0) - pooled_mean**2
        rms.mean[sl] = pooled_mean.repeat(count)
        rms.var[sl] = pooled_var.repeat(count)


class Agent(nn.Module):
    """Separate actor and critic MLPs with tanh activations."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int,
        logstd_init: tuple[float, ...],
        critic_dim: int | None = None,
        groups: list[tuple[int, ...]] | None = None,
        enc_hidden: int = 64,
        enc_out: int = 32,
        pool: bool = False,
    ):
        """Build the networks. The small final actor layer makes the initial policy output ~0.

        critic_dim: input size of the critic if it differs from the actor's (privileged critic).
        groups: object input blocks for a StructuredActor with shared encoders (None: plain MLP).
        pool: the StructuredActor sums the codes of each group.
        """
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(critic_dim or obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        if groups:
            self.actor_mean = StructuredActor(
                obs_dim, act_dim, hidden, groups, enc_hidden, enc_out, pool
            )
        else:
            self.actor_mean = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, act_dim), std=0.01),
                nn.Tanh(),
            )
        self.actor_logstd = nn.Parameter(torch.tensor([logstd_init], dtype=torch.float32))

    def get_value(self, x: Tensor) -> Tensor:
        """Value estimate."""
        return self.critic(x)

    def get_action_and_value(
        self,
        x: Tensor,
        action: Tensor | None = None,
        deterministic: bool = False,
        cx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample (or evaluate) actions; return action, log-prob, entropy and value.

        cx is the critic input when it differs from the actor input (privileged critic).
        """
        action_mean = self.actor_mean(x)
        probs = Normal(action_mean, torch.exp(self.actor_logstd.expand_as(action_mean)))
        if action is None:
            action = action_mean if deterministic else probs.sample()
        value = self.critic(x if cx is None else cx)
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), value


def save_checkpoint(
    path: Path,
    agent: Agent,
    obs_rms: RunningMeanStd,
    args: Args,
    iteration: int,
    critic_rms: RunningMeanStd | None = None,
):
    """Save the torch checkpoint and the numpy actor export used for deployment."""
    critic_stats = {}
    if critic_rms is not None:
        critic_stats = {
            "critic_obs_mean": critic_rms.mean,
            "critic_obs_var": critic_rms.var,
            "critic_obs_count": critic_rms.count,
        }
    torch.save(
        {
            "agent": agent.state_dict(),
            "obs_mean": obs_rms.mean,
            "obs_var": obs_rms.var,
            "obs_count": obs_rms.count,
            **critic_stats,
            "args": dataclasses.asdict(args),
            "actor_groups": getattr(agent.actor_mean, "groups", None),
            "iteration": iteration,
        },
        path / "checkpoint.pt",
    )
    actor = agent.actor_mean
    structure = {}
    if isinstance(actor, StructuredActor):  # Encoders and layout for racer_core.actor_forward
        for g, encoder in enumerate(actor.encoders):
            enc_layers = [m for m in encoder if isinstance(m, nn.Linear)]
            for j, layer in enumerate(enc_layers):
                structure[f"enc{g}_W{j}"] = layer.weight.detach().cpu().numpy()
                structure[f"enc{g}_b{j}"] = layer.bias.detach().cpu().numpy()
        structure |= {
            "group_start": np.array([g[0] for g in actor.groups], dtype=np.int32),
            "group_size": np.array([g[1] for g in actor.groups], dtype=np.int32),
            "group_count": np.array([g[2] for g in actor.groups], dtype=np.int32),
            "group_mask": np.array([g[3] for g in actor.groups], dtype=np.int32),
            "group_pool": np.bool_(actor.pool),
            "rest_idx": actor.rest_idx.cpu().numpy().astype(np.int32),
        }
        actor = actor.mlp
    layers = [m for m in actor if isinstance(m, nn.Linear)]
    np.savez(
        path / "actor.npz",
        **structure,
        **{f"W{i}": layer.weight.detach().cpu().numpy() for i, layer in enumerate(layers)},
        **{f"b{i}": layer.bias.detach().cpu().numpy() for i, layer in enumerate(layers)},
        obs_mean=obs_rms.mean.cpu().numpy().astype(np.float32),
        obs_std=obs_rms.std.cpu().numpy().astype(np.float32),
        obs_clip=np.float32(obs_rms.clip),
        c_offset=np.float32(args.c_offset),
        c_scale=np.float32(args.c_scale),
        nearest_poles=np.int32(args.nearest_poles),
        gate_frame=np.bool_(args.gate_frame),
        nearest_gates=np.int32(args.nearest_gates),
        frame_waypoint=np.float32(args.frame_waypoint),
        last_action=np.bool_(args.last_action),
        exit_gate=np.float32(args.exit_gate),
        all_gates=np.bool_(args.all_gates),
        prev_gate=np.bool_(args.prev_gate),
        body_rates=np.bool_(args.body_rates),
        frame_blend=np.float32(args.frame_blend),
        next_rel_target=np.bool_(args.next_rel_target),
        id_gates=np.bool_(args.id_gates),
        pass_onehot=np.bool_(args.pass_onehot),
        control=np.str_(args.control),
        yaw_rate=np.bool_(args.yaw_rate),
        heading_frame=np.bool_(args.heading_frame),
        skip_target_slot=np.bool_(args.skip_target_slot),
        simple_obs=np.bool_(args.simple_obs),
        pole_field=np.float32(args.pole_field),
        freq=np.int32(args.freq or load_config(ROOT / "config" / args.config).env.freq),
    )


def write_note(run_path: Path, args: Args, overrides: dict[str, Any]):
    """Write note.md: description, start checkpoint and the settings that differ from the defaults."""
    lines = [f"# Run {run_path.name}", "", args.note or "(no description given)", ""]
    lines.append(f"- Started: {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- Resumed from: {args.resume or 'scratch'}")
    lines.append(f"- Config: {args.config}")
    changed = {k: v for k, v in overrides.items() if k != "note"}
    lines.append("- Settings changed on the command line: " + (
        ", ".join(f"{k}={v}" for k, v in changed.items()) if changed else "none"
    ))
    (run_path / "note.md").write_text("\n".join(lines) + "\n")


# region Train
def train(**kwargs: Any) -> Path:
    """Train the racer with PPO. Keyword arguments override fields of Args."""
    args = Args.create(**kwargs)
    start_it, fields = 0, None
    if args.continue_run:
        # Continue an interrupted run in place with its own settings, from its last checkpoint. The
        # optimizer state is not saved, so Adam restarts its moment estimates.
        run_path = ROOT / args.continue_run
        ck = torch.load(run_path / "checkpoint.pt", weights_only=False, map_location=args.device)
        saved = {k: v for k, v in ck["args"].items() if k not in ("batch_size", "num_iterations")}
        # Settings given on the command line override the run's own (e.g. a new rule)
        changed = {k: v for k, v in kwargs.items() if k != "continue_run"}
        args = Args.create(**{**saved, **changed, "continue_run": args.continue_run})
        lines = (run_path / "progress.csv").read_text().splitlines(keepends=True)
        # Older checkpoints don't store their iteration: the last multiple of checkpoint_every
        n_rows = len(lines) - 1
        start_it = ck.get("iteration", n_rows // args.checkpoint_every * args.checkpoint_every)
        (run_path / "progress.csv").write_text("".join(lines[: start_it + 1]))
        fields = lines[0].strip().split(",")
        with open(run_path / "note.md", "a") as f:
            new = ", ".join(f"{k}={v}" for k, v in changed.items())
            f.write(f"- Continued: {time.strftime('%Y-%m-%d %H:%M')} from iteration {start_it}"
                    + (f", changed: {new}" if new else "") + "\n")
    else:
        run_path = ROOT / args.run_dir / time.strftime("%Y%m%d-%H%M%S")
        run_path.mkdir(parents=True, exist_ok=True)
        write_note(run_path, args, kwargs)
    set_seeds(args.seed + start_it)
    (run_path / "iterations.txt").write_text(f"{args.num_iterations}\n")  # For eval_loop.sh
    print(f"Run dir: {run_path}")
    print(f"{args.num_iterations} iterations of {args.batch_size} samples")

    envs = make_env(args)
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]
    dt = 1.0 / (args.freq or load_config(ROOT / "config" / args.config).env.freq)
    torch.set_default_device(args.device)  # Model, buffers and statistics live on this device
    pad = lambda v: tuple(v[:act_dim]) + (v[-1],) * (act_dim - len(v))  # noqa: E731
    privileged = args.privileged_critic
    critic_dim = envs.unwrapped.critic_obs_dim if privileged else obs_dim
    groups = envs.unwrapped.obs_groups if args.shared_encoders or args.simple_obs else None
    agent = Agent(
        obs_dim, act_dim, args.hidden, pad(args.logstd_init), critic_dim, groups, args.enc_hidden,
        args.enc_out, pool=args.simple_obs,
    )
    raw_cols = envs.unwrapped.raw_obs_cols  # Mask inputs (slot flags): never normalized
    optimizer = optim.AdamW(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd(obs_dim, args.obs_clip)
    critic_rms = RunningMeanStd(critic_dim, args.obs_clip) if privileged else None
    if args.continue_run or args.resume:
        if args.resume and not args.continue_run:
            ck = torch.load(
                ROOT / args.resume / "checkpoint.pt", weights_only=False, map_location=args.device
            )
        agent.load_state_dict(ck["agent"])
        obs_rms.mean, obs_rms.var, obs_rms.count = ck["obs_mean"], ck["obs_var"], ck["obs_count"]
        if critic_rms is not None and "critic_obs_mean" in ck:
            critic_rms.mean, critic_rms.var = ck["critic_obs_mean"], ck["critic_obs_var"]
            critic_rms.count = ck["critic_obs_count"]
    if args.continue_run:
        print(f"Continuing from iteration {start_it}")
    elif args.resume:
        if args.sigma_scale != 1.0:
            with torch.no_grad():
                agent.actor_logstd += float(np.log(args.sigma_scale))
            sigma = torch.exp(agent.actor_logstd).flatten().tolist()
            print(f"Action noise std scaled by {args.sigma_scale}: {[round(s, 3) for s in sigma]}")
        n_done = sum(1 for _ in open(ROOT / args.resume / "progress.csv")) - 1
        print(f"Resumed from {args.resume} (checkpoint of iteration {n_done // 10 * 10})")

    T, N = args.num_steps, args.num_envs
    obs = torch.zeros((T, N, obs_dim))  # normalized with the statistics of this rollout
    raw_obs = torch.zeros((T, N, obs_dim))
    cobs = torch.zeros((T, N, critic_dim)) if privileged else None  # Critic inputs, normalized
    raw_cobs = torch.zeros((T, N, critic_dim)) if privileged else None
    actions = torch.zeros((T, N, act_dim))
    logprobs = torch.zeros((T, N))
    rewards = torch.zeros((T, N))
    terms = torch.zeros((T, N))
    truncs = torch.zeros((T, N))
    valids = torch.zeros((T, N), dtype=torch.bool)
    values = torch.zeros((T, N))

    next_obs, reset_info = envs.reset(seed=args.seed + start_it)
    next_cobs = reset_info["critic_obs"] if privileged else None
    # Failure-weighted mid-air starts: smoothed failure rate per target pass
    n_pass = int(envs.unwrapped.data.gate_sequence.shape[0])
    fail_ema = np.full(n_pass, 0.5)
    log_sigma_max = torch.log(torch.tensor([pad(args.sigma_max)])) if args.sigma_max else None
    ep_len = torch.zeros(N)
    n_start, ground = episode_start(envs)  # Start gate index and ground/mid-air of each episode
    reported = torch.zeros(N, dtype=torch.bool)  # Timeouts are reported on two consecutive steps
    log_file = open(run_path / "progress.csv", "a" if fields else "w", newline="")
    # Continued runs keep their columns; columns added since are left out of their progress.csv
    log_writer = csv.DictWriter(log_file, fieldnames=fields, extrasaction="ignore") if fields else None
    global_step = start_it * args.batch_size
    train_start = time.time()

    for iteration in range(start_it + 1, args.num_iterations + 1):
        iter_start = time.time()
        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = (
                1.0 - (iteration - 1.0) / args.num_iterations
            ) * args.learning_rate

        penalty = args.crash_penalty
        if args.penalty_start > 0:  # Ramp crash and hover penalties (from scratch: no hover trap)
            r0, r1 = args.penalty_ramp
            frac = float(np.clip((iteration - r0) / max(r1 - r0, 1), 0.0, 1.0))
            penalty = args.penalty_start + frac * (args.crash_penalty - args.penalty_start)
            stall = args.penalty_start + frac * (args.stall_penalty - args.penalty_start)
            envs.unwrapped.set_penalties(penalty, stall)
        attempts, failures = torch.zeros(n_pass), torch.zeros(n_pass)
        pass_ids = torch.arange(n_pass)
        ep_gates, ep_lens, lap_times = [], [], []
        n_finish = n_crash = n_stall = n_wrong = n_wall = n_via = n_ceiling = n_illegal = 0
        n_trunc = n_ground = n_ground_finish = 0
        for step in range(T):
            global_step += N
            raw_obs[step] = next_obs
            obs[step] = obs_rms(next_obs)
            if privileged:
                raw_cobs[step] = next_cobs
                cobs[step] = critic_rms(next_cobs)
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(
                    obs[step], cx=cobs[step] if privileged else None
                )
            values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, term, trunc, info = envs.step(action)
            next_cobs = info["critic_obs"] if privileged else None
            valid = info["valid"].bool()
            rewards[step] = reward
            terms[step] = term.float()
            truncs[step] = trunc.float()
            valids[step] = valid

            # Episode statistics. Gates count only passes flown in the episode (mid-air starts begin
            # at a later gate). Laps and lap times come from ground starts only.
            ep_len += valid.float()
            finished, crashed = info["finished"].bool(), info["crashed"].bool()
            lap_times += (ep_len[finished & ground] * dt).tolist()
            ended = valid & (term.bool() | trunc.bool()) & ~reported
            reported |= ended
            ep_gates += (info["gates_passed"] - n_start)[ended].tolist()
            # Per-pass attempts and failures (an episode fails at the pass it was flying to)
            s0, e = n_start[ended][:, None], info["gates_passed"][ended][:, None]
            attempts += ((pass_ids >= s0) & (pass_ids <= e.clamp(max=n_pass - 1))).sum(0)
            failures += (pass_ids == e).sum(0)
            ep_lens += (ep_len[ended] * dt).tolist()
            n_finish += int(finished.sum())
            n_ground_finish += int((finished & ground).sum())
            n_ground += int((ended & ground).sum())
            n_crash += int(crashed.sum())
            n_stall += int(info["stalled"].sum())
            n_wrong += int(info["wrong_way"].sum())
            n_via += int(info["via_reached"].sum())
            n_wall += int(info["wall"].sum())
            n_ceiling += int(info["ceiling"].sum())
            n_illegal += int(info["illegal"].sum())
            n_trunc += int((ended & trunc.bool() & ~term.bool()).sum())
            if (~valid).any():  # The junk step starts a new episode
                new = ~valid
                n0, g0 = episode_start(envs)
                n_start[new], ground[new] = n0[new], g0[new]
                ep_len[new] = 0
                reported[new] = False

        # GAE. Terminations cut the value, truncations only cut the advantage chain. Junk steps
        # always follow a termination or truncation, so they never leak into valid advantages.
        if args.failure_starts > 0:  # Start more mid-air episodes at the passes that fail most
            attempts, failures = attempts.cpu().numpy(), failures.cpu().numpy()
            rate = failures / np.maximum(attempts, 1)
            fail_ema = np.where(attempts > 0, 0.9 * fail_ema + 0.1 * rate, fail_ema)
            weights = (1 - args.failure_starts) / n_pass + args.failure_starts * fail_ema / max(
                fail_ema.sum(), 1e-6
            )
            envs.unwrapped.set_leg_weights(weights)

        with torch.no_grad():
            next_value = agent.get_value(
                critic_rms(next_cobs) if privileged else obs_rms(next_obs)
            ).flatten()
            advantages = torch.zeros_like(rewards)
            lastgaelam = torch.zeros(N)
            for t in reversed(range(T)):
                nextvalues = next_value if t == T - 1 else values[t + 1]
                delta = rewards[t] + args.gamma * (1.0 - terms[t]) * nextvalues - values[t]
                done = torch.clamp(terms[t] + truncs[t], max=1.0)
                lastgaelam = delta + args.gamma * args.gae_lambda * (1.0 - done) * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values

        mask = valids.reshape(-1)
        b_obs = obs.reshape(-1, obs_dim)[mask]
        b_cobs = cobs.reshape(-1, critic_dim)[mask] if privileged else None
        b_logprobs = logprobs.reshape(-1)[mask]
        b_actions = actions.reshape(-1, act_dim)[mask]
        b_advantages = advantages.reshape(-1)[mask]
        b_returns = returns.reshape(-1)[mask]
        b_values = values.reshape(-1)[mask]
        n_valid = b_obs.shape[0]
        minibatch_size = n_valid // args.num_minibatches

        clipfracs = []
        for _ in range(args.update_epochs):
            b_inds = torch.randperm(n_valid)
            for start in range(0, n_valid - minibatch_size + 1, minibatch_size):
                mb = b_inds[start : start + minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb], b_actions[mb], cx=b_cobs[mb] if privileged else None
                )
                logratio = newlogprob - b_logprobs[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_advantages[mb]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef),
                ).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_clipped = b_values[mb] + torch.clamp(
                        newvalue - b_values[mb], -args.clip_coef, args.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (newvalue - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2
                    ).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                if log_sigma_max is not None:  # Keep the exploration noise below the cap
                    with torch.no_grad():
                        agent.actor_logstd.clamp_(max=log_sigma_max)
            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        # Statistics for the next rollout, from the real states of this one
        x_new = raw_obs.reshape(-1, obs_dim)[mask]
        keep = off_slot_mask(x_new, envs.unwrapped.obs_groups) if args.skip_target_slot else None
        obs_rms.update(x_new, keep)
        if groups:
            tie_statistics(obs_rms, groups)
        if raw_cols:  # The actor multiplies slot codes by these 0/1 flags: keep them as they are
            obs_rms.mean[raw_cols], obs_rms.var[raw_cols] = 0.0, 1.0
        if privileged:
            c_new = raw_cobs.reshape(-1, critic_dim)[mask]
            if keep is not None:  # The critic input starts with the policy input
                keep = torch.cat([keep, torch.ones_like(c_new[:, obs_dim:], dtype=torch.bool)], -1)
            critic_rms.update(c_new, keep)

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        sigma = torch.exp(agent.actor_logstd).detach().flatten().tolist()
        n_eps = len(ep_gates)
        row = {
            "iter": iteration,
            "step": global_step,
            "episodes": n_eps,
            "gates_mean": float(np.mean(ep_gates)) if n_eps else np.nan,
            "gates_max": int(np.max(ep_gates)) if n_eps else 0,
            "finish_rate": n_finish / max(n_eps, 1),
            "ground_episodes": n_ground,
            "ground_finish_rate": n_ground_finish / max(n_ground, 1),
            "crash_rate": n_crash / max(n_eps, 1),
            "stall_rate": n_stall / max(n_eps, 1),
            "wrong_way_rate": n_wrong / max(n_eps, 1),
            "via_per_episode": n_via / max(n_eps, 1),
            "wall_rate": n_wall / max(n_eps, 1),
            "ceiling_rate": n_ceiling / max(n_eps, 1),
            "illegal_rate": n_illegal / max(n_eps, 1),
            "trunc_rate": n_trunc / max(n_eps, 1),
            "ep_len_s": float(np.mean(ep_lens)) if n_eps else np.nan,
            "lap_s": float(np.mean(lap_times)) if lap_times else np.nan,
            "reward_per_step": float(rewards[valids].mean()),
            "pg_loss": pg_loss.item(),
            "v_loss": v_loss.item(),
            "entropy": entropy_loss.item(),
            "approx_kl": approx_kl.item(),
            "clipfrac": float(np.mean(clipfracs)),
            "explained_var": float(explained_var),
            "sigma_c": sigma[0],
            "sigma_roll": sigma[1],
            "sigma_pitch": sigma[2],
            "valid_frac": n_valid / mask.numel(),
            "penalty": penalty,
            **{f"fail_p{k}": float(fail_ema[k]) for k in range(n_pass)},
            "sps": int(args.batch_size / (time.time() - iter_start)),
        }
        if log_writer is None:
            log_writer = csv.DictWriter(log_file, fieldnames=list(row))
            log_writer.writeheader()
        log_writer.writerow(row)
        log_file.flush()
        print(
            f"it {iteration:4d}/{args.num_iterations} step {global_step / 1e6:6.1f}M | "
            f"gates {row['gates_mean']:.2f} (max {row['gates_max']}) fin {row['finish_rate']:.2f} "
            f"lap {row['ground_finish_rate']:.2f} in {row['lap_s']:.2f}s "
            f"crash {row['crash_rate']:.2f} wall {row['wall_rate']:.2f} "
            f"high {row['ceiling_rate']:.2f} illegal {row['illegal_rate']:.2f} "
            f"stall {row['stall_rate']:.2f} pen {row['penalty']:.0f} ep {row['ep_len_s']:.1f}s | "
            f"r/step {row['reward_per_step']:.4f} vl {row['v_loss']:.3f} kl {row['approx_kl']:.4f} "
            f"ev {row['explained_var']:.2f} sig {sigma[0]:.2f}/{sigma[1]:.2f}/{sigma[2]:.2f} | "
            f"{row['sps']} sps",
            flush=True,
        )
        if iteration % args.checkpoint_every == 0 or iteration == args.num_iterations:
            save_checkpoint(run_path, agent, obs_rms, args, iteration, critic_rms)
            if iteration % args.snapshot_every == 0:
                shutil.copy(run_path / "actor.npz", run_path / f"actor_it{iteration}.npz")

    n_trained = global_step - start_it * args.batch_size
    print(f"Trained {n_trained} steps in {(time.time() - train_start) / 60:.1f} min")
    log_file.close()
    envs.close()
    return run_path


if __name__ == "__main__":
    fire.Fire(train)
