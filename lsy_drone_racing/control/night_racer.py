"""Level-3 RL racer trained by night/ppo.py: numpy-only deployment (attitude control, yaw 0, 50 Hz).

The policy works in the horizontal frame of the target gate and uses only the official observations.
Two networks ship next to this file as night_racer_<name>.npz (see night/HANDOFF.md):
    b1  default, slows down before the finish, also trained on level 2 and tight layouts
    v7  simulation only: slightly faster, but crosses the finish at about 4 m/s
Choose one with `network` under [controller] in the config. The environment variable
NIGHT_RACER=<name or file.npz> overrides it.
    python scripts/sim.py --config level3_night.toml
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger("lsy_drone_racing.night_racer")

MASS, THRUST = 0.0434, (4 * 0.02136263065537499, 0.8)


def network_path(name: str = "b1") -> Path:
    """Path of a shipped network (b1, v7) or of any exported .npz file."""
    here = Path(__file__).parent
    path = Path(name) if name.endswith(".npz") else here / f"night_racer_{name}.npz"
    if not path.is_file():
        names = sorted(p.stem.removeprefix("night_racer_") for p in here.glob("night_racer_*.npz"))
        raise FileNotFoundError(f"No network '{name}' ({path}). Shipped networks: {names}")
    return path


def _mat(q: NDArray) -> NDArray:
    """Rotation matrices from xyzw quaternions."""
    x, y, z, w = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    m = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    ]
    return np.stack(m, -1).reshape(*x.shape, 3, 3)


class NightPolicy:
    """Batched observation encoding and network (N worlds); the controller uses N = 1."""

    def __init__(self, path: str | Path):
        """Load the exported network."""
        f = np.load(path)
        self.layers = [(f[f"W{i}"], f[f"b{i}"]) for i in range(int(f["n_layers"]))]
        self.mean, self.std = f["mean"], f["std"]
        self.tilt, self.cscale = float(f["tilt"]), float(f["cscale"])
        self.feat = (
            int(f["feat"]) if "feat" in f else 0
        )  # 1: pole miss-distance inputs, 2: + action memory
        self.act = self.old = None  # Last action, and the three before it

    def reset(self, n: int = 1):
        """Forget the previous actions."""
        self.act, self.old = np.zeros((n, 3)), np.zeros((n, 3, 3))

    def observe(self, o: dict[str, NDArray]) -> tuple[NDArray, NDArray]:
        """Network inputs and gate frame from batched official observations."""
        p, v, n = o["pos"].astype(np.float64), o["vel"], o["pos"].shape[0]
        rows, seq = np.arange(n), o["gate_sequence"]
        n_pass = seq.shape[1]
        k = np.clip(o["n_gates_passed"], 0, n_pass)
        R, gp, gR = _mat(o["quat"]), o["gates_pos"], _mat(o["gates_quat"])
        gv, ov = o["gates_visited"].astype(float), o["obstacles_visited"].astype(float)
        tg = seq[rows, np.minimum(k, n_pass - 1)]
        tR = gR[rows, tg]
        h = tR[:, :2, 0] / (np.linalg.norm(tR[:, :2, 0], axis=-1, keepdims=True) + 1e-9)
        F = np.zeros((n, 3, 3))
        F[:, 0, 0], F[:, 1, 0], F[:, 0, 1], F[:, 1, 1], F[:, 2, 2] = (
            h[:, 0],
            h[:, 1],
            -h[:, 1],
            h[:, 0],
            1,
        )

        def loc(x: NDArray) -> NDArray:
            return np.einsum("nji,nj->ni", F, x)

        rel = loc(gp[rows, tg] - p)
        w = np.einsum("nij,nj->ni", R, o["ang_vel"])
        out = [
            rel,
            np.tanh(rel / 0.25),
            loc(v),
            loc(R[:, :, 2]),
            loc(R[:, :, 0])[:, :2],
            loc(w) * 0.2,
            loc(tR[:, :, 0])[:, 2:],
            tR[:, 2, 1:2],
            gv[rows, tg][:, None],
            p[:, 2:],
            self.act,
            (k[:, None] == np.arange(n_pass)).astype(float),
        ]
        for j in (1, 2):
            g = seq[rows, np.minimum(k + j, n_pass - 1)]
            x = np.concatenate(
                [loc(gp[rows, g] - p), loc(gR[rows, g][:, :, 0])[:, :2], gv[rows, g][:, None]], -1
            )
            out.append(np.where((k + j < n_pass)[:, None], x, 0.0))
        r = rows[:, None]
        d = np.linalg.norm(gp - p[:, None], axis=-1)
        d[rows, tg] += 1e3
        i = np.argsort(d, -1, kind="stable")[:, :3]
        gr = np.einsum("nji,nkj->nki", F, gp[r, i] - p[:, None])
        ga = np.einsum("nji,nkj->nki", F, gR[..., 0][r, i])
        sg = np.sign(ga[..., :1] + 1e-6)
        out.append(np.concatenate([gr, ga[..., :2] * sg, gv[r, i][..., None]], -1).reshape(n, -1))
        pr = o["obstacles_pos"][..., :2] - p[:, None, :2]
        d = np.linalg.norm(pr, axis=-1)
        i = np.argsort(d, -1, kind="stable")
        pl, d = np.einsum("nji,nkj->nki", F[:, :2, :2], pr[r, i]), d[r, i][..., None]
        x = [pl, pl / (d + 1e-6) * np.exp(-d / 0.4), ov[r, i][..., None]]
        if (
            self.feat
        ):  # Miss distance and distance along the velocity and along the line to the gate
            for u, eps in ((loc(v)[:, :2], 0.3), (rel[:, :2], 0.1)):
                e = (u / np.sqrt((u * u).sum(-1, keepdims=True) + eps**2))[:, None]
                al = (pl * e).sum(-1, keepdims=True)
                cr = pl[..., 1:] * e[..., :1] - pl[..., :1] * e[..., 1:]
                near = (
                    np.exp(-np.abs(cr) / 0.15) * np.sign(cr) * (al > 0) * np.exp(-np.maximum(al, 0))
                )
                x += [cr, near, al]
        out.append(np.concatenate(x, -1).reshape(n, -1))
        if self.feat > 1:
            out.append(self.old.reshape(n, -1))
        return np.concatenate(out, -1), F

    def __call__(self, o: dict[str, NDArray]) -> NDArray:
        """Attitude commands (N, 4) [roll, pitch, yaw, thrust]."""
        x, F = self.observe(o)
        x = np.clip((x - self.mean) / self.std, -8, 8)
        for W, b in self.layers[:-1]:
            x = x @ W + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        a = np.clip(x @ self.layers[-1][0] + self.layers[-1][1], -1.5, 1.5)
        self.old = np.concatenate([self.act[:, None], self.old[:, :-1]], 1)
        self.act = a
        m = np.linalg.norm(a[:, :2], axis=-1, keepdims=True)
        th = np.minimum(m, 1) * self.tilt
        b = np.concatenate([a[:, :2] / (m + 1e-6) * np.sin(th), np.cos(th)], -1)
        b = np.einsum("nij,nj->ni", F, b)
        cmd = np.stack(
            [
                -np.arcsin(np.clip(b[:, 1], -1, 1)),
                np.arctan2(b[:, 0], b[:, 2]),
                0 * b[:, 0],
                np.clip(MASS * 9.81 * (1 + self.cscale * a[:, 2]), *THRUST),
            ],
            -1,
        )
        return cmd.astype(np.float32)


class NightRacer(Controller):
    """Flies the exported policy."""

    def __init__(self, obs: dict[str, NDArray], info: dict, config: dict):
        """Load the network."""
        super().__init__(obs, info, config)
        path = network_path(os.environ.get("NIGHT_RACER") or config.controller.get("network", "b1"))
        logger.info(f"Night racer network: {path.name}")
        self.policy = NightPolicy(path)
        self.policy.reset()
        self._n_pass = len(obs["gate_sequence"])
        self._finished = False

    def compute_control(self, obs: dict[str, NDArray], info: dict | None = None) -> NDArray:
        """Attitude command [roll, pitch, yaw, thrust]."""
        keys = (
            "pos",
            "quat",
            "vel",
            "ang_vel",
            "n_gates_passed",
            "gate_sequence",
            "gates_pos",
            "gates_quat",
            "gates_visited",
            "obstacles_pos",
            "obstacles_visited",
        )
        return self.policy({k: np.asarray(obs[k])[None] for k in keys})[0]

    def step_callback(
        self,
        action: NDArray,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Stop after the last gate."""
        self._finished = bool(obs["n_gates_passed"] >= self._n_pass)
        return self._finished

    def episode_reset(self):
        """Reset for the next episode."""
        self.policy.reset()
        self._finished = False
