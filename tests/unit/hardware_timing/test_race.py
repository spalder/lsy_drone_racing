"""Measured-gate admission and return on a small synthetic course."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from ml_collections import ConfigDict

import numpy as np
import pytest

from lsy_drone_racing.hardware_timing.race import RaceRoute
from lsy_drone_racing.utils import load_config
from scripts.hardware_timing import ROOT


def course(path: Path, lateral: float = 0.0) -> tuple[ConfigDict, dict]:
    cfg = load_config(ROOT / "config/hardware_timing.toml")
    cfg.env.track.gates = cfg.env.track.gates[:1]
    cfg.env.track.obstacles = cfg.env.track.obstacles[:0]
    cfg.env.track.gate_order = [1]
    cfg.lab.tracking_error = 0.025
    cfg.race.crossing_window_m = 0.46
    cfg.controller.file = "attitude_mpcc_v3_safe.py"
    pad = np.array([-1.0, lateral, 0.01])
    layout = dict(
        pad=pad,
        gates_pos=[[0.0, 0.0, 0.7]],
        gates_quat=[[0.0, 0.0, 0.0, 1.0]],
        obstacles_pos=np.empty((0, 3)),
    )
    climb = np.linspace(pad, [-1.0, lateral, 0.7], 151)
    lane = np.linspace(climb[-1], [0.51, lateral, 0.7], 301)[1:]
    pos = np.concatenate((climb, lane))
    t = np.arange(len(pos)) / 50
    vel = np.gradient(pos, 0.02, axis=0)
    np.savez(
        path,
        pos=pos,
        vel=vel,
        t=t,
        controller=cfg.controller.file,
        n_gates_passed=(pos[:, 0] > 0).astype(int),
        source="simulation",
    )
    return cfg, layout


def test_scheduled_gate_and_recovery(tmp_path: Path) -> None:
    tape = tmp_path / "lap.npz"
    cfg, layout = course(tape)
    route = RaceRoute(cfg, tape, layout, measured=False)
    assert route.minimum[0] > 0
    i = route.crossings[0]
    gate = route.allowed_gate(i)
    p = route.pos[i]
    assert gate == 0
    assert route.geometry.segment(p, p)[0] < 0
    obs = dict(pos=p, vel=route.vel[i], quat=[0.0, 0.0, 0.0, 1.0], n_gates_passed=1)
    route.monitor(obs)
    recovery = route.recovery(obs, "abort")
    assert recovery.recovering
    assert recovery.phase.allowed_gate == 0
    assert recovery.phases[-1].allowed_gate is None
    np.testing.assert_array_equal(recovery.phases[-1].end, layout["pad"])


def test_gate_material_remains_closed(tmp_path: Path) -> None:
    tape = tmp_path / "lap.npz"
    cfg, layout = course(tape, lateral=0.18)
    with pytest.raises(ValueError, match="gate1"):
        RaceRoute(cfg, tape, layout, measured=False)


def test_measured_race_needs_matching_demonstrated_pace(tmp_path: Path) -> None:
    tape = tmp_path / "lap.npz"
    cfg, layout = course(tape)
    cfg.lab.survey_verified = True
    cfg.race.qualification_id = "other run"
    cfg.race.qualified_controller = "attitude_mpcc_v3.py"
    with pytest.raises(ValueError, match="demonstrated run"):
        RaceRoute(cfg, tape, layout, measured=True)
