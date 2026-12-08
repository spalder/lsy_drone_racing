"""Exercise each independently loadable sortie against deterministic synthetic motion."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lsy_drone_racing.utils import load_config, load_controller

ROOT = Path(__file__).resolve().parents[2]


def _controller(name: str, axis: str = "x") -> tuple:
    config = load_config(ROOT / "config/hardware_timing.toml")
    config.lab.axis = axis
    cls = load_controller(ROOT / f"lsy_drone_racing/control/{name}.py")
    track = config.env.track
    pad = np.array(track.drones[0]["pos"])
    plan = cls.prepare(
        config,
        pad,
        [g["pos"] for g in track.gates],
        Rotation.from_euler("xyz", [g["rpy"] for g in track.gates]).as_quat(),
        [o["pos"] for o in track.obstacles],
        measured=False,
    )
    obs = dict(pos=pad.copy(), quat=np.array([0.0, 0.0, 0.0, 1.0]), vel=np.zeros(3))
    return cls(obs, {"lab_plan": plan}, config), obs, config


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "axis", "repeated"),
    [
        ("hover_hold", "x", "quiet_hover"),
        ("vertical_step_response", "x", "step_down"),
        ("straight_line_shuttle", "x", "inbound"),
        ("straight_line_shuttle", "y", "inbound"),
        ("figure_eight_tracking", "x", "figure_eight"),
    ],
)
def test_sortie_finishes_and_resets(name: str, axis: str, repeated: str) -> None:
    controller, obs, config = _controller(name, axis)
    start = {k: v.copy() for k, v in obs.items()}
    phases = []
    first = None
    for _ in range(config.lab.max_episode_steps):
        action = controller.compute_control(obs, {})
        assert action.shape == (4,) and np.all(np.isfinite(action))
        if first is None:
            first = action.copy()
        ref = controller.reference
        phase = (ref["phase"], ref["repetition"])
        if not phases or phase != phases[-1]:
            phases.append(phase)
            if len(phases) == 2:
                # The launch column settles before the first maneuver or transfer.
                np.testing.assert_allclose(obs["pos"][:2], start["pos"][:2])
                assert np.linalg.norm(obs["vel"]) <= config.lab.settle_speed
                assert obs["pos"][2] >= config.lab.hover_z - config.lab.settle_distance
        obs.update(pos=np.array(ref["pos"]), vel=np.array(ref["vel"]))
        if controller.step_callback(action, obs, 0, False, False, {}):
            break
    assert controller.landed and controller.finished and controller.reason == "completed"
    assert phases[0] == ("takeoff", 0) and phases[-1] == ("landing", 0)
    assert [r for p, r in phases if p == repeated] == (
        [0] if name == "hover_hold" else list(range(1, config.lab.repeats + 1))
    )
    np.testing.assert_allclose(obs["pos"], start["pos"], atol=config.lab.landing_z_tolerance)
    assert controller.min_flown_clearance > 0
    controller.episode_reset()
    assert not controller.landed and not controller.finished
    np.testing.assert_array_equal(controller.compute_control(start, {}), first)


@pytest.mark.integration
def test_settle_timeout_exits_excitation_and_recovers() -> None:
    controller, obs, config = _controller("hover_hold")
    phases = set()
    for _ in range(config.lab.max_episode_steps):
        action = controller.compute_control(obs, {})
        ref = controller.reference
        phases.add(ref["phase"])
        obs.update(pos=np.array(ref["pos"]), vel=np.array(ref["vel"]))
        if not controller.recovering:
            # Measured motion stays inside its corridor but never settles after takeoff.
            obs["vel"][0] = config.lab.settle_speed * 1.2
        if controller.step_callback(action, obs, 0, False, False, {}):
            break
    assert controller.landed and controller.finished
    assert controller.reason.startswith("settle timeout")
    assert "brake" in phases and "landing" in phases and "quiet_hover" not in phases
