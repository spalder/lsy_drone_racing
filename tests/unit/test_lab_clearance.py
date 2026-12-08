"""Survey, braking, recovery and original attitude law regression fixtures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control.attitude_controller import AttitudeController
from lsy_drone_racing.control.figure_eight_tracking import FigureEightTracking
from lsy_drone_racing.control.hover_hold import HoverHold
from lsy_drone_racing.control.lab_clearance import Clearance
from lsy_drone_racing.control.lab_maneuver import TrackingLost
from lsy_drone_racing.control.straight_line_shuttle import StraightLineShuttle
from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def rig() -> tuple:
    config = load_config(ROOT / "config/hardware_timing.toml")
    track = config.env.track
    return (
        config,
        np.array(track.drones[0]["pos"]),
        np.array([g["pos"] for g in track.gates]),
        Rotation.from_euler("xyz", [g["rpy"] for g in track.gates]).as_quat(),
        np.array([p["pos"] for p in track.obstacles]),
    )


def test_reject_foot_and_shuttle_stopping_zone(rig: tuple) -> None:
    _, pad, gates, quats, poles = rig
    gates[0, :2] = pad[:2] + [0.27, 0.0]
    quats[0] = [0.0, 0.0, 0.0, 1.0]
    geo = Clearance(*rig, measured=False)
    gap, name = geo.segment(pad, pad, pad_column=True)
    assert gap <= 0 and name == "gate1 foot"
    with pytest.raises(ValueError, match="gate1"):
        HoverHold.prepare(*rig, measured=False)
    gates[0, :2] = [0.5, 0.25]
    poles[0, :2] = pad[:2] + [0.48, 0.0]
    with pytest.raises(ValueError, match="pole1"):
        StraightLineShuttle.prepare(*rig, measured=False)


def test_closed_curve_chord_and_overhead_band(rig: tuple) -> None:
    cfg, pad, gates, _, _ = rig
    geo = Clearance(*rig, measured=False)
    center = gates[0]
    normal = Rotation.from_quat(rig[3][0]).as_matrix()[:, 0]
    a, b = center - normal * 0.27, center + normal * 0.27
    assert min(geo.segment(a, a)[0], geo.segment(b, b)[0]) > 0
    assert geo.segment(a, b)[0] <= 0
    cfg.lab.figure_z = 1.8
    cfg.lab.center_offset_xy = (gates[0, :2] - pad[:2]).tolist()
    with pytest.raises(ValueError, match="boundary"):
        FigureEightTracking.prepare(*rig, measured=False)


def test_survey_and_missing_channels_fail_closed(rig: tuple) -> None:
    with pytest.raises(ValueError, match="survey"):
        HoverHold.prepare(*rig)
    cfg, pad, g, q, p = rig
    cfg.lab.survey_verified = True
    with pytest.raises(ValueError, match="Incomplete"):
        HoverHold.prepare(cfg, pad, g, q, p[:-1])
    plan = HoverHold.prepare(*rig)
    obs = {"pos": pad, "vel": np.zeros(3), "quat": [0.0, 0.0, 0.0, 1.0]}
    ctl = HoverHold(obs, {"lab_plan": plan}, cfg)
    for info in ({}, {"tracking_age_s": 0.5}, {"tracking_age_s": float("nan")}):
        with pytest.raises(TrackingLost):
            ctl.compute_control(obs, info)


def test_abort_avoids_pole_on_default_projection(rig: tuple) -> None:
    cfg, pad, _, _, poles = rig
    poles[0, :2] = pad[:2] + [0.76, 0]
    plan = StraightLineShuttle.prepare(*rig, measured=False)
    obs = {
        "pos": np.r_[pad[:2] + [0.18, 0], cfg.lab.hover_z],
        "vel": np.array([0.16, 0, 0]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    ctl = StraightLineShuttle(obs, {"lab_plan": plan}, cfg)
    assert plan.geometry.segment(obs["pos"], obs["pos"] + [1, 0, 0])[0] <= 0
    ctl.abort(obs, "operator interrupt")
    assert ctl.phase.name == "brake"
    for _ in range(2500):
        action = ctl.compute_control(obs)
        obs.update(pos=np.array(ctl.reference["pos"]), vel=np.array(ctl.reference["vel"]))
        if ctl.step_callback(action, obs, 0, False, False, {}):
            break
    assert ctl.landed and ctl.reason == "operator interrupt"
    np.testing.assert_allclose(obs["pos"], pad, atol=1e-14)


def test_attitude_waypoint_outputs_on_base_revision(rig: tuple) -> None:
    cfg, pad, _, _, _ = rig
    obs = {
        "pos": pad,
        "vel": np.array([0.05, -0.01, 0.01]),
        "quat": np.array([0.01, 0.02, 0.03, 1.0]),
    }
    ctl = AttitudeController(obs, {}, cfg)
    expected = {
        0: [-0.014697619, -0.068114936, 0.0010004251, 0.49196663],
        4: [-0.016041540, -0.058508415, 0.00093810976, 0.51105678],
        8: [-0.017199695, -0.047847025, 0.00082272117, 0.53037447],
    }
    for tick in range(9):
        action = ctl.compute_control(obs)
        if tick in expected:
            np.testing.assert_allclose(action, expected[tick], atol=1e-7, rtol=0)
        ctl.step_callback(action, obs, 0, False, False, {})


def test_scheduled_opening_preserves_material_and_other_gates(rig: tuple) -> None:
    _, _, gates, quats, _ = rig
    clearance = Clearance(*rig, measured=False)
    axes = Rotation.from_quat(quats[0]).as_matrix()
    start, end = gates[0] - 0.12 * axes[:, 0], gates[0] + 0.12 * axes[:, 0]
    assert clearance.segment(start, end, allowed_gate=0)[0] > 0
    assert clearance.segment(start, end, allowed_gate=1)[0] <= 0
    assert (
        clearance.segment(start + 0.12 * axes[:, 1], end + 0.12 * axes[:, 1], allowed_gate=0)[0]
        <= 0
    )
    with pytest.raises(ValueError, match="Unknown scheduled gate"):
        clearance.segment(start, end, allowed_gate=-1)


def test_automatic_height_uses_measured_obstacle_tops(rig: tuple) -> None:
    cfg, pad, _, _, poles = rig
    cfg.lab.figure_auto_elevate = True
    cfg.lab.center_offset_xy = [0.55, 0.0]
    poles[0, :2] = pad[:2] + [0.60, 0.0]
    # At the real 2 m ceiling the swept stop/return envelope does not fit.
    with pytest.raises(ValueError, match="elevated figure-eight band"):
        FigureEightTracking.prepare(*rig, measured=False)
    cfg.lab.physical_ceiling = 2.5
    cfg.env.track.safety_limits.pos_limit_high = [2.5, 1.5, 2.5]
    plan = FigureEightTracking.prepare(*rig, measured=False)
    assert poles[0, 2] < plan.height_band[0] < plan.phases[0].end[2] < plan.height_band[1] < 2.5
