"""Reopen synthetic host, device and bag records without a radio or ROS process."""

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.analyze_hardware_timing import WRAP_MS, analyze_run


def _fixture(directory: Path, *, align: bool) -> None:
    base_ns = 100_000_000_000
    ticks_per_ms = 1_000_100  # Inject 100 ppm and a rollover just after the initial anchor.

    def host(t: float) -> int:
        return int(base_ns + ticks_per_ms * t)

    def write(producer: str, event: str, t: float, **fields: object) -> None:
        row = dict(event=event, producer=producer, monotonic_ns=host(t), **fields)
        with (directory / f"{producer}.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")

    (directory / "manifest.json").write_text(
        json.dumps({"run_id": "synthetic", "status": "interrupted"})
    )
    if align:
        for t in (0, 100):
            write(
                "clocks",
                "device_anchor",
                t,
                device_tick=(WRAP_MS - 10 + t) % WRAP_MS,
                boot_id=0,
                host_lower_ns=host(t) - 1000,
                host_upper_ns=host(t) + 1000,
            )
    for t, value in [(0, 0), (10, 0), (20, 0), (30, 3), (60, 3)]:
        write(
            "onboard",
            "sample",
            t + 2,
            values={"ctrltarget.roll": value, "ctrltarget.pitch": 0},
            block="target",
            profile="timing",
            period_ms=10,
            device_tick=(WRAP_MS - 10 + t) % WRAP_MS,
            boot_id=0,
            units={"ctrltarget.roll": "deg", "ctrltarget.pitch": "deg"},
        )
    write(
        "onboard",
        "sample",
        4,
        values={"pm.vbatMV": 3881},
        block="battery",
        profile="timing",
        period_ms=100,
        device_tick=WRAP_MS - 8,
        boot_id=0,
        battery_v=3.881,
    )
    write(
        "onboard",
        "sample",
        110,
        values={"gyro.x": 2},
        block="gyro",
        profile="timing",
        period_ms=10,
        device_tick=1,
        boot_id=1,
    )
    for i, angle in enumerate([0, 3, -4]):
        tick = i * 20
        ids = dict(command_id=i, decision_id=i)
        pose = dict(
            generation=i + 1,
            arrival_ns=host(tick - 1),
            stamp_ns=0,
            last_corrected_frame=100,
            bridge_arrival_ns=host(-3),
            estimate_id=i + 1,
            tracking_valid=i < 2,
        )
        twist = dict(generation=1 if i < 2 else 4, arrival_ns=host(-1 if i < 2 else tick - 2))
        motion = dict(pos=[i, 0, 0], quat=[0, 0, 0, 1], vel=[1 - i, 0, 0], ang_vel=[0, 0, 0])
        write("host", "tick_start", tick, **ids)
        write(
            "host",
            "inference_observation",
            tick + 0.1,
            obs=motion,
            motion={"pose": pose, "twist": twist},
            **ids,
        )
        write("host", "compute_start", tick + 0.5, **ids)
        action = [angle / 57.3, 0, 0, 0.3]
        write(
            "host", "compute_end", tick + 1, action_si=action, reference={"pos": [i, 0, 0]}, **ids
        )
        write("radio", "send_entry", tick + 1, action_si=action, wire=[angle, 0, 0, 25000], **ids)
        write("radio", "send_start", tick + 1.1, **ids)
        if i == 2:
            write("radio", "send_error", tick + 2, error="injected", **ids)
            write("host", "step_error", tick + 2, error="injected", **ids)
        else:
            write("radio", "send_return", tick + 2, **ids)
            write(
                "host",
                "callback_observation",
                tick + 3,
                obs=motion,
                motion={"pose": pose, "twist": twist},
                **ids,
            )
            write("host", "callback_end", tick + 4, **ids)
            write("host", "tick_end", tick + 4, missed_deadline=False, **ids)
    with (directory / "host.jsonl").open("ab") as out:
        out.write(b'{"event":')
    with sqlite3.connect(directory / "bag_0.db3") as db:
        db.execute("CREATE TABLE topics(id INTEGER,name TEXT)")
        db.execute("CREATE TABLE messages(id INTEGER,topic_id INTEGER)")
        db.execute("INSERT INTO topics VALUES(1,'/tf')")
        db.execute("INSERT INTO messages VALUES(2,1)")


@pytest.mark.parametrize("align", [False, True])
def test_reopen_for_replay(tmp_path: Path, align: bool) -> None:
    _fixture(tmp_path, align=align)
    result = analyze_run(tmp_path)
    assert result["decisions"] == 3
    assert result["status"] == "interrupted"
    assert result["bag"]["topic_counts"] == {"/tf": 1}
    assert len(result["warnings"]) == 1
    assert "incomplete final record" in result["warnings"][0]
    assert result["send_errors"] == [2]
    assert result["assessed_deadlines"] == 2
    assert result["target_matches"] == {"matched": 1}
    assert result["onboard"]["blocks"]["0/target"]["estimated_missing_samples"] == 2
    assert result["onboard"]["battery_v"]["p50"] == 3.881
    assert result["metrics"]["capture_to_use_ms"]["p50"] is None
    assert result["metrics"]["bridge_arrival_to_use_ms"]["n"] == 3
    assert result["prediction_only_updates"] == 2
    assert result["marked"]["decision_id"] == 2
    rows = [json.loads(line) for line in (tmp_path / "replay.jsonl").read_text().splitlines()]
    assert rows[0]["previous_issued_si"] is None
    assert rows[1]["previous_issued_si"] == rows[0]["issued_si"]
    assert rows[1]["callback"]["pos"] == [1, 0, 0]
    assert rows[1]["inference"]["pose_minus_twist_arrival_ms"] == pytest.approx(20.002)
    assert rows[2]["inference"]["tracking_valid"] is False
    assert rows[1]["observed_target"]["values"]["ctrltarget.roll"] == 0
    assert rows[2]["observed_target"]["values"]["ctrltarget.roll"] == 3
    edge = rows[1]["sampled_target_edge"]
    assert edge["device_bracket_ms"] == [WRAP_MS + 10, WRAP_MS + 20]
    assert all(r["first_use_host_ns"] is None and r["applied_command_si"] is None for r in rows)
    bounds = edge["issue_to_sampled_target_ms"]
    if align:
        assert bounds[0] == 0 and 9 <= bounds[1] <= 11
        assert result["clock_alignment"]["0"]["drift_ppm"] == pytest.approx(100)
    else:
        assert bounds is None
    assert result["clock_alignment"]["1"]["aligned"] is False
    assert (tmp_path / "reversal.svg").stat().st_size > 1000
    # Reanalysis ignores its exported decision table.
    assert analyze_run(tmp_path)["decisions"] == len(rows)


def test_failed_attempt_does_not_advance_history(tmp_path: Path) -> None:
    _fixture(tmp_path, align=False)
    host = tmp_path / "host.jsonl"
    # Resume with two complete receive-only decisions after the injected send error.
    records = host.read_bytes().splitlines(keepends=True)
    host.write_bytes(b"".join(records[:-1]))
    for decision in (3, 4):
        for event in ("tick_start", "inference_observation", "tick_end"):
            with host.open("a") as out:
                data = {
                    "decision_id": decision,
                    "producer": "host",
                    "event": event,
                    "monotonic_ns": 100_000_000_000 + decision * 20_000_000,
                }
                out.write(json.dumps(data) + "\n")
    with (tmp_path / "onboard.jsonl").open("a") as out:
        data = {
            "event": "sample",
            "producer": "onboard",
            "monotonic_ns": 100_041_000_000,
            "device_tick": 31,
            "boot_id": 0,
            "block": "mode",
            "period_ms": 100,
            "values": {"ctrltarget.mode_yaw": 1},
        }
        out.write(json.dumps(data) + "\n")
    analyze_run(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "replay.jsonl").read_text().splitlines()]
    assert rows[2]["attempted_si"] != rows[1]["issued_si"]
    assert rows[2]["issued_si"] is None
    assert rows[3]["previous_issued_si"] == rows[4]["previous_issued_si"] == rows[1]["issued_si"]
    assert rows[3]["observed_target"]["values"]["ctrltarget.roll"] == 3


def test_unavailable_fields_and_angular_reversal(tmp_path: Path) -> None:
    _fixture(tmp_path, align=True)
    data = []
    for line in (tmp_path / "host.jsonl").read_text().splitlines()[:-1]:
        event = json.loads(line)
        if "obs" in event:
            event["obs"]["vel"] = [0, 0, 0]
            event["obs"]["ang_vel"] = [0, 0, 1 - event["decision_id"]]
        data.append(json.dumps(event))
    (tmp_path / "host.jsonl").write_text("\n".join(data) + "\n")
    data = []
    for line in (tmp_path / "onboard.jsonl").read_text().splitlines():
        event = json.loads(line)
        if "ctrltarget.pitch" in event["values"]:
            event["values"]["ctrltarget.pitch"] = None
        if "battery_v" in event:
            event["battery_v"] = None
        data.append(json.dumps(event))
    (tmp_path / "onboard.jsonl").write_text("\n".join(data) + "\n")
    result = analyze_run(tmp_path)
    assert result["marked"]["reason"] == "measured z angular velocity reversal"
    assert result["onboard"]["battery_v"]["n"] == 0
    assert result["sampled_target_edges"] == []


def test_device_clock_discontinuity_disables_alignment(tmp_path: Path) -> None:
    _fixture(tmp_path, align=True)
    file = tmp_path / "onboard.jsonl"
    samples = [json.loads(line) for line in file.read_text().splitlines()]
    targets = [s for s in samples if s["block"] == "target"]
    # Apparent reset or out-of-order read on the same connection. No later anchor
    # can establish the time of this sample relative to the preceding boot.
    targets[-1]["device_tick"] = 1
    file.write_text("".join(json.dumps(s) + "\n" for s in samples))
    result = analyze_run(tmp_path)
    assert result["clock_alignment"]["0"]["aligned"] is False
    assert len(result["clock_alignment"]["0"]["discontinuities"]) == 1
    assert result["sampled_target_edges"][0]["issue_to_sampled_target_ms"] is None
