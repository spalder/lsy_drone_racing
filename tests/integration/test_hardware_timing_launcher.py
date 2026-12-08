"""Flight admission, disarmed benches, and teardown using the real wrapper on a fake link."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from lsy_drone_racing.hardware_timing.fake import FakeEnv
from scripts.hardware_timing import main

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np


def read_run(output: Path) -> tuple[dict, list, dict]:
    (run,) = output.iterdir()
    manifest = json.loads((run / "manifest.json").read_text())
    events = [json.loads(row) for row in (run / "host.jsonl").read_text().splitlines()]
    return manifest, events, json.loads((run / "summary.json").read_text())


@pytest.mark.parametrize("mode, sends", [("bench-motion", 0), ("bench-command", 8)])
def test_disarmed_bench(tmp_path: Path, mode: str, sends: int):
    main([mode, "--fake", "--telemetry", "racing", "--output", str(tmp_path), "--duration", ".16"])
    manifest, events, summary = read_run(tmp_path)
    assert manifest["status"] == "complete"
    assert manifest["fake_radio"]["arming_requests"] == 0
    assert manifest["fake_radio"]["sends"] == sends
    assert manifest["fake_radio"]["external_poses"] >= 3
    assert not any(e["event"] == "arm_request" for e in events)
    assert summary["decisions"] == 8
    assert summary["telemetry"]["battery"]["source"] == "pm.vbatMV"


def test_rejected_plan_never_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    make = FakeEnv.__init__

    def at_gate(self: FakeEnv, *args: object, **kwargs: object):
        make(self, *args, **kwargs)
        self._ros_connector.tf_pos["gate1"][:2] = self._ros_connector.tf_pos[self.drone_name][:2]

    monkeypatch.setattr(FakeEnv, "__init__", at_gate)
    with pytest.raises(ValueError, match="gate1"):
        main(["flight", "--fake", "--output", str(tmp_path)])
    manifest, events, _ = read_run(tmp_path)
    assert manifest["fake_radio"]["arming_requests"] == manifest["fake_radio"]["sends"] == 0
    assert "arm_request" not in [e["event"] for e in events]


def test_interrupt_keeps_capture_through_only_landing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    step = FakeEnv.step

    def interrupt(self: FakeEnv, action: np.ndarray) -> tuple:
        if self.drone.decision_id == 3:
            raise KeyboardInterrupt
        return step(self, action)

    monkeypatch.setattr(FakeEnv, "step", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(["flight", "--fake", "--output", str(tmp_path)])
    manifest, events, summary = read_run(tmp_path)
    names = [e["event"] for e in events]
    assert manifest["status"] == "partial"
    assert manifest["fake_radio"]["arming_requests"] == 1
    assert (
        names.index("preflight_passed") < names.index("arm_request") < names.index("recovery_start")
    )
    assert names.index("recovery_start") < names.index("landed") < names.index("run_error")
    assert names.count("landed") == 1
    assert summary["decisions"] > 4
    (run,) = tmp_path.iterdir()
    onboard = [json.loads(row) for row in (run / "onboard.jsonl").read_text().splitlines()]
    anchors = [json.loads(row) for row in (run / "clocks.jsonl").read_text().splitlines()]
    assert onboard[0]["monotonic_ns"] < events[names.index("arm_request")]["monotonic_ns"]
    assert max(a["monotonic_ns"] for a in anchors) > events[names.index("landed")]["monotonic_ns"]


def test_send_failure_is_reopenable(tmp_path: Path):
    with pytest.raises(OSError, match="injected"):
        main(
            [
                "bench-command",
                "--fake",
                "--duration",
                ".16",
                "--fake-fail-at",
                "3",
                "--output",
                str(tmp_path),
            ]
        )
    manifest, _, summary = read_run(tmp_path)
    assert manifest["status"] == "partial"
    assert manifest["fake_radio"]["arming_requests"] == 0
    assert summary["send_errors"] == [2]
