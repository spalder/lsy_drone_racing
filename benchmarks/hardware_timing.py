"""Measure production decision-loop work with and without tracing on a disarmed fake radio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lsy_drone_racing.hardware_timing.capture import TraceRecorder
from lsy_drone_racing.hardware_timing.fake import FakeEnv
from lsy_drone_racing.hardware_timing.loop import decision_loop
from lsy_drone_racing.utils import load_config
from scripts.hardware_timing import BenchSequence


class _DiscardTelemetry:
    """Drain identical device blocks on the unrecorded run."""

    def record(self, *args: object, **kwargs: object) -> None:
        pass

    def update_manifest(self, **fields: object) -> None:
        pass


def compare(output: Path, duration: float, seed: int) -> dict:
    cfg = load_config(Path(__file__).resolve().parents[1] / "config/hardware_timing.toml")
    freq = cfg.env.freq
    ticks = round(duration * freq)
    if ticks <= 0:
        raise ValueError("Duration must include at least one decision")
    result = {"duration_s": duration, "seed": seed, "decision_hz": freq, "telemetry": "timing"}
    for mode in ("off", "on"):
        trace = TraceRecorder(output, {"benchmark": True, "seed": seed}) if mode == "on" else None
        sink = trace or _DiscardTelemetry()
        env = FakeEnv(cfg, sink, bench=True)
        seq = BenchSequence(ticks, freq, seed, motion=False)
        work = []
        try:
            env.drone.connect()
            env.drone.reset(arm=False)
            env.drone.start_telemetry("timing")
            env.drone.recorder = trace
            count, _ = decision_loop(
                env, seq, freq, lambda: True, recorder=trace, max_steps=ticks, work_seconds=work
            )
            assert count == ticks == env.radio.sends and env.radio.arms == 0
        finally:
            env.close()
            if trace:
                trace.close()
        p50, p95, p99, maximum = np.percentile(np.array(work) * 1000, (50, 95, 99, 100)).tolist()
        result[mode] = {
            "ticks": ticks,
            "work_ms": {"p50": p50, "p95": p95, "p99": p99, "max": maximum},
            "missed_deadlines": sum(t >= 1 / freq for t in work),
            "recorder_drops": sum(trace.manifest["dropped_events"].values()) if trace else None,
            "trace": str(trace.path) if trace else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("logs/hardware_timing/overhead"))
    args = parser.parse_args()
    print(json.dumps(compare(args.output, args.duration, args.seed), indent=2))
