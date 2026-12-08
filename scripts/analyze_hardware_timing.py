"""Reopen a timing run and export decision-aligned observations for offline replay."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

WRAP_MS = 1 << 24
TARGET_AXES = ("ctrltarget.roll", "ctrltarget.pitch")
TARGET_VALUES = (*TARGET_AXES, "ctrltarget.thrust", "ctrltarget.yaw")
PUBLIC_MOTION = ("pos", "quat", "vel", "ang_vel")


def _read_streams(directory: Path, warnings: list[str]) -> dict[str, list[dict]]:
    streams = {}
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == "replay.jsonl":
            continue
        rows = []
        with path.open("rb") as stream:
            for index, line in enumerate(stream, start=1):
                try:
                    row = json.loads(line, parse_constant=lambda _: None)
                except (ValueError, UnicodeDecodeError) as exc:
                    if line.endswith(b"\n"):
                        raise ValueError(f"{path}:{index}: unreadable trace record") from exc
                    warnings.append(f"{path.name}: incomplete final record {index}")
                    continue
                rows.append(row)
        streams[path.stem] = rows
    return streams


def _bag_counts(directory: Path) -> dict:
    # Read each split once. SQLite storage permits offline inspection without ROS.
    counts = Counter()
    sqlite_files = sorted(directory.glob("**/*.db3"))
    if sqlite_files:
        for path in sqlite_files:
            with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
                counts.update(
                    dict(
                        db.execute(
                            "SELECT t.name, COUNT(m.id) FROM topics t "
                            "LEFT JOIN messages m ON m.topic_id=t.id GROUP BY t.name"
                        )
                    )
                )
        return {"status": "read", "topic_counts": counts}
    meta = list(directory.glob("**/metadata.yaml"))
    if not meta:
        return {"status": "missing", "topic_counts": {}}
    try:
        import rosbag2_py
    except ImportError:
        return {"status": "requires rosbag2_py", "topic_counts": {}}
    for path in meta:
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=str(path.parent), storage_id=""),
            rosbag2_py.ConverterOptions("", ""),
        )
        while reader.has_next():
            name, _, _ = reader.read_next()
            counts[name] += 1
    return {"status": "read", "topic_counts": counts}


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _stats(values: list[float]) -> dict:
    if not values:
        return dict(n=0, p50=None, p95=None, p99=None, max=None)
    p50, p95, p99 = np.percentile(values, (50, 95, 99))
    return dict(n=len(values), p50=float(p50), p95=float(p95), p99=float(p99), max=max(values))


def _device_times(samples: list[dict], anchors: list[dict]) -> dict:
    """Unwrap by boot and interpolate only between independently bounded clock events."""
    groups = defaultdict(list)
    for row in samples + anchors:
        if row.get("boot_id") is not None and row.get("device_tick") is not None:
            groups[row["boot_id"]].append(row)
    report = {}
    for boot, rows in groups.items():

        def host_order(row: dict) -> int:
            if row["event"] == "device_anchor":
                return (row["host_lower_ns"] + row["host_upper_ns"]) // 2
            return row["monotonic_ns"]

        rows.sort(key=host_order)
        first = rows[0]
        last_by_block, discontinuities = {}, []
        for row in rows:
            tick = int(row["device_tick"])
            # Host receipt selects only the wrap epoch, never the one-way offset.
            expected = first["device_tick"] + (host_order(row) - host_order(first)) / 1e6
            row["unwrapped_ms"] = tick + WRAP_MS * round((expected - tick) / WRAP_MS)
            if row["event"] == "sample":
                block = row["block"]
                if block in last_by_block and row["unwrapped_ms"] < last_by_block[block]:
                    discontinuities.append(
                        {"block": block, "host_read_ns": row["monotonic_ns"], "device_tick": tick}
                    )
                last_by_block[block] = row["unwrapped_ms"]
        sync = sorted(
            (r for r in rows if r["event"] == "device_anchor"), key=lambda r: r["unwrapped_ms"]
        )
        ticks = [r["unwrapped_ms"] for r in sync]
        valid = (
            not discontinuities and len(sync) >= 2 and all(b > a for a, b in zip(ticks, ticks[1:]))
        )
        valid = valid and all(r["host_lower_ns"] <= r["host_upper_ns"] for r in sync)
        valid = valid and all(
            a["host_upper_ns"] < b["host_lower_ns"] for a, b in zip(sync, sync[1:])
        )
        report[str(boot)] = dict(
            anchor_count=len(sync), aligned=valid, drift_ppm=None, discontinuities=discontinuities
        )
        if not valid:
            continue
        mid = [host_order(a) for a in sync]
        slope = (mid[-1] - mid[0]) / (ticks[-1] - ticks[0])
        report[str(boot)].update(
            drift_ppm=(slope / 1e6 - 1) * 1e6,
            max_anchor_halfwidth_ms=max(
                (r["host_upper_ns"] - r["host_lower_ns"]) / 2e6 for r in sync
            ),
            max_affine_residual_ms=max(
                abs(m - mid[0] - slope * (t - ticks[0])) / 1e6 for m, t in zip(mid, ticks)
            ),
        )
        for row in rows:
            t = row["unwrapped_ms"]
            if not ticks[0] <= t <= ticks[-1]:
                continue
            i = min(len(sync) - 2, bisect_right(ticks, t) - 1)
            f = (t - ticks[i]) / (ticks[i + 1] - ticks[i])
            lo, hi = [
                (1 - f) * sync[i][key] + f * sync[i + 1][key]
                for key in ("host_lower_ns", "host_upper_ns")
            ]
            # Allow for quantization of both the sample and anchor ticks.
            quantization_ns = (sync[i + 1]["host_upper_ns"] - sync[i]["host_lower_ns"]) / (
                ticks[i + 1] - ticks[i]
            )
            row["aligned_bounds_ns"] = [
                int(np.floor(lo - quantization_ns)),
                int(np.ceil(hi + quantization_ns)),
            ]
    return report


def _telemetry(samples: list[dict]) -> dict:
    blocks = defaultdict(list)
    battery = []
    for sample in samples:
        blocks[(sample.get("boot_id"), sample["block"])].append(sample)
        if _finite(sample.get("battery_v")) and sample["battery_v"] > 0:
            battery.append(sample["battery_v"])
    report = {}
    for (boot, block), rows in blocks.items():
        ticks = [r["unwrapped_ms"] for r in rows if "unwrapped_ms" in r]
        ordered = all(b >= a for a, b in zip(ticks, ticks[1:]))
        dt = np.diff(ticks).tolist() if ordered else []
        period = rows[0]["period_ms"]
        report[f"{boot}/{block}"] = dict(
            samples=len(rows),
            period_ms=period,
            interval_ms=_stats(dt),
            achieved_hz=1000 * (len(ticks) - 1) / (ticks[-1] - ticks[0])
            if ordered and len(ticks) >= 2 and ticks[-1] > ticks[0]
            else None,
            estimated_missing_samples=sum(max(0, round(d / period) - 1) for d in dt)
            if ordered
            else None,
        )
    return dict(blocks=report, battery_v=_stats(battery))


def _motion(row: dict, previous: dict) -> dict:
    obs = row.get("obs", {})
    prov = row.get("motion") or {}
    pose, twist = prov.get("pose") or {}, prov.get("twist") or {}
    now = prov.get("snapshot_end_ns", row.get("monotonic_ns"))
    result = {k: obs.get(k) for k in PUBLIC_MOTION}
    result.update(
        pose=pose,
        twist=twist,
        snapshot_ns=now,
        snapshot_begin_ns=prov.get("snapshot_begin_ns"),
        timestamp_basis="atomic snapshot end"
        if "snapshot_end_ns" in prov
        else "host observation event",
        tracking_valid=pose.get("tracking_valid", pose.get("valid")),
    )
    for name, key in [
        ("capture_to_use_ms", "capture_monotonic_ns"),
        ("bridge_arrival_to_use_ms", "bridge_arrival_ns"),
        ("pose_arrival_to_use_ms", "arrival_ns"),
    ]:
        stamp = pose.get(key)
        # Camera/bridge lineage belongs to the last correction used by this estimate.
        lineage_known = pose.get("last_corrected_frame") is not None or key == "arrival_ns"
        result[name] = (
            (now - stamp) / 1e6
            if (now is not None and stamp is not None and now >= stamp and lineage_known)
            else None
        )
    pa, ta = pose.get("arrival_ns"), twist.get("arrival_ns")
    result["twist_arrival_to_use_ms"] = (
        (now - ta) / 1e6 if None not in (now, ta) and now >= ta else None
    )
    result["pose_minus_twist_arrival_ms"] = (pa - ta) / 1e6 if None not in (pa, ta) else None
    for name, key in [
        ("pose", "generation"),
        ("correction", "last_corrected_frame"),
        ("estimate", "estimate_id"),
    ]:
        a, b = previous.get(key), pose.get(key)
        result[f"{name}_reused"] = (a == b) if a is not None and b is not None else None
    result["prediction_only"] = None
    if result["correction_reused"] is not None and result["estimate_reused"] is not None:
        result["prediction_only"] = result["correction_reused"] and not result["estimate_reused"]
    a, b = previous.get("generation"), pose.get("generation")
    result["skipped_pose_generations"] = (
        max(0, b - a - 1) if isinstance(a, int) and isinstance(b, int) else None
    )
    return result


def _observed_target(sample: dict) -> dict:
    values = {k: v for k, v in sample["values"].items() if k in TARGET_VALUES}
    return dict(
        values=values,
        units={k: sample.get("units", {}).get(k) for k in values},
        boot_id=sample.get("boot_id"),
        device_tick=sample["device_tick"],
        host_read_ns=sample["monotonic_ns"],
        host_sample_bounds_ns=sample.get("aligned_bounds_ns"),
    )


def _target_edges(samples: list[dict], rows: list[dict]) -> list[dict]:
    """Match distinct roll/pitch transitions; identical levels have no command identity."""

    def level(values: list[float] | tuple[float, ...]) -> tuple:
        return tuple(round(v, 4) for v in values)

    transitions = defaultdict(list)
    previous = None
    for row in rows:
        wire = row["wire"]
        if not wire or row["send_status"] != "returned" or not all(_finite(v) for v in wire[:2]):
            previous = None
            continue
        current = level(wire[:2])
        if previous is not None and current != previous:
            transitions[previous, current].append(row)
        previous = current

    last = {}
    edges = []
    for sample in samples:
        if not all(_finite(sample["values"].get(axis)) for axis in TARGET_AXES):
            continue
        boot = sample.get("boot_id")
        key = (boot, sample["block"])
        current = level([sample["values"][axis] for axis in TARGET_AXES])
        old = last.get(key)
        last[key] = (current, sample)
        if (
            old is None
            or old[0] == current
            or sample.get("unwrapped_ms", 0) < old[1].get("unwrapped_ms", 0)
        ):
            continue
        lo = old[1].get("aligned_bounds_ns")
        hi = sample.get("aligned_bounds_ns")
        # Host read is an upper bound on receipt even if no independent clock anchor exists.
        limit = min(hi[1], sample["monotonic_ns"]) if hi else sample["monotonic_ns"]
        candidates = [r for r in transitions[old[0], current] if r["issue_ns"] <= limit]
        event = dict(
            boot_id=boot,
            from_deg=old[0],
            to_deg=current,
            device_bracket_ms=[old[1].get("unwrapped_ms"), sample.get("unwrapped_ms")],
            candidates=[r["command_id"] for r in candidates],
            status="ambiguous" if len(candidates) > 1 else "unmatched",
            issue_to_sampled_target_ms=None,
        )
        if len(candidates) == 1:
            row = candidates[0]
            event["status"] = "matched"
            if boot is not None and lo and hi and lo[0] <= limit:
                event["issue_to_sampled_target_ms"] = [
                    max(0.0, (lo[0] - row["issue_ns"]) / 1e6),
                    (limit - row["issue_ns"]) / 1e6,
                ]
            row["sampled_target_edge"] = event
        edges.append(event)
    # A sampled signal can revisit an old value even if the host never resends it.
    # A single issued command cannot account for two distinct observed edges.
    unique = Counter(e["candidates"][0] for e in edges if e["status"] == "matched")
    for e in edges:
        if e["status"] == "matched" and unique[e["candidates"][0]] > 1:
            e.update(status="ambiguous", issue_to_sampled_target_ms=None)
    for row in rows:
        if row["sampled_target_edge"] and row["sampled_target_edge"]["status"] != "matched":
            row["sampled_target_edge"] = None
    return edges


def _decisions(
    streams: dict, targets: list[dict], samples: list[dict], max_age_s: float | None
) -> list[dict]:
    events = defaultdict(lambda: defaultdict(list))
    for producer in ("host", "radio"):
        for event in streams.get(producer, []):
            if event.get("decision_id") is not None:
                events[event["decision_id"]][event["event"]].append(event)
    target_times = [s["monotonic_ns"] for s in targets]
    sample_times = [s["monotonic_ns"] for s in samples]
    previous_pose, previous_issued, previous_tick = {}, None, None
    rows = []
    previous_decision = None
    for decision, group in sorted(events.items()):
        if previous_decision is not None and decision != previous_decision + 1:
            previous_issued = None
        previous_decision = decision
        # A duplicate key is ambiguous. Keep its raw records, blank the derived join.
        one = {k: v[0] for k, v in group.items() if len(v) == 1}

        def stamp(event: str) -> int | None:
            return one.get(event, {}).get("monotonic_ns")

        def duration(start: str, end: str) -> float | None:
            a, b = stamp(start), stamp(end)
            return (b - a) / 1e6 if None not in (a, b) and b >= a else None

        inference = one.get("inference_observation", {})
        motion = _motion(inference, previous_pose)
        previous_pose = motion["pose"]
        callback = _motion(one.get("callback_observation", {}), motion["pose"])
        tick = stamp("tick_start")
        ns = motion["snapshot_ns"]
        target_idx = bisect_right(target_times, ns) - 1 if ns is not None else -1
        sample_idx = bisect_right(sample_times, ns) - 1 if ns is not None else -1
        boot = samples[sample_idx].get("boot_id") if sample_idx >= 0 else None
        target = (
            targets[target_idx]
            if target_idx >= 0 and targets[target_idx].get("boot_id") == boot
            else None
        )
        for snapshot in (motion, callback):
            ages = [
                snapshot[k]
                for k in (
                    "pose_arrival_to_use_ms",
                    "twist_arrival_to_use_ms",
                    "bridge_arrival_to_use_ms",
                )
            ]
            if max_age_s is None or all(age is None for age in ages):
                snapshot["stale"] = None
            else:
                snapshot["stale"] = any(age > max_age_s * 1000 for age in ages if age is not None)
        entry = one.get("send_entry", {})
        status = "unknown"
        if "send_error" in one:
            status = "error"
        elif "send_return" in one:
            status = "returned"
        row = dict(
            decision_id=decision,
            command_id=entry.get("command_id"),
            ambiguity=[k for k, v in group.items() if len(v) > 1],
            tick_ns=tick,
            issue_ns=stamp("send_entry"),
            previous_issued_si=previous_issued,
            attempted_si=entry.get("action_si"),
            issued_si=entry.get("action_si") if status == "returned" else None,
            wire=entry.get("wire"),
            send_status=status,
            requested_si=one.get("compute_end", {}).get("action_si"),
            step_error=one.get("step_error", {}).get("error"),
            send_error=one.get("send_error", {}).get("error"),
            reference=one.get("compute_end", {}).get("reference") or {},
            gate_progress=inference.get("obs", {}).get("n_gates_passed"),
            course={k: v for k, v in inference.get("obs", {}).items() if k not in PUBLIC_MOTION},
            callback_course={
                k: v
                for k, v in one.get("callback_observation", {}).get("obs", {}).items()
                if k not in PUBLIC_MOTION
            },
            inference=motion,
            callback=callback,
            device_boot_id=boot,
            observed_target=_observed_target(target) if target is not None else None,
            sampled_target_edge=None,
            applied_command_si=None,
            first_use_host_ns=None,
            period_ms=(tick - previous_tick) / 1e6 if None not in (tick, previous_tick) else None,
            compute_ms=duration("compute_start", "compute_end"),
            callback_ms=duration("callback_observation", "callback_end"),
            send_queue_ms=duration("send_entry", "send_start"),
            send_ms=duration("send_start", "send_return"),
            host_work_ms=duration("tick_start", "tick_end"),
            missed_deadline=one.get("tick_end", {}).get("missed_deadline"),
        )
        previous_tick = tick
        # Only a successful host return advances actor history. A partial attempt has
        # unknown outcome. Disarmed motion-only decisions have no send attempt.
        if status == "returned":
            previous_issued = row["issued_si"]
        elif status == "unknown" and any(k.startswith("send_") for k in group):
            previous_issued = None
        rows.append(row)
    return rows


def _metrics(rows: list[dict]) -> dict:
    metrics = {}
    for key in [
        "period_ms",
        "compute_ms",
        "callback_ms",
        "send_queue_ms",
        "send_ms",
        "host_work_ms",
        "capture_to_use_ms",
        "bridge_arrival_to_use_ms",
        "pose_arrival_to_use_ms",
        "pose_minus_twist_arrival_ms",
    ]:
        values = [r.get(key, r["inference"].get(key)) for r in rows]
        metrics[key] = _stats([v for v in values if v is not None])
    return metrics


def _mark(rows: list[dict], decision: int | None) -> tuple[dict, str]:
    if decision is not None:
        for row in rows:
            if row["decision_id"] == decision:
                return row, "operator-selected decision"
        raise ValueError(f"Unknown decision {decision}")
    for field, label in (("vel", "velocity"), ("ang_vel", "angular velocity")):
        signs = [0, 0, 0]
        for row in rows:
            vel = row["inference"].get(field)
            if vel is None:
                continue
            for axis, value in enumerate(vel):
                if value is not None and abs(value) >= 0.05:
                    sign = 1 if value > 0 else -1
                    if signs[axis] and signs[axis] != sign:
                        return row, f"measured {'xyz'[axis]} {label} reversal"
                    signs[axis] = sign
    for row in rows:
        if row.get("sampled_target_edge") is not None:
            return row, "sampled target transition"
    for old, new in zip(rows, rows[1:]):
        if old.get("wire") and new.get("wire") and old["wire"] != new["wire"]:
            return new, "command change"
    return rows[0], "first recorded decision"


def _plot(directory: Path, rows: list[dict], targets: list[dict], mark: dict, reason: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    center = next(
        (
            t
            for t in (mark["tick_ns"], mark["issue_ns"], mark["inference"]["snapshot_ns"])
            if t is not None
        ),
        None,
    )
    if center is None:
        return
    window = [r for r in rows if r["tick_ns"] is not None and abs(r["tick_ns"] - center) <= 2e9]
    t = [(r["tick_ns"] - center) / 1e9 for r in window]
    figure = Figure(figsize=(10, 7), constrained_layout=True)
    FigureCanvasAgg(figure)
    motion_ax, velocity_ax, roll_ax, pitch_ax = figure.subplots(4, 1, sharex=True)
    for axis, color in enumerate(("C0", "C1", "C2")):
        name = "xyz"[axis]
        for label, key, style in [("measured", "inference", "-"), ("reference", "reference", "--")]:
            vals = [(r[key].get("pos") or [None] * 3)[axis] for r in window]
            if any(v is not None for v in vals):
                motion_ax.plot(t, vals, style, color=color, label=f"{name} {label}")
        velocity_field = "ang_vel" if "angular velocity" in reason else "vel"
        velocity = [(r["inference"].get(velocity_field) or [None] * 3)[axis] for r in window]
        if any(v is not None for v in velocity):
            velocity_ax.plot(t, velocity, color=color, label=name)
    motion_ax.set_ylabel("Position (m)")
    velocity_ax.set_ylabel(
        "Body rate (rad/s)" if "angular velocity" in reason else "Velocity (m/s)"
    )
    for i, ax in enumerate((roll_ax, pitch_ax)):
        vals = [(r["wire"] or [None] * 4)[i] for r in window]
        send_times = [
            np.nan if r["issue_ns"] is None else (r["issue_ns"] - center) / 1e9 for r in window
        ]
        if any(v is not None for v in vals):
            ax.step(send_times, vals, where="post", label="host wire request")
        # Show unaligned samples at host receipt with a distinct marker and an explicit time base.
        for aligned in (False, True):
            xs, ys = [], []
            for sample in targets:
                bounds = sample.get("aligned_bounds_ns")
                if bool(bounds) != aligned or not _finite(sample["values"].get(TARGET_AXES[i])):
                    continue
                stamp = sum(bounds) / 2 if bounds else sample["monotonic_ns"]
                if abs(stamp - center) <= 2e9:
                    xs.append((stamp - center) / 1e9)
                    ys.append(sample["values"][TARGET_AXES[i]])
            if xs:
                ax.plot(
                    xs,
                    ys,
                    "." if aligned else "x",
                    markersize=3,
                    label="onboard target (aligned)" if aligned else "onboard target (read time)",
                )
        ax.set_ylabel(("Roll" if i == 0 else "Pitch") + " (deg)")
    for ax in (motion_ax, velocity_ax, roll_ax, pitch_ax):
        ax.axvline(0, color="0.5", linestyle=":")
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="best", ncol=3, fontsize=8)
    figure.suptitle(f"Decision {mark['decision_id']} · {reason}")
    pitch_ax.set_xlabel("Host monotonic time relative to marked decision (s)")
    figure.savefig(directory / "reversal.svg", format="svg")


def analyze_run(run_dir: str | Path, decision: int | None = None) -> dict[str, Any]:
    """Write summary.json, replay.jsonl and a marked trace in the original run directory."""
    directory = Path(run_dir)
    manifest = json.loads((directory / "manifest.json").read_text())
    warnings = []
    streams = _read_streams(directory, warnings)
    samples = sorted(
        (r for r in streams.get("onboard", []) if r["event"] == "sample"),
        key=lambda r: r["monotonic_ns"],
    )
    anchors = [r for r in streams.get("clocks", []) if r["event"] == "device_anchor"]
    clocks = _device_times(samples, anchors)
    targets = [s for s in samples if any(k in TARGET_VALUES for k in s["values"])]
    max_age_s = manifest.get("config", {}).get("lab", {}).get("max_tracking_age_s")
    rows = _decisions(streams, targets, samples, max_age_s)
    edges = _target_edges(targets, rows)
    boot0 = next((r["tick_ns"] for r in rows if r["tick_ns"] is not None), None)
    timed = [r for r in rows if r["tick_ns"] is not None]
    events, rates = {}, {}
    for producer, data in streams.items():
        stamps = defaultdict(list)
        for row in data:
            stamps[row["event"]].append(row["monotonic_ns"])
        events[producer] = {key: len(t) for key, t in stamps.items()}
        rates[producer] = {
            key: (len(t) - 1) * 1e9 / (max(t) - min(t)) if max(t) > min(t) else None
            for key, t in stamps.items()
        }
    edge_bounds = [
        e["issue_to_sampled_target_ms"]
        for e in edges
        if e["issue_to_sampled_target_ms"] is not None
    ]
    with (directory / "replay.jsonl").open("w") as replay:
        for row in rows:
            replay.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    mark = None
    if rows:
        chosen, reason = _mark(rows, decision)
        _plot(directory, rows, targets, chosen, reason)
        mark = dict(decision_id=chosen["decision_id"], reason=reason)
    try:
        bag = _bag_counts(directory)
    except (RuntimeError, sqlite3.Error, OSError) as exc:
        bag = {"status": "read_error", "error": str(exc)}
    summary = dict(
        schema_version=1,
        run_id=manifest.get("run_id"),
        status=manifest.get("status"),
        units=manifest.get("units"),
        telemetry=manifest.get("telemetry"),
        counts=events,
        achieved_event_hz=rates,
        decisions=len(rows),
        bag=bag,
        clock_alignment=clocks,
        onboard=_telemetry(samples),
        metrics=_metrics(rows),
        first_second=_metrics([r for r in timed if r["tick_ns"] - boot0 < 1e9]),
        after_first_second=_metrics([r for r in timed if r["tick_ns"] - boot0 >= 1e9]),
        missed_deadlines=sum(r["missed_deadline"] is True for r in rows),
        assessed_deadlines=sum(r["missed_deadline"] is not None for r in rows),
        send_errors=[r["decision_id"] for r in rows if r["send_status"] == "error"],
        ambiguous_joins=[r["decision_id"] for r in rows if r["ambiguity"]],
        decisions_without_wire=[r["decision_id"] for r in rows if r["wire"] is None],
        unknown_source_frames=sum(
            r["inference"]["pose"].get("last_corrected_frame") is None for r in rows
        ),
        reused_corrections=sum(r["inference"]["correction_reused"] is True for r in rows),
        prediction_only_updates=sum(r["inference"]["prediction_only"] is True for r in rows),
        sampled_target_edges=edges,
        issue_to_sampled_target_lower_ms=_stats([b[0] for b in edge_bounds]),
        issue_to_sampled_target_upper_ms=_stats([b[1] for b in edge_bounds]),
        target_matches=Counter(e["status"] for e in edges),
        dropped_events=manifest.get("dropped_events"),
        marked=mark,
        warnings=warnings,
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--decision", type=int, help="Center the plot on this decision")
    args = parser.parse_args()
    result = analyze_run(args.run_dir, args.decision)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "decisions",
                    "missed_deadlines",
                    "send_errors",
                    "bag",
                    "target_matches",
                    "marked",
                    "warnings",
                )
            },
            indent=2,
        )
    )
    print(args.run_dir / "summary.json")
