"""Capability-discovered cflib2 log blocks on the wrapper's existing connection."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from cflib2 import Crazyflie

    from lsy_drone_racing.hardware_timing.capture import TraceRecorder

TICK_MODULUS = 1 << 24
_TARGET = {
    "ctrltarget.roll": "deg",
    "ctrltarget.pitch": "deg",
    "ctrltarget.thrust": "firmware target",
}
_GYRO = {f"gyro.{axis}": "deg/s" for axis in "xyz"}
_PARAMS = (
    "flightmode.stabModeRoll",
    "flightmode.stabModePitch",
    "flightmode.stabModeYaw",
    "stabilizer.controller",
    "stabilizer.estimator",
)


def select_blocks(
    toc: dict[str, str], profile: str
) -> tuple[list[tuple[str, int, dict[str, str]]], list[str]]:
    """Select by exact field semantics and split at the 26-byte CRTP value limit."""
    if profile not in ("timing", "racing", "minimal"):
        raise ValueError(f"Unknown telemetry profile {profile}")
    groups = []
    missing = []
    voltage = next((name for name in ("pm.vbat", "pm.vbatMV") if name in toc), None)
    if voltage:
        groups.append(("battery", 100, {voltage: "V" if voltage == "pm.vbat" else "mV"}))
    else:
        missing.append("battery (pm.vbat [V] or pm.vbatMV [mV])")
    fast = 20 if profile == "racing" else 10
    groups.append(("target_gyro", fast, {**_TARGET, **(_GYRO if profile != "minimal" else {})}))
    if profile != "minimal":
        groups.append(
            ("mode", 100, {f"ctrltarget.mode_{axis}": "mode" for axis in ("roll", "pitch", "yaw")})
        )
    if profile == "racing":
        groups.extend(
            [
                ("motor", 20, {f"motor.m{i}": "motor output" for i in range(1, 5)}),
                (
                    "rpm",
                    20,
                    {f"motor.m{i}_rpm": "RPM (verify mechanical conversion)" for i in range(1, 5)},
                ),
            ]
        )
    blocks = []
    for group, period, channels in groups:
        size, serial, names = 0, 0, {}
        for name, unit in channels.items():
            kind = toc.get(name)
            if kind not in {
                "u8",
                "i8",
                "u16",
                "i16",
                "f16",
                "u32",
                "i32",
                "f32",
                "u64",
                "i64",
                "f64",
            }:
                missing.append(name)
                continue
            n_bytes = int(kind[1:]) // 8
            if size + n_bytes > 26:
                blocks.append((group if not serial else f"{group}_{serial}", period, names))
                size, serial, names = 0, serial + 1, {}
            names[name] = unit
            size += n_bytes
        if names:
            blocks.append((group if not serial else f"{group}_{serial}", period, names))
    return blocks, missing


class OnboardCollector:
    """Read firmware log blocks and clock anchors on the active flight connection."""

    def __init__(self, cf: Crazyflie, recorder: TraceRecorder, profile: str) -> None:
        """Set up the profile report and a fresh connection epoch."""
        self.cf, self.recorder, self.profile = cf, recorder, profile
        self.boot_id = uuid4().hex  # A single connection epoch. Never carry anchors over reconnect.
        self.streams = []
        self.anchor_channel = None
        self.report = {
            "profile": profile,
            "boot_id": self.boot_id,
            "missing_channels": [],
            "blocks": {},
            "battery": {
                "source": None,
                "unit": None,
                "requested_hz": 10,
                "samples": 0,
                "status": "missing",
            },
        }

    async def start(self) -> None:
        """Discover log variables, start supported blocks and record the initial clock anchor."""
        try:
            self.log = self.cf.log()
            toc = {name: self.log.get_type(name) for name in self.log.names()}
            self.report["toc"] = toc
            blocks, missing = select_blocks(toc, self.profile)
            self.report["missing_channels"] = missing
            for name, period, units in blocks:
                report = self.report["blocks"][name] = {
                    "units": units,
                    "period_ms": period,
                    "samples": 0,
                    "status": "starting",
                }
                try:
                    async with asyncio.timeout(3):
                        block = await self.log.create_block()
                        for channel in units:
                            await block.add_variable(channel)
                        stream = await block.start(period)
                    report["status"] = "active"
                    self.streams.append(
                        (
                            stream,
                            asyncio.create_task(self._consume(stream, name, period, units, report)),
                        )
                    )
                    self.anchor_channel = self.anchor_channel or next(iter(units))
                    if name == "battery":
                        channel = next(iter(units))
                        self.report["battery"].update(
                            source=channel, unit=units[channel], status="waiting_for_sample"
                        )
                except Exception as exc:
                    report.update(status="start_failed", error=repr(exc))
                    self.report["missing_channels"].extend(units)
        except Exception as exc:
            self.report.update(error=repr(exc))
            self.report["missing_channels"].append("TOC unavailable (including battery)")
        params = {}
        for name in _PARAMS:
            try:
                params[name] = await asyncio.wait_for(self.cf.param().get(name), 0.5)
            except Exception:
                params[name] = None
        self.report["parameters"] = params
        await self._anchor("start")
        self.recorder.update_manifest(telemetry=self.report)

    async def _anchor(self, phase: str) -> None:
        # A newly allocated, never-started block has no older samples. Its first
        # sample must be generated between the start request and next() returning.
        if self.anchor_channel is None:
            return
        stream = None
        try:
            async with asyncio.timeout(1):
                block = await self.log.create_block()
                await block.add_variable(self.anchor_channel)
                low = time.monotonic_ns()
                stream = await block.start(10)
                sample = await stream.next()
                high = time.monotonic_ns()
                self.recorder.record(
                    "clocks",
                    "device_anchor",
                    phase=phase,
                    boot_id=self.boot_id,
                    device_tick=sample.timestamp,
                    host_lower_ns=low,
                    host_upper_ns=high,
                    method="first sample of a new block",
                )
        except Exception as exc:
            self.recorder.record("clocks", "anchor_unavailable", phase=phase, error=repr(exc))
        finally:
            if stream is not None:
                await self._stop_stream(stream)

    async def _consume(
        self, stream: Any, block: str, period: int, units: dict[str, str], report: dict
    ) -> None:
        previous = first = None
        elapsed = 0
        try:
            while True:
                data = await stream.next()
                now = time.monotonic_ns()
                values = dict(data.data)
                tick = int(data.timestamp)
                if first is None:
                    first = tick
                gap = None if previous is None else (tick - previous) % TICK_MODULUS
                if gap is not None:
                    elapsed += gap
                previous = tick
                battery_v = None
                if block == "battery":
                    channel = next(iter(units))
                    sample = values.get(channel)
                    if sample is not None:
                        battery_v = float(sample) * (0.001 if units[channel] == "mV" else 1.0)
                    if battery_v is not None and 0 < battery_v < float("inf"):
                        self.report["battery"]["samples"] += 1
                        self.report["battery"]["status"] = "observed"
                    else:
                        battery_v = None
                report["samples"] += 1
                report["device_elapsed_ms"] = elapsed
                self.recorder.record(
                    "onboard",
                    "sample",
                    monotonic_ns=now,
                    profile=self.profile,
                    boot_id=self.boot_id,
                    block=block,
                    period_ms=period,
                    device_tick=tick,
                    elapsed_since_last_ms=gap,
                    values=values,
                    units=units,
                    battery_v=battery_v,
                )
        except Exception as exc:
            report.update(status="stream_error", error=repr(exc))
            self.recorder.record("onboard", "stream_error", block=block, error=repr(exc))

    async def _stop_stream(self, stream: Any) -> None:
        try:
            await asyncio.wait_for(stream.stop(), 1)
        except Exception as exc:
            self.recorder.record("onboard", "stop_error", error=repr(exc))

    async def stop(self) -> None:
        """Record the final clock anchor, stop log blocks and persist channel status."""
        await self._anchor("end")
        for _, task in self.streams:
            task.cancel()
        await asyncio.gather(*(task for _, task in self.streams), return_exceptions=True)
        await asyncio.gather(*(self._stop_stream(stream) for stream, _ in self.streams))
        self.streams.clear()
        for block in self.report["blocks"].values():
            if block["status"] == "active":
                block["status"] = "stopped" if block["samples"] else "no_samples"
        battery = self.report["battery"]
        if battery["source"] and not battery["samples"]:
            battery["status"] = "no_valid_samples"
            self.report["missing_channels"].append(battery["source"] + " (no valid samples)")
        self.recorder.update_manifest(telemetry=self.report)
