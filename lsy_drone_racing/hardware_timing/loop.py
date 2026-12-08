"""Deployment decision loop shared by normal, recorded and fake-radio runs."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from gymnasium import Env

    from lsy_drone_racing.control import Controller
    from lsy_drone_racing.hardware_timing.capture import TraceRecorder
    from lsy_drone_racing.hardware_timing.fake import FakeEnv
    from lsy_drone_racing.utils.deploy_viewer import DeployViewer

logger = logging.getLogger(__name__)


def decision_loop(
    env: Env | FakeEnv,
    controller: Controller,
    freq: float,
    running: Callable[[], bool],
    *,
    recorder: TraceRecorder | None = None,
    viewer: DeployViewer | None = None,
    guard: Callable[[dict, dict, int, bool], None] | None = None,
    start_id: int = 0,
    max_steps: int | None = None,
    send: bool = True,
    recovering: bool = False,
    work_seconds: list[float] | None = None,
) -> tuple[int, dict | None]:
    """Run through the completed callback at the same cadence as normal deployment.

    The recorder takes independent inference and callback snapshots. The command ID follows the
    attempt through the radio call even when the call raises.
    """
    core = env.unwrapped
    period = 1 / freq
    decision = start_id
    missed = 0

    def event(name: str, **fields: object) -> None:
        if recorder is not None:
            recorder.record("host", name, decision_id=decision, command_id=decision, **fields)

    while running() and (max_steps is None or decision - start_id < max_steps):
        tick = time.monotonic()
        event("tick_start")
        if recorder is not None:
            core.drone.decision_id = decision
        try:
            obs = {k: v[0] for k, v in core.obs().items()}
            info = core.info()
            event("inference_observation", obs=obs, motion=getattr(core, "last_motion", {}))
            if guard:
                guard(obs, info, missed, recovering)
            event("compute_start")
            action = controller.compute_control(obs, info)
            event("compute_end", action_si=action, reference=getattr(controller, "reference", {}))
            if recorder is not None and not np.all(np.isfinite(action)):
                raise ValueError("Nonfinite controller action")
            if send:
                after, reward, terminated, truncated, info = env.step(action)
            else:
                after = {k: v[0] for k, v in core.obs().items()}
                reward, terminated, truncated, info = 0, False, False, core.info()
            event("callback_observation", obs=after, motion=getattr(core, "last_motion", {}))
            if viewer:
                viewer.update(after["pos"], after["quat"])
            done = controller.step_callback(action, after, reward, terminated, truncated, info)
            event(
                "callback_end",
                terminated=bool(terminated),
                truncated=bool(truncated),
                finished=bool(done),
            )
        except BaseException as exc:
            event("step_error", error=repr(exc))
            raise
        elapsed = time.monotonic() - tick
        if work_seconds is not None:
            work_seconds.append(elapsed)
        missed = missed + 1 if elapsed >= period else 0
        event("tick_end", missed_deadline=bool(missed))
        if done or ((terminated or truncated) and not recovering):
            return decision + 1, after
        if missed:
            logger.warning("Decision overran the period by %.3f s", elapsed - period)
        else:
            time.sleep(period - elapsed)
        decision += 1
    return decision, None
