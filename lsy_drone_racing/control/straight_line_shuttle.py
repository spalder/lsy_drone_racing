"""Fixed-heading straight line, with a measured settle at each direction change."""

import numpy as np

from lsy_drone_racing.control.lab_clearance import vector
from lsy_drone_racing.control.lab_maneuver import ManeuverController, Plan


class StraightLineShuttle(ManeuverController):
    """Repeat out-and-back traversals with a settle at each endpoint."""

    @staticmethod
    def build(plan: Plan) -> None:
        """Append this sortie reference through landing."""
        lab = plan.settings
        if lab.axis not in ("x", "y"):
            raise ValueError("Select exactly one shuttle axis, x or y")
        hover = np.r_[plan.pad[:2], lab.hover_z]
        center = hover + np.r_[vector(lab.center_offset_xy, 2), 0]
        offset = np.zeros(3)
        offset[0 if lab.axis == "x" else 1] = lab.shuttle_distance / 2
        plan.move("takeoff", hover)
        plan.move("approach", center - offset)
        for rep in range(1, lab.repeats + 1):
            plan.move("outbound", center + offset, rep)
            plan.move("inbound", center - offset, rep)
        plan.move("return", hover)
        plan.move("landing", plan.pad)
