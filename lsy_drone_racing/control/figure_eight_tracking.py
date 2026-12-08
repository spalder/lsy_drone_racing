"""Fixed-heading figure eight with a smooth entry and exit, for held-out tracking."""

import numpy as np

from lsy_drone_racing.control.lab_clearance import vector
from lsy_drone_racing.control.lab_maneuver import ManeuverController, Plan


class FigureEightTracking(ManeuverController):
    """Traverse at a checked height and track a held-out figure eight."""

    @staticmethod
    def build(plan: Plan) -> None:
        """Append this sortie reference through landing."""
        lab = plan.settings
        height = lab.figure_z
        if lab.figure_auto_elevate:
            # Include the traverse and the fan of possible returns at altitude.
            radii = vector(lab.figure_radii, 2)
            center_xy = plan.pad[:2] + vector(lab.center_offset_xy, 2)
            geom = plan.geometry
            margin = geom.margin + plan.stop_margin
            low_xy = np.minimum(plan.pad[:2], center_xy - radii) - margin[:2]
            high_xy = np.maximum(plan.pad[:2], center_xy + radii) + margin[:2]
            top = geom.low[2]
            for box in geom.boxes:
                half = np.abs(box.axes) @ box.half
                if np.all(box.center[:2] + half[:2] >= low_xy) and np.all(
                    box.center[:2] - half[:2] <= high_xy
                ):
                    top = max(top, box.center[2] + half[2])
            lower, upper = top + margin[2], geom.high[2] - margin[2]
            if lower >= upper:
                raise ValueError(f"No elevated figure-eight band: {lower:.3f} to {upper:.3f} m")
            height = (lower + upper) / 2
            plan.height_band = [float(lower), float(upper)]
        hover = np.r_[plan.pad[:2], height]
        center = hover + np.r_[vector(lab.center_offset_xy, 2), 0]
        plan.move("takeoff", hover)
        plan.move("approach", center)
        for rep in range(1, lab.repeats + 1):
            plan.move("figure_eight", center, rep, lab.figure_period_s, lab.figure_radii)
        plan.move("return", hover)
        plan.move("landing", plan.pad)
