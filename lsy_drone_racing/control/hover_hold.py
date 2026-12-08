"""Settled ten-second hover above the measured pad."""

from lsy_drone_racing.control.lab_maneuver import ManeuverController, Plan


class HoverHold(ManeuverController):
    """Hold a settled hover and land in the measured start column."""

    @staticmethod
    def build(plan: Plan) -> None:
        """Append this sortie reference through landing."""
        hover = plan.pad.copy()
        hover[2] = plan.settings.hover_z
        plan.move("takeoff", hover)
        plan.move("quiet_hover", hover, duration=plan.settings.hover_hold_s)
        plan.move("landing", plan.pad)
