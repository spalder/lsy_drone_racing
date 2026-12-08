"""Repeated isolated height changes in the launch column."""

from lsy_drone_racing.control.lab_maneuver import ManeuverController, Plan


class VerticalStepResponse(ManeuverController):
    """Repeat isolated height steps above the pad."""

    @staticmethod
    def build(plan: Plan) -> None:
        """Append this sortie reference through landing."""
        lab = plan.settings
        hover = plan.pad.copy()
        hover[2] = lab.hover_z
        plan.move("takeoff", hover)
        for rep in range(1, lab.repeats + 1):
            plan.move("step_up", hover + [0, 0, lab.step_height], rep, lab.step_rise_s)
            plan.move("step_down", hover, rep, lab.step_rise_s)
        plan.move("landing", plan.pad)
