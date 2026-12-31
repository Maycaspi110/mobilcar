"""The car's driving state and the reason for it, in words (31-12: the city app's "Driving State" and the run report).

One label from what decided this frame's command, in the drive's own order of priority: the city (emergency stop,
red light, pedestrian, slow zone, ...) over the object handling over the lane driving. Nothing here decides
anything: it names what the drive already did.
"""
from __future__ import annotations

# the avoider's states -> the label shown
_AVOID = {"STOP": "STOPPING", "LOOK": "WAITING", "PLAN": "WAITING", "HOLD": "WAITING", "BLOCKED": "WAITING"}
_RETURN_STEPS = ("back in", "level")


def driving_state(lane_state: str, speed: float, city_reason: str = "", avoider=None) -> tuple[str, str]:
    """(label, reason). lane_state: the lane driver's state (TRACKING / HOLD / LOST ...); speed: what is sent."""
    av = avoider
    if city_reason:
        stop = speed <= 0.0
        return ("STOPPED" if stop else "SLOWING"), city_reason
    if av is not None and av.state != "DRIVE":
        reason = av.reason or av.state.lower()
        if av.state == "BYPASS":
            step = av.plan.steps[av.step_i].what if av.plan is not None and av.step_i < len(av.plan.steps) else ""
            if step in _RETURN_STEPS:
                return "RETURNING TO LANE", reason
            if speed < 0:
                return "REVERSING", reason
            return "GOING ROUND", reason
        return _AVOID.get(av.state, av.state), reason
    if av is not None and av.reason:                    # an object ahead, further away: slower
        return "SLOWING", av.reason
    if lane_state == "LOST":
        return ("STOPPED" if speed <= 0 else "LANE LOST"), "the lane is not seen"
    if lane_state == "HOLD":
        return "HOLDING", "the line is not seen: holding the last decision"
    if speed <= 0:
        return "STOPPED", "speed 0"
    return "LANE FOLLOWING", "following the right lane"
