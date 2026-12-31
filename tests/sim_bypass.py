"""A small closed-loop check of mobilcar/avoid.py (no pictures): a car with the real turning radius drives up a
straight road to a box, a simulated detector sees the box with the camera's delay, and the avoider takes over.
Used by tests/test_avoid.py; also runnable: python tests/sim_bypass.py"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

from mobilcar.avoid import AvoidConfig, ObstacleAvoider, _corners, _hits  # noqa: E402
from mobilcar.obstacle_detector import BoardObstacle, BoardObstacleDetector  # noqa: E402

NEAR_CM = BoardObstacleDetector().ground_cm(160, BoardObstacleDetector.NEAR_ROW)[0]   # the detector's "near"


def run(obj_y=0.0, obj_x=60.0, obj_w=6.0, obj_d=5.0, v_factor=1.0, latency=0.4, r_factor=1.0, go_around=True,
        fps=25.0, seconds=14.0, cfg: AvoidConfig | None = None, road: tuple[float, float] | None = None,
        back_delay=0.0, fwd_delay=0.0, motion: bool = False, heading: bool = True, heading_noise_deg: float = 0.12, heading_scale: float = 1.037,
        seed: int = 1, model_latency: float = 0.3):
    """road = (left, right): the track's solid lines (y, cm), seen by the camera beside the object.
    back_delay / fwd_delay: the speed controller starts moving this long after it is told to (29-12: backing up
    ~1.0-1.5 s on the real car); motion: the avoider gets the camera's "moving" (0.2 s late).
    heading: the avoider gets the car's turn measured from the room (as the drive's RoomHeading), as late as the
    picture, heading_scale too large (the drive's RoomHeading: +13.4 deg a lap = 3.7 %, docs/ODOMETRY_VO.md) with
    heading_noise_deg of noise a frame (0.12: the image's halves differ by 0.16 deg a frame, median, 12:49); the avoider is told the drive's delay model (model_latency,
    the drive's 0.3 s; `latency` is the true one, so 0.5 tests a camera slower than the model)."""
    import random
    rng = random.Random(seed)
    c = cfg or AvoidConfig(go_around=go_around)
    av = ObstacleAvoider(c)
    av.set_latency(model_latency)
    psi_seen_prev = 0.0
    box = (obj_x, obj_x + obj_d, obj_y - obj_w / 2, obj_y + obj_w / 2)      # the real object, no margin
    x = y = psi = 0.0
    poses: deque = deque()
    out = {"hit": False, "min_gap": 1e9, "states": [], "final": None, "passed": False, "max_y": 0.0, "back": 0.0,
           "body": (0.0, 0.0)}
    dt = 1.0 / fps
    t = 0.0
    esc = "neutral"
    sign_t, last_sign, moved = 0.0, 0, deque()      # when the command's direction last changed; (t, moving)
    trace = out["trace"] = []
    while t < seconds:
        poses.append((t, x, y, psi))
        while len(poses) > 1 and poses[1][0] <= t - latency + 1e-9:
            poses.popleft()
        seen = poses[0]                                   # the newest pose at least `latency` old
        _, sx, sy, spsi = seen
        # the detector: the box's near side in the camera's frame, at the delayed pose
        cx, cy = sx + c.cam_x_cm * math.cos(spsi), sy + c.cam_x_cm * math.sin(spsi)
        obs = []
        corners = [(box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3])]
        rel = [((px - cx) * math.cos(spsi) + (py - cy) * math.sin(spsi),
                -(px - cx) * math.sin(spsi) + (py - cy) * math.cos(spsi)) for px, py in corners]
        fwd = min(r[0] for r in rel)
        lat0, lat1 = min(r[1] for r in rel), max(r[1] for r in rel)
        front_blocked = False
        if fwd > 0:
            half = 0.06 + 0.12 * min(1.0, max(0.0, (3.2 * 143.4 / fwd + 96 - 88) / 92))
            path = half * 320 / 143.4 * fwd                              # the path strip, in cm at that distance
            if lat1 > -path and lat0 < path and fwd < 29.0:
                if fwd >= 5.5:
                    rl, rr = (-99.0, 99.0) if road is None else (road[0] - cy, road[1] - cy)
                    obs.append(BoardObstacle(0, 0, 0, fwd <= NEAR_CM, 0.5, 0.5, round(fwd, 1), round(lat0, 1),
                                             round(lat1, 1), round(rl, 1), round(rr, 1)))
                else:
                    front_blocked = True
        # the lane driving: back to y = 0, heading 0 (a simple stand-in for Steady Drive)
        lane_w = max(0.0, min(100.0, 50.0 - 4.0 * y - 60.0 * psi))
        while len(moved) > 1 and moved[1][0] <= t - 0.2 + 1e-9:
            moved.popleft()
        mv = (moved[0][1] if moved else False) if motion else None
        turn = None
        if heading:
            turn = -(spsi - psi_seen_prev) * heading_scale + math.radians(rng.gauss(0.0, heading_noise_deg))  # + = left
        psi_seen_prev = spsi
        w, v = av.update(t, lane_w, 16.0, obs, front_blocked, mv, turn)
        av.wait_plan()
        out["states"].append(av.state)
        if av.plan is not None:
            out["plan_seen"] = av.plan.text()
        # the car: speed % -> cm/s (the true one is v_factor x what the avoider assumes), full lock radius
        sp = (v - 5.0) / (c.speed - 5.0) * c.v_cm_s * v_factor if v > 5.0 else 0.0
        if v < 0:                    # the speed controller: back after forward = a brake; back after neutral = reverse
            sp = -c.v_cm_s * c.v_back_ratio * v_factor * min(1.0, -v / c.back_speed) if esc == "neutral" else 0.0
        esc = "forward" if v > 0 else ("neutral" if v == 0 and esc != "back" or esc == "neutral" else "back")
        if v == 0:
            esc = "neutral"
        sign = (v > 5.0) - (v < 0)
        if sign != last_sign:
            sign_t, last_sign = t, sign
        if (sign < 0 and t - sign_t < back_delay) or (sign > 0 and t - sign_t < fwd_delay):
            sp = 0.0                                   # the speed controller has not started yet
        moved.append((t, abs(sp) > 0.5))
        trace.append((round(t, 2), av.state, round(w), round(v), round(x, 1), round(y, 1), round(math.degrees(psi), 1),
                      None if av.psi_meas is None else round(math.degrees(av.psi_meas), 1),
                      av.plan.steps[av.step_i].what if av.state == "BYPASS" and av.plan else ""))
        steer = (w - 50.0) / 50.0
        r = (c.r_right_cm if steer > 0 else c.r_left_cm) * r_factor
        k = steer / r
        d = sp * dt
        x += d * math.cos(psi + k * d / 2)
        y += d * math.sin(psi + k * d / 2)
        psi += k * d
        if sp < 0:
            out["back"] += -d
        cr = _corners(x, y, psi, c)
        if _hits(cr, box):
            out["hit"] = True
        out["body"] = (min(out["body"][0], float(cr[:, 1].min())), max(out["body"][1], float(cr[:, 1].max())))
        gap = max(box[0] - (x + c.front_cm), 0.0)
        if abs(y - obj_y) < (obj_w / 2 + c.half_w_cm) and not out["passed"]:
            out["min_gap"] = min(out["min_gap"], gap)     # how close in front of it, while behind it
        out["max_y"] = max(out["max_y"], abs(y))
        if x - c.rear_cm > box[1]:
            out["passed"] = True
        t += dt
    out["final"] = (round(x, 1), round(y, 1), round(math.degrees(psi), 1))
    out["plan"] = av.plan.text() if av.plan else out.get("plan_seen")
    out["heading_ends"] = av.heading_ends
    return out


if __name__ == "__main__":
    for lat in (0.3, 0.5):
        for vf in (0.75, 1.0, 1.3):
            for oy in (-2.0, 0.0, 2.0):
                r = run(obj_y=oy, v_factor=vf, latency=lat)
                print(f"lat {lat} v x{vf} obj_y {oy:+}: hit {r['hit']} passed {r['passed']} min gap "
                      f"{r['min_gap']:.1f} back {r['back']:.1f} max|y| {r['max_y']:.1f} final {r['final']} {r['plan']}")
