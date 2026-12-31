"""Final project (branch The-finel-project, 2026-12-28): an object on the road: slow down, stop before it, and (with
go_around) plan a way round it, backing up first when there is not enough room, and drive it.

The lane driving (Steady Drive) decides wheel and speed every frame; while an object is in the car's path
(mobilcar.obstacle_detector.BoardObstacleDetector) this takes over:

    DRIVE --(object near, CONFIRM frames in a row)--> STOP --> LOOK --+--(it was taken away)--> DRIVE
                                                                      +--(go_around off, the default)--> HOLD --(clear)--> DRIVE
                                                                      +--(a plan)--> BYPASS --> DRIVE
                                                                      +--(no plan / MAX_TRIES)--> BLOCKED --(clear)--> DRIVE
- Seen further away in the path: speed at most CAUTION_SPEED, so it can stop in time. While it comes nearer, its
  distance in the picture gives the car's real speed in cm/s (the plan's times need it).
- STOP: a short brake (BRAKE_S of reverse, only if it was moving), then speed 0. LOOK: it stands still for LOOK_S and
  measures the object (distance, left and right edge) from the frames of the last half second.
- The plan (plan_bypass): a small simulation of the car (rear axle, turning radius at full lock, its outline) tries
  every short manoeuvre of the same shape and keeps the shortest one that does not touch the object:
      back straight (b cm)  ->  back with the wheels turned AWAY from the side (c cm: the nose turns towards the side:
      this fixes the angle)  ->  out at full lock (a)  ->  straighten (the heading back to the road's)  ->  past it
      ->  back in at full lock  ->  straighten  ->  the lane driving takes over.
  It passes on the side with more room (the left, the overtaking side, when it is the same).
- BYPASS drives the plan, each step for length / speed. Something near in front again on the way: STOP and LOOK again.
Speed below 0 = reverse (car_link, CarConfig.asg_reverse_max; drive.py --obstacles turns it on).
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AvoidConfig:
    confirm: int = 3            # frames with a near object before stopping ...
    confirm_window: int = 5     # ... out of the last this many (30-12 18:05, 403-404 s: a shoe at the board's side was
                                # near in 4 frames with misses between them, never 3 in a row: no stop. On the runs of
                                # 28-12 .. 30-12 "3 of 5" adds that stop, one beside the earbuds case and one false one
                                # at the board's edge (28-12 18:47, the car already at the edge); none on the laps
                                # without objects (15:09, 15:56, 09:44))
    go_around: bool = False     # False: stop and wait until the object is taken away
    brake_s: float = 0.15       # STOP: this long reverse first = the speed controller's brake (0 = off)
    caution_frames: int = 2     # an object in the path further away, this many frames in a row ...
    caution_speed: float = 13.0 # ... = at most this speed (the slowest the car still drives) ...
    caution_hold_s: float = 1.0 # ... for this long after it was last seen
    stop_s: float = 0.6
    look_s: float = 1.2         # LOOK: standing still, the object measured from the frames of its last 0.5 s
    clear_frames: int = 6       # frames in a row with nothing near in front = the road is clear
    max_tries: int = 3
    retry_s: float = 2.0        # BLOCKED (no way round found): look and plan again after this long (28-12 21:26)
    # --- the car (car_calibration/results/main, simulator/app/sim/config/car_real_board.yaml)
    r_right_cm: float = 14.0    # turning radius at full lock (rear axle), a little more than measured (12.5 / 14.6):
    r_left_cm: float = 16.0     # the real car turns tighter, so it goes further sideways than planned (safe)
    cam_x_cm: float = 3.6       # the camera in front of the rear axle
    front_cm: float = 5.5       # the car's outline from the rear axle: front, rear, half width
    rear_cm: float = 2.0
    half_w_cm: float = 2.4
    # --- the object, as the camera cannot see all of it (only its base, from the front)
    obj_min_w_cm: float = 7.0   # at least this wide (the earbuds case: ~6)
    obj_depth_cm: float = 7.0   # and this long
    margin_cm: float = 2.0      # free space kept round it (29-12: at least 2 cm also while passing its corner)
    max_side_cm: float = 18.5   # the car's body never further than this sideways (the road), when no line is seen
    # 28-12 18:47: going round, the car left the board. Now it stays INSIDE the track: the body never crosses the
    # solid line (or the board's edge) the camera sees on that side (BoardObstacle.road_left_cm / road_right_cm),
    # keeping line_gap_cm from it; with no room on either side it waits (it may back up to fix its angle).
    swing_err: float = 1.25
    line_gap_cm: float = 0.8     # (the speed and the turning radius are not exact: room for the error)
    # --- driving the plan
    speed: float = 15.0         # forward speed while going round (full lock needs ~15: fix 13's lock floor)
    back_speed: float = 45.0    # % of the reverse range (car_link: 0x80 - (deadzone .. asg_reverse_max))
    v_cm_s: float = 14.0        # the car's speed at `speed` when it could not be measured (29-12: measured on
                                # the approaches of 28-12 20:48 / 21:26, speed 13: 9-12 cm/s; 18 was ~25 % too fast)
    v_back_ratio: float = 0.8   # reverse speed / forward speed (not measured: reverse is slow on these ESCs)
    esc_tap_s: float = 0.12     # many RC speed controllers reverse only after "tap back, neutral, back"
    # 29-12: the car's speed controller starts backing up ~1.0-1.5 s after it is told to (21:26: 0.8 s of reverse,
    # the object stayed at 6.3 cm: the car never moved, then it turned into the object's corner and stopped again).
    # A step in a new direction is timed from when the camera sees the car move (ObstacleDetector.moving):
    move_wait_s: float = 3.0    # at most this long (no motion: it goes on, timed from then)
    move_lag_s: float = 0.2     # the picture shows the motion this late (run 29-12 17:49: forward 0.2-0.25 s)
    # --- where it stops (30-12): 2 cm from the object, not as soon as it is "near" (16.5 cm). The camera is
    # front_cm - cam_x_cm = 1.9 cm behind the bumper and sees the board from 5.5 cm on; after the brake the picture
    # still moves ~0.3 s (30-12 09:44, 25.7 s and 47.4 s): the car goes on ~v * stop_lead_s + stop_coast_cm.
    # It brakes when the object (as last seen, carried on by the speed when it is under the picture) is that far.
    stop_gap_cm: float = 2.0
    stop_lead_s: float = 0.4    # measured 0.2-0.3 s; 0.4 keeps 2 cm also with a slower camera (sim 0.5 s)
    stop_coast_cm: float = 0.5
    view_min_cm: float = 5.5    # the nearest board the camera sees (row 180 of 180)
    approach_hold_s: float = 0.6   # an object no longer seen (under the picture, or one frame missed): this long
    safety_cm: float = 8.0      # going round, from "past it" on: something nearer than this in front = stop again,
    latency_s: float = 0.5      # ... once the step has run this long (the camera shows the past: ~0.3-0.5 s)
    history_s: float = 3.0
    # 31-12: backing up only into space known to be free. The front camera cannot see behind; the only space known
    # free is the stretch the car itself has just driven along (it was there a moment ago). A plan may back up at
    # most that far, less this margin; with less room it plans without backing up, or it stays stopped.
    rear_margin_cm: float = 3.0
    rear_max_cm: float = 40.0   # never counted further back than this (things may have moved in since)
    # 31-12: going round by the measured heading. The drive measures the car's turn from the room every frame
    # (RoomHeading, the city map uses it too). A turning step ends when the heading reaches the plan's (predicted
    # over the picture's delay), not after a time: a car slower / faster than assumed, or a step that started late,
    # no longer leaves the heading off at the end of "straighten" (the sim: the way back crossed the far solid line).
    # The way back in is planned again from where the car is (dead reckoning with the measured heading).
    heading_feedback: bool = False  # 31-12, off: in the sim (144 cases x 3 seeds) an object that comes into view on
                                    # the way fails 3 of 72 timed, 4-16 with the camera's turn; the turn helps only an
                                    # object seen close from the start, and hurts when the delay is longer than assumed
    heading_min_frac: float = 0.6   # a turning step runs at least this share of its planned time ...
    heading_max_frac: float = 1.4   # ... and at most this share (the heading drifts with noise: it may correct a
                                    # step, never run it far off its plan)
    heading_lead_extra_s: float = 0.1   # the heading is predicted over the drive's delay model + this (the sim: a
                                        # camera 0.2 s slower than the model then still keeps the car inside)
    v_unknown_factor: float = 1.35  # stopping before the speed was measured on the way in: the car taken this much
                                    # faster than assumed (the worst case; an object seen from the start, 30-12 sim)


@dataclass
class Step:
    """One step of a plan: steer -1 (full left) .. +1 (full right), forward (+1) or back (-1), cm of driving."""

    steer: float
    direction: int
    cm: float
    what: str
    psi_end: float | None = None    # the planned heading at its end (rad, + = right); turning steps end on it


@dataclass
class Plan:
    side: int                   # -1 = round on the left, +1 = on the right
    steps: list[Step] = field(default_factory=list)
    back_cm: float = 0.0
    side_cm: float = 0.0        # how far sideways at most
    cost: float = 0.0           # cm of driving, backing up counted more

    def text(self) -> str:
        s = "left" if self.side < 0 else "right"
        return (f"reverse {self.back_cm:.0f} cm, then " if self.back_cm >= 1 else "") + f"round it on the {s}"


# ------------------------------------------------------------------------------------------------- the planner
def _corners(x: float, y: float, psi: float, c: AvoidConfig) -> np.ndarray:
    """The car's 4 corners (x forward, y right) at rear-axle pose (x, y, psi); psi > 0 = turned right."""
    ca, sa = math.cos(psi), math.sin(psi)
    pts = np.array([(c.front_cm, -c.half_w_cm), (c.front_cm, c.half_w_cm), (-c.rear_cm, c.half_w_cm),
                    (-c.rear_cm, -c.half_w_cm)])
    return np.c_[x + pts[:, 0] * ca - pts[:, 1] * sa, y + pts[:, 0] * sa + pts[:, 1] * ca]


def _hits(corners: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Do the car's outline and the box (x0, x1, y0, y1) overlap? (separating axes of both rectangles)"""
    x0, x1, y0, y1 = box
    if corners[:, 0].max() < x0 or corners[:, 0].min() > x1 or corners[:, 1].max() < y0 or corners[:, 1].min() > y1:
        return False                                      # the bounding boxes do not even overlap
    bx = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    for poly in (corners, bx):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            n = np.array([-e[1], e[0]])
            pa, pb = corners @ n, bx @ n
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def _drive(pose, step: Step, c: AvoidConfig, box, ds: float = 1.0):
    """Drive one step from pose; returns (new pose, touched the box, how far the body went: (most left y, most
    right y) of its corners, y + = right)."""
    x, y, psi = pose
    r = c.r_right_cm if step.steer > 0 else c.r_left_cm
    k = step.steer / r                                  # curvature, + = to the right
    n = max(1, int(math.ceil(step.cm / ds)))
    d = step.direction * step.cm / n
    cr = _corners(x, y, psi, c)
    hit, lo, hi = False, float(cr[:, 1].min()), float(cr[:, 1].max())
    for _ in range(n):
        x += d * math.cos(psi + k * d / 2)
        y += d * math.sin(psi + k * d / 2)
        psi += k * d
        cr = _corners(x, y, psi, c)
        lo, hi = min(lo, float(cr[:, 1].min())), max(hi, float(cr[:, 1].max()))
        if box is not None and _hits(cr, box):
            hit = True
    return (x, y, psi), hit, (lo, hi)


def object_box(dist_cm: float, left_cm: float, right_cm: float, c: AvoidConfig,
               side: int = 0) -> tuple[float, float, float, float]:
    """The object as a box in the car's frame (rear axle, x forward, y right), with the margin round it. The
    camera often sees only a piece of its base: a box narrower than obj_min_w_cm is made wider AWAY from the side
    it is passed on (side -1 / +1; 0 = both ways), as the side it is passed on is the one it saw."""
    x0 = c.cam_x_cm + dist_cm
    lo, hi = left_cm, right_cm
    if hi - lo < c.obj_min_w_cm:
        if side > 0:
            lo = hi - c.obj_min_w_cm
        elif side < 0:
            hi = lo + c.obj_min_w_cm
        else:
            mid = (lo + hi) / 2
            lo, hi = mid - c.obj_min_w_cm / 2, mid + c.obj_min_w_cm / 2
    return (x0 - c.margin_cm, x0 + c.obj_depth_cm + c.margin_cm, lo - c.margin_cm, hi + c.margin_cm)


def plan_bypass(dist_cm: float, left_cm: float, right_cm: float, side: int, c: AvoidConfig,
                road: tuple[float, float] | None = None, max_back: float = float("inf")) -> Plan | None:
    """The shortest manoeuvre of the shape above round the object on `side`, or None. road = (left, right) y of the
    track's edges (cm, + = right): the body stays between them. max_back: at most this many cm of backing up
    (straight + turning), the space known to be free behind."""
    box = object_box(dist_cm, left_cm, right_cm, c, side)
    lim_l, lim_r = -c.max_side_cm, c.max_side_cm
    if road is not None:
        gap_l = c.line_gap_cm if side < 0 else 0.5          # the wide gap on the side it swings out to
        gap_r = c.line_gap_cm if side > 0 else 0.5
        lim_l, lim_r = max(lim_l, road[0] + gap_l), min(lim_r, road[1] - gap_r)

    def grow(v: float) -> float:
        # the real car turns tighter than planned (r_*_cm are larger than measured): it swings out further, by
        # ~1/r; the swing beyond the body's own width is taken SWING_ERR larger for the track's edges
        w = c.half_w_cm
        return v if abs(v) <= w else math.copysign(w + (abs(v) - w) * c.swing_err, v)

    def inside(*spans) -> bool:
        return all(grow(lo) >= lim_l and grow(hi) <= lim_r for lo, hi in spans)
    r_out = c.r_right_cm if side > 0 else c.r_left_cm
    r_in = c.r_left_cm if side > 0 else c.r_right_cm
    best, best_cost = None, float("inf")
    for b in np.arange(0.0, 25.1, 2.5):                     # back straight
        for cc in np.arange(0.0, 18.1, 3.0):                 # back with the wheels away from the side: the angle
            if b + cc > max_back + 1e-9:
                continue
            p0, hit, s0 = _drive((0.0, 0.0, 0.0), Step(0.0, -1, b, ""), c, box)
            p0, hit2, s1 = _drive(p0, Step(-side, -1, cc, ""), c, box)
            if hit or hit2 or not inside(s1):
                continue
            for a in np.arange(2.0, 26.1, 1.0):              # out at full lock
                steps = [Step(0.0, -1, float(b), "back", 0.0), Step(-float(side), -1, float(cc), "back, turning",
                                                                    float(p0[2]))]
                out = Step(float(side), 1, float(a), "out")
                p1, h1, y1 = _drive(p0, out, c, box)
                out.psi_end = float(p1[2])
                # straighten: the heading back to 0 (the road's), on the other lock
                straighten = Step(-float(side), 1, abs(p1[2]) * r_in, "straighten")
                p2, h2, y2 = _drive(p1, straighten, c, box)
                straighten.psi_end = float(p2[2])
                if h1 or h2 or not inside(y1, y2) or abs(p2[1]) < 1.0:
                    continue
                # past it: until the rear clears the box's far side, with room for turning back in
                past = max(0.0, box[1] + c.rear_cm + 1.0 - p2[0])
                p3, h3, y3 = _drive(p2, Step(0.0, 1, past, "past it"), c, box)
                if h3 or not inside(y3):
                    continue
                # back in: two arcs that take it back to y = 0 with the heading 0
                shift = abs(p3[1])
                ang = math.acos(max(-1.0, 1.0 - shift / (r_in + r_out)))   # each arc: r (1 - cos ang)
                back_in = Step(-float(side), 1, ang * r_in, "back in")
                p4, h4, y4 = _drive(p3, back_in, c, box)
                back_in.psi_end = float(p4[2])
                level = Step(float(side), 1, ang * r_out, "level")
                p5, h5, y5 = _drive(p4, level, c, box)
                level.psi_end = float(p5[2])
                if h4 or h5 or not inside(y4, y5):
                    continue
                cost = 2.0 * b + 2.5 * cc + a + straighten.cm + back_in.cm + level.cm + 0.5 * past
                if cost < best_cost:
                    best_cost = cost
                    best = Plan(side, [s for s in steps + [out, straighten, Step(0.0, 1, past, "past it",
                                                                                 float(p3[2])),
                                                           back_in, level] if s.cm > 0.05],
                                float(b + cc), float(max(abs(v) for v in (*y1, *y2, *y3))), float(cost))
                break                                        # a longer `a` only costs more
    return best


# ------------------------------------------------------------------------------------------------- the driver
class ObstacleAvoider:
    def __init__(self, cfg: AvoidConfig | None = None):
        self.cfg = cfg or AvoidConfig()
        self.state = "DRIVE"
        self.t0 = 0.0
        self.seen = 0               # frames in a row with a near object
        self._near_hist: deque[bool] = deque(maxlen=self.cfg.confirm_window)   # near or not, the last frames
        self.clear = 0              # ... with nothing near in front
        self.tries = 0
        self.reason = ""
        self.plan: Plan | None = None
        self.step_i = 0
        self.step_t0 = 0.0
        self.far_seen = 0
        self.caution_until = -1.0
        self.moving = False         # the last command sent while driving had speed > 0
        self.braking = False
        self._near_seen: tuple[float, float] | None = None       # (t, dist cm) of the last near object while driving
        self._road_fresh = True                                   # last_road is from this stop's way in
        self._stop_est: float | None = None                       # how far the object is when standing (estimate)
        self.v_meas: float | None = None                           # cm/s at self.v_speed, from the approach
        self.back_scale, self.rev_moving, self._byp_t, self._plan_dist = 1.0, 0.0, 0.0, 0.0   # backing up: measured
        self.cam_moving: bool | None = None    # the camera sees the car move (None = not known)
        self._started = self._settled = False
        self.v_speed = 0.0
        self.approach: deque[tuple[float, float, float]] = deque()  # (t, dist cm, speed sent) while driving
        self.last_road = None                # (t, left, right): the track's edges last seen beside the object
        self.looks: deque[tuple] = deque()   # (t, dist, left, right, road left, road right) while LOOK
        self.history: deque[tuple[float, float, float]] = deque()   # (t, wheel, speed) sent while driving
        self._planner: threading.Thread | None = None
        self.driven_cm = 0.0                 # cm driven forward since the last reset: the space known free behind
        self.free_behind_cm = 0.0            # ... as it was when the car stopped for the object
        self.block_reason = ""               # why it does not go round (shown in the app)
        self.obstacle_cm: float | None = None   # the object's distance from the front bumper (cm), None = none
        self.obstacle_est = False               # ... estimated (its base is under the picture)
        self._t_last: float | None = None
        self.lat_pred = 0.3                  # the picture's delay the heading is predicted over (the drive's model)
        self.psi_meas: float | None = None   # going round: the heading measured from the room since the start (rad,
        self.est = (0.0, 0.0)                # + = right) and the car's place by it (x, y cm, dead reckoning)
        self.heading_ends = 0                # steps ended by the heading (not by the time): for the tests / log
        self._turn: float | None = None
        self._turn_t: float | None = None

    def set_latency(self, latency_s: float | None) -> None:
        """The drive's delay model (s): the stop and the heading are predicted over it."""
        if latency_s:
            self.lat_pred = float(latency_s)

    def _enter(self, state: str, t: float) -> None:
        self.state, self.t0 = state, t

    # ---------------------------------------------------------------- speeds
    def _v(self, speed: float) -> float:
        """cm/s at a forward speed %: the measured one scaled (the car does not move below ~5 %)."""
        c = self.cfg
        if self.v_meas is not None and self.v_speed > 5.0:
            return max(6.0, self.v_meas * (speed - 5.0) / (self.v_speed - 5.0))
        return max(6.0, c.v_cm_s * (speed - 5.0) / (c.speed - 5.0))

    def _measure_speed(self) -> None:
        """The approach: distance against how far it should have gone by the speeds sent (each LATENCY_S late, as
        the camera shows the past), a least-squares slope -> cm/s per speed % above 5. Works across a slow-down on
        the way in (28-12: the caution speed came just before the stop, the old one-speed fit then had no frames,
        and a car faster than assumed swung out further than planned)."""
        pts = list(self.approach)
        if len(pts) < 5:
            return
        lat = self.cfg.latency_s
        sent = [(p[0], p[2]) for p in pts]

        def speed_at(tt: float) -> float:                      # the speed sent at time tt (the last one before it)
            v = sent[0][1]
            for ts, sv in sent:
                if ts > tt:
                    break
                v = sv
            return v

        use = [p for p in pts if 6.0 < p[1] < 30.0]
        if len(use) < 5 or use[-1][0] - use[0][0] < 0.25:
            return
        u, acc, tp = [], 0.0, use[0][0]                       # "speed-seconds" above 5 % since the first frame used
        for p in use:
            n = max(1, int((p[0] - tp) / 0.02))
            for k in range(n):
                acc += max(0.0, speed_at(tp + (k + 0.5) * (p[0] - tp) / n - lat) - 5.0) * (p[0] - tp) / n
            tp = p[0]
            u.append(acc)
        d = np.array([p[1] for p in use])
        u = np.array(u)
        if u[-1] - u[0] < 1.0:
            return
        k = -float(np.polyfit(u, d, 1)[0])                    # cm per (speed % above 5) second
        sp = pts[-1][2]
        if 6.0 <= k * (sp - 5.0) <= 40.0:
            self.v_meas, self.v_speed = k * (sp - 5.0), sp

    # ---------------------------------------------------------------- every frame
    def update(self, t: float, wheel: float, speed: float, obstacles, front_blocked: bool = False,
               moving: bool | None = None, turn: float | None = None) -> tuple[float, float]:
        """obstacles: this frame's BoardObstacle list (nearest first); moving: the camera sees the car move
        (None = not known: steps are timed from when they are sent); turn: the car's turn since the last frame,
        measured from the room (rad, + = LEFT, mobilcar.room_map.RoomHeading; None = not measured). Returns the
        (wheel, speed) to send."""
        c = self.cfg
        self._turn = turn
        self.cam_moving = moving
        frame_dt = 0.0 if self._t_last is None else max(0.0, min(0.2, t - self._t_last))
        self._t_last = t
        cam_front = c.front_cm - c.cam_x_cm                     # the camera is this far behind the bumper
        if obstacles:
            self.obstacle_cm, self.obstacle_est = max(0.0, obstacles[0].dist_cm - cam_front), False
        elif self.state == "DRIVE" and self._near_seen is not None and self.moving:
            d = self._near_seen[1] - self._v(min(speed, c.caution_speed)) * (t - self._near_seen[0])
            self.obstacle_cm, self.obstacle_est = max(0.0, d - cam_front), True
        elif self.state in ("STOP", "LOOK", "HOLD", "BLOCKED", "PLAN") and (front_blocked or self._stop_est):
            est = self._stop_est if self._stop_est is not None else c.view_min_cm
            self.obstacle_cm, self.obstacle_est = max(0.0, est - cam_front), True
        else:
            self.obstacle_cm, self.obstacle_est = None, False
        near = next((o for o in obstacles if o.near), None)
        self.seen = self.seen + 1 if near is not None else 0
        self._near_hist.append(near is not None)
        if near is not None and self.state in ("DRIVE", "STOP", "LOOK"):
            rl, rr = getattr(near, "road_left_cm", -99.0), getattr(near, "road_right_cm", 99.0)
            if rl > -90 or rr < 90:                 # the track's edges beside it, kept for when it is under the bumper
                self.last_road = (t, rl, rr)
        self.clear = self.clear + 1 if (not obstacles and not front_blocked) else 0   # nothing in the path
        self.far_seen = self.far_seen + 1 if obstacles else 0
        if self.far_seen >= c.caution_frames:
            self.caution_until = t + c.caution_hold_s
        dt = t - self.t0

        if self.state == "DRIVE":
            if self.moving and self.history:
                self.driven_cm = min(c.rear_max_cm + c.rear_margin_cm,
                                     self.driven_cm + self._v(self.history[-1][2]) * frame_dt)
            if near is not None and sum(self._near_hist) >= c.confirm:
                self._near_seen = (t, near.dist_cm)
            if self._near_seen is not None and t - self._near_seen[0] > c.approach_hold_s:
                self._near_seen = None
            close = False
            if self._near_seen is not None:
                self._measure_speed()                     # the speed from the way in, every frame (not assumed)
                v = self._v(min(speed, c.caution_speed)) if self.moving else 0.0
                v_stop = v * (1.0 if self.v_meas is not None else c.v_unknown_factor)
                d_now = self._near_seen[1] - v * (t - self._near_seen[0])     # carried on under the picture
                cam_front = c.front_cm - c.cam_x_cm
                lead = max(c.stop_lead_s, self.lat_pred + 0.1)      # a slower camera: brake earlier
                close = (not self.moving or front_blocked or
                         d_now - v_stop * lead - c.stop_coast_cm <= cam_front + c.stop_gap_cm)
                if close:
                    self._stop_est = max(cam_front + 0.3, d_now - v_stop * lead - c.stop_coast_cm)
            if close:
                self._near_seen = None
                self._road_fresh = True
                self.free_behind_cm = self.driven_cm
                self.tries += 1
                self.braking = self.moving and c.brake_s > 0
                self._measure_speed()
                self._enter("STOP", t)
                dt = 0.0
            else:
                self.reason = ""
                if self._near_seen is not None and speed > c.caution_speed:
                    speed = c.caution_speed
                    self.reason = "object ahead: coming up to it"
                if t < self.caution_until and speed > c.caution_speed:
                    speed = c.caution_speed
                    self.reason = "object ahead: slow"
                self.moving = speed > 0.0
                if obstacles and speed > 0.0:
                    self.approach.append((t, obstacles[0].dist_cm, speed))
                while self.approach and t - self.approach[0][0] > 2.0:
                    self.approach.popleft()
                if speed > 0.0:
                    self.history.append((t, wheel, speed))
                    while self.history and t - self.history[0][0] > c.history_s:
                        self.history.popleft()
                return wheel, speed

        if self.state == "STOP":
            self.reason = "obstacle ahead: stopping"
            if dt >= c.stop_s:
                self.looks.clear()
                self._enter("LOOK", t)
                return 50.0, 0.0
            if self.braking and dt < c.brake_s:
                return 50.0, -c.back_speed                  # brake
            return 50.0, 0.0

        if self.state == "LOOK":
            self.reason = "obstacle ahead: looking"
            if near is not None:
                self.looks.append((t, near.dist_cm, near.left_cm, near.right_cm,
                                   getattr(near, "road_left_cm", -99.0), getattr(near, "road_right_cm", 99.0), True))
            elif front_blocked:                                 # right at the bumper: its base is below the picture
                self.looks.append((t, 5.0, -c.obj_min_w_cm / 2, c.obj_min_w_cm / 2, -99.0, 99.0, False))
            if dt < c.look_s:
                return 50.0, 0.0
            if self.clear >= c.clear_frames:
                return self._drive_on(t, wheel, speed)
            if not c.go_around:
                self.block_reason = "going round is switched off (go.py ... --no-go-around)"
                self._enter("HOLD", t)
                return 50.0, 0.0
            if self.tries > c.max_tries:
                self.block_reason = f"tried {c.max_tries} times, no safe way round"
                self._enter("BLOCKED", t)
                return 50.0, 0.0
            self._start_planning(t, obstacles)
            self._enter("PLAN", t)
            return 50.0, 0.0

        if self.state == "PLAN":                                # the plan is made in a thread: the loop goes on
            self.reason = "obstacle ahead: planning the way round"
            if self._planner is not None and self._planner.is_alive():
                return 50.0, 0.0
            self._planner = None
            if self.plan is None:
                if not self.block_reason:
                    self.block_reason = "the object could not be measured"
                self._enter("BLOCKED", t)
                return 50.0, 0.0
            self.step_i, self.step_t0 = 0, t
            self.psi_meas, self.est, self._est_t = None, (0.0, 0.0), t
            self.back_scale, self.rev_moving, self._byp_t = 1.0, 0.0, t   # measured while backing up (below)
            self._started = self._settled = False               # this step's motion seen (new direction)
            self._enter("BYPASS", t)

        if self.state in ("HOLD", "BLOCKED"):
            self.reason = ("obstacle ahead: stopped, waiting" if self.state == "HOLD" else
                           "road blocked: waiting") + (f" ({self.block_reason})" if self.block_reason else "")
            if self.clear >= c.clear_frames:
                return self._drive_on(t, wheel, speed)
            if self.state == "BLOCKED" and c.go_around and dt >= c.retry_s and self.tries < c.max_tries:
                self.tries += 1                                 # no way round yet: look again, plan again
                self.looks.clear()
                self._road_fresh = False                        # what it sees now counts (below, _plan_inputs)
                self._enter("LOOK", t)
                self.reason = "road blocked: looking again"
            return 50.0, 0.0

        if self.state == "BYPASS":
            return self._bypass(t, near, front_blocked, wheel, speed, obstacles)
        return wheel, speed

    def pause(self, dt: float) -> None:
        """The city stopped the car half way round (red light, pedestrian): the current step waits."""
        if self.state == "BYPASS":
            self.step_t0 += dt

    def _drive_on(self, t: float, wheel: float, speed: float) -> tuple[float, float]:
        self.tries = 0
        self.block_reason = ""
        self.history.clear()
        self.approach.clear()
        self._near_seen = None
        self.last_road = None
        self.moving = False
        self.plan = None
        self._enter("DRIVE", t)
        self.reason = ""
        return wheel, min(speed, self.cfg.caution_speed)

    def _start_planning(self, t: float, obstacles) -> None:
        self.plan = None
        self.block_reason = ""
        args = self._plan_inputs(t, obstacles)
        self._plan_dist = args[0] if args is not None else 0.0
        if args is None:
            self._planner = None
            return

        def work():
            self.plan = self._make_plan(*args)
        self._planner = threading.Thread(target=work, daemon=True, name="bypass-plan")
        self._planner.start()

    def wait_plan(self) -> None:
        """Tests and offline replays: wait for the planning thread."""
        if self._planner is not None:
            self._planner.join()

    def _plan_inputs(self, t: float, obstacles):
        c = self.cfg
        recent = [q for q in self.looks if t - q[0] <= 0.5] or list(self.looks)
        if not recent:
            return None
        dist = float(np.median([q[1] for q in recent]))
        if dist <= c.view_min_cm + 0.5 and self._stop_est is not None:
            dist = min(dist, self._stop_est)      # its base is under the picture: as far as the stop left it
        left = float(np.median([q[2] for q in recent]))
        right = float(np.median([q[3] for q in recent]))
        # the track's edges: the middle of the recent frames (28-12 21:26: one frame with a false edge 3.4 cm
        # beside the car, the nearest of all, took every way round away and it waited a minute; the planner keeps
        # its own room for the error, line_gap_cm / swing_err)
        road = (float(np.median([q[4] for q in recent])), float(np.median([q[5] for q in recent])))
        if self.last_road is not None:
            lr, rr = self.last_road[1], self.last_road[2]
            if self._road_fresh and t - self.last_road[0] <= 4.0:      # seen on the way in / while stopping
                road = (max(road[0], lr), min(road[1], rr))
            elif not any(len(q) > 6 and q[6] for q in recent):
                # looking again (BLOCKED): what it sees now counts, but a side it cannot see keeps the edge seen
                # before (30-12: stopped 2 cm from it, the object hides the lines; with the edges forgotten it
                # planned a way round over the solid line)
                road = (road[0] if road[0] > -90 else lr, road[1] if road[1] < 90 else rr)
        o = next((o for o in obstacles if o.near), None)
        # the side with more room; the left (overtaking) unless the right has clearly more
        room_l, room_r = (o.free_left, o.free_right) if o is not None else (0.5, 0.5)
        mid = (left + right) / 2
        first = 1 if (room_r > room_l + 0.1 or mid < -1.0) else -1
        back = max(0.0, self.free_behind_cm - c.rear_margin_cm)
        return dist, left, right, first, road, back

    def _make_plan(self, dist: float, left: float, right: float, first: int,
                   road: tuple[float, float] | None = None, max_back: float = float("inf")) -> Plan | None:
        c = self.cfg
        plans = [p for p in (plan_bypass(dist, left, right, side, c, road, max_back) for side in (-1, 1))
                 if p is not None]
        if not plans:
            self.block_reason = self._why_not(dist, left, right, road, max_back)
            return None
        # the cheaper side; the overtaking side (left) or the one with more room wins when close (10 %)
        return min(plans, key=lambda p: p.cost * (0.9 if p.side == first else 1.0))

    def _why_not(self, dist: float, left: float, right: float, road, max_back: float) -> str:
        """Why there is no way round (the planner tried both sides): the exact reason, for the app."""
        c = self.cfg
        if max_back < float("inf"):
            loose = [p for p in (plan_bypass(dist, left, right, s, c, road) for s in (-1, 1)) if p is not None]
            if loose:
                need = min(p.back_cm for p in loose)
                return (f"needs {need:.0f} cm of reverse, only {max_back:.0f} cm behind known free "
                        f"(the stretch it just drove)")
        if road is not None:
            room_l = left - road[0] if road[0] > -90 else None
            room_r = road[1] - right if road[1] < 90 else None
            car = 2 * c.half_w_cm + 2 * c.margin_cm
            txt = ", ".join(f"{n} {v:.0f} cm" for n, v in (("left", room_l), ("right", room_r)) if v is not None)
            return (f"no room inside the road: free beside it {txt or 'unknown'}, the car needs about {car:.0f} cm "
                    f"+ its swing")
        return "no way round found (the object is too wide)"

    def _next_step(self, t, near, front_blocked, wheel, speed, obstacles, fwd, st):
        c = self.cfg
        p = self.plan
        self.driven_cm = (min(c.rear_max_cm + c.rear_margin_cm, self.driven_cm + st.cm) if fwd
                          else max(0.0, self.driven_cm - st.cm))
        self.step_i += 1
        self.step_t0 = t
        self._started = self._settled = False
        if self.step_i >= len(p.steps):
            return self._drive_on(t, wheel, speed)
        nxt = p.steps[self.step_i]
        if nxt.what == "back in" and self.psi_meas is not None and c.heading_feedback:
            self._replan_back_in(p)
        return self._bypass(t, near, front_blocked, wheel, speed, obstacles)

    def _replan_back_in(self, p: Plan) -> None:
        """The way back in again from where the car is (its measured heading and place): two arcs to y = 0,
        heading 0. Only the arcs' lengths change, never the side; a place on the wrong side keeps the plan."""
        c = self.cfg
        i = self.step_i
        if i + 1 >= len(p.steps) or p.steps[i + 1].what != "level":
            return
        y, psi = self.est[1], self.psi_meas
        side = p.side
        r_in = c.r_left_cm if side > 0 else c.r_right_cm
        r_out = c.r_right_cm if side > 0 else c.r_left_cm
        # y after first undoing the heading left over (an arc on the lock that brings psi to 0)
        shift = side * y
        if shift <= 0.5 or abs(psi) > 0.6:
            return
        ang = math.acos(max(-1.0, 1.0 - shift / (r_in + r_out)))
        back_in, level = p.steps[i], p.steps[i + 1]
        # heading targets: from psi now, turn back by ang + psi on the inner lock, then level to 0
        back_in.psi_end = -side * ang
        back_in.cm = max(0.5, abs(back_in.psi_end - psi) * r_in)
        level.psi_end = 0.0
        level.cm = ang * r_out

    def _measure_back(self, t: float, obstacles, moving: bool) -> None:
        """Backing up with the object in front: the camera shows how far the car really went back (the object's
        distance grows). That against how far it should have gone = the true speed / the one assumed; the rest of
        the plan is timed with it (29-12: a car 20 % slower than assumed backed up too little and passed the
        object's corner at 0 cm, a faster one swung out over the line; the sim's 36 cases)."""
        c = self.cfg
        step_dt = max(0.0, min(0.2, t - self._byp_t))
        self._byp_t = t
        if moving:
            self.rev_moving += step_dt
        seen = [o.dist_cm for o in (obstacles or ()) if o.dist_cm > 0]
        m = self.rev_moving - c.latency_s                       # the camera shows the past
        if not seen or m < 0.3:
            return
        should = self._v(c.speed) * c.v_back_ratio * m
        moved = min(seen) - self._plan_dist
        if should >= 1.5:
            self.back_scale = float(np.clip(moved / should, 0.6, 1.6))

    def _bypass(self, t: float, near, front_blocked: bool, wheel: float, speed: float,
                obstacles=()) -> tuple[float, float]:
        c = self.cfg
        p = self.plan
        # the measured turn counts on every frame, also while a step waits for the car to start or stand (the
        # picture is late: the turn of the last motion still comes in then)
        if self._turn is not None and self._turn_t != t:
            self.psi_meas = (self.psi_meas or 0.0) - self._turn
            self._turn_t = t
        st = p.steps[self.step_i]
        fwd = st.direction > 0
        first_back = all(s.direction < 0 for s in p.steps[:self.step_i + 1])   # still in the first backing up
        # the speed measured on the way in is good for forward; without it, backing up tells it too
        scale = self.back_scale if (not fwd or self.v_meas is None) else 1.0
        v = (self._v(c.speed) if fwd else self._v(c.speed) * c.v_back_ratio) * scale
        dt = t - self.step_t0
        tap = 0.0
        if not fwd and (self.step_i == 0 or p.steps[self.step_i - 1].direction > 0) and c.esc_tap_s > 0:
            tap = 2 * c.esc_tap_s                                # "tap back, neutral" before the first reverse
        new_dir = self.step_i == 0 or p.steps[self.step_i - 1].direction != st.direction
        if new_dir and fwd and self.step_i > 0 and not self._settled and self.cam_moving is not None:
            # from backing up to forward: first stand still (as the camera sees it), so that the forward motion's
            # start can be seen too (the speed controller starts forward ~0.2 s late: the arc out came out short)
            if self.cam_moving and dt < c.move_wait_s / 3:
                self.reason = f"going round: {st.what}, stopping first ({p.text()})"
                return 50.0, 0.0
            self._settled = True
            self.step_t0, dt = t, 0.0
        if new_dir and not self._started and dt >= tap:
            # the speed controller starts late (backing up ~1 s, forward ~0.2 s): keep sending, count from the
            # first motion seen
            if self.cam_moving is None:
                self._started = True
            elif self.cam_moving or dt - tap >= c.move_wait_s:
                self._started = True
                if self.cam_moving:                             # it began move_lag_s ago (not before the tap)
                    self.step_t0 = t - tap - min(c.move_lag_s, dt - tap)
                    dt = t - self.step_t0
            if not self._started:
                self.reason = f"going round: {st.what}, waiting for the car to move ({p.text()})"
                if first_back:
                    self._byp_t = t
                return 50.0 + 50.0 * st.steer, (c.speed if fwd else -c.back_speed)
        if first_back:
            self._measure_back(t, obstacles, dt >= tap)
        else:
            self._byp_t = t
        self.reason = f"going round: {st.what} ({p.text()})"
        # the heading from the room (+ = right here), and the car's place by it, while the step drives
        frame_dt = max(0.0, min(0.2, t - self._est_t))
        self._est_t = t
        r_st = c.r_right_cm if st.steer > 0 else c.r_left_cm
        k_st = st.steer / r_st
        if self._turn is None and self.psi_meas is not None and self._turn_t != t:   # no picture: the model
            self.psi_meas += st.direction * k_st * v * frame_dt if dt >= tap else 0.0
            self._turn_t = t
        if self.psi_meas is not None and dt >= tap:
            psi_now = self.psi_meas + st.direction * k_st * v * min(self.lat_pred + c.heading_lead_extra_s, dt - tap)
            ds = st.direction * v * frame_dt
            self.est = (self.est[0] + ds * math.cos(psi_now), self.est[1] + ds * math.sin(psi_now))
        else:
            psi_now = None
        turning = c.heading_feedback and abs(st.steer) > 0.5 and st.psi_end is not None
        if turning and psi_now is not None and dt >= tap + c.heading_min_frac * st.cm / v:
            start = p.steps[self.step_i - 1].psi_end if self.step_i > 0 else 0.0
            way = math.copysign(1.0, st.psi_end - (start or 0.0)) if abs(st.psi_end - (start or 0.0)) > 1e-3 else 0.0
            if way and (psi_now - st.psi_end) * way >= 0.0:     # the heading has reached the plan's
                self.heading_ends += 1
                return self._next_step(t, near, front_blocked, wheel, speed, obstacles, fwd, st)
        late = st.what in ("past it", "back in", "level") and dt > c.latency_s
        # 30-12: on the way out too (the car slower than it thinks swings out less): the object straight ahead at
        # the bumper (or under the picture) = it is not out far enough: stop, look again, plan again
        early = st.what in ("out", "straighten") and dt > c.latency_s
        at_bumper = front_blocked or (near is not None and near.dist_cm <= c.front_cm - c.cam_x_cm + c.margin_cm + 2.5)
        if fwd and ((late and near is not None and near.dist_cm <= c.safety_cm) or (early and at_bumper)):
            self.braking = True                                   # something in front again: stop and look
            self.free_behind_cm = self.driven_cm
            self._enter("STOP", t)
            self.tries += 1
            return 50.0, -c.back_speed
        by_heading = turning and self.psi_meas is not None
        if dt >= tap + st.cm / v * (c.heading_max_frac if by_heading else 1.0):
            return self._next_step(t, near, front_blocked, wheel, speed, obstacles, fwd, st)
        if dt < c.esc_tap_s and tap:
            return 50.0, -c.back_speed
        if tap and dt < tap:
            return 50.0, 0.0
        w = 50.0 + 50.0 * st.steer
        return w, (c.speed if fwd else -c.back_speed)
