"""Simple drive (2026-12-21, go.py race --simple): steer by the lane the camera sees, gently, never a blind lock.

Why: on the friend's board (runs 2026-12-21 21:47 - 22:19) ASG4's detector + filter + edge tracker rejected the
lane 25-40 % of the time while the whole board was in view, and every rejection became a full-lock HOLD of up to
2 s: the car left the lane in mid-bend. The curve lane (curve_lane.py) still had a centre path in ~95 % of those
frames. The friend's car (video 21.41.53, lap 9.4 s) steers smoothly, slows ~30 % in a bend (36-42 cm/s on
straights, 25-30 cm/s in bends) and speeds up out of it.

Per frame:
1. target = the point on the curve lane's centre path (metres, X right, Z ahead of the rear axle) `look_m`
   (+ `look_per_speed` x speed) from the rear axle, seen from the pose the car will have when the command lands
   (`latency`: the delay model's replay of the commands in flight); pure pursuit: curvature 2X / (X^2 + Z^2), wheel angle
   atan(wheelbase x curvature), as a share of the lock angle on that side -> Wheel 0-100 (x `gain`).
2. which cue: the dashes or both edges first; else ASG4's own wheel when ASG4 is tracking; else one edge;
   else (nothing) the last wheel, eased toward straight, for at most `blind_s`, then ASG4's wheel.
3. the wheel is smoothed (`smooth`: share of the new value per frame).
4. speed: `v_straight` with the wheel near 50, down to `v_bend` at full lock; it drops at once and rises at
   most `accel_per_s` per second (out of the bend, like the friend's car). ASG4's speed 0 (lost) is kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np


@dataclass(frozen=True)
class SimpleConfig:
    enabled: bool = False
    look_m: float = 0.10          # m from the rear axle to the target point on the path
    look_per_speed: float = 0.0   # extra m per speed % (a farther target when faster)
    gain: float = 1.0
    wheelbase_m: float = 0.044
    lock_right_deg: float = 19.5
    lock_left_deg: float = 16.8
    smooth: float = 0.6           # share of the new wheel per frame (1 = no smoothing)
    use_one_edge: bool = True
    blind_s: float = 0.6
    blind_ease: float = 0.85      # per frame, toward straight, while blind
    v_straight: float = 24.0
    v_bend: float = 18.0
    accel_per_s: float = 12.0     # speed % per second, up only
    latency: bool = True          # target seen from the predicted pose
    k_center: float = 0.0         # Wheel % per lane width of offset from the lane centre at near_m (0 = off)
    near_m: float = 0.06          # m ahead of the rear axle
    lane_w_m: float = 0.05        # centre line to edge line
    # assist (2026-12-22, run 18:08 6.0-6.4 s): keep ASG4's wheel and speed; only while the curve lane cues a
    # sharp turn (cr.turn) from the dashes or both edges, turn INTO it at least as much as pure pursuit on that
    # path asks. (There the turn clamp held ASG4's left-leaning 40 at 45 = straight for this car, then one frame
    # of 0, for ~0.35 s at the corner entry; full right came too late and the car left at the outside.)
    assist: bool = False
    assist_src: str = "center,edges"   # cues the assist trusts (comma list; "one_edge" may be added)
    # corner (2026-12-22, same run): the board's corners are tighter than the car's lock radius (~13 cm), so the
    # car must be at full lock BEFORE it reaches the corner. On the curve lane's centre path, seen from the
    # predicted pose: the corner = the first point whose heading is >= corner_start_deg toward one side, provided
    # the path turns >= corner_deg that way. When that point is within corner_r (m), full lock toward it, kept
    # until the path within release_m is within release_deg of the car's heading (aligned on the new line) or
    # corner_max_s. Seen on 2 frames in a row before it fires.
    corner: bool = False
    corner_deg: float = 55.0
    corner_start_deg: float = 25.0
    corner_r: float = 0.14
    corner_src: str = "center,edges,one_edge"
    release_m: float = 0.10
    release_deg: float = 20.0
    corner_min_s: float = 0.25
    corner_max_s: float = 1.6
    corner_v: float = 0.0           # speed % while locked (0 = keep ASG4's)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SimpleConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"unknown asg.simple keys: {sorted(bad)}")
        def conv(k, v):
            if k in ("enabled", "use_one_edge", "latency", "assist", "corner"):
                return bool(v)
            return str(v) if k in ("assist_src", "corner_src") else float(v)
        return replace(cls(), **{k: conv(k, v) for k, v in d.items()})


def _point_at(path: np.ndarray, s: float) -> np.ndarray | None:
    if len(path) < 2:
        return None
    seg = np.hypot(*np.diff(path, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 1e-6:
        return None
    if s >= cum[-1]:
        return path[-1]
    i = int(np.searchsorted(cum, s) - 1)
    i = max(0, min(i, len(seg) - 1))
    a = (s - cum[i]) / max(seg[i], 1e-9)
    return path[i] + a * (path[i + 1] - path[i])


class SimpleDrive:
    def __init__(self, cfg: SimpleConfig):
        self.c = cfg
        self.reset()

    def reset(self) -> None:
        self.wheel = 50.0
        self.speed = 0.0
        self.t_prev: float | None = None
        self.t_seen: float | None = None
        self.cue = ""
        self.c_side = 0                 # corner lock in force: +1 right / -1 left
        self.c_t0 = 0.0
        self.c_seen = 0                 # side seen on the previous frame (2 in a row to fire)

    @staticmethod
    def _local(centre: np.ndarray, pose: tuple | None) -> np.ndarray:
        P = np.asarray(centre, float)
        if pose is not None:
            dx, dz, dth = pose
            X, Z = P[:, 0] - dx, P[:, 1] - dz
            co, si = math.cos(dth), math.sin(dth)
            P = np.column_stack([co * X - si * Z, si * X + co * Z])
        return P

    def corner_ahead(self, P: np.ndarray) -> tuple[int, float] | None:
        """(side, distance m) of the corner on the path P (X right, Z ahead, from near), or None."""
        c = self.c
        if len(P) < 3:
            return None
        d = np.diff(P, axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        k = seg > 1e-3
        if k.sum() < 2:
            return None
        P0, d = P[:-1][k], d[k]
        head = np.degrees(np.arctan2(d[:, 0], d[:, 1]))        # + = right of the car's heading
        for side in (1, -1):
            h = side * head
            if h.max() >= c.corner_deg:
                i = int(np.argmax(h >= c.corner_start_deg))
                return side, float(np.hypot(*P0[i]))
        return None

    def corner_step(self, t: float, cr, wheel: float, speed: float, pose: tuple | None) -> tuple[float, float]:
        c = self.c
        src = getattr(cr, "source", "none") if cr is not None else "none"
        centre = getattr(cr, "centre", None) if cr is not None else None
        P = self._local(centre, pose) if centre is not None and len(centre) >= 3 and src in c.corner_src.split(",") else None
        hit = self.corner_ahead(P) if P is not None else None
        if self.c_side:
            done = t - self.c_t0 >= c.corner_max_s
            if not done and P is not None and t - self.c_t0 >= c.corner_min_s:
                near = P[np.hypot(P[:, 0], P[:, 1]) <= c.release_m]
                if len(near) >= 2:
                    dd = near[-1] - near[0]
                    aligned = self.c_side * math.degrees(math.atan2(dd[0], dd[1])) < c.release_deg
                    more = hit is not None and hit[0] == self.c_side and hit[1] <= c.corner_r
                    done = aligned and not more
            if done:
                self.c_side = 0
            else:
                self.cue = "corner"
                return (100.0 if self.c_side > 0 else 0.0), (c.corner_v if c.corner_v > 0.0 and speed > 0.0 else speed)
        side = hit[0] if hit is not None and hit[1] <= c.corner_r else 0
        fire = side != 0 and side == self.c_seen
        self.c_seen = side
        if fire and speed > 0.0:
            self.c_side, self.c_t0, self.cue = side, t, "corner"
            return (100.0 if side > 0 else 0.0), (c.corner_v if c.corner_v > 0.0 else speed)
        return wheel, speed

    def pursuit(self, centre: np.ndarray, speed: float, pose: tuple | None = None) -> float | None:
        """Wheel for the path point `look_m` (+ look_per_speed x speed) from the rear axle, seen from the pose
        the car will have when this command lands (`pose` = (dx right, dz forward, dth right) in m / rad, the
        delay model's replay of the commands still in flight)."""
        c = self.c
        P = np.asarray(centre, float)
        if pose is not None:
            dx, dz, dth = pose
            X, Z = P[:, 0] - dx, P[:, 1] - dz
            co, si = math.cos(dth), math.sin(dth)
            P = np.column_stack([co * X - si * Z, si * X + co * Z])
        L = c.look_m + c.look_per_speed * speed
        d = np.hypot(P[:, 0], P[:, 1])
        ahead = np.nonzero((d >= L) & (P[:, 1] > 0.0))[0]
        if len(ahead) == 0:
            p = P[-1]
        else:
            i = int(ahead[0])
            if i == 0:
                p = P[0]
            else:
                a = (L - d[i - 1]) / max(d[i] - d[i - 1], 1e-9)
                p = P[i - 1] + float(np.clip(a, 0.0, 1.0)) * (P[i] - P[i - 1])
        X, Z = float(p[0]), float(p[1])
        d2 = X * X + Z * Z
        if d2 < 1e-6 or Z <= 0.0:
            return None
        delta = math.degrees(math.atan(c.wheelbase_m * 2.0 * X / d2)) * c.gain
        lock = c.lock_right_deg if delta > 0 else c.lock_left_deg
        wheel = 50.0 + 50.0 * float(np.clip(delta / lock, -1.0, 1.0))
        if c.k_center > 0.0 and len(P) >= 2:
            # "always in the middle": the car's offset from the lane centre just ahead pulls it back at once
            o = np.argsort(P[:, 1])
            Zs, Xs = P[o, 1], P[o, 0]
            if Zs[0] <= c.near_m + 0.03:
                x_near = float(np.interp(c.near_m, Zs, Xs))
                wheel += c.k_center * x_near / max(c.lane_w_m, 1e-3)
        return float(np.clip(wheel, 0.0, 100.0))

    def step(self, t: float, cr, asg_wheel: float, asg_speed: float, asg_tracked: bool,
             pose: tuple | None = None) -> tuple[float, float]:
        c = self.c
        dt = 0.04 if self.t_prev is None else max(1e-3, min(0.2, t - self.t_prev))
        self.t_prev = t
        target = None
        src = getattr(cr, "source", "none") if cr is not None else "none"
        centre = getattr(cr, "centre", None) if cr is not None else None
        ok_path = centre is not None and len(centre) >= 2
        if c.corner:
            self.cue = ""
            return self.corner_step(t, cr, asg_wheel, asg_speed, pose)
        if c.assist:
            self.cue = ""
            turn = int(getattr(cr, "turn", 0) or 0) if cr is not None else 0
            if turn and asg_tracked and asg_speed > 0.0 and ok_path and src in c.assist_src.split(","):
                p = self.pursuit(centre, asg_speed, pose)
                if p is not None and (p - asg_wheel) * turn > 0.0:
                    self.cue = "in"
                    return float(p), asg_speed
            return asg_wheel, asg_speed
        if ok_path and src in ("center", "edges"):
            target, self.cue = self.pursuit(centre, self.speed, pose), src
        if target is None and asg_tracked:
            target, self.cue = asg_wheel, "asg"
        if target is None and ok_path and src == "one_edge" and c.use_one_edge:
            target, self.cue = self.pursuit(centre, self.speed, pose), "one_edge"
        if target is not None:
            self.t_seen = t
            self.wheel += c.smooth * (target - self.wheel)
        elif self.t_seen is not None and t - self.t_seen <= c.blind_s:
            self.cue = "blind"
            self.wheel = 50.0 + c.blind_ease * (self.wheel - 50.0)
        else:
            self.cue = "asg-hold"
            self.wheel += c.smooth * (asg_wheel - self.wheel)
        self.wheel = float(np.clip(self.wheel, 0.0, 100.0))

        if asg_speed <= 0.0:
            self.speed = 0.0
            return self.wheel, 0.0
        a = abs(self.wheel - 50.0) / 50.0
        want = c.v_straight + (c.v_bend - c.v_straight) * a
        if self.speed <= 0.0 or want < self.speed:
            self.speed = want
        else:
            self.speed = min(want, self.speed + c.accel_per_s * dt)
        return self.wheel, float(self.speed)
