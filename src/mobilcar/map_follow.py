"""Driving by the learned lap: SHADOW MODE only (2026-12-30, odometry-vo). Nothing here reaches the car.

After the first lap the room map (RoomMap with lap learning + visual localization) holds the lap: positions, and
from them the heading, curvature and turn radius at every 2 cm. MapShadow computes, per frame, the steering and
speed the car WOULD get from that lap:
  steering  Pure Pursuit to a point `lookahead` ahead on the lap: curvature k = 2 sin(alpha) / Ld, alpha the
            angle to the point from the car's heading (rear axle). The curvature becomes a CH1 offset through the
            taped circles of the car (car_calibration/results/main/circle.json, radius per CH1 byte), and the
            offset becomes the wheel % through the real car's mapping (simulator/app/real/config/real_car.yaml).
  speed     the cruise speed, lowered ahead of a curve so that v^2 * k stays under the lateral acceleration the
            car drives today at the cruise speed in its tightest turns (taken from the lap, not tuned).
  mode      "map" when the map is trusted, "lines" when it is not but the lane is seen, "stop" otherwise.
Safety events (city rules, obstacles, emergency) are applied after any driving command and would override it;
in shadow mode the drive's own command is the one sent.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WHEELBASE_M = 0.044


def _circle_table():
    """[(CH1 offset from 0x80, curvature 1/m)], from the taped circles (rear-axle radius = diameter / 2)."""
    try:
        j = json.loads((ROOT / "car_calibration/results/main/circle.json").read_text())
        rows = [(int(b) - 128, 2.0 / (float(d) / 100.0)) for b, _rate, d in j["rows"] if d]
    except Exception:
        rows = [(-127, 8.7), (-96, 8.3), (-64, 6.1), (-40, 3.8), (24, 5.3), (48, 7.1), (64, 10.5), (96, 10.0)]
    left = sorted((-o, k) for o, k in rows if o < 0)       # (offset magnitude, curvature)
    right = sorted((o, k) for o, k in rows if o > 0)
    return left, right


class SteeringMap:
    """Curvature (1/m, + = left) -> wheel % (50 straight, > 50 right), through CH1 like the real car."""

    def __init__(self, right_max=61, left_max=64, right_sat=96, left_sat=127, knee=0.9):
        self.rmax, self.lmax, self.rsat, self.lsat, self.knee = right_max, left_max, right_sat, left_sat, knee
        left, right = _circle_table()
        self._side = {}
        for name, rows, sat in (("left", left, left_sat), ("right", right, right_sat)):
            offs = [0.0] + [o for o, _ in rows]
            ks = [0.0] + [k for _, k in rows]
            ks = np.maximum.accumulate(ks)                     # past saturation it turns no tighter
            self._side[name] = (np.array(offs, float), np.array(ks, float), sat)

    def max_curvature(self, side: str) -> float:
        return float(self._side[side][1][-1])

    def _offset_to_wheel(self, mag: float, side: str) -> float:
        mx, sat = (self.rmax, self.rsat) if side == "right" else (self.lmax, self.lsat)
        k = self.knee
        if mag <= k * mx:
            a = mag / mx
        elif sat > mx:
            a = k + (mag - k * mx) / (sat - k * mx) * (1.0 - k)
        else:
            a = min(1.0, mag / mx)
        a = min(1.0, a)
        return 50.0 + 50.0 * a if side == "right" else 50.0 - 50.0 * a

    def wheel(self, curvature: float) -> float:
        side = "left" if curvature > 0 else "right"
        offs, ks, _ = self._side[side]
        c = min(abs(curvature), float(ks[-1]))
        # the first offset that gives this curvature (the curve is flat past saturation)
        i = int(np.searchsorted(ks, c))
        if i <= 0:
            mag = 0.0
        elif i >= len(ks):
            mag = float(offs[-1])
        else:
            k0, k1 = ks[i - 1], ks[i]
            mag = float(offs[i - 1] + (offs[i] - offs[i - 1]) * ((c - k0) / (k1 - k0) if k1 > k0 else 1.0))
        return self._offset_to_wheel(mag, side)


def lap_geometry(lap: np.ndarray, step_m: float = 0.02):
    """Per lap sample: heading (rad), curvature (1/m, + = left), turn radius (m, inf on straights)."""
    p = np.asarray(lap, float)
    n = len(p)
    d1 = (np.roll(p, -2, 0) - np.roll(p, 2, 0)) / 2.0
    heading = np.arctan2(d1[:, 1], d1[:, 0])
    dh = np.angle(np.exp(1j * (np.roll(heading, -2) - np.roll(heading, 2))))
    ds = np.linalg.norm(np.roll(p, -2, 0) - np.roll(p, 2, 0), axis=1)
    curv = np.where(ds > 1e-6, dh / np.maximum(ds, 1e-6), 0.0)
    # smooth over ~10 cm (the lap's points are 2 cm apart and noisy)
    w = max(1, int(round(0.05 / step_m)))
    ker = np.ones(2 * w + 1) / (2 * w + 1)
    curv = np.convolve(np.r_[curv[-w:], curv, curv[:w]], ker, mode="valid")[:n]
    radius = np.where(np.abs(curv) > 0.5, 1.0 / np.maximum(np.abs(curv), 1e-9), np.inf)
    return heading, curv, radius


@dataclass
class ShadowCommand:
    t: float
    mode: str                 # map / lines / stop
    wheel: float | None       # what the map controller would send (None: not computed)
    speed: float | None
    curvature_ahead: float    # 1/m, the tightest curvature in the preview
    lookahead_m: float
    map_conf: float           # 0..1
    reason: str


class MapShadow:
    """Pure Pursuit on the learned lap + a speed plan from its curvature. Shadow mode: it only computes."""

    LOOKAHEAD_M = 0.12        # base lookahead (the camera sees the lane ~7-30 cm ahead)
    LOOKAHEAD_S = 0.30        # + the distance driven in this time
    PREVIEW_M = 0.35          # the speed plan looks this far ahead on the lap
    FIX_STALE_S = 2.0         # map trusted while a visual fix was accepted this recently ...
    MAX_OFF_LAP_M = 0.06      # ... and the car is this close to the lap ...
    MAX_HEADING_RAD = 0.45    # ... and heading within ~26 deg of the lap's

    def __init__(self, steering: SteeringMap | None = None):
        self.steer = steering or SteeringMap()
        self._lap_id = None
        self._geo = None
        self._fix_t = None
        self._fixes = 0

    def _lap(self, learner):
        lap = learner.lap_path if learner.lap_path is not None and len(learner.lap_path) else learner.centerline
        if lap is None or len(lap) < 10:
            return None
        if self._lap_id is not id(lap):
            self._lap_id = id(lap)
            self._lap_pts = np.asarray(lap, float)
            self._geo = lap_geometry(self._lap_pts)
            # the lateral acceleration the drive reaches today: cruise speed in the lap's tightest turns
            k = np.abs(self._geo[1])
            self._k_tight = float(np.percentile(k, 95)) if len(k) else 0.0
        return self._lap_pts

    def step(self, learner, t: float, v_m_s: float | None, lane_ok: bool, cruise_speed: float) -> ShadowCommand:
        lap = self._lap(learner)
        if learner.landmark_fixes > self._fixes:
            self._fixes = learner.landmark_fixes
            self._fix_t = t
        if lap is None:
            return self._fallback(t, lane_ok, 0.0, "no learned lap yet")
        pose = np.asarray(learner.pose, float)
        n = len(lap)
        d = np.linalg.norm(lap - pose[:2], axis=1)
        i = int(np.argmin(d))
        heading, curv, _radius = self._geo
        herr = abs(math.atan2(math.sin(heading[i] - pose[2]), math.cos(heading[i] - pose[2])))
        stale = self._fix_t is None or t - self._fix_t > self.FIX_STALE_S
        conf = float(np.clip(1.0 - d[i] / (2 * self.MAX_OFF_LAP_M), 0, 1) * np.clip(1.0 - herr / (2 * self.MAX_HEADING_RAD), 0, 1)
                     * (0.0 if stale else 1.0))
        if stale or d[i] > self.MAX_OFF_LAP_M or herr > self.MAX_HEADING_RAD:
            why = ("no visual fix for %.1f s" % (t - self._fix_t)) if stale and self._fix_t is not None else \
                  ("no visual fix yet" if stale else ("%.0f cm off the lap" % (d[i] * 100) if d[i] > self.MAX_OFF_LAP_M
                                                       else "heading %.0f deg off the lap" % math.degrees(herr)))
            return self._fallback(t, lane_ok, conf, why)
        v = max(0.0, v_m_s or 0.0)
        ld = self.LOOKAHEAD_M + self.LOOKAHEAD_S * v
        # the lap's direction of travel: the car drives towards increasing index if the lap's heading agrees
        seg = np.cumsum(np.linalg.norm(np.diff(lap[(i + np.arange(n)) % n], axis=0), axis=1))
        j = (i + int(np.searchsorted(seg, ld)) + 1) % n
        target = lap[j] - pose[:2]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        local = np.array([c * target[0] + s * target[1], -s * target[0] + c * target[1]])
        ld_real = float(np.hypot(*local))
        alpha = math.atan2(local[1], local[0])
        k_cmd = 2.0 * math.sin(alpha) / max(ld_real, 1e-3)
        wheel = self.steer.wheel(k_cmd)
        # speed: slow ahead of a curve tighter than the ones the car drives at cruise today
        jp = (i + int(np.searchsorted(seg, self.PREVIEW_M)) + 1) % n
        idx = (i + np.arange((jp - i) % n + 1)) % n
        k_ahead = float(np.max(np.abs(curv[idx]))) if len(idx) else 0.0
        speed = cruise_speed
        if self._k_tight > 0 and k_ahead > self._k_tight:
            speed = cruise_speed * math.sqrt(self._k_tight / k_ahead)
        return ShadowCommand(t, "map", float(wheel), float(speed), k_ahead, ld_real, conf, "following the learned lap")

    def _fallback(self, t, lane_ok, conf, why) -> ShadowCommand:
        if lane_ok:
            return ShadowCommand(t, "lines", None, None, 0.0, 0.0, conf, why + ": the lines drive")
        return ShadowCommand(t, "stop", None, 0.0, 0.0, 0.0, conf, why + " and no lane: stop")
