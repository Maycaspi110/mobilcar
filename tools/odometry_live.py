"""Live Odometry in the city app's map card: the lap the car learned, and where the car is on it.

One map: Haim's RoomMap with the improved visual odometry (mobilcar.odometry_vo "arc": one fisheye camera, ground
band 15-30 cm, camera only, reverse kept, no travel while standing, each step an arc about the rear axle).
It learns the lap on the first lap and closes it only at a VISUAL return (whole-image SIFT match to a keyframe of
that lap), then localizes the car against the lap's visual landmarks (~every 35 cm). No board scaling, no forced
closure. The RAW odometry (the same frame-by-frame motion, never corrected) is kept apart: speed, turn rate and
the frame's turn come from it (no jumps), and it is saved to odometry_raw.csv in the run folder to measure drift.
The frames come from the camera reader (every frame: run 15:09, only the 47 % the drive processed gave +21..34 deg
a lap, every frame +7.5 deg).

It runs in a PROCESS of its own at low priority (2026-12-30, after the 14:46 run): as a thread it shared Python's
lock with the drive loop and the drive's step went from ~49 to ~63 ms (p95 69 -> 128 ms), the lane enhancer
2-4x slower. The drive hands over the frame (shared memory) and goes on; if the odometry is busy the frame is
skipped for it (counted). The process also draws the map, so the drive process only forwards a JPEG.
Display only: nothing here sends a command to the car.

backend="thread" keeps the in-process version (research and tests); variant="haim" runs Haim's original channels
(research only, not shown in the app).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import queue
import threading
import time
from collections import deque
from types import SimpleNamespace

from pathlib import Path

import cv2
import numpy as np

VARIANTS = ("arc", "improved", "haim")
WHEELBASE_M = 0.044                 # May's measurement (config/odometry/car.json)
PATH_BGR = (255, 198, 100)          # #64c6ff, the app's map line
MODES = ("city", "odometry")
SLOTS = 6                           # shared-memory frame ring: up to 4 frames (160 ms) wait while SIFT runs
AUTOSAVE_S = 10.0
AUTOSAVE_DIR = Path(__file__).resolve().parents[1] / "outputs" / "odometry" / "live_last"


def make_drive(cfg, variant: str = "arc", loop: bool = True):
    """One RoomMapDrive run synchronously (the caller gives it its thread / process). loop: lap learning + visual
    localization (False: pure dead reckoning, research). cfg: a config path or an asg pipeline."""
    from mobilcar.room_map import RoomMapDrive

    pipe = cfg
    if isinstance(cfg, str) or hasattr(cfg, "__fspath__"):
        from mobilcar.asg_engine import make_pipeline
        from mobilcar.config import load_config
        pipe = make_pipeline(load_config(cfg))
    drive = RoomMapDrive.for_live(pipe, accelerate=False)
    drive.close()                                             # stop its own worker: observe() is called by ours
    learner = drive.learner
    learner.board_cm = None                                   # no scaling to the board's size
    if not loop:
        learner._check_learning_closure = lambda *a, **k: None    # no lap closure
    else:
        learner.fix_filter = True           # landmark fixes fused by uncertainty (run 12:49: 2 m drift p90 11.6 -> 8.7 %)
    if variant in ("improved", "arc"):
        from mobilcar import odometry_vo
        odometry_vo.install(learner, variant)
    elif variant != "haim":
        raise ValueError(f"variant must be one of {VARIANTS}")
    return drive


def core_split():
    """(drive CPUs, odometry CPUs), or None. Run 17:16 (2026-12-30): with the odometry beside it the drive's step
    went 34 -> 44 ms on a replay, and even one busy core costs it 16 %: on this laptop's hybrid CPU (Ryzen AI 9
    HX 370) logical CPUs 0-7 are the 4 fast cores, 8-23 the slower ones (a fixed loop: 25-28 against 32-45 ms).
    So the odometry runs on the slow cores only and the drive on the fast ones. Elsewhere: the halves."""
    import os
    n = os.cpu_count() or 1
    if n < 8:
        return None
    try:
        import platform
        name = platform.processor() + " " + os.environ.get("PROCESSOR_IDENTIFIER", "")
    except Exception:
        name = ""
    fast = 8 if (n == 24 and ("HX 370" in name or "AuthenticAMD" in name and "Family 26" in name)) else n // 2
    return list(range(fast)), list(range(fast, n))


def pin_drive() -> None:
    """The drive process (and its threads) on the fast cores, away from the odometry process."""
    split = core_split()
    if split is None:
        return
    try:
        import psutil
        psutil.Process().cpu_affinity(split[0])
    except Exception as exc:
        print(f"pin_drive: {exc!r}")


def lane_cue(res):
    """The few things RoomMap reads from the lane result (sent to the odometry process instead of `res`)."""
    cmd = getattr(res, "command", None)
    pts = getattr(res, "lane_points", None)
    return SimpleNamespace(
        lane_points=None if pts is None else np.asarray(pts, np.float32),
        confidence=float(getattr(res, "confidence", 0.0)),
        command=None if cmd is None else SimpleNamespace(state=getattr(cmd, "state", ""),
                                                         e_near=float(getattr(cmd, "e_near", 0.0))),
    )


class OdometryCore:
    """The map and its readings, one frame at a time (no thread of its own)."""

    WINDOW_S = 0.5            # speed and turn rate: over the last half second (raw odometry)
    CONF_FRAMES = 13          # confidence: the last half second of frames
    EASE_S = 0.5              # a visual fix moves the drawn car over half a second (the map's pose moves at once)

    def __init__(self, factory, home_auto: bool = False):
        self._factory = factory
        self.home_auto = home_auto          # replays: Return Home asked again after each arrival (shadow)
        self.log: list[tuple] = []          # (t, raw x, y, yaw, raw dist, map x, y, yaw, phase, fixes)
        self.reset()

    def reset(self) -> None:
        self.drive = self._factory()
        self._hist: deque = deque()
        self._head = deque(maxlen=self.CONF_FRAMES)
        self._fwd = deque(maxlen=self.CONF_FRAMES)
        self.raw = (0.0, 0.0, 0.0)
        self.raw_dist = 0.0
        self._fixes = 0
        self._ease = np.zeros(3)            # drawn pose - map pose, fading out after a fix
        self._was_learning = True
        self._t = None
        self.trail = [(0.0, 0.0)]           # the first lap as it is learned (map frame)
        self.laps: list[dict] = []          # one row per lap driven on the learned map (raw odometry measures)
        self.vlaps: list[dict] = []         # one row per lap between VISUAL returns to the start view
        self.vis_rejected = 0               # returns refused: too soon or too short to be a lap
        self._vis_ref = None
        self._vis_last = None
        self._vis_peak = None
        self._vis_n = 0
        self._stand_turn = 0.0              # |turn| measured while the drive commands a stop
        self._stop_since = None
        self._hand = False                  # this lap: the car turned while stopped (lifted / carried by hand)
        self._lap_i = None                  # the car's index on the learned lap (the last frame)
        self._lap_start = None              # (t, raw x, y, yaw, raw dist) at the last start crossing
        from mobilcar.map_follow import MapShadow
        self.shadow = MapShadow()
        self.shadow_cmd = None
        from mobilcar.home import HomeTracker
        self.home = HomeTracker(auto_return=self.home_auto)    # Return to Home, shadow mode (2027-01-01)
        self.back = [False]
        self.reading = self._blank()

    @staticmethod
    def _blank() -> dict:
        return {"t": 0.0, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "heading_deg": 0.0, "dtheta_deg": 0.0,
                "dist_cm": 0.0, "speed_cm_s": None, "rate_deg_s": None, "steer_deg": None, "radius_cm": None,
                "motion": "unknown", "conf": 0.0, "conf_heading": 0.0, "conf_speed": 0.0, "frames": 0,
                "dropped": 0, "phase": "learning", "lap_cm": None, "fixes": 0, "laps": 0.0,
                "raw_gap_cm": None, "raw_gap_deg": None, "lap_count": 0,
                "shadow_mode": None, "shadow_wheel": None, "shadow_speed": None, "shadow_reason": "",
                "drive_wheel": None, "drive_speed": None, "map_conf": 0.0, "laps_table": [],
                "lap_rotation_deg": None, "hand_moved": False, "lap_err_mean_deg": None, "lap_err_max_deg": None,
                "laps_counted": 0}

    def lap(self):
        m = self.drive.learner
        if m.centerline is None:
            return None
        lp = m.lap_path if m.lap_path is not None and len(m.lap_path) else m.centerline
        return np.asarray(lp, float)

    def step(self, cue, frame, t, wheel, speed) -> None:
        d = self.drive
        m = d.learner
        try:
            line, tier = d.measure(cue)
        except Exception:
            line, tier = None, 3
        head0, fwd0 = m.motion_frames, m.forward.ok
        m.last_step = None
        before = m.pose.copy()
        d.observe(frame, t, line, tier)
        d.issued(t, wheel, speed)
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        self._head.append(float(m.motion_frames > head0))
        self._fwd.append(float(m.forward.ok > fwd0))
        x_step, turn = m.last_step if m.last_step is not None else (0.0, 0.0)
        a, b, h = self.raw                  # the raw odometry: the same step, never corrected
        lat = x_step * math.tan(turn / 2) if 1e-9 < abs(turn) < 1.5 else 0.0
        self.raw = (a + math.cos(h) * x_step - math.sin(h) * lat, b + math.sin(h) * x_step + math.cos(h) * lat,
                    h + turn)
        self.raw_dist += max(x_step, 0.0)
        if float(speed) <= 0.0:             # stopped by command, yet the camera turns: the car is moved by hand
            if self._stop_since is None:
                self._stop_since = t
            if t - self._stop_since > self.COAST_S:     # past the coast-down (in the recordings it ends within 0.5 s)
                self._stand_turn += abs(turn)
                if self._stand_turn > self.HAND_TURN:
                    self._hand = True
        else:
            self._stop_since = None
            self._stand_turn = 0.0
        # a visual fix: the map's pose jumped; the drawn car eases over EASE_S
        closed = m.centerline is not None and self._was_learning
        self._was_learning = m.centerline is None
        if m.landmark_fixes > self._fixes or closed:
            self._fixes = m.landmark_fixes
            jump = m.pose - rotation_step(before, x_step, lat, turn)
            jump[2] = math.atan2(math.sin(jump[2]), math.cos(jump[2]))
            self._ease -= jump
        self._ease *= math.exp(-dt / self.EASE_S) if dt > 0 else 1.0
        shown = m.pose + self._ease
        rx, ry, ryaw = self.raw
        hist = self._hist
        hist.append((t, rx, ry, ryaw))
        while len(hist) > 2 and t - hist[0][0] > self.WINDOW_S:
            hist.popleft()
        t0, x0, y0, yaw0 = hist[0]
        span = t - t0
        conf_h = float(np.mean(self._head))
        conf_v = float(np.mean(self._fwd))
        v = rate = steer = radius = None
        motion = "unknown"
        if span > 0.15:
            mid = 0.5 * (ryaw + yaw0)
            along = (rx - x0) * math.cos(mid) + (ry - y0) * math.sin(mid)        # + forward, - reverse
            if conf_v >= 0.5:
                v = along / span
            if conf_h >= 0.5:
                rate = (ryaw - yaw0) / span
            if v is not None:               # stopped: hardly moving AND hardly turning
                still = abs(v) < 0.01 and (rate is None or abs(rate) < math.radians(3))
                motion = "stop" if still else ("reverse" if v < -0.01 else "forward")
            if v is not None and rate is not None and abs(v) >= 0.05:
                # the bicycle model: tan(steer) = wheelbase * turn rate / speed (+ = right). An estimate.
                steer = -math.degrees(math.atan(WHEELBASE_M * rate / v))
                if abs(rate) >= math.radians(5):
                    radius = abs(v / rate)
        phase = "localized" if m.centerline is not None else "learning"
        if phase == "learning":
            px, py = self.trail[-1]
            if math.hypot(m.pose[0] - px, m.pose[1] - py) >= 0.004:
                self.trail.append((float(m.pose[0]), float(m.pose[1])))
                self.back.append(v is not None and v < -0.01)
        lap_m = float(getattr(m, "lap_distance", 0.0) or 0.0) if phase == "localized" else None
        gap = gap_deg = None
        if phase == "localized":            # how far the raw odometry has drifted from the localized map
            gap = math.hypot(rx - m.pose[0], ry - m.pose[1]) * 100
            gap_deg = math.degrees(math.atan2(math.sin(ryaw - m.pose[2]), math.cos(ryaw - m.pose[2])))
        self._count_lap(t)
        try:
            self._visual_lap(frame, t)
        except Exception as exc:
            print(f"visual lap: {exc!r}")
        lane_ok = bool(cue is not None and cue.command is not None and cue.command.state == "TRACKING"
                       and cue.confidence >= 0.42)
        try:
            sc = self.shadow.step(m, t, None if v is None else v, lane_ok, float(speed))
        except Exception as exc:            # the shadow must never stop the map
            sc = None
            print(f"shadow: {exc!r}")
        self.shadow_cmd = sc
        hd = (math.degrees(shown[2]) + 180.0) % 360.0 - 180.0
        self.reading = {"t": t, "x": float(shown[0]), "y": float(shown[1]), "yaw_deg": math.degrees(ryaw),
                        "heading_deg": hd, "dtheta_deg": math.degrees(turn), "dist_cm": self.raw_dist * 100,
                        "speed_cm_s": None if v is None else v * 100,
                        "rate_deg_s": None if rate is None else math.degrees(rate),
                        "steer_deg": None if steer is None else float(np.clip(steer, -40, 40)),
                        "radius_cm": None if radius is None else min(radius * 100, 999.0), "motion": motion,
                        "conf": 0.5 * (conf_h + conf_v), "conf_heading": conf_h, "conf_speed": conf_v,
                        "frames": int(m.motion_frames + m.missed_motion), "dropped": 0, "phase": phase,
                        "lap_cm": None if not lap_m else lap_m * 100, "fixes": int(m.landmark_fixes),
                        "laps": float(m.distance / lap_m) if lap_m else 0.0,
                        "raw_gap_cm": gap, "raw_gap_deg": gap_deg, "lap_count": len(self.vlaps),
                        "shadow_mode": None if sc is None else sc.mode,
                        "shadow_wheel": None if sc is None else sc.wheel,
                        "shadow_speed": None if sc is None else sc.speed,
                        "shadow_reason": "" if sc is None else sc.reason,
                        "drive_wheel": float(wheel), "drive_speed": float(speed),
                        "map_conf": 0.0 if sc is None else sc.map_conf,
                        "laps_table": [dict(x) for x in self.vlaps[-12:]],
                        "lap_rotation_deg": None if self._vis_last is None else math.degrees(ryaw - self._vis_last[1]),
                        "hand_moved": self._hand, **self.lap_stats()}
        try:                                # Return to Home (shadow): reads the map, never changes it
            self.home.step(t, frame, m, self.lap(), self.raw, self.raw_dist, v, lane_ok, float(speed),
                           sc is not None and sc.mode == "map", getattr(m, "_detect_sift", None)
                           or (lambda f, _t: m.start_view._detect(f) if hasattr(m, "start_view") else None))
            self.reading["home"] = self.home.status()
        except Exception as exc:            # RTH must never stop the odometry
            print(f"home: {exc!r}")
        self.log.append((round(t, 4), rx, ry, ryaw, self.raw_dist, float(m.pose[0]), float(m.pose[1]),
                         float(m.pose[2]), phase, int(m.landmark_fixes), float(wheel), float(speed),
                         "" if sc is None else sc.mode, "" if sc is None or sc.wheel is None else round(sc.wheel, 1),
                         "" if sc is None or sc.speed is None else round(sc.speed, 1)))

    VIS_MIN_INLIERS = 40                    # a return to the start view (StartView.MIN_INLIERS)
    VIS_WINDOW = 0.18                       # look for it within this share of the lap around the start
    VIS_MAX_TURN = math.radians(20)         # the return view must face the way the start view does
    COAST_S = 0.5                           # after a stop command the car still rolls (and turns) this long
    HAND_TURN = math.radians(20)            # turned more than this while standing: lifted or carried by hand

    def _visual_lap(self, frame, t: float) -> None:
        """A lap ends at the VISUAL return to the start view (SIFT + RANSAC, as tools/odometry_laps.py): the inlier
        peak near the start. The true turn of the lap is 360 deg x laps + the change of the view's own rotation
        against the reference (measured in the image), so the angle error is measured without any lap-end error.
        The reference is the camera frame at the first start crossing on the learned map."""
        m = self.drive.learner
        lap = self.lap()
        if lap is None or self._lap_i is None:
            return
        n = len(lap)
        frac = self._lap_i / n
        near = frac < self.VIS_WINDOW or frac > 1.0 - self.VIS_WINDOW
        sv = m.start_view
        rx, ry, ryaw = self.raw
        # the frame's SIFT, shared with the map's own matching (31-12: one SIFT a frame, the same features)
        feats_of = getattr(m, "_detect_sift", None) or (lambda f, _t: sv._detect(f))
        if self._vis_ref is None:
            if self._lap_start is not None and frac < 0.05:  # just crossed the start: this view is the reference
                feats = feats_of(frame, t)
                if feats is not None:
                    self._vis_ref = feats
                    self._hand = False      # what happened before the first lap is not in any lap
                    self._vis_last = (t, ryaw, self.raw_dist, rx, ry, 0.0)
            return
        peak = self._vis_peak
        if not near:
            if peak is not None:
                self._close_visual_lap(peak)
            self._vis_peak = None
            return
        self._vis_n += 1
        if self._vis_n % 2:                       # every second frame (SIFT is the costly part)
            return
        match = sv.match_features(feats_of(frame, t), self._vis_ref)
        inl, turn = (match if match is not None else (0, 0.0))
        if (inl >= self.VIS_MIN_INLIERS and abs(turn) <= self.VIS_MAX_TURN
                and (peak is None or inl > peak[0])):     # the same place AND the same direction as the start view
            self._vis_peak = (inl, t, ryaw, self.raw_dist, rx, ry, float(turn))
        elif peak is not None and inl < 0.6 * peak[0]:
            self._close_visual_lap(peak)
            self._vis_peak = None

    def lap_stats(self) -> dict:
        """Over the laps driven (not the ones the car was moved by hand in): mean |error|, max |error|."""
        e = [abs(x["err_deg"]) for x in self.vlaps if not x.get("note")]
        if not e:
            return {"lap_err_mean_deg": None, "lap_err_max_deg": None, "laps_counted": 0}
        return {"lap_err_mean_deg": float(np.mean(e)), "lap_err_max_deg": float(np.max(e)), "laps_counted": len(e)}

    def _close_visual_lap(self, peak) -> None:
        inl, t, ryaw, dist, rx, ry, turn = peak
        t0, yaw0, d0, x0, y0, turn0 = self._vis_last
        lap_m = getattr(self.drive.learner, "lap_distance", 0.0) or 0.0
        if t - t0 < 3.0 or dist - d0 < max(1.0, 0.6 * lap_m):   # the same pass of the start, not a lap
            self.vis_rejected += 1
            return
        raw_turn = math.degrees(ryaw - yaw0)
        laps = max(1, round(abs(raw_turn) / 360.0))
        true = math.copysign(360.0 * laps, raw_turn) + math.degrees(turn - turn0)
        err = raw_turn - true
        row = {"lap": len(self.vlaps) + 1, "time_s": t - t0, "length_cm": (dist - d0) * 100, "turn_deg": raw_turn,
               "true_deg": true, "err_deg": err, "err_pct": 100.0 * err / abs(true) if true else 0.0,
               "closure_cm": math.hypot(rx - x0, ry - y0) * 100, "inliers": int(inl), "t_end": t,
               "note": "moved by hand" if self._hand else ""}
        self._hand = False
        self.vlaps.append(row)
        self._vis_last = (t, ryaw, dist, rx, ry, turn)

    def _count_lap(self, t: float) -> None:
        """A lap ends when the localized car passes the learned lap's start. Its row is measured on the RAW
        odometry (never corrected): length, total turn, the turn's error against 360 deg, and how far the raw
        position is from where the lap started (on a closed lap it would be 0)."""
        m = self.drive.learner
        lap = self.lap()
        if lap is None or len(lap) < 10:
            return
        n = len(lap)
        i = int(np.argmin(np.linalg.norm(lap - m.pose[:2], axis=1)))
        rx, ry, ryaw = self.raw
        now = (t, rx, ry, ryaw, self.raw_dist)
        prev, self._lap_i = self._lap_i, i
        if prev is None:
            return
        if prev > 0.75 * n and i < 0.25 * n:                 # passed the start, forward
            if self._lap_start is not None:
                t0, x0, y0, yaw0, d0 = self._lap_start
                turn = math.degrees(ryaw - yaw0)
                full = 360.0 * (1 if turn >= 0 else -1) * max(1, round(abs(turn) / 360.0))
                self.laps.append({"lap": len(self.laps) + 1, "time_s": t - t0, "length_cm": (self.raw_dist - d0) * 100,
                                  "turn_deg": turn, "err_360_deg": turn - full,
                                  "closure_cm": math.hypot(rx - x0, ry - y0) * 100, "t_end": t})
            self._lap_start = now

    def view(self):
        """(path, reverse mask, closed): the learned lap once there is one, else the first lap as it is learned."""
        lap = self.lap()
        if lap is not None and len(lap) > 2:
            return lap, np.zeros(len(lap), bool), True
        return np.asarray(self.trail, float), np.asarray(self.back, bool), False

    def save(self, folder) -> None:
        import csv
        from pathlib import Path
        Path(folder).mkdir(parents=True, exist_ok=True)
        path = Path(folder) / "odometry_raw.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "raw_x_m", "raw_y_m", "raw_yaw_rad", "raw_dist_m", "map_x_m", "map_y_m", "map_yaw_rad",
                        "phase", "landmark_fixes", "drive_wheel", "drive_speed", "shadow_mode", "shadow_wheel",
                        "shadow_speed"])
            w.writerows(self.log)
        with (Path(folder) / "odometry_laps.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lap", "time_s", "length_cm", "turn_deg", "true_deg", "err_deg", "err_pct",
                                              "closure_cm", "inliers", "t_end", "note"])
            w.writeheader()
            w.writerows(self.vlaps)
        with (Path(folder) / "odometry_laps_by_map_index.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lap", "time_s", "length_cm", "turn_deg", "err_360_deg", "closure_cm",
                                              "t_end"])
            w.writeheader()
            w.writerows(self.laps)
        try:
            self.home.save(folder)          # home_passes.csv, home_returns.csv, home_reloc.csv, home_summary.json
        except Exception as exc:
            print(f"home save: {exc!r}")

    def home_command(self, cmd: str) -> str:
        """The app's Set Home / Return Home / Cancel (shadow mode: shown, never sent to the car)."""
        return self.home.command(cmd)


def rotation_step(pose, x, lat, turn):
    """The pose after one raw step from `pose` (what the map would be at without a visual fix)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.r_[pose[0] + c * x - s * lat, pose[1] + s * x + c * lat, pose[2] + turn]


# ---------------------------------------------------------------------------------------------------- drawing
class MapPainter:
    """The odometry map, in the app's look: dark grid, one blue path, a white start dot, the car with an arrow."""

    W, H = 640, 480

    def __init__(self):
        self._bounds = None

    def reset(self) -> None:
        self._bounds = None

    def _to_px(self, pts: np.ndarray) -> np.ndarray:
        (cx, cy), s = self._center, self._scale
        return np.c_[self.W / 2 - (pts[:, 1] - cy) * s, self.H / 2 - (pts[:, 0] - cx) * s]

    def _fit(self, path: np.ndarray) -> None:
        lo, hi = path.min(0) - 0.15, path.max(0) + 0.15
        if self._bounds is not None:                          # grow only: the picture does not jump
            lo, hi = np.minimum(lo, self._bounds[0]), np.maximum(hi, self._bounds[1])
        span = np.maximum(hi - lo, 0.6)
        mid = 0.5 * (lo + hi)
        self._bounds = (mid - span / 2, mid + span / 2)
        self._center = mid
        self._scale = min((self.H - 40) / span[0], (self.W - 40) / span[1])

    def draw(self, reading: dict, path, back, closed: bool = False) -> np.ndarray:
        path = np.asarray(path, float).reshape(-1, 2)
        back = np.asarray(back, bool)
        img = np.empty((self.H, self.W, 3), np.uint8)
        img[:] = (28, 15, 7)                                  # #070f1c
        self._fit(path)
        s = self._scale
        step = 0.1 if s * 0.1 >= 14 else 0.5                  # grid: 10 cm, or 50 cm when zoomed out
        lo, hi = self._bounds
        grid = (71, 51, 32)                                   # #203347
        for gx in np.arange(math.floor(lo[0] / step) * step, hi[0] + step, step):
            yy = int(self._to_px(np.array([[gx, 0.0]]))[0, 1])
            cv2.line(img, (0, yy), (self.W, yy), grid, 1)
        for gy in np.arange(math.floor(lo[1] / step) * step, hi[1] + step, step):
            xx = int(self._to_px(np.array([[0.0, gy]]))[0, 0])
            cv2.line(img, (xx, 0), (xx, self.H), grid, 1)
        px = self._to_px(path).astype(np.int32)
        if len(px) > 1:
            cv2.polylines(img, [px], closed, PATH_BGR, 3, cv2.LINE_AA)
            if back.any():                                    # reverse: drawn in amber over it
                seg = np.flatnonzero(back[1:]) + 1
                cv2.polylines(img, [np.stack([px[i - 1], px[i]]) for i in seg], False, (36, 165, 245), 3, cv2.LINE_AA)
        start = tuple(int(v) for v in self._to_px(path[:1] if closed else np.zeros((1, 2)))[0])
        cv2.circle(img, start, 5, (255, 255, 255), -1, cv2.LINE_AA)
        home = (reading.get("home") or {}).get("home_xy")
        if home is not None:                                  # Return to Home: a fixed house where home is
            hx, hy = (int(v) for v in self._to_px(np.array([home], float))[0])
            house = np.array([[hx - 7, hy + 6], [hx - 7, hy - 2], [hx, hy - 9], [hx + 7, hy - 2], [hx + 7, hy + 6]], np.int32)
            cv2.fillPoly(img, [house], (80, 200, 250), cv2.LINE_AA)
            cv2.rectangle(img, (hx - 2, hy + 1), (hx + 2, hy + 6), (28, 15, 7), -1)
            hm = reading.get("home") or {}
            if hm.get("message") == "Home Detected":          # a verified return: a ring round the house
                cv2.circle(img, (hx, hy), 16, (94, 197, 34), 2, cv2.LINE_AA)
                cv2.putText(img, f"Home Detected ({hm.get('passes', 0)})", (hx + 20, hy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (94, 197, 34), 1, cv2.LINE_AA)
        if closed:
            label = f"Learned lap {reading.get('lap_cm') or 0:.0f} cm  -  localized by sight"
        else:
            label = "Learning the lap (first lap)"
        cv2.putText(img, label, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 240, 255), 1, cv2.LINE_AA)
        self._car(img, np.array([reading["x"], reading["y"]]), math.radians(reading["yaw_deg"]))
        bar = int(round(step * s))
        cv2.line(img, (self.W - 20 - bar, self.H - 16), (self.W - 20, self.H - 16), (230, 240, 255), 2)
        cv2.putText(img, f"{int(step * 100)} cm", (self.W - 20 - bar, self.H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (230, 240, 255), 1, cv2.LINE_AA)
        return img

    def _car(self, img, xy, yaw) -> None:
        """The car (6.8 x 3.2 cm, at least 20 px long) as a rounded body with a chevron ahead of it."""
        L = max(0.068, 20 / self._scale)
        W = L / 2
        c, s = math.cos(yaw), math.sin(yaw)
        f, l = np.array([c, s]), np.array([-s, c])
        body = np.array([xy - l * W / 2, xy + l * W / 2, xy + f * L + l * W / 2, xy + f * L - l * W / 2])
        cv2.fillPoly(img, [self._to_px(body).astype(np.int32)], PATH_BGR, cv2.LINE_AA)
        tip = xy + f * L * 1.55
        chev = np.array([xy + f * L * 1.15 + l * W / 2, tip, xy + f * L * 1.15 - l * W / 2])
        cv2.polylines(img, [self._to_px(chev).astype(np.int32)], False, PATH_BGR, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------------------------------- process
def _child(cfg, variant, shm_name, shape, jobs, ctrl, out, want_map):
    """The odometry process: low priority, few OpenCV threads, frames from shared memory (a ring of SLOTS: the
    queue holds at most SLOTS - 2 jobs, so the drive never writes a slot the process may still read)."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10)
        split = core_split()
        if split is not None:
            p.cpu_affinity(split[1])                # the slow cores only: the drive keeps the fast ones to itself
    except Exception:
        pass
    cv2.setNumThreads(2)
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray((SLOTS,) + tuple(shape), np.uint8, buffer=shm.buf)
    core = OdometryCore(lambda: make_drive(cfg, variant))
    painter = MapPainter()
    out.put(("ready", None))
    last_map = last_save = 0.0
    try:
        while True:
            try:
                job = jobs.get(timeout=0.2)
            except queue.Empty:
                job = "idle"
            while True:                                     # control messages first
                try:
                    c = ctrl.get_nowait()
                except queue.Empty:
                    break
                if c == "reset":
                    core.reset()
                    painter.reset()
                    out.put(("reading", dict(core.reading)))
                elif isinstance(c, tuple) and c[0] == "home":
                    try:
                        why = core.home_command(c[1])
                        core.reading["home"] = core.home.status()
                        core.reading["home"]["refused"] = why
                    except Exception as exc:
                        print(f"home command: {exc!r}")
                    out.put(("reading", dict(core.reading)))
                elif isinstance(c, tuple) and c[0] == "save":
                    try:
                        core.save(c[1])
                    except Exception as exc:
                        print(f"odometry save: {exc!r}")
                    out.put(("saved", c[1]))
            if job is None:
                return
            if job != "idle":
                slot, cue, t, wheel, speed = job
                frame = buf[slot].copy()
                try:
                    core.step(cue, frame, t, wheel, speed)
                except Exception as exc:                    # the odometry must never stop the drive
                    print(f"odometry: {exc!r}")
                out.put(("reading", dict(core.reading)))
            now = time.monotonic()
            if want_map.value and now - last_map >= 0.12:
                last_map = now
                try:                                        # a drawing error must not end the odometry
                    ok, jpg = cv2.imencode(".jpg", painter.draw(core.reading, *core.view()),
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        out.put(("map", jpg.tobytes()))
                except Exception as exc:
                    print(f"odometry map: {exc!r}")
            if now - last_save >= AUTOSAVE_S:               # run 15:56 lost its files: keep a copy as it goes
                last_save = now
                try:
                    AUTOSAVE_DIR.mkdir(parents=True, exist_ok=True)
                    core.save(AUTOSAVE_DIR)
                except Exception as exc:
                    print(f"odometry autosave: {exc!r}")
    except Exception as exc:
        print(f"odometry process stopped: {exc!r}")
        try:
            out.put(("error", repr(exc)))
        except Exception:
            pass
    finally:
        del buf
        shm.close()


class OdometryLive:
    """The Live Odometry, fed from the drive loop. backend "process" (the app) or "thread" (research, tests).
    factory: for backend "thread" only, a () -> drive replacing make_drive (tests)."""

    def __init__(self, cfg=None, variant: str = "arc", backend: str = "process", factory=None):
        self.variant = variant
        self.backend = backend
        self.dropped = 0
        self.ready = False
        self._reading = OdometryCore._blank()
        self._jpeg = None
        self._jpeg_seq = 0
        self._lock = threading.Lock()
        self._closed = False
        self._cfg = cfg
        self._factory = factory or (lambda: make_drive(cfg, variant))
        if backend == "thread":
            self._painter = MapPainter()
            self._core = None
            self._jobs: queue.Queue = queue.Queue(maxsize=2)
            self._reset_asked = False
            self._thread = threading.Thread(target=self._thread_run, name="odometry", daemon=True)
            self._thread.start()
        elif backend == "process":
            self._proc = None                                 # started with the first frame (its size)
        else:
            raise ValueError("backend must be process or thread")

    # driving thread --------------------------------------------------------------------------------
    def note(self, res, wheel: float, speed: float) -> None:
        """The drive's latest lane result and command, for the frames that come from the camera reader."""
        self._last = (lane_cue(res), float(wheel), float(speed))

    def submit_frame(self, frame, t: float) -> None:
        """Every camera frame (the reader thread), with the drive's latest lane cue and command."""
        cue, wheel, speed = getattr(self, "_last", None) or (lane_cue(None), 50.0, 0.0)
        self._submit(cue, frame, t, wheel, speed)

    def submit(self, res, frame, t: float, wheel: float, speed: float) -> None:
        self._submit(lane_cue(res), frame, t, wheel, speed)

    def _submit(self, cue, frame, t: float, wheel: float, speed: float) -> None:
        if self._closed:
            return
        if self.backend == "thread":
            try:
                self._jobs.put_nowait((cue, frame.copy(), t, wheel, speed))
            except queue.Full:
                self.dropped += 1
            return
        if self._proc is None:
            self._start(frame.shape)
        if not self.ready or frame.shape != self._shape:
            self.dropped += 1
            return
        if self._jobs.full():                                  # the process is still busy with the last one
            self.dropped += 1
            return
        self._slot = (self._slot + 1) % SLOTS                  # a slot the process is not reading
        self._buf[self._slot] = frame
        try:
            self._jobs.put_nowait((self._slot, cue, t, wheel, speed))
        except queue.Full:
            self.dropped += 1

    def want_map(self, on: bool) -> None:
        self._want_map = on
        if self.backend == "process" and self._proc is not None:
            self._want.value = 1 if on else 0

    def reset(self) -> None:
        if self.backend == "thread":
            self._reset_asked = True
        elif self._proc is not None:
            self._ctrl.put("reset")

    def home(self, cmd: str) -> None:
        """Set Home / Return Home / Cancel from the app (2027-01-01, shadow mode: nothing is sent to the car)."""
        if cmd not in ("set", "return", "cancel"):
            raise ValueError("home: set, return or cancel")
        if self.backend == "thread":
            self._home_asked = cmd
        elif self._proc is not None:
            self._ctrl.put(("home", cmd))

    def close(self, save_to=None) -> None:
        """Stop; save_to: a run folder for odometry_raw.csv (the raw odometry and the localized map, per frame)."""
        if self._closed:
            return
        self._closed = True
        if self.backend == "thread":
            try:
                self._jobs.put(None, timeout=1.0)
            except queue.Full:
                pass
            self._thread.join(timeout=5)
            if save_to is not None and self._core is not None:
                self._core.save(save_to)
            return
        if self._proc is None:
            return
        alive = self._proc.is_alive()
        try:
            if save_to is not None:
                self._ctrl.put(("save", str(save_to)))
            self._jobs.put(None, timeout=1.0)
        except Exception:
            pass
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.terminate()
        if save_to is not None and not (Path(save_to) / "odometry_raw.csv").exists():
            import shutil                                   # the process had stopped: its last autosave
            for f in ("odometry_raw.csv", "odometry_laps.csv", "odometry_laps_by_map_index.csv"):
                if (AUTOSAVE_DIR / f).exists():
                    shutil.copy2(AUTOSAVE_DIR / f, Path(save_to) / f)
            print(f"odometry: saved from the autosave (the process was {'running' if alive else 'stopped'})")
        self._shm.close()
        self._shm.unlink()

    def status(self) -> dict:
        with self._lock:
            r = dict(self._reading)
        r["dropped"] = self.dropped
        r["ready"] = self.ready
        r["alive"] = self.backend == "thread" or self._proc is None or self._proc.is_alive()
        r["error"] = getattr(self, "error", None)
        return r

    def map_jpeg(self):
        """(jpeg bytes, sequence) of the latest odometry map."""
        if self.backend == "thread":
            with self._lock:
                core = self._core
                if core is None:
                    return None, 0
                img = self._painter.draw(core.reading, *core.view())
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return (jpg.tobytes() if ok else None), time.monotonic_ns()
        with self._lock:
            return self._jpeg, self._jpeg_seq

    # process backend -------------------------------------------------------------------------------
    def _start(self, shape) -> None:
        from multiprocessing import shared_memory
        ctx = mp.get_context("spawn")
        self._shape = tuple(shape)
        self._shm = shared_memory.SharedMemory(create=True, size=SLOTS * int(np.prod(shape)))
        self._buf = np.ndarray((SLOTS,) + self._shape, np.uint8, buffer=self._shm.buf)
        self._slot = 0
        self._jobs = ctx.Queue(maxsize=SLOTS - 2)
        self._ctrl = ctx.Queue()
        self._out = ctx.Queue()
        self._want = ctx.Value("i", 1 if getattr(self, "_want_map", False) else 0)
        self._proc = ctx.Process(target=_child, name="odometry", daemon=True,
                                 args=(str(self._cfg), self.variant, self._shm.name, self._shape,
                                       self._jobs, self._ctrl, self._out, self._want))
        self._proc.start()
        threading.Thread(target=self._collect, name="odometry-in", daemon=True).start()

    def _collect(self) -> None:
        while not self._closed:
            try:
                kind, data = self._out.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            with self._lock:
                if kind == "ready":
                    self.ready = True
                elif kind == "error":
                    self.error = data
                elif kind == "reading":
                    self._reading = data
                elif kind == "map":
                    self._jpeg, self._jpeg_seq = data, self._jpeg_seq + 1

    # thread backend --------------------------------------------------------------------------------
    def _thread_run(self) -> None:
        with self._lock:
            self._core = OdometryCore(self._factory)
        self.ready = True
        while True:
            job = self._jobs.get()
            if job is None:
                return
            with self._lock:
                if self._reset_asked:
                    self._reset_asked = False
                    self._core.reset()
                    self._painter.reset()
                core = self._core
                if getattr(self, "_home_asked", None):
                    core.home_command(self._home_asked)
                    self._home_asked = None
                cue, frame, t, wheel, speed = job
                try:
                    core.step(cue, frame, t, wheel, speed)
                except Exception as exc:
                    print(f"odometry: {exc!r}")
                self._reading = dict(core.reading)


class OdometryMapView:
    """The app's map card: the city map (CityView) or the Live Odometry map, switched from the app."""

    def __init__(self, odometry: OdometryLive, city_view=None):
        self.odo = odometry
        self.city_view = city_view
        self.mode = "odometry" if city_view is None else "city"
        self.odo.want_map(self.mode == "odometry")
        self.loc = getattr(city_view, "loc", None)           # the app's Direction button (city map only)
        self._blank = None

    def set_mode(self, mode: str) -> None:
        if mode not in MODES or (mode == "city" and self.city_view is None):
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.odo.want_map(mode == "odometry")

    def reset(self) -> None:
        self.odo.reset()

    def click(self, x: float, y: float) -> None:
        if self.mode == "city" and self.city_view is not None:
            self.city_view.click(x, y)

    def render(self, now: float):
        """A BGR picture (the city) or JPEG bytes (the odometry map, drawn in the odometry's process)."""
        if self.mode == "city" and self.city_view is not None:
            return self.city_view.render(now)
        jpg, _ = self.odo.map_jpeg()
        if jpg is not None:
            return jpg
        if self._blank is None:
            self._blank = MapPainter().draw(OdometryCore._blank(), [(0.0, 0.0)], [False])
        return self._blank
