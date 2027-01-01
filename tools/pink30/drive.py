"""Pink Board Demo 30: Enhanced Detection (Pink-Board-to-White-Paper + Demo 9 Anchor + Map 19).

Completely self-contained under tools/pink30/ — zero edits to any existing demo, config,
or core detection/steering module.

How it works:
  - Uses config/universal_pink_anchor.json (Demo 9 steering + anchored guards) as the driving engine.
  - Replaces only the raw-to-detector image view with PinkBoardEnhancer (shadow-invariant pink->white
    paper normalization, black-floor contrast calibration, and non-board background suppression).
  - Keeps the raw pink frame for the human overlay and for Map 19 (display-only room map in its
    background thread, --board-cm 70 100), and adds a compact live "DET VIEW" preview inset.

Usage:
  Live driving:   .venv/bin/python tools/pink30/drive.py --drive --config config/universal_pink_anchor.json --board-cm 70 100
  Watch-only:     .venv/bin/python tools/pink30/drive.py --watch --config config/universal_pink_anchor.json --board-cm 70 100
  Offline check:  .venv/bin/python tools/pink30/drive.py --video outputs/run_20261214_165809 --out /tmp/d30
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, demo17, pipeline
from mobilcar.config import load_config
from mobilcar.obstacle_detector import BoardObstacleDetector
from mobilcar.room_map import RoomMapDrive

from tools.pink30.enhancer import EnhanceResult, PinkBoardEnhancer
from tools.pink30.any_board import AnyBoardEnhancer

PROFILE = ROOT / "config/universal_pink_anchor.json"


FLOOR_ON = 0.25      # floor guard: share of floor in the near half of the picture on the side the wheel is locked to
FLOOR_OFF = 0.10     # ...while the other side is (almost) all board
FLOOR_LOCK = 25.0    # wheel at most this far from full lock


def floor_left_right(det_frame: np.ndarray) -> tuple[float, float]:
    """Share of 'not the board' (the enhancer's NON_PAPER colour) in the near 45 % of the picture, left and right half."""
    band = det_frame[int(det_frame.shape[0] * 0.55):]
    off = np.abs(band.astype(np.int16) - np.array(PinkBoardEnhancer.NON_PAPER_BGR, dtype=np.int16)).sum(axis=2) < 25
    half = off.shape[1] // 2
    return float(off[:, :half].mean()), float(off[:, half:].mean())


class Demo30Pipeline(asg_engine.AsgPipeline):
    """Wraps a Demo 9 AsgPipeline with PinkBoardEnhancer on the detector input + Map 19 display."""

    def __init__(
        self,
        base_pipe: asg_engine.AsgPipeline,
        *,
        enhancer: PinkBoardEnhancer | None = None,
        board_cm: tuple[float, float] | None = (70.0, 100.0),
        threaded_map: bool = True,
        enable_map: bool = True,
        show_det_inset: bool = True,
        max_speed: float | None = None,
        start_max_speed: float | None = None,
        start_cap_s: float = 0.0,
        label: str | None = None,
        floor_guard: bool = False,
        city=None,
        city_app=None,
        obstacles: bool = False,
        go_around: bool = False,
        city_view=None,
        odometry=None,
    ):
        self._base_pipe = base_pipe
        # 2026-12-30 (odometry-vo): Live Odometry in the city app's map card (odometry = the config path).
        # Display only, in a low-priority process of its own (as threads it slowed the drive loop); no command
        # depends on it.
        self.odometry = None
        self._camera_feed = False
        if odometry:
            from tools.odometry_live import OdometryLive, OdometryMapView
            self.odometry = OdometryLive(str(odometry))
            if city_app is not None:
                city_app.show_odometry(OdometryMapView(self.odometry, city_view))
        # final project (--obstacles): any object on the road in front of the car -> stop, back up, go around
        self.obstacle_detector = self.avoider = None
        self.obstacle_list: list = []
        self._obs_size = (1, 1)
        self._room = None
        self.city_place = None          # the stop line / zebra ahead (cm), when the map knows where the car is
        self.city_script: list[tuple[float, str]] = []   # offline tests: (run time s, city command)
        self.replay_speed: float | None = None           # offline: the recorded speed (the map follows the video)
        self.city_trace: list[tuple] = []
        if obstacles:
            from mobilcar.avoid import AvoidConfig, ObstacleAvoider
            from mobilcar.obstacle_detector import BoardObstacleDetector
            self.obstacle_detector = BoardObstacleDetector()
            self.avoider = ObstacleAvoider(AvoidConfig(go_around=go_around))
        # final project (--city): the simulated city's rules (mobilcar.city.CityState) and its traffic-control app
        self.city = city
        self.city_app = city_app
        self.city_view = city_view          # tools.city_view.CityView: the map from above in the app
        self.city_reason = ""
        self._t_prev = None
        # 2026-12-27 (--floor-guard, go.py race --fix 13): while driving blind (HOLD) at a lock towards a side where
        # the floor beyond the board is seen and the other side is board, steer to the other lock instead
        self.floor_guard = bool(floor_guard)
        self.floor_lr = (0.0, 0.0)
        self.floor_flips = 0
        # Disable base white-balance view so our enhanced white-paper image is not double-processed
        self._base_pipe.cfg.asg.view = ""
        self._base_pipe.balance = None

        self.enhancer = enhancer or PinkBoardEnhancer()
        self.threaded_map = threaded_map
        self.enable_map = enable_map
        self.show_det_inset = show_det_inset
        self.max_speed = float(max_speed) if max_speed is not None and max_speed > 0.0 else None
        self.start_max_speed = float(start_max_speed) if start_max_speed is not None and start_max_speed > 0.0 else None
        self.start_cap_s = max(0.0, float(start_cap_s))
        self.label = label.strip() if label else None
        self._speed_t0: float | None = None

        self.mapped: RoomMapDrive | None = None
        if enable_map:
            self.mapped = RoomMapDrive.for_live(base_pipe, accelerate=False)
            self.mapped.learner.board_cm = board_cm
            if not threaded_map:
                self.mapped.close()

        self.rows: list[tuple] = []
        self.metric_rows: list[tuple] = []      # drive_metrics.csv: lane deviation, obstacle, driving state
        self.last = None

    def _active_speed_cap(self, t: float) -> float | None:
        """Return active upper speed cap (first-lap start cap takes precedence during start_cap_s)."""
        if self.start_max_speed is None and self.max_speed is None:
            return None
        if self._speed_t0 is None:
            self._speed_t0 = t
        cap = self.max_speed
        if self.start_max_speed is not None and self.start_cap_s > 0.0 and (t - self._speed_t0) <= self.start_cap_s:
            cap = self.start_max_speed if cap is None else min(cap, self.start_max_speed)
        return cap

    # Forward AsgPipeline methods/attributes expected by pipeline.run_live / FrameReader / Recorder
    def __getattr__(self, name):
        return getattr(self._base_pipe, name)

    def set_latency(self, latency_s: float) -> None:
        self._base_pipe.set_latency(latency_s)

    def latency_s(self) -> float | None:
        return self._base_pipe.latency_s()

    def crop(self, frame):
        return self._base_pipe.crop(frame)

    def step(self, frame, t: float, *, render: bool = True):
        cropped = frame if isinstance(frame, asg_engine.AsgCropped) else self._base_pipe.crop(
            frame.frame if hasattr(frame, "frame") else frame
        )
        orig_frame = cropped.frame

        # 1) Enhance raw pink frame -> crisp neutral white-paper frame for ASG4 + CurveLane
        enh: EnhanceResult = self.enhancer.process(orig_frame)

        # 2) Run full Demo 9 ASG4 + CurveLane + anchored guards on the enhanced detector frame
        res = self._base_pipe.step(enh.det_frame, t, render=False)
        # Restore original pink camera frame for overlay rendering & RoomMap
        res.frame = orig_frame

        # 2b) Optional upper speed cap (e.g. Demo 31 slow start / lower cruise speed)
        # Never touches speed == 0 (LOST stops) and never lowers turn/lock floor below ASG4's v_min.
        active_cap = self._active_speed_cap(t)
        if active_cap is not None and res.command.speed > 0.0 and res.command.speed > active_cap:
            res.command.speed = float(active_cap)
            self._base_pipe._set_history(t, speed=float(active_cap))

        # 2c) Floor guard (--floor-guard): never hold blind towards the floor (cf. a friend's car, OOP-Ex4 D54)
        if self.floor_guard:
            self.floor_lr = floor_left_right(enh.det_frame)
            w = float(res.command.wheel)
            if res.command.state == "HOLD" and res.command.speed > 0.0:
                fl, fr = self.floor_lr
                new = None
                if w <= FLOOR_LOCK and fl >= FLOOR_ON and fr <= FLOOR_OFF:
                    new = 100.0                                    # holding left into the floor: right
                elif w >= 100.0 - FLOOR_LOCK and fr >= FLOOR_ON and fl <= FLOOR_OFF:
                    new = 0.0                                      # holding right into the floor: left
                if new is not None:
                    res.command.wheel = new
                    self._base_pipe._set_history(t, wheel=new)     # the delay model replays what is sent
                    res.detection.source += "/floor"
                    self.floor_flips += 1

        # the car's turn since the last frame, from the room (+ = left): the city map follows it, and going round
        # ends its turning steps on it (31-12). Measured once a frame, only when something uses it.
        yaw = None
        av = self.avoider
        if self.city_view is not None or (av is not None and av.cfg.go_around and av.cfg.heading_feedback
                                          and av.state != "DRIVE"):
            if self._room is None:
                from mobilcar.room_map import RoomHeading
                self._room = RoomHeading(top=165)
            yaw = self._room.update(orig_frame)
        elif self._room is not None:
            self._room.gray = None            # frames skipped: the next measured turn starts afresh, no stale pair

        # 2e) Objects on the road (--obstacles): stop, back up (the last commands backwards), go around
        if self.avoider is not None:
            if self.avoider.state == "DRIVE":
                self.obstacle_detector.wheel = float(res.command.wheel)   # the strip bends where it steers
            self.obstacle_list = self.obstacle_detector.detect(orig_frame)
            self._obs_size = orig_frame.shape[:2]
            self.avoider.set_latency(self._base_pipe.latency_s())
            w0, v0 = float(res.command.wheel), float(res.command.speed)
            w, v = self.avoider.update(t, w0, v0, self.obstacle_list, self.obstacle_detector.front_blocked,
                                       self.obstacle_detector.moving, yaw)
            if (w, v) != (w0, v0):
                res.command.wheel, res.command.speed = float(w), float(v)
                self._base_pipe._set_history(t, wheel=float(w), speed=float(v))
                res.detection.source += "/obstacle"

        # 2d) The simulated city (--city): red light, pedestrian, slow zone, emergency stop; only ever slows down
        #     (after 2e: a red light or the emergency stop also stops backing up / going around)
        frame_dt = 0.0 if self._t_prev is None else max(0.0, min(0.2, t - self._t_prev))
        self._t_prev = t
        if self.city is not None:
            while self.city_script and t >= self.city_script[0][0]:       # --city-script (offline tests)
                self.city.command(self.city_script.pop(0)[1])
            w0, v0 = float(res.command.wheel), float(res.command.speed)
            note = self.avoider.reason if self.avoider is not None else ""
            self.city_place = self.city_view.places() if self.city_view is not None else None
            w, v, self.city_reason = self.city.apply(w0, v0, res.command.state, note, self.city_place)
            if w != w0 and (self.avoider is None or self.avoider.state == "DRIVE"):
                res.command.wheel = float(w)                          # an oncoming car: keep a little right
                self._base_pipe._set_history(t, wheel=float(w))
            if self.avoider is not None and self.avoider.state == "BYPASS" and v != v0:
                if v == 0.0:
                    self.avoider.pause(frame_dt)                      # stopped half way round: the plan waits
                else:
                    v = v0                                            # yellow / slow zone: keep the plan's speed
            if v != v0:
                res.command.speed = float(v)
                self._base_pipe._set_history(t, speed=float(v))     # the delay model replays what is sent
                res.detection.source += "/city"
            if self.replay_speed is not None:
                pl = self.city_place
                self.city_trace.append((round(t, 2), self.city.status()["light"], round(float(res.command.speed), 1),
                                        self.city_reason, None if pl is None else round(pl["stop_cm"]),
                                        None if pl is None else round(pl["cross_cm"])))

        if self.city_view is not None:
            sp = float(res.command.speed) if self.replay_speed is None else self.replay_speed
            v_cm = self.avoider._v(max(sp, 6.0)) if self.avoider is not None else 18.0 * max(0.0, sp - 5.0) / 10.0
            if sp <= 5.0 and sp >= 0.0:
                v_cm = 0.0
            av = self.avoider
            self.city_view.update(t, float(res.command.wheel), sp, v_cm, self.obstacle_list,
                                  av.state if av is not None else "DRIVE",
                                  (self.city_reason or (av.reason if av is not None else "")),
                                  av.plan if av is not None else None, yaw=yaw)

        # 2b) The display-only odometry. Live it gets EVERY camera frame from the reader (on_camera_frame);
        # here only the lane cue and the command. Offline (no reader) the processed frames are sent from here.
        if self.odometry is not None:
            sp = float(res.command.speed) if self.replay_speed is None else self.replay_speed
            if self._camera_feed:
                self.odometry.note(res, float(res.command.wheel), sp)
            else:
                self.odometry.submit(res, orig_frame, t, float(res.command.wheel), sp)

        # 3) Feed display-only Map 19 (runs in background thread in live mode; zero steering effect)
        if self.mapped is not None:
            latency = self._base_pipe.latency_s()
            if latency is not None and latency != self.mapped.motion.p.latency_s:
                self.mapped.motion.p = replace(self.mapped.motion.p, latency_s=latency)
            line, tier = self.mapped.measure(res)
            if self.threaded_map:
                self.mapped.submit(orig_frame.copy(), t, line, tier, float(res.command.wheel), float(res.command.speed))
            else:
                self.mapped.observe(orig_frame, t, line, tier)
                self.mapped._publish()
                self.mapped.issued(t, float(res.command.wheel), float(res.command.speed))

        # 2f) What the app shows and the run report reads (31-12): measured, never a command
        self._metrics(res, t, enh.det_frame.shape[1])

        curve_src = res.curve.source if res.curve is not None else "off"
        self.rows.append((
            round(t, 4),
            res.command.state,
            int(res.tier),
            round(float(res.confidence), 3),
            res.detection.source,
            curve_src,
            round(enh.board_frac, 3),
            round(enh.ref_r, 1),
            round(enh.ms, 2),
            round(float(res.command.wheel), 1),
            round(float(res.command.speed), 1),
        ))

        res._demo30 = (enh.det_frame, enh.board_frac, enh.ref_r, enh.ms, res.command.state, int(res.tier), active_cap)
        if render:
            self.render_result(res)
        self.last = res
        return res

    def _metrics(self, res, t: float, width: int) -> None:
        from mobilcar.drive_state import driving_state
        from mobilcar.lane_metrics import lane_deviation_cm
        try:
            dev = lane_deviation_cm(getattr(res, "lane_points", None), res.command.state, float(res.confidence),
                                    width)
        except Exception:                                    # a reading must never stop the car
            dev = None
        av = self.avoider
        label, why = driving_state(res.command.state, float(res.command.speed), self.city_reason, av)
        m = {"lane_dev_cm": None if dev is None else round(dev, 1),
             "obstacle_cm": None if av is None or av.obstacle_cm is None else round(av.obstacle_cm, 1),
             "obstacle_est": bool(av is not None and av.obstacle_est),
             "drive_state": label, "drive_reason": why,
             "no_bypass_reason": av.block_reason if av is not None and av.state in ("HOLD", "BLOCKED") else "",
             "bypass": av.plan.text() if av is not None and av.state == "BYPASS" and av.plan is not None else ""}
        self.metric_rows.append((round(t, 3), m["lane_dev_cm"], m["obstacle_cm"], int(m["obstacle_est"]), label,
                                 av.state if av is not None else "", why, m["no_bypass_reason"],
                                 round(float(res.command.wheel), 1), round(float(res.command.speed), 1)))
        city = self.city if self.city is not None else (self.city_app.city if self.city_app is not None else None)
        if city is not None:
            city.set_metrics(m)

    def render_result(self, res) -> None:
        self._base_pipe.render_result(res)
        res.overlay = self._draw_demo30(res.overlay, res)
        if self.avoider is not None:
            res.overlay = self._draw_obstacles(res.overlay)
        if self.city is not None:
            res.overlay = self._draw_city(res.overlay)
        if self.city_app is not None:
            self.city_app.publish(res.overlay)

    @staticmethod
    def _banner(out: np.ndarray, text: str, colour, y: int) -> None:
        """One message on a dark rounded strip (it never runs into the lines drawn under it)."""
        f, sc, th = cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
        (tw, tht), _ = cv2.getTextSize(text, f, sc, th)
        x = 10
        layer = out.copy()
        cv2.rectangle(layer, (x - 4, y - tht - 10), (x + tw + 14, y + 8), (20, 20, 24), -1, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.78, out, 0.22, 0, dst=out)
        cv2.rectangle(out, (x - 4, y - tht - 10), (x + 2, y + 8), colour, -1)            # a colour tab
        cv2.putText(out, text, (x + 8, y), f, sc, (245, 245, 245), th, cv2.LINE_AA)

    def _messages(self, out: np.ndarray) -> None:
        """The city's reason and the avoider's, one under the other, above the debug lines at the bottom."""
        h = out.shape[0]
        msgs = []
        if self.city is not None and self.city_reason:
            msgs.append((self.city_reason.upper(), (60, 60, 230)))
        if self.avoider is not None and self.avoider.reason:
            msgs.append((self.avoider.reason.split(" (")[0].upper()[:48], (40, 165, 245)))   # the plan: on the page
        for k, (text, col) in enumerate(msgs):
            self._banner(out, text, col, h - 62 - 34 * k)

    def _draw_obstacles(self, image: np.ndarray) -> np.ndarray:
        """A red box round every object in the path, with its distance."""
        out = image.copy()
        fh, fw = self._obs_size
        sy, sx = out.shape[0] / fh, out.shape[1] / fw
        det = self.obstacle_detector
        k = out.shape[0] / det.H                                    # working rows -> picture rows
        for o in self.obstacle_list:
            d = max(4.0, o.dist_cm)
            base = int(o.y_base * sy)
            # an object ~5 cm tall standing at its base: its top in the picture (the camera is 3.2 cm high)
            top = max(0, int((det.HORIZON_ROW + (det.CAM_H - 5.0) * det.FOCAL / d) * k))
            cx = (o.x0 + o.x1) / 2 * sx
            half = max((o.x1 - o.x0) * sx / 2, 2.5 * det.FOCAL / d * k)   # at least ~5 cm wide
            x0, x1 = int(cx - half), int(cx + half)
            col = (40, 40, 235)
            layer = out.copy()
            cv2.rectangle(layer, (x0, top), (x1, base), col, -1)
            cv2.addWeighted(layer, 0.12, out, 0.88, 0, dst=out)            # a light red tint inside
            cv2.rectangle(out, (x0, top), (x1, base), col, 4 if o.near else 2, cv2.LINE_AA)
            for cxx, cyy, dx, dy in ((x0, top, 1, 1), (x1, top, -1, 1), (x0, base, 1, -1), (x1, base, -1, -1)):
                cv2.line(out, (cxx, cyy), (cxx + 16 * dx, cyy), col, 6)       # corner marks
                cv2.line(out, (cxx, cyy), (cxx, cyy + 16 * dy), col, 6)
            label = f"OBJECT  {o.dist_cm:.0f} cm" + ("  STOP" if o.near else "")
            f, sc = cv2.FONT_HERSHEY_SIMPLEX, 0.55
            (tw, th), _ = cv2.getTextSize(label, f, sc, 2)
            ly = top - 8 if top - th - 12 > 0 else min(out.shape[0] - 6, top + th + 12)
            cv2.rectangle(out, (x0, ly - th - 7), (x0 + tw + 12, ly + 5), col, -1, cv2.LINE_AA)
            cv2.putText(out, label, (x0 + 6, ly), f, sc, (255, 255, 255), 2, cv2.LINE_AA)
        if self.city is None:
            self._messages(out)
        return out

    @staticmethod
    def _person(out: np.ndarray, x: int, base: int, tall: int, walking: bool = True) -> None:
        """A walking (or standing) person, feet at (x, base), `tall` px high."""
        u = max(1.0, tall / 10.0)                                    # one tenth of the person
        ph = time.monotonic() * 7.0
        sw, arm = (math.sin(ph) * 1.3 * u, math.sin(ph) * 1.1 * u) if walking else (0.4 * u, 0.3 * u)
        cv2.ellipse(out, (x, base + int(0.3 * u)), (int(2.2 * u), max(1, int(0.5 * u))), 0, 0, 360, (30, 30, 30), -1,
                    cv2.LINE_AA)                                    # a shadow on the road
        hip = (x, int(base - 4.6 * u))
        for s_, c_ in ((sw, (70, 55, 45)), (-sw, (55, 42, 35))):    # legs (dark trousers) and shoes
            knee = (int(x + s_ * 0.55), int(base - 2.3 * u))
            foot = (int(x + s_), base)
            cv2.line(out, hip, knee, c_, max(2, int(0.75 * u)), cv2.LINE_AA)
            cv2.line(out, knee, foot, c_, max(2, int(0.7 * u)), cv2.LINE_AA)
            cv2.line(out, foot, (foot[0] + int(0.7 * u), foot[1]), (25, 25, 25), max(2, int(0.45 * u)), cv2.LINE_AA)
        sh = (x, int(base - 7.6 * u))
        body = np.array([(x - 1.0 * u, sh[1]), (x + 1.0 * u, sh[1]), (x + 0.8 * u, hip[1]),
                         (x - 0.8 * u, hip[1])], np.int32)
        for s_ in (-arm, arm):                                     # arms
            cv2.line(out, (x, sh[1] + int(0.4 * u)), (int(x + s_), int(sh[1] + 2.8 * u)), (175, 95, 40),
                     max(2, int(0.5 * u)), cv2.LINE_AA)
        cv2.fillPoly(out, [body], (190, 110, 45), cv2.LINE_AA)        # a blue jacket
        cv2.circle(out, (x, int(sh[1] - 1.1 * u)), max(3, int(0.95 * u)), (150, 185, 225), -1, cv2.LINE_AA)
        cv2.ellipse(out, (x, int(sh[1] - 1.4 * u)), (max(3, int(0.98 * u)), max(2, int(0.7 * u))), 0, 180, 360,
                    (40, 30, 25), -1, cv2.LINE_AA)                  # hair

    @staticmethod
    def _signal(out: np.ndarray, px: int, top: int, bw: int, bh: int, pole_to: int, light: str) -> None:
        """A traffic light: a pole down to row pole_to, a housing with visors, the lit lamp glowing."""
        cv2.line(out, (px, top + bh), (px, pole_to), (75, 75, 80), max(2, bw // 6), cv2.LINE_AA)
        cv2.rectangle(out, (px - bw // 2 - 2, top - 2), (px + bw // 2 + 2, top + bh + 2), (90, 90, 95), -1, cv2.LINE_AA)
        cv2.rectangle(out, (px - bw // 2, top), (px + bw // 2, top + bh), (22, 22, 25), -1, cv2.LINE_AA)
        colours = {"red": (54, 67, 244), "yellow": (36, 180, 250), "green": (90, 200, 70)}
        r = max(2, int(bh / 8.0))
        for k_, name in enumerate(("red", "yellow", "green")):
            c_ = (px, top + int(bh * (0.18 + 0.32 * k_)))
            if light == name:
                glow = out.copy()
                cv2.circle(glow, c_, int(r * 2.2), colours[name], -1, cv2.LINE_AA)
                cv2.addWeighted(glow, 0.35, out, 0.65, 0, dst=out)
                cv2.circle(out, c_, r, colours[name], -1, cv2.LINE_AA)
                cv2.circle(out, (c_[0] - r // 3, c_[1] - r // 3), max(1, r // 3), (235, 235, 235), -1, cv2.LINE_AA)
            else:
                cv2.circle(out, c_, r, (55, 55, 60), -1, cv2.LINE_AA)
            cv2.ellipse(out, c_, (r + 2, r + 2), 0, 200, 340, (10, 10, 12), 2, cv2.LINE_AA)   # visor

    def _to_picture(self, xy, h: int, w: int, up_cm: float = 0.0):
        """A point of the map (px), up_cm above the board, in the camera picture (x, y), or None if behind / too
        near (the camera model of BoardObstacleDetector: 3.2 cm high, focal 143.4 px of 320, horizon row 96)."""
        fwd, lat = self.city_view.car_frame(xy)
        if fwd < 3.0:
            return None
        d = BoardObstacleDetector
        x = (d.W / 2 + lat * d.FOCAL / fwd) * w / d.W
        y = (d.HORIZON_ROW + (d.CAM_H - up_cm) * d.FOCAL / fwd) * h / d.H
        return int(x), int(y), fwd

    def _draw_city(self, image: np.ndarray) -> np.ndarray:
        """In the camera picture (on the laptop only): the city's traffic light, the stop line and the pedestrian.
        When the map knows where the car is they stand in their places on the board (the light by the stop line,
        the pedestrian on the zebra crossing) and come nearer as the car does; otherwise as signs by the road."""
        out = image.copy()
        h, w = out.shape[:2]
        st = self.city.status()
        light = st["light"]
        self._oncoming(out, st)
        if self.city_place is not None and self.city_view is not None:
            self._draw_city_placed(out, st, light)
            self._dashboard(out, st)
            self._messages(out)
            return out
        # the pedestrian: a zebra on the road ahead and a person walking across it, left to right
        if st["pedestrian_s"] > 0:
            layer = out.copy()
            k = 1.0 - st["pedestrian_s"] / max(self.city.cfg.pedestrian_s, 0.1)
            y0, y1 = int(0.60 * h), int(0.70 * h)
            for j in range(-3, 4):
                xa, xb = w / 2 + j * 0.07 * w, w / 2 + j * 0.10 * w        # wider near the car
                poly = np.array([(xa - 0.022 * w, y0), (xa + 0.022 * w, y0), (xb + 0.03 * w, y1),
                                 (xb - 0.03 * w, y1)], np.int32)
                cv2.fillPoly(layer, [poly], (240, 240, 240), cv2.LINE_AA)
            cv2.addWeighted(layer, 0.75, out, 0.25, 0, dst=out)
            for j, (who, k) in sorted(enumerate(self._crossers(st)), key=lambda z: z[1][0]["off"]):
                x = 0.5 + 0.36 * who["way"] * (2 * k - 1)
                self._crosser(out, who, j, int(x * w), int((0.665 - 0.002 * who["off"]) * h), int(0.26 * h), True)
        # a red light: the stop line across the road
        if light == "red":
            layer = out.copy()
            cv2.line(layer, (int(0.22 * w), int(0.73 * h)), (int(0.78 * w), int(0.73 * h)), (250, 250, 250),
                     int(0.022 * h), cv2.LINE_AA)
            cv2.addWeighted(layer, 0.85, out, 0.15, 0, dst=out)
        # the traffic light by the right side of the road
        self._signal(out, int(0.93 * w), int(0.46 * h), int(0.052 * w), int(0.22 * h), int(0.80 * h), light)
        self._dashboard(out, st)
        self._messages(out)
        return out

    # ---------------------------------------------------------------- the living city (tools/city_hud.py)
    def _crossers(self, st: dict):
        """(who, how far across 0..1) for everyone at the zebra (one pedestrian, a crowd, a cyclist)."""
        t = st.get("cross_t")
        ped_s = max(self.city.cfg.pedestrian_s, 0.1)
        for who in st.get("crossers") or [{"kind": "person", "off": 0.0, "delay": 0.0, "speed": 1.0, "way": 1}]:
            k = 0.0 if t is None else min(1.0, max(0.0, (t - who["delay"]) * who["speed"] / ped_s))
            yield who, k

    @staticmethod
    def _crosser(out, who: dict, j: int, x: int, y: int, tall: int, walking: bool) -> None:
        from tools import city_hud
        if who["kind"] == "bike":
            city_hud.cyclist(out, x, y, tall, who["way"], phase=1.7 * j)
        else:
            city_hud.person(out, x, y, tall, walking, phase=1.7 * j, jacket=city_hud.JACKETS[j % 6])

    def _oncoming(self, out: np.ndarray, st: dict) -> None:
        """A car coming the other way in the other lane: from ~1.2 m ahead to past the car (on its left)."""
        k = st.get("oncoming")
        if k is None:
            return
        from tools import city_hud
        from tools.city_view import CityView
        h, w = out.shape[:2]
        d = BoardObstacleDetector
        fwd = 125.0 * (1.0 - k) - 8.0
        if fwd < 7.0:
            return
        lat = -2.0 * CityView.LANE_CM - 2.5                       # the middle of the other lane, beside the car
        px_cm = d.FOCAL / fwd * w / d.W
        x = (d.W / 2 + lat * d.FOCAL / fwd) * w / d.W
        y = (d.HORIZON_ROW + d.CAM_H * d.FOCAL / fwd) * h / d.H
        city_hud.car_front(out, int(x), int(min(h + 40, y)), px_cm)

    def _dashboard(self, out: np.ndarray, st: dict) -> None:
        from tools import city_hud
        car = st.get("car") or {}
        city_hud.hud(out, float(car.get("wheel", 50.0)), float(car.get("speed", 0.0)))

    def _draw_city_placed(self, out: np.ndarray, st: dict, light: str) -> None:
        h, w = out.shape[:2]
        view = self.city_view
        from tools.city_sim import LANE

        # the zebra crossing: white bars along the road, across its whole width
        c, ta, na = view.crossing()
        layer = out.copy()
        drawn = False
        for j in np.arange(-LANE + 6, LANE - 3, 12.0):
            q = c + na * j
            corners = [q - ta * 10 - na * 3, q + ta * 10 - na * 3, q + ta * 10 + na * 3, q - ta * 10 + na * 3]
            pts = [self._to_picture(v, h, w) for v in corners]
            if all(p is not None and p[2] < 90 for p in pts):
                cv2.fillPoly(layer, [np.array([p[:2] for p in pts], np.int32)], (240, 240, 240), cv2.LINE_AA)
                drawn = True
        if drawn:
            cv2.addWeighted(layer, 0.75, out, 0.25, 0, dst=out)
        # the people: waiting beside the road at the zebra, then walking (riding) across it; the far ones first
        walking = st["pedestrian_s"] > 0
        if walking or st.get("pedestrian_waiting"):
            todo = []
            for j, (who, k) in enumerate(self._crossers(st)):
                q = c + na * (LANE + 20) * (1 - 2 * k) * who["way"] + ta * who["off"]
                p = self._to_picture(q, h, w)
                top = self._to_picture(q, h, w, up_cm=8.0)            # a person ~8 cm tall (the car's scale)
                if p is not None and top is not None and 7.0 <= p[2] < 120:   # nearer: under the camera
                    todo.append((p[2], j, who, p[0], min(h - 4, p[1]), min(int(0.45 * h), max(8, p[1] - top[1]))))
            for _, j, who, x, y, tall in sorted(todo, key=lambda z: -z[0]):
                self._crosser(out, who, j, x, y, tall, walking)
        # the stop line, white across the road (always there, as on the map)
        a, b = view.stop_line()
        pa, pb = self._to_picture(a, h, w), self._to_picture(b, h, w)
        if pa is not None and pb is not None and max(pa[2], pb[2]) < 90:
            layer = out.copy()
            th = max(2, int(1.0 * BoardObstacleDetector.FOCAL / pa[2] * h / BoardObstacleDetector.H))
            cv2.line(layer, pa[:2], pb[:2], (250, 250, 250), th, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.85, out, 0.15, 0, dst=out)
        # the traffic light on its post by the stop line (the map's light_xy), its size by the distance
        lx, ly = view.tr.light_xy
        base = self._to_picture((lx, ly), h, w)
        if base is not None and base[2] < 150 and -0.2 * w < base[0] < 1.2 * w:
            px_cm = BoardObstacleDetector.FOCAL / base[2] * w / BoardObstacleDetector.W
            top = self._to_picture((lx, ly), h, w, up_cm=13.0)
            bw, bh = max(6, int(2.4 * px_cm)), max(14, int(5.6 * px_cm))
            self._signal(out, base[0], top[1], bw, bh, base[1], light)
        else:                                                          # not in sight: a small sign at the edge
            self._signal(out, int(0.96 * w), int(0.52 * h), int(0.03 * w), int(0.12 * h), int(0.66 * h), light)


    def redraw(self, frame, prev):
        out = self._base_pipe.redraw(frame, prev)
        if prev is not None and hasattr(prev, "_demo30"):
            out = self._draw_demo30(out, prev)
        return out

    def _draw_demo30(self, image: np.ndarray, res) -> np.ndarray:
        out = image.copy()
        info = getattr(res, "_demo30", None)
        if info is None:
            return out
        det_frame, board_frac, ref_r, enh_ms, state, tier, active_cap = info

        # Clean top status bar
        if state == "TRACKING":
            bar_col = (35, 125, 55)
        elif state == "HOLD":
            bar_col = (35, 115, 175)
        else:
            bar_col = (40, 55, 185)
        if self.label is not None:
            label = f"{self.label} (cap {active_cap:.1f})" if active_cap is not None else self.label
        elif active_cap is not None:
            label = f"DEMO 31 SLOW (cap {active_cap:.1f})"
        else:
            label = "DEMO 30 DETECTION"
        txt = (
            f"{label} | {state} T{tier} | board={board_frac * 100:.0f}% | "
            f"R={ref_r:.0f} | enh={enh_ms:.1f}ms"
        )
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), bar_col, -1)
        cv2.putText(out, txt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # Map 19 inset (top-right, matching Demo 19 / 20 layout)
        if self.mapped is not None:
            with self.mapped._lock:
                centerline, lines, snap_pose, snap_tr, trail, off_mask, off_now, off_reason, _ = self.mapped._snapshot
            if trail is not None and (lines or len(trail)):
                pane = out[83:204, -160:-8]
                pts_list = [trail, *lines]
                if centerline is not None and len(centerline):
                    pts_list.append(centerline)
                points = np.vstack(pts_list)
                lo, hi = points.min(axis=0), points.max(axis=0)
                scale = min(102 / max(hi[0] - lo[0], 0.16), 134 / max(hi[1] - lo[1], 0.16))
                center = (lo + hi) / 2
                pane[:] = (25, 25, 25)

                def px(p):
                    return np.rint((center - p)[..., ::-1] * scale + [76, 60]).astype(np.int32)

                if centerline is not None and len(centerline):
                    cv2.polylines(pane, [px(centerline)], True, (110, 235, 130), 2, cv2.LINE_AA)
                else:
                    if len(trail) >= 2:
                        cv2.polylines(pane, [px(trail)], False, (255, 164, 65), 1, cv2.LINE_AA)
                    cv2.polylines(pane, [px(line) for line in lines], False, (0, 210, 245), 1, cv2.LINE_AA)

                if snap_tr and snap_pose is not None:
                    rear = px(snap_pose[:2])
                    nose = px(snap_pose[:2] + 0.07 * np.array([math.cos(snap_pose[2]), math.sin(snap_pose[2])]))
                    cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.45)

        # Compact live "DET VIEW" preview inset below the map (shows exact detector input)
        if self.show_det_inset and det_frame is not None:
            ih, iw = 76, 152
            y1 = 210 if self.mapped is not None else 83
            if y1 + ih < out.shape[0] - 26:
                crop_det = det_frame[150:, :]
                thumb = cv2.resize(crop_det, (iw, ih), interpolation=cv2.INTER_AREA)
                out[y1:y1 + ih, -160:-8] = thumb
                cv2.rectangle(out, (out.shape[1] - 160, y1), (out.shape[1] - 8, y1 + ih), (210, 210, 210), 1)
                cv2.putText(out, "DET VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 2, cv2.LINE_AA)
                cv2.putText(out, "DET VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def on_camera_frame(self, cropped, t: float) -> None:
        """The live reader thread, for every camera frame (2026-12-30): the odometry measures every frame, not only
        the ones the drive had time for (run 15:09, 47 % processed: heading +21..34 deg a lap, all frames +7.5)."""
        if self.odometry is not None:
            self._camera_feed = True
            self.odometry.submit_frame(cropped.frame, t)

    def close_and_save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.odometry is not None:
            self.odometry.close(save_to=folder)              # odometry_raw.csv: raw odometry + localized map
        if self.mapped is not None:
            if self.threaded_map:
                self.mapped.close()
            self.mapped.save(folder / "lap_map.json")
        with (folder / "demo30_detection.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "state", "tier", "conf", "source", "curve_source",
                "board_frac", "ref_r", "enh_ms", "wheel", "speed",
            ])
            w.writerows(self.rows)
        with (folder / "drive_metrics.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "lane_dev_cm", "obstacle_cm", "obstacle_est", "drive_state", "avoider_state",
                        "reason", "no_bypass_reason", "wheel", "speed"])
            w.writerows(self.metric_rows)


_OFFLINE_STOP = {"on": False}      # 02-01: the app's Finish Drive ends a replay (run_offline) as it ends a live run


def _install_demo9(cfg_path: Path) -> None:
    mg = demo17.load_demo17(str(cfg_path))
    if mg is not None:
        demo17.install(mg)


def run_offline(
    run_dir: Path,
    out_dir: Path,
    *,
    cfg_path: Path = PROFILE,
    board_cm: tuple[float, float] | None = (70.0, 100.0),
    render_overlay: bool = False,
    enable_map: bool = True,
    max_speed: float | None = None,
    start_max_speed: float | None = None,
    start_cap_s: float = 0.0,
    label: str | None = None,
    board: str = "pink",
    floor_guard: bool = False,
    city=None,
    city_app=None,
    realtime: bool = False,
    obstacles: bool = False,
    go_around: bool = False,
    city_view=None,
    city_script: list[tuple[float, str]] | None = None,
    odometry: bool = False,
) -> Path:
    """Replay an existing recorded run synchronously through Demo 30.
    realtime: play it at the recording's own pace (for watching the city app without the car).
    city_script: [(run time s, city command)] pressed by themselves (tests); the city's trace -> city_trace.csv.
    The map moves by the RECORDED speed (the video shows how the car really moved, not what this replay sends)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _install_demo9(cfg_path)
    cfg = load_config(cfg_path)
    inner = asg_engine.make_pipeline(cfg)
    d30 = Demo30Pipeline(
        inner,
        board_cm=board_cm,
        threaded_map=False,
        enable_map=enable_map,
        max_speed=max_speed,
        start_max_speed=start_max_speed,
        start_cap_s=start_cap_s,
        label=label,
        enhancer=AnyBoardEnhancer() if board == "any" else None,
        floor_guard=floor_guard,
        city=city,
        city_app=city_app,
        obstacles=obstacles,
        go_around=go_around,
        city_view=city_view,
        odometry=cfg_path if odometry else None,
    )
    if city_script:
        d30.city_script = sorted(city_script)
    if city_app is not None:
        render_overlay = True                                   # the app shows the overlay

    rows = {}
    csv_path = run_dir / "commands.csv"
    if csv_path.exists():
        with csv_path.open() as f:
            for r in csv.DictReader(f):
                rows[int(r["frame"])] = (float(r["time"]), int(r["processed"]), float(r["speed"]))

    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    if render_overlay:
        writer = cv2.VideoWriter(str(out_dir / "overlay_demo30.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))

    idx = 0
    clock0 = None                                               # realtime: (wall clock, run time) at the start
    cmd_log = []                                                # 02-01: this replay's own commands.csv
    last_cmd = (50.0, 0.0)
    _OFFLINE_STOP["on"] = False
    while True:
        if _OFFLINE_STOP["on"]:                                 # the app's Finish Drive on a replay
            break
        ok, frame = cap.read()
        if not ok:
            break
        if rows:
            if idx not in rows or rows[idx][1] != 1:
                if idx in rows and d30.odometry is not None:     # as live: the odometry sees every camera frame
                    d30.on_camera_frame(d30._base_pipe.crop(frame), rows[idx][0])
                if idx in rows:
                    cmd_log.append((rows[idx][0], idx, last_cmd[0], last_cmd[1], 0))
                idx += 1
                continue
            t = rows[idx][0]
            if d30.odometry is not None:
                d30.on_camera_frame(d30._base_pipe.crop(frame), t)
            d30.replay_speed = rows[idx][2]
        else:
            t = idx / fps
        if realtime:
            if clock0 is None:
                clock0 = (time.monotonic(), t)
            lag = (t - clock0[1]) - (time.monotonic() - clock0[0])
            if lag > 0:
                time.sleep(lag)
        res = d30.step(frame, t, render=render_overlay)
        last_cmd = (float(res.command.wheel), float(res.command.speed))
        cmd_log.append((t, idx, last_cmd[0], last_cmd[1], 1))
        if writer is not None:
            writer.write(res.overlay)
        idx += 1
    staged = city_app is not None and hasattr(city_app, "set_stage") and _OFFLINE_STOP["on"]
    if staged:
        city_app.set_stage("saving")
        city_app.run_folder = out_dir
    cap.release()
    if writer is not None:
        writer.release()
    if out_dir.resolve() != run_dir.resolve():                  # never over the recorded run's own file
        with (out_dir / "commands.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["time", "frame", "wheel", "speed", "processed"])
            wr.writerows(cmd_log)
    if staged:
        city_app.set_stage("odometry")
    d30.close_and_save(out_dir)
    if d30.city_trace and city_script:
        with (out_dir / "city_trace.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["time", "light", "speed", "reason", "stop_cm", "cross_cm"])
            wr.writerows(d30.city_trace)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="Live car: Demo 30 enhanced detection + Demo 9 steering + Map 19")
    mode.add_argument("--watch", action="store_true", help="Live watch-only (no UDP drive commands sent)")
    mode.add_argument("--video", type=Path, help="Offline replay on a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--no-map", action="store_true", help="Disable display-only Map 19 background thread")
    ap.add_argument("--max-speed", type=float, default=None, help="Optional upper speed cap for steady driving (e.g. 20.5)")
    ap.add_argument("--start-max-speed", type=float, default=None, help="Optional stricter upper speed cap for opening lap(s) (e.g. 20.5)")
    ap.add_argument("--start-cap-s", type=float, default=0.0, help="Duration in seconds of --start-max-speed (e.g. 25.0)")
    ap.add_argument("--label", type=str, default=None, help="Optional custom HUD banner title (e.g. 'THE GOLDEN DEMO')")
    ap.add_argument("--render", action="store_true", help="Offline --video mode: also write overlay_demo30.mp4")
    ap.add_argument("--board", choices=("pink", "any"), default="pink",
                    help="pink (default, The Golden Demo) or any: a light board of any colour with dark lines "
                         "(tools/pink30/any_board.py)")
    ap.add_argument("--floor-guard", action="store_true",
                    help="while driving blind at a lock towards the floor beyond the board, steer to the other lock")
    ap.add_argument("--city", action="store_true",
                    help="final project: the simulated city (traffic light, pedestrian, slow zone) and its "
                         "traffic-control app on http://localhost:<--city-port>")
    ap.add_argument("--city-port", type=int, default=8010)
    ap.add_argument("--realtime", action="store_true", help="offline --video: play at the recording's own pace")
    ap.add_argument("--city-script", default="", help="offline --video --city: e.g. 22:pedestrian,40:red,52:green")
    ap.add_argument("--obstacles", action="store_true",
                    help="final project: any object on the road in front of the car -> slow when it is seen, stop "
                         "before it (a short brake) and wait until it is taken away (mobilcar/avoid.py); turns "
                         "reverse on (asg_reverse_max 30) for the brake")
    ap.add_argument("--no-odometry", action="store_true",
                    help="with --city: no Live Odometry in the app's map card")
    ap.add_argument("--odometry", action="store_true",
                    help="the live odometry in the app even without --city (the app opens with the odometry map only)")
    ap.add_argument("--go-around", action="store_true",
                    help="with --obstacles: after stopping, back up (the last commands backwards) and go round it")
    args = ap.parse_args()

    city = city_app = city_view = None
    odometry = (args.city or args.odometry) and not args.no_odometry
    if args.odometry and not args.city:          # the app with the odometry card only (no city rules)
        from mobilcar.city import CityState
        from tools.city_app import CityApp
        city = None
        city_app = CityApp(CityState())
        city_app.start(args.city_port)
        print(f"Odometry app: http://localhost:{args.city_port}")
    if args.city:
        from mobilcar.city import CityState
        from tools.city_app import CityApp
        city = CityState()
        city_app = CityApp(city)
        city_app.start(args.city_port)
        from tools.city_view import CityView
        city_view = CityView(city)                     # the map from above, drawn in the app's own thread
        city_app.show_map(city_view)
        city_app.on_finish = pipeline.request_stop      # the app's "Finish drive" button ends the run (and saves)
        print(f"City traffic control: http://localhost:{args.city_port}")

    board_cm = (float(args.board_cm[0]), float(args.board_cm[1])) if args.board_cm else None

    if args.video is not None:
        if city_app is not None:                 # 02-01: Finish Drive on a replay: it ends, the report follows
            city_app.on_finish = lambda: _OFFLINE_STOP.update(on=True)
        out = run_offline(
            args.video,
            args.out,
            cfg_path=args.config,
            board_cm=board_cm,
            render_overlay=args.render,
            enable_map=not args.no_map,
            max_speed=args.max_speed,
            start_max_speed=args.start_max_speed,
            start_cap_s=args.start_cap_s,
            label=args.label,
            board=args.board,
            floor_guard=args.floor_guard,
            city=city,
            city_app=city_app,
            realtime=args.realtime,
            obstacles=args.obstacles,
            go_around=args.go_around,
            city_view=city_view,
            city_script=[(float(a), b) for a, b in (x.split(":") for x in args.city_script.split(","))]
            if args.city_script else None,
            odometry=odometry,
        )
        print(f"Demo 30 offline results saved to {out}")
        if city_app is not None and city_app.finish_pressed:
            _finish_in_app(city_app, Path(out))
        return

    _install_demo9(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False  # Keep top status bar clean for Demo 30 HUD
    if args.obstacles and not cfg.car.asg_reverse_max:
        cfg.car.asg_reverse_max = 30                      # backing up: the same reverse as manual driving
    inner = asg_engine.make_pipeline(cfg)
    d30 = Demo30Pipeline(
        inner,
        board_cm=board_cm,
        threaded_map=True,
        enable_map=not args.no_map,
        max_speed=args.max_speed,
        start_max_speed=args.start_max_speed,
        start_cap_s=args.start_cap_s,
        label=args.label,
        enhancer=AnyBoardEnhancer() if args.board == "any" else None,
        floor_guard=args.floor_guard,
        city=city,
        city_app=city_app,
        obstacles=args.obstacles,
        go_around=args.go_around,
        city_view=city_view,
        odometry=args.config if odometry else None,
    )

    # 2026-12-30: the drive on the laptop's fast cores, the odometry process on the slow ones (run 17:16 lost the
    # lane at 8.5 commands/s; on its replay the step is 44 -> 28 ms with the odometry on, 34 -> 26 ms without it)
    from tools.odometry_live import pin_drive
    pin_drive()
    orig_factory = asg_engine.make_pipeline
    run_folder = None
    if city_app is not None:
        pipeline.STAGE_HOOK["fn"] = _app_stage_hook(city_app)
    try:
        asg_engine.make_pipeline = lambda _cfg: d30
        if args.label:
            print(f"{args.label} | Pink Board Enhanced Detection (max_speed={args.max_speed}). q / Ctrl+C to stop.")
        elif args.max_speed is not None or args.start_max_speed is not None:
            print(
                f"DEMO 31 SLOW | Demo 30 Enhanced Detection + Speed Cap "
                f"(start<={args.start_max_speed} for {args.start_cap_s:.0f}s, cruise<={args.max_speed}). q / Ctrl+C to stop."
            )
        else:
            print("DEMO 30 | Pink Board Enhanced Detection (Pink->Paper + Demo 9 Anchor). q / Ctrl+C to stop.")
        run_folder = pipeline.run_live(
            cfg.video.rtsp_url,
            cfg,
            str(args.out),
            drive=args.drive,
            record=True,
            show=not args.city,          # with the city app the camera is in the app: no second window
        )
    finally:
        asg_engine.make_pipeline = orig_factory
        pipeline.STAGE_HOOK["fn"] = None
        if run_folder is not None:
            if city_app is not None:
                city_app.run_folder = Path(run_folder)
                city_app.set_stage("odometry")
            d30.close_and_save(run_folder)
            print(f"Demo 30 detection log & map saved in {run_folder}")
            if city_app is not None:                 # 02-01: the report in the app's tab, the app kept until then
                _finish_in_app(city_app, Path(run_folder))
            else:
                _report_after_drive(Path(run_folder))
        elif city_app is not None and city_app.finish_pressed:
            city_app.set_stage("error", "The run ended before anything was saved.")
            _serve_until_closed(city_app, wait_s=120)


def _app_stage_hook(city_app):
    """pipeline.run_live's end ("stopping", "saving", "saved") -> the Finish Drive screen."""
    names = {"stopping": "stopping", "saving": "saving", "saved": "saving"}
    return lambda s: city_app.set_stage(names.get(s, s))


def _make_report(city_app, folder: Path) -> None:
    """report.html by the report program in a low-priority process (the drive is over); up to 3 minutes."""
    import subprocess
    city_app.set_stage("report")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    try:
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "run_report_html.py"), str(folder)],
                           creationflags=flags, capture_output=True, text=True, timeout=180)
        if p.returncode != 0 or not (folder / "report.html").exists():
            last = (p.stderr or "").strip().splitlines()
            raise RuntimeError(last[-1] if last else f"exit code {p.returncode}")
        city_app.set_stage("ready")
        print(f"Run report: {folder / 'report.html'}")
    except subprocess.TimeoutExpired:
        city_app.set_stage("error", "Making the report took more than 3 minutes.")
    except Exception as e:                                   # shown in the app, with Retry
        city_app.set_stage("error", f"The report could not be made ({e}).")


def _finish_in_app(city_app, folder: Path) -> None:
    city_app.run_folder = folder
    city_app.on_retry = lambda: _make_report(city_app, folder)
    _make_report(city_app, folder)
    _serve_until_closed(city_app)


def _serve_until_closed(city_app, wait_s: float = 1800.0) -> None:
    """The app stays up after the drive until the report is open and is closed (Close Report), its tab has been
    closed for 5 minutes, or nobody opened it in WAIT_S; Ctrl+C ends it at once. The report is served from
    localhost, so the car's Wi-Fi is not needed. No page open at all: the report opens in the browser."""
    import webbrowser
    t0 = time.monotonic()
    opened = False
    print("The app stays open with the report (Close Report in the report, or Ctrl+C, ends it).")
    try:
        while not city_app.closed.is_set():
            time.sleep(0.5)
            now = time.monotonic()
            ready = city_app.finish_state["stage"] == "ready"
            if ready and not opened and not city_app.report_seen.is_set() and now - city_app.last_poll > 5.0:
                webbrowser.open(f"http://localhost:{city_app.port}/report/report.html")
                opened = True
            if city_app.report_seen.is_set():
                if now - city_app.last_ping > 300.0:
                    break
            elif now - t0 > wait_s:
                break
    except KeyboardInterrupt:
        pass
    city_app.stop()


def _report_after_drive(folder: Path) -> None:
    """31-12: report.html in the run folder, made after the drive (Finish Drive) by a separate, low-priority
    process: the drive is over, and nothing here can slow or stop it."""
    import subprocess
    try:
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
        subprocess.Popen([sys.executable, str(ROOT / "tools" / "run_report_html.py"), str(folder), "--open"],
                         creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Run report: {folder / 'report.html'} (ready in a few seconds)")
    except Exception as e:                                   # a report must never break the end of a run
        print(f"Run report not made: {e}")


if __name__ == "__main__":
    main()
