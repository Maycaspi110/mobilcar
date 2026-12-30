"""Live odometry in the city app's map card: Haim's room map (mode 19) next to the improved visual odometry.

Two copies of Haim's RoomMap follow the car from the same camera frames, each in a thread of its own:
  haim      Haim's original channels, unchanged (room-flow heading x1.19, near ground band, command model);
  improved  the same map with mobilcar.odometry_vo "improved" swapped in (one fisheye camera, ground band
            15-30 cm, camera only: no command model, reverse kept, no travel while standing).
Both are pure dead reckoning: no lap closure and no scaling to the board, so what the app draws is what the
camera measured (the drift is visible, nothing hides it).

Display only. The driving thread hands over a frame and goes on: if a tracker is still busy the frame is dropped
for that tracker (counted), so the drive never waits. Nothing here sends a command to the car.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

VARIANTS = ("haim", "improved")
COLORS = {"haim": (36, 165, 245), "improved": (248, 189, 56)}       # BGR: amber, sky blue (the app's accent)
NAMES = {"haim": "Haim (original)", "improved": "Improved"}
MODES = ("city", "haim", "improved", "both")


def make_drive(base_pipe, variant: str):
    """One RoomMapDrive run synchronously (we give it its own thread), pure dead reckoning."""
    from mobilcar.room_map import RoomMapDrive

    drive = RoomMapDrive.for_live(base_pipe, accelerate=False)
    drive.close()                                             # stop its own worker: observe() is called by ours
    learner = drive.learner
    learner.board_cm = None                                   # no scaling to the board's size
    learner._check_learning_closure = lambda *a, **k: None    # no lap closure
    if variant == "improved":
        from mobilcar import odometry_vo
        odometry_vo.install(learner, "improved")
    return drive


class Tracker:
    """One variant: its own RoomMapDrive and thread. Readings are published as a small dict + the path."""

    WINDOW_S = 0.5            # speed and turn rate: over the last half second
    CONF_FRAMES = 25          # confidence: share of the last second's frames both channels measured

    def __init__(self, base_pipe, variant: str, drive_factory=make_drive):
        self.variant = variant
        self._factory = lambda: drive_factory(base_pipe, variant)
        self._jobs: queue.Queue = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self.dropped = 0
        self._reset_asked = False
        self._new()
        self._thread = threading.Thread(target=self._run, name=f"odo-{variant}", daemon=True)
        self._thread.start()

    def _new(self) -> None:
        self.drive = self._factory()
        self._hist: deque = deque()               # (t, x, y, yaw, dist) over WINDOW_S
        self._meas: deque = deque(maxlen=self.CONF_FRAMES)
        self._last_t = None
        self._path = [(0.0, 0.0)]
        self._back = [False]                      # path points driven in reverse
        self._reading = {"t": 0.0, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "dist_cm": 0.0, "speed_cm_s": 0.0,
                         "rate_deg_s": 0.0, "conf": 0.0, "frames": 0, "dropped": self.dropped}

    # driving thread --------------------------------------------------------------------------------
    def submit(self, res, frame, t: float, wheel: float, speed: float) -> None:
        try:
            line, tier = self.drive.measure(res)
        except Exception:
            line, tier = None, 3
        try:
            self._jobs.put_nowait((frame, t, line, tier, wheel, speed))
        except queue.Full:
            self.dropped += 1

    def reset(self) -> None:
        self._reset_asked = True

    def close(self) -> None:
        try:
            self._jobs.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=5)

    # tracker thread --------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if self._reset_asked:
                self._reset_asked = False
                with self._lock:
                    self._new()
            frame, t, line, tier, wheel, speed = job
            try:
                self._step(frame, t, line, tier, wheel, speed)
            except Exception as exc:              # the odometry must never stop the drive
                print(f"odometry {self.variant}: {exc!r}")

    def _step(self, frame, t, line, tier, wheel, speed) -> None:
        d = self.drive
        m = d.learner
        head0, fwd0 = m.motion_frames, m.forward.ok
        d.observe(frame, t, line, tier)
        d.issued(t, wheel, speed)
        self._meas.append(float(m.motion_frames > head0) * 0.5 + float(m.forward.ok > fwd0) * 0.5)
        x, y, yaw = (float(v) for v in m.pose)
        dist = float(m.distance)
        h = self._hist
        h.append((t, x, y, yaw, dist))
        while len(h) > 2 and t - h[0][0] > self.WINDOW_S:
            h.popleft()
        t0, x0, y0, yaw0, _ = h[0]
        span = t - t0
        if span > 0.05:
            dx, dy = x - x0, y - y0
            mid = 0.5 * (yaw + yaw0)
            along = dx * math.cos(mid) + dy * math.sin(mid)          # + forward, - reverse
            v = along / span
            rate = (yaw - yaw0) / span
        else:
            v = rate = 0.0
        with self._lock:
            px, py = self._path[-1]
            if math.hypot(x - px, y - py) >= 0.004:
                self._path.append((x, y))
                self._back.append(v < -0.01)
            self._reading = {"t": t, "x": x, "y": y, "yaw_deg": math.degrees(yaw), "dist_cm": dist * 100,
                             "speed_cm_s": v * 100, "rate_deg_s": math.degrees(rate),
                             "conf": float(np.mean(self._meas)) if self._meas else 0.0,
                             "frames": int(m.motion_frames + m.missed_motion), "dropped": self.dropped}

    def snapshot(self):
        with self._lock:
            return dict(self._reading), np.asarray(self._path, float), np.asarray(self._back, bool)


class OdometryLive:
    """Both trackers, fed from the drive loop. reset() restarts both maps at the car's current place."""

    def __init__(self, base_pipe, variants=VARIANTS, drive_factory=make_drive):
        self.trackers = {v: Tracker(base_pipe, v, drive_factory) for v in variants}
        self.t_reset = time.monotonic()

    def submit(self, res, frame, t: float, wheel: float, speed: float) -> None:
        frame = frame.copy()                                  # one copy, read by both threads
        for tr in self.trackers.values():
            tr.submit(res, frame, t, wheel, speed)

    def reset(self) -> None:
        for tr in self.trackers.values():
            tr.reset()
        self.t_reset = time.monotonic()

    def close(self) -> None:
        for tr in self.trackers.values():
            tr.close()

    def status(self) -> dict:
        return {v: tr.snapshot()[0] for v, tr in self.trackers.items()}


class OdometryMapView:
    """The app's map card: the city map (CityView) or the odometry map, switched from the app."""

    W, H = 640, 480

    def __init__(self, odometry: OdometryLive, city_view=None):
        self.odo = odometry
        self.city_view = city_view
        self.mode = "both" if city_view is None else "city"
        self._bounds = None
        self.loc = getattr(city_view, "loc", None)           # the app's Direction button (city map only)

    # the app's controls ------------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in MODES or (mode == "city" and self.city_view is None):
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode

    def reset(self) -> None:
        self.odo.reset()
        self._bounds = None

    def click(self, x: float, y: float) -> None:
        if self.mode == "city" and self.city_view is not None:
            self.city_view.click(x, y)

    # drawing -----------------------------------------------------------------------------------------
    def render(self, now: float) -> np.ndarray:
        if self.mode == "city" and self.city_view is not None:
            return self.city_view.render(now)
        shown = VARIANTS if self.mode == "both" else (self.mode,)
        snaps = {v: self.odo.trackers[v].snapshot() for v in shown if v in self.odo.trackers}
        return self.draw(snaps)

    def _to_px(self, pts: np.ndarray) -> np.ndarray:
        """Map metres (x = the car's first heading, y = left) to the picture: up = first heading."""
        (cx, cy), s = self._center, self._scale
        return np.c_[self.W / 2 - (pts[:, 1] - cy) * s, self.H / 2 - (pts[:, 0] - cx) * s]

    def _fit(self, paths) -> None:
        pts = np.vstack([p for p in paths if len(p)] or [np.zeros((1, 2))])
        lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
        if self._bounds is not None:                         # grow only: the picture does not jump
            lo, hi = np.minimum(lo, self._bounds[0]), np.maximum(hi, self._bounds[1])
        span = np.maximum(hi - lo, 0.6)
        mid = 0.5 * (lo + hi)
        lo, hi = mid - span / 2, mid + span / 2
        self._bounds = (lo, hi)
        self._center = mid
        self._scale = min((self.H - 40) / span[0], (self.W - 40) / span[1])

    def draw(self, snaps: dict) -> np.ndarray:
        img = np.zeros((self.H, self.W, 3), np.uint8)
        img[:] = (22, 12, 4)
        self._fit([p for _, p, _ in snaps.values()])
        s = self._scale
        step = 0.1 if s * 0.1 >= 14 else 0.5                  # grid: 10 cm, or 50 cm when zoomed out
        lo, hi = self._bounds
        for gx in np.arange(math.floor(lo[0] / step) * step, hi[0] + step, step):
            y = int(self._to_px(np.array([[gx, 0.0]]))[0, 1])
            cv2.line(img, (0, y), (self.W, y), (60, 38, 18) if abs(gx / 0.5 - round(gx / 0.5)) < 1e-6 else (40, 26, 12), 1)
        for gy in np.arange(math.floor(lo[1] / step) * step, hi[1] + step, step):
            x = int(self._to_px(np.array([[0.0, gy]]))[0, 0])
            cv2.line(img, (x, 0), (x, self.H), (60, 38, 18) if abs(gy / 0.5 - round(gy / 0.5)) < 1e-6 else (40, 26, 12), 1)
        start = self._to_px(np.zeros((1, 2)))[0]
        cv2.circle(img, (int(start[0]), int(start[1])), 6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, "start", (int(start[0]) + 8, int(start[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (200, 200, 200), 1, cv2.LINE_AA)
        for v, (r, path, back) in snaps.items():
            col = COLORS[v]
            px = self._to_px(path).astype(np.int32)
            for i in range(1, len(px)):
                c = tuple(int(0.55 * k) for k in col) if back[i] else col     # reverse: dimmer
                cv2.line(img, tuple(px[i - 1]), tuple(px[i]), c, 2, cv2.LINE_AA)
            self._car(img, np.array([r["x"], r["y"]]), math.radians(r["yaw_deg"]), col)
        # legend + scale bar
        y = 22
        for v in snaps:
            cv2.line(img, (12, y - 4), (34, y - 4), COLORS[v], 3, cv2.LINE_AA)
            cv2.putText(img, NAMES[v], (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 240, 255), 1, cv2.LINE_AA)
            y += 20
        bar = int(round(step * s))
        cv2.line(img, (self.W - 20 - bar, self.H - 16), (self.W - 20, self.H - 16), (230, 240, 255), 2)
        cv2.putText(img, f"{int(step * 100)} cm", (self.W - 20 - bar, self.H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (230, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "measured path, no lap correction", (12, self.H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (150, 170, 190), 1, cv2.LINE_AA)
        return img

    def _car(self, img, xy, yaw, col) -> None:
        """The car (6.8 x 3.2 cm, drawn at least 14 px long) and its heading arrow."""
        L = max(0.068, 14 / self._scale)
        W = L * 3.2 / 6.8
        c, s = math.cos(yaw), math.sin(yaw)
        f, l = np.array([c, s]), np.array([-s, c])
        rear = xy - 0.01 * f                                  # the pose is the rear axle; the body runs ahead of it
        body = np.array([rear - l * W / 2, rear + l * W / 2, rear + f * L + l * W / 2, rear + f * L - l * W / 2])
        cv2.fillPoly(img, [self._to_px(body).astype(np.int32)], tuple(int(0.35 * k) for k in col), cv2.LINE_AA)
        cv2.polylines(img, [self._to_px(body).astype(np.int32)], True, col, 1, cv2.LINE_AA)
        a, b = self._to_px(np.array([xy, xy + f * L * 1.9])).astype(np.int32)
        cv2.arrowedLine(img, tuple(a), tuple(b), col, 2, cv2.LINE_AA, tipLength=0.3)
