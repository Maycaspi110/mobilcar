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

import cv2
import numpy as np

VARIANTS = ("arc", "improved", "haim")
WHEELBASE_M = 0.044                 # May's measurement (config/odometry/car.json)
PATH_BGR = (255, 198, 100)          # #64c6ff, the app's map line
MODES = ("city", "odometry")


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
    if variant in ("improved", "arc"):
        from mobilcar import odometry_vo
        odometry_vo.install(learner, variant)
    elif variant != "haim":
        raise ValueError(f"variant must be one of {VARIANTS}")
    return drive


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

    def __init__(self, factory):
        self._factory = factory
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
        self.back = [False]
        self.reading = self._blank()

    @staticmethod
    def _blank() -> dict:
        return {"t": 0.0, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "heading_deg": 0.0, "dtheta_deg": 0.0,
                "dist_cm": 0.0, "speed_cm_s": None, "rate_deg_s": None, "steer_deg": None, "radius_cm": None,
                "motion": "unknown", "conf": 0.0, "conf_heading": 0.0, "conf_speed": 0.0, "frames": 0,
                "dropped": 0, "phase": "learning", "lap_cm": None, "fixes": 0, "laps": 0.0,
                "raw_gap_cm": None, "raw_gap_deg": None}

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
                        "raw_gap_cm": gap, "raw_gap_deg": gap_deg}
        self.log.append((round(t, 4), rx, ry, ryaw, self.raw_dist, float(m.pose[0]), float(m.pose[1]),
                         float(m.pose[2]), phase, int(m.landmark_fixes)))

    def view(self):
        """(path, reverse mask, closed): the learned lap once there is one, else the first lap as it is learned."""
        lap = self.lap()
        if lap is not None and len(lap) > 2:
            return lap, np.zeros(len(lap), bool), True
        return np.asarray(self.trail, float), np.asarray(self.back, bool), False

    def save(self, folder) -> None:
        import csv
        from pathlib import Path
        path = Path(folder) / "odometry_raw.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "raw_x_m", "raw_y_m", "raw_yaw_rad", "raw_dist_m", "map_x_m", "map_y_m", "map_yaw_rad",
                        "phase", "landmark_fixes"])
            w.writerows(self.log)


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
    """The odometry process: low priority, few OpenCV threads, frames from shared memory (two slots: the drive
    writes the slot the process is not reading; the job names its slot)."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10)
    except Exception:
        pass
    cv2.setNumThreads(2)
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray((2,) + tuple(shape), np.uint8, buffer=shm.buf)
    core = OdometryCore(lambda: make_drive(cfg, variant))
    painter = MapPainter()
    out.put(("ready", None))
    last_map = 0.0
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
                ok, jpg = cv2.imencode(".jpg", painter.draw(core.reading, *core.view()),
                                       [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    out.put(("map", jpg.tobytes()))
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
        self._slot ^= 1                                        # the slot the process is not reading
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
        try:
            if save_to is not None:
                self._ctrl.put(("save", str(save_to)))
            self._jobs.put(None, timeout=1.0)
        except Exception:
            pass
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.terminate()
        self._shm.close()
        self._shm.unlink()

    def status(self) -> dict:
        with self._lock:
            r = dict(self._reading)
        r["dropped"] = self.dropped
        r["ready"] = self.ready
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
        self._shm = shared_memory.SharedMemory(create=True, size=2 * int(np.prod(shape)))
        self._buf = np.ndarray((2,) + self._shape, np.uint8, buffer=self._shm.buf)
        self._slot = 0
        self._jobs = ctx.Queue(maxsize=1)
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
