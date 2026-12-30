"""The Live Odometry in the city app: never blocks the drive, readings (speed, heading, steering estimate),
not available when not measured, mode and reset from the app."""
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.odometry_live import MapPainter, OdometryLive, OdometryMapView  # noqa: E402


class FakeLearner:
    def __init__(self):
        self.pose = np.zeros(3)
        self.distance = 0.0
        self.motion_frames = self.missed_motion = 0
        self.forward = SimpleNamespace(ok=0)
        self.centerline = self.lap_path = None
        self.landmark_fixes = 0
        self.lap_distance = 0.0
        self.last_step = None


class FakeDrive:
    """Drives forward 1 cm and turns 1 degree each frame; `gate` can hold the tracker thread."""

    gate = None

    def __init__(self):
        self.learner = FakeLearner()

    def measure(self, res):
        return None, 3

    def observe(self, frame, t, line, tier):
        if FakeDrive.gate is not None:
            FakeDrive.gate.wait()
        m = self.learner
        m.pose[:2] += 0.01 * np.array([math.cos(m.pose[2]), math.sin(m.pose[2])])
        m.pose[2] += math.radians(1.0)
        m.last_step = (0.01, math.radians(1.0))
        if getattr(self, "fix", None) is not None:       # a landmark fix inside this frame's observe
            m.pose[:2] += self.fix
            m.landmark_fixes += 1
            self.fix = None
        m.distance += 0.01
        m.motion_frames += 1
        m.forward.ok += 1

    def issued(self, t, wheel, speed):
        pass


def make(**kw):
    return OdometryLive(backend="thread", factory=FakeDrive, **kw)


def wait_frames(odo, n, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if odo.status()["frames"] >= n:
            return odo.status()
        time.sleep(0.01)
    raise AssertionError(odo.status())


RES = SimpleNamespace(lane_points=None, confidence=0.9, command=SimpleNamespace(state="TRACKING", e_near=0.0))
FRAME = np.zeros((360, 640, 3), np.uint8)


def test_readings_speed_heading_turn_rate_steering_distance():
    FakeDrive.gate = None
    odo = make()
    for i in range(30):
        odo.submit(RES, FRAME, i * 0.04, 50.0, 20.0)
        time.sleep(0.003)
    r = wait_frames(odo, 30)
    assert abs(r["dist_cm"] - 30.0) < 1e-6 and abs(r["yaw_deg"] - 30.0) < 1e-6
    assert abs(r["dtheta_deg"] - 1.0) < 1e-6
    assert 23.0 < r["speed_cm_s"] <= 25.1 and r["motion"] == "forward"      # 1 cm per 0.04 s
    assert abs(r["rate_deg_s"] - 25.0) < 0.5                                 # 1 degree per 0.04 s, to the left
    # the bicycle model: atan(0.044 m * 0.436 rad/s / 0.25 m/s) = 4.4 deg, to the left (negative)
    assert -5.0 < r["steer_deg"] < -3.8
    assert r["conf"] == 1.0
    odo.close()


def test_speed_is_not_available_when_the_camera_did_not_measure_it():
    class Blind(FakeDrive):
        def observe(self, frame, t, line, tier):
            self.learner.missed_motion += 1          # neither the heading nor the forward travel was measured

    FakeDrive.gate = None
    odo = OdometryLive(backend="thread", factory=Blind)
    for i in range(20):
        odo.submit(RES, FRAME, i * 0.04, 50.0, 20.0)
        time.sleep(0.003)
    r = wait_frames(odo, 20)
    assert r["speed_cm_s"] is None and r["rate_deg_s"] is None and r["steer_deg"] is None
    assert r["motion"] == "unknown" and r["conf"] == 0.0
    odo.close()


def test_a_busy_odometry_skips_frames_and_the_drive_does_not_wait():
    FakeDrive.gate = threading.Event()
    odo = make()
    t0 = time.perf_counter()
    for i in range(50):
        odo.submit(RES, FRAME, i * 0.04, 50.0, 20.0)
    assert time.perf_counter() - t0 < 0.5
    assert odo.dropped > 0
    FakeDrive.gate.set()
    FakeDrive.gate = None
    odo.close()


def test_reset_starts_the_map_again_and_the_view_switches_modes():
    FakeDrive.gate = None
    odo = make()
    for i in range(10):
        odo.submit(RES, FRAME, i * 0.04, 50.0, 20.0)
        time.sleep(0.003)
    wait_frames(odo, 10)
    city = SimpleNamespace(render=lambda now: np.full((300, 400, 3), 7, np.uint8), click=lambda x, y: None,
                           loc=SimpleNamespace(flip=lambda: None))
    view = OdometryMapView(odo, city)
    assert view.mode == "city"
    assert view.render(0.0).shape == (300, 400, 3)            # the city map stays as it was
    view.set_mode("odometry")
    assert isinstance(view.render(0.0), bytes)                # the odometry map comes as JPEG
    view.reset()
    odo.submit(RES, FRAME, 1.0, 50.0, 20.0)
    end = time.monotonic() + 5
    while time.monotonic() < end and odo.status()["frames"] != 1:
        time.sleep(0.01)
    r = odo.status()
    assert r["frames"] == 1 and abs(r["dist_cm"] - 1.0) < 1e-6
    odo.close()


def test_the_map_draws_a_path_start_and_car():
    img = MapPainter().draw({"x": 0.3, "y": 0.1, "yaw_deg": 90.0}, [(0, 0), (0.1, 0), (0.3, 0.1)], [False, False, True])
    assert img.shape == (MapPainter.H, MapPainter.W, 3)
    assert (img == (255, 255, 255)).all(axis=2).any()           # the white start dot
    assert (np.abs(img.astype(int) - (255, 198, 100)).sum(axis=2) < 30).sum() > 200   # the blue path and car


def test_app_mode_and_reset_endpoints():
    from fastapi.testclient import TestClient

    from mobilcar.city import CityState
    from tools.city_app import CityApp

    FakeDrive.gate = None
    odo = make()
    app = CityApp(CityState())
    c = TestClient(app.app)
    assert c.get("/odo").json() == {"on": False}
    app.show_odometry(OdometryMapView(odo, None))            # no city map: the odometry only
    o = c.get("/odo").json()
    assert o["mode"] == "odometry" and "speed_cm_s" in o["r"]
    assert c.post("/odo/mode/city").status_code == 400       # there is no city map in this run
    assert c.post("/odo/mode/haim").status_code == 400       # one map only: no comparison in the app
    assert c.post("/odo/reset").json()["ok"]
    s = c.get("/status").json()
    assert s["odo_mode"] == "odometry" and s["has_city_map"] is False
    odo.close()


def test_after_a_visual_fix_the_drawn_car_eases_and_the_raw_odometry_is_untouched():
    from tools.odometry_live import OdometryCore

    core = OdometryCore(FakeDrive)
    for i in range(20):
        core.step(RES, FRAME, i * 0.04, 50.0, 20.0)
    m = core.drive.learner
    raw_before = core.raw
    core.drive.fix = np.array([0.10, 0.10])            # a landmark fix moves the map 14 cm
    core.step(RES, FRAME, 0.80, 50.0, 20.0)
    r = core.reading
    assert math.hypot(r["x"] - m.pose[0], r["y"] - m.pose[1]) > 0.12      # the car is drawn where it was ...
    for i in range(1, 60):
        core.step(RES, FRAME, 0.80 + i * 0.04, 50.0, 20.0)
    r = core.reading
    assert math.hypot(r["x"] - m.pose[0], r["y"] - m.pose[1]) < 0.01      # ... and eases onto the fixed pose
    # the raw odometry never jumps: 80 steps of 1 cm and 1 degree from the start
    assert abs(core.raw_dist - 0.80) < 1e-9 and abs(math.degrees(core.raw[2]) - 80.0) < 1e-6
    assert raw_before != core.raw


def test_the_raw_odometry_and_the_map_are_saved(tmp_path):
    from tools.odometry_live import OdometryCore

    core = OdometryCore(FakeDrive)
    for i in range(5):
        core.step(RES, FRAME, i * 0.04, 50.0, 20.0)
    core.save(tmp_path)
    lines = (tmp_path / "odometry_raw.csv").read_text().splitlines()
    assert lines[0].startswith("t,raw_x_m") and len(lines) == 6


def test_turning_while_stopped_marks_the_lap_moved_by_hand_but_the_coast_down_does_not():
    from tools.odometry_live import OdometryCore

    core = OdometryCore(FakeDrive)                     # the fake car turns 1 degree each frame
    for i in range(10):
        core.step(RES, FRAME, i * 0.04, 50.0, 20.0)
    for i in range(10, 22):                            # a stop command: 0.44 s of rolling on is the coast-down
        core.step(RES, FRAME, i * 0.04, 50.0, 0.0)
    assert not core._hand
    for i in range(22, 30):                            # moving again
        core.step(RES, FRAME, i * 0.04, 50.0, 20.0)
    for i in range(30, 70):                            # stopped 1.6 s yet turning 40 degrees: lifted by hand
        core.step(RES, FRAME, i * 0.04, 50.0, 0.0)
    assert core._hand


def test_a_lap_needs_the_same_view_direction_and_a_lap_length_and_the_mean_leaves_out_hand_laps():
    from tools.odometry_live import OdometryCore

    core = OdometryCore(FakeDrive)
    m = core.drive.learner
    m.lap_distance = 2.6
    m.start_view = SimpleNamespace(_detect=lambda f: "feats", match_features=lambda a, b: (90, math.radians(30)))
    core.lap = lambda: np.zeros((100, 2))
    core._lap_i, core._vis_ref = 2, "ref"
    core._vis_last = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for k in range(4):
        core._visual_lap(FRAME, 1.0 + k * 0.04)
    assert core._vis_peak is None                      # 30 degrees off the start view: not the start
    m.start_view.match_features = lambda a, b: (90, math.radians(4))
    for k in range(4):
        core._visual_lap(FRAME, 2.0 + k * 0.04)
    assert core._vis_peak is not None
    core.raw, core.raw_dist = (0.0, 0.0, math.radians(-350.0)), 1.2
    core._close_visual_lap((90, 12.0, math.radians(-350.0), 1.2, 0.0, 0.0, math.radians(4)))
    assert core.vlaps == [] and core.vis_rejected == 1     # 1.2 m of a 2.6 m lap is not a lap
    core._close_visual_lap((90, 12.0, math.radians(-350.0), 2.6, 0.0, 0.0, math.radians(4)))
    lap = core.vlaps[-1]
    assert abs(lap["true_deg"] - (-356.0)) < 1e-6 and abs(lap["err_deg"] - 6.0) < 1e-6   # -360 + 4
    core._hand = True
    core._close_visual_lap((90, 24.0, math.radians(-730.0), 5.2, 0.0, 0.0, math.radians(4)))
    assert core.vlaps[-1]["note"] == "moved by hand" and abs(core.vlaps[-1]["err_deg"] - (-20.0)) < 1e-6
    s = core.lap_stats()
    assert s["laps_counted"] == 1 and abs(s["lap_err_mean_deg"] - 6.0) < 1e-6   # shown, not averaged


def test_save_makes_its_folder(tmp_path):
    from tools.odometry_live import OdometryCore

    core = OdometryCore(FakeDrive)
    core.step(RES, FRAME, 0.0, 50.0, 20.0)
    core.save(tmp_path / "a" / "b")
    assert (tmp_path / "a" / "b" / "odometry_laps.csv").exists()


def test_the_drive_and_the_odometry_get_separate_cores():
    import os

    from tools.odometry_live import core_split

    split = core_split()
    n = os.cpu_count() or 1
    if n < 8:
        assert split is None
        return
    drive, odo = split
    assert drive and odo and not set(drive) & set(odo) and sorted(drive + odo) == list(range(n))
