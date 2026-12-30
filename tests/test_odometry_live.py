"""The live odometry in the city app: never blocks the drive, both maps follow, mode and reset from the app."""
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.odometry_live import OdometryLive, OdometryMapView  # noqa: E402


class FakeLearner:
    def __init__(self):
        self.pose = np.zeros(3)
        self.distance = 0.0
        self.motion_frames = self.missed_motion = 0
        self.forward = SimpleNamespace(ok=0)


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
        m.distance += 0.01
        m.motion_frames += 1
        m.forward.ok += 1

    def issued(self, t, wheel, speed):
        pass


def factory(pipe, variant):
    return FakeDrive()


def wait_frames(odo, n, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if all(r["frames"] >= n for r in odo.status().values()):
            return
        time.sleep(0.01)
    raise AssertionError(odo.status())


def test_both_maps_follow_and_read_speed_turn_rate_distance():
    FakeDrive.gate = None
    odo = OdometryLive(None, drive_factory=factory)
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(30):
        odo.submit(None, frame, i * 0.04, 50.0, 20.0)
        time.sleep(0.002)
    wait_frames(odo, 30)
    for r in odo.status().values():
        assert abs(r["dist_cm"] - 30.0) < 1e-6
        assert abs(r["yaw_deg"] - 30.0) < 1e-6
        assert 23.0 < r["speed_cm_s"] <= 25.1          # 1 cm per 0.04 s
        assert abs(r["rate_deg_s"] - 25.0) < 0.5       # 1 degree per 0.04 s
        assert r["conf"] == 1.0
    odo.close()


def test_a_busy_tracker_skips_frames_and_the_drive_does_not_wait():
    FakeDrive.gate = threading.Event()
    odo = OdometryLive(None, drive_factory=factory)
    frame = np.zeros((360, 640, 3), np.uint8)
    t0 = time.perf_counter()
    for i in range(50):
        odo.submit(None, frame, i * 0.04, 50.0, 20.0)
    assert time.perf_counter() - t0 < 0.5
    assert all(tr.dropped > 0 for tr in odo.trackers.values())
    FakeDrive.gate.set()
    FakeDrive.gate = None
    odo.close()


def test_reset_starts_both_maps_again_and_the_view_switches_modes():
    FakeDrive.gate = None
    odo = OdometryLive(None, drive_factory=factory)
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(10):
        odo.submit(None, frame, i * 0.04, 50.0, 20.0)
        time.sleep(0.002)
    wait_frames(odo, 10)
    city = SimpleNamespace(render=lambda now: np.full((300, 400, 3), 7, np.uint8), click=lambda x, y: None,
                           loc=SimpleNamespace(flip=lambda: None))
    view = OdometryMapView(odo, city)
    assert view.mode == "city"
    assert view.render(0.0).shape == (300, 400, 3)            # the city map stays as it was
    for mode in ("haim", "improved", "both"):
        view.set_mode(mode)
        assert view.render(0.0).shape == (OdometryMapView.H, OdometryMapView.W, 3)
    view.reset()
    odo.submit(None, frame, 1.0, 50.0, 20.0)
    end = time.monotonic() + 5
    while time.monotonic() < end and any(r["frames"] != 1 for r in odo.status().values()):
        time.sleep(0.01)
    for r in odo.status().values():
        assert r["frames"] == 1 and abs(r["dist_cm"] - 1.0) < 1e-6
    odo.close()


def test_app_mode_and_reset_endpoints():
    from fastapi.testclient import TestClient

    from mobilcar.city import CityState
    from tools.city_app import CityApp

    FakeDrive.gate = None
    odo = OdometryLive(None, drive_factory=factory)
    app = CityApp(CityState())
    c = TestClient(app.app)
    assert c.get("/odo").json() == {"on": False}
    app.show_odometry(OdometryMapView(odo, None))            # no city map: the odometry only
    assert c.get("/odo").json()["mode"] == "both"
    assert c.post("/odo/mode/haim").json()["mode"] == "haim"
    assert c.post("/odo/mode/city").status_code == 400       # there is no city map in this run
    assert c.post("/odo/reset").json()["ok"]
    s = c.get("/status").json()
    assert s["odo_mode"] == "haim" and s["has_city_map"] is False
    odo.close()
