"""Return to Home (mobilcar/home.py, 2027-01-01): home passes, Return Home in a closed loop with the pipeline's
delay and braking, relocalization and Localization Lost. A simulated car on a learned circular lap; the camera's
matches are simulated from where the car truly is."""
import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mobilcar.home import HomeConfig, HomeTracker  # noqa: E402

R = 0.38                                  # a circular lap, 2.39 m, driven counter-clockwise (index grows)
L = 2 * math.pi * R
N = int(L / 0.02)


def lap_pts(s0=0.0):
    a = (np.arange(N) * 0.02 + s0) / R
    return np.c_[R * np.sin(a), R * (1 - np.cos(a))]


class Car:
    """The true car: s along the lap (m), the pipeline's delay, a linear roll-out after a stop."""

    def __init__(self, lat=0.3, brake_s=0.15, k=0.008):
        self.s, self.v, self.t = 0.0, 0.0, 0.0
        self.k, self.brake_s = k, brake_s
        self.q = deque([0.0] * int(round(lat / 0.04)))

    def step(self, speed_cmd, dt=0.04):
        self.q.append(speed_cmd)
        target = self.k * self.q.popleft()
        if target < self.v:                   # rolls out: v drops to 0 over 2 x brake_s
            self.v = max(target, self.v - dt * self.v0 / (2 * self.brake_s))
        else:
            self.v, self.v0 = target, target
        if target >= self.v:
            self.v0 = self.v
        self.s += self.v * dt
        self.t += dt


class Learner:
    def __init__(self, car, learned=True):
        self.car = car
        self.centerline = lap_pts() if learned else None
        self.lap_path = None
        self.lap_distance = L if learned else None
        self._last_sift = None
        self._landmarks = [{"ref": ("lm", s), "pose": np.r_[R * math.sin(s / R), R * (1 - math.cos(s / R)), s / R]}
                           for s in np.arange(0.0, L, 0.35)]
        self.blind = False                    # the camera sees nothing it knows
        self.bias = 0.0                       # the map's error along the lap (m): + = it thinks it is further on
        self.start_view = SimpleNamespace(match_features=self._match)

    @property
    def pose(self):
        a = (self.car.s + self.bias) / R
        return np.r_[R * math.sin(a), R * (1 - math.cos(a)), a]

    def _match(self, feats, ref):
        """Inliers from how far the car truly is from where the reference was taken (the same direction)."""
        if self.blind:
            return (5, 0.0)
        s_ref = ref[1]
        d = abs(((self.car.s - s_ref) + L / 2) % L - L / 2)
        slope = 300 if ref[0] == "lm" else 600          # home views: recognised within ~8 cm; landmarks ~18 cm
        return (int(max(0, 90 - slope * d)), 0.0)


def feats_of(car):
    return lambda frame, t: ("view", car.s % L)


def run(tr, car, m, seconds, cmd=20.0, lane_ok=True, map_ok=True, apply=False, v_seen=True, reverse=False):
    for _ in range(int(seconds / 0.04)):
        raw = tuple(m.pose) if not reverse else tuple(m.pose)
        tr.step(car.t, None, m, m.centerline, raw, car.s, car.v if v_seen else None, lane_ok, cmd, map_ok,
                feats_of(car))
        car.step(tr.rth_speed if (apply and tr.rth_speed is not None) else cmd)
    return tr


def test_home_is_set_at_the_start_with_reference_views_and_passes_are_counted_once_a_lap():
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, 3 * L / 0.16 + 4.0)                  # three laps at 16 cm/s
    assert tr.home_raw is not None and np.allclose(tr.home_raw, 0.0) and len(tr.refs) == 4
    assert len(tr.passes) == 3, tr.passes               # one pass a lap, never twice
    p = tr.passes[0]
    assert abs(p["raw_heading_err_deg"]) < 1.5 and p["raw_closure_cm"] < 3.0 and p["inliers"] >= 40
    assert 0.9 * L * 100 < p["lap_length_cm"] < 1.1 * L * 100


def test_no_pass_without_a_lap_of_travel_nor_on_heading_alone():
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, 0.6 * L / 0.16)                      # 60 % of a lap: never a pass
    assert not tr.passes
    m.blind = True                                      # a whole lap, heading back at 0, the view never seen
    run(tr, car, m, 0.5 * L / 0.16)
    assert not tr.passes


def test_return_home_stops_at_home_with_the_delay_and_the_roll_out():
    for lat, start in ((0.3, 0.3), (0.35, 0.8), (0.3, 1.9)):
        car = Car(lat=lat)
        m = Learner(car)
        tr = HomeTracker(HomeConfig(latency_s=lat))
        run(tr, car, m, (L + start) / 0.16)               # a lap and a bit
        assert tr.request(car.t) == "" and tr.state() == "RETURNING HOME"
        run(tr, car, m, 25.0, apply=True)
        assert tr.state() == "HOME REACHED" and car.v == 0.0
        err = ((car.s % L) + L / 2) % L - L / 2           # where it stopped vs home (s = 0), + past it
        assert abs(err) < 0.03, (lat, start, err)
        r = tr.returns[-1]
        assert r["est_err_cm"] < 3.0 and r["distance_cm"] > 0 and r["time_s"] > 0


def test_return_home_is_refused_before_the_lap_is_learned():
    car = Car()
    m = Learner(car, learned=False)
    tr = HomeTracker()
    run(tr, car, m, 1.0)
    assert "no learned lap" in tr.request(car.t) and tr.mode is None


def test_relocalizing_stops_without_a_lane_then_localization_lost_then_found_again():
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, (L + 0.5) / 0.16)
    tr.request(car.t)
    m.blind = True
    run(tr, car, m, 1.0, map_ok=False, lane_ok=False, apply=True)
    assert tr.state() == "RELOCALIZING" and tr.rth_speed == 0.0          # no lane: stop at once, no blind driving
    run(tr, car, m, 5.0, map_ok=False, lane_ok=False, apply=True)
    assert tr.state() == "LOST" and tr.rth_speed == 0.0 and "Localization Lost" in tr.reason
    m.blind = False                                                     # it sees the lap's landmarks again
    run(tr, car, m, 1.5, map_ok=False, lane_ok=True, apply=True)
    assert tr.reloc_eps and tr.reloc_eps[-1]["success"]
    assert tr.state() == "LOST" and tr.rth_speed == 0.0                  # the map is not trusted yet: still stopped
    run(tr, car, m, 25.0, map_ok=True, lane_ok=True, apply=True)
    assert tr.state() == "HOME REACHED"


def test_relocalizing_with_a_lane_crawls_at_most_half_a_metre():
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, (L + 0.2) / 0.16)
    tr.request(car.t)
    m.blind = True
    s0 = car.s
    run(tr, car, m, 12.0, map_ok=False, lane_ok=True, apply=True)
    assert car.s - s0 <= 0.5 + 0.06 and car.v == 0.0 and tr.state() == "LOST"


def test_set_home_only_while_standing_and_save(tmp_path):
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, 2.0)
    assert "stands" in tr.command("set")
    run(tr, car, m, 1.0, cmd=0.0)
    assert tr.command("set") == "" and abs(tr.home_map[0] - m.pose[0]) < 1e-9
    tr.save(tmp_path)
    for f in ("home_passes.csv", "home_returns.csv", "home_reloc.csv", "home_summary.json"):
        assert (tmp_path / f).exists()


def test_when_the_map_says_home_too_early_it_crawls_until_the_camera_sees_home():
    """Runs 18:34 / 15:56: the map stopped 10-20 cm short of home. It crawls on (at most 25 cm) to the home view."""
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, (L + 0.5) / 0.16)
    m.bias = 0.15
    tr.request(car.t)
    run(tr, car, m, 25.0, apply=True)
    err = ((car.s % L) + L / 2) % L - L / 2
    r = tr.returns[-1]
    assert tr.state() == "HOME REACHED" and r["confirmed_by_camera"] and r["crawled_cm"] > 0
    assert abs(err) < 0.06, err


def test_home_not_confirmed_by_the_camera_stops_after_25_cm():
    car = Car()
    m = Learner(car)
    tr = HomeTracker()
    run(tr, car, m, (L + 0.5) / 0.16)
    tr.request(car.t)
    run(tr, car, m, 8.0, apply=True)                     # most of the way back, then the view is gone
    m.blind = True
    run(tr, car, m, 20.0, apply=True)
    r = tr.returns[-1]
    assert not r["confirmed_by_camera"] and r["crawled_cm"] <= 25 + 6 and car.v == 0.0
    assert "not confirmed" in tr.reason


def test_the_app_has_return_home_set_home_and_the_home_readings():
    from fastapi.testclient import TestClient
    from mobilcar.city import CityState
    from tools.city_app import PAGE, CityApp
    for i in ("b_home", "b_setHome", "b_homeX", "h_state", "h_dist", "h_passes", "h_conf", "h_rth"):
        assert f'id="{i}"' in PAGE
    c = TestClient(CityApp(CityState()).app)
    assert c.post("/odo/home/return").status_code == 404           # no odometry in this run


def test_home_commands_reach_the_odometry_and_are_shown():
    """Set Home / Return Home from the app reach the odometry (thread backend here) and show in its readings."""
    import time
    from test_odometry_live import FRAME, RES, FakeDrive
    from tools.odometry_live import OdometryLive
    FakeDrive.gate = None
    odo = OdometryLive(backend="thread", factory=FakeDrive)
    for i in range(10):
        odo.submit(RES, FRAME, i * 0.04, 50.0, 20.0)
        time.sleep(0.003)
    time.sleep(0.2)
    h = odo.status()["home"]
    assert max(abs(v) for v in h["home_xy"]) <= 0.011 and h["state"] == "LEARNING" and h["shadow"]   # the first frame
    odo.home("return")
    odo.submit(RES, FRAME, 0.44, 50.0, 20.0)
    time.sleep(0.2)
    assert "no learned lap" in odo.status()["home"]["refused"]
    odo.close()


def test_the_report_has_the_return_to_home_section(tmp_path):
    from tools import run_report_html as rr
    tr = HomeTracker()
    car = Car()
    m = Learner(car)
    run(tr, car, m, (L + 0.5) / 0.16)
    tr.request(car.t)
    run(tr, car, m, 20.0, apply=True)
    tr.save(tmp_path)
    (tmp_path / "commands.csv").write_text("time,frame,wheel,speed,processed\n0,0,50,0,1\n0.04,1,50,0,1\n")
    page = rr.make(tmp_path).read_text(encoding="utf-8")
    for k in ("Raw Loop Closure Drift", "Home Position Error", "Home Heading Error (raw)", "Returns (Home Reached)",
              "Attempts / found", "none in this run", '"home"', '"homeh"'):
        assert k in page, k
