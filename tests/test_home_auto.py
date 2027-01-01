"""Home learned automatically wherever the car is put (2027-01-01): on a straight or in the middle of a turn, with no
map learned before and no future information. A stadium lap (two straights, two half circles); the raw odometry
starts at (0, 0, 0) where the car starts, with a small drift; the camera's matches come from where the car truly is."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mobilcar.home import HomeTracker  # noqa: E402

S, RAD = 0.5, 0.30                       # straight length, turn radius (m)
L = 2 * S + 2 * math.pi * RAD


def true_pose(s):
    """(x, y, heading) at s along the stadium, driven counter-clockwise."""
    s %= L
    a = math.pi * RAD
    if s < S:
        return np.array([s, 0.0, 0.0])
    if s < S + a:
        th = (s - S) / RAD
        return np.array([S + RAD * math.sin(th), RAD * (1 - math.cos(th)), th])
    if s < 2 * S + a:
        return np.array([S - (s - S - a), 2 * RAD, math.pi])
    th = (s - 2 * S - a) / RAD
    return np.array([-RAD * math.sin(th), 2 * RAD - RAD * (1 - math.cos(th)), math.pi + th])


class Learner:
    """No learned lap: the car only has its raw odometry, its camera and the road it drove."""

    def __init__(self, twin=None):
        self.centerline = self.lap_path = None
        self.lap_distance = None
        self._last_sift = None
        self._landmarks = []
        self.s = 0.0
        self.twin = twin                 # another place whose view looks like home's (repeated scenery)
        self.start_view = SimpleNamespace(match_features=self._match, _detect=lambda f: ("view", f))
        self.pose = np.zeros(3)

    def _match(self, feats, ref):
        s_now, s_ref = feats[1], ref[1]
        d = abs(((s_now - s_ref) + L / 2) % L - L / 2)
        inl = max(0, 90 - 600 * d)
        if self.twin is not None:
            dt = abs(((s_now - (s_ref + self.twin)) + L / 2) % L - L / 2)
            inl = max(inl, 80 - 600 * dt)
        return (int(inl), 0.0)


def drive(s0, laps=2.3, v=0.16, drift_deg_per_m=0.6, twin=None):
    m = Learner(twin)
    tr = HomeTracker()
    p0 = true_pose(s0)
    c, sn = math.cos(-p0[2]), math.sin(-p0[2])
    t, s, travelled = 0.0, s0, 0.0
    truth = []                           # the true returns: raw travel when s passes s0 again
    while travelled < laps * L:
        p = true_pose(s)
        drift = math.radians(drift_deg_per_m) * travelled
        dx, dy = p[0] - p0[0], p[1] - p0[1]
        raw = (c * dx - sn * dy, sn * dx + c * dy, p[2] - p0[2] + 2 * math.pi * (math.floor(s / L) - math.floor(s0 / L))
               + drift)
        m.pose = np.array(raw)
        tr.step(t, s % L, m, None, raw, travelled, v, True, 20.0, False, lambda f, _t, s=s: ("view", s % L))
        s += v * 0.04
        travelled += v * 0.04
        t += 0.04
        if int((travelled) / L) > len(truth):
            truth.append(int(travelled / L) * L)
    return tr, truth


def test_home_is_found_again_at_the_end_of_the_first_lap_from_any_start():
    for s0 in (0.10, 0.25, S + 0.2, S + 0.5, S + math.pi * RAD + 0.2, L - 0.3):    # straights and mid-turn
        tr, truth = drive(s0)
        assert len(tr.passes) == 2, (s0, tr.passes, tr.rejected)
        for p, true_d in zip(tr.passes, truth):
            assert abs(p["home_at_m"] - true_d) < 0.03, (s0, p["home_at_m"], true_d)       # within 3 cm
        assert tr.passes[0]["road_shape_rms_deg"] is not None and tr.passes[0]["road_shape_rms_deg"] < 5


def test_a_place_that_looks_like_home_but_has_another_road_shape_is_not_home():
    # home on a straight; a look-alike view 0.86 lap on, inside the turn before it (35 cm of turn after it; at 0.9 lap
    # only 24 cm of turn is left and its shape is close to the straight's: a truly ambiguous place)
    tr, truth = drive(0.05, laps=1.3, twin=0.86 * L)
    assert len(tr.passes) == 1 and abs(tr.passes[0]["home_at_m"] - truth[0]) < 0.03, tr.passes
    assert tr.rejected, "the look-alike was not checked"


def test_no_pass_without_a_whole_turn_even_when_the_view_matches():
    tr, _ = drive(0.05, laps=0.6, twin=0.5 * L)          # half a lap: the view matches, the heading is half a turn
    assert not tr.passes


def test_every_run_learns_its_own_home():
    a, _ = drive(0.1, laps=0.2)
    b, _ = drive(S + 0.4, laps=0.2)
    assert a.refs[0]["feats"][1] != b.refs[0]["feats"][1] and np.allclose(a.home_raw, 0) and np.allclose(b.home_raw, 0)


def test_after_the_first_lap_home_is_confirmed_before_the_car_reaches_it():
    """The approach (the views and the road's shape of the 40 cm before home, from the first lap): from the second
    lap on, home is confirmed AHEAD; the detection (home view peak) and the confirmation are kept apart."""
    for s0 in (0.25, S + 0.5):
        tr, truth = drive(s0, laps=2.6)
        assert len(tr.passes) == 2 and tr.approach and len(tr.approach) == 4
        first, second = tr.passes
        assert first["method"] == "after" and first["confirm_gap_cm"] > 0          # confirmed 40 cm past home
        assert second["method"] == "approach" and second["confirm_gap_cm"] < 0      # confirmed before home
        assert second["t_confirm"] < second["t_detect"]
        assert abs(second["home_at_m"] - truth[1]) < 0.03


def test_return_home_with_home_confirmed_ahead_stops_before_home_not_past_it():
    """02-01: Return Home pressed; home confirmed ahead by the camera at raw travel h: the car slows and the stop
    (where it is + the stopping distance) falls at home, never past it. Only with Return Home pressed."""
    for v in (0.10, 0.16, 0.25):
        tr = HomeTracker()
        tr._geo = (None, None, 3.0)
        tr.mode = "RETURNING HOME"
        tr._ret = {"n": 1, "t_start": 0.0, "d_start": 0.0, "relocs": 0}
        h = 2.0
        tr._early = {"h": h, "t_confirm": 0.0, "d_confirm": 1.5, "rms": 5.0}
        d, t = 1.55, 0.0
        speeds = []
        while tr.mode == "RETURNING HOME" and d < h + 0.2:
            tr._return(t, None, d, v, True, 20.0, True, (0.0, 1.0))
            speeds.append(tr.rth_speed)
            d += v * 0.04
            t += 0.04
        assert tr.mode == "HOME REACHED", v
        rt = tr.returns[-1]
        assert rt["stopped_by"] == "camera ahead"
        assert h - 0.03 <= rt["stop_at_m"] <= h + 1e-6, (v, rt["stop_at_m"])       # at home, not past it
        assert min(speeds[:-1]) < 20.0                                              # it slowed down first
    idle = HomeTracker()                                                            # no Return Home: nothing
    idle._early = {"h": 2.0, "t_confirm": 0.0, "d_confirm": 1.5, "rms": 5.0}
    idle._return(0.0, None, 1.9, 0.16, True, 20.0, True, (0.0, 1.0))
    assert idle.rth_speed is None and idle.mode is None
