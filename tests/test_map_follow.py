"""The map controller in shadow mode: steering from curvature, the lap's geometry, Pure Pursuit, the fallbacks."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mobilcar.map_follow import MapShadow, SteeringMap, lap_geometry  # noqa: E402


def circle(r=0.25, step=0.02, left=True):
    n = int(round(2 * math.pi * r / step))
    a = np.arange(n) * 2 * math.pi / n * (1 if left else -1)
    return np.c_[r * np.sin(a), r * (1 - np.cos(a))] if left else np.c_[r * np.sin(-a), -r * (1 - np.cos(a))]


def test_steering_straight_left_right_and_saturation():
    m = SteeringMap()
    assert m.wheel(0.0) == 50.0
    assert m.wheel(3.0) < 50.0 < m.wheel(-3.0)                 # + curvature = left = wheel below 50
    w = [m.wheel(-k) for k in np.linspace(0.5, 9.0, 12)]
    assert all(b >= a for a, b in zip(w, w[1:]))                # tighter right turn, more wheel
    assert m.wheel(-50.0) == m.wheel(-m.max_curvature("right"))  # past the tightest taped circle: no more
    assert m.wheel(50.0) == 0.0


def test_lap_geometry_of_a_circle():
    lap = circle(0.25)
    heading, curv, radius = lap_geometry(lap)
    assert abs(float(np.median(curv)) - 4.0) < 0.2              # 1 / 0.25 m, to the left
    assert abs(float(np.median(radius)) - 0.25) < 0.02


def learner_on(lap, pose, fixes=1):
    return SimpleNamespace(lap_path=lap, centerline=lap, pose=np.asarray(pose, float), landmark_fixes=fixes)


def test_pure_pursuit_on_the_learned_lap_turns_with_it():
    lap = circle(0.25)
    sh = MapShadow()
    cmd = sh.step(learner_on(lap, [0.0, 0.0, 0.0]), 1.0, 0.2, True, 14.5)
    assert cmd.mode == "map" and cmd.wheel < 45                 # a left circle: steer left
    # off to the inside of the circle the controller steers less (back out towards the lap)
    cmd_in = sh.step(learner_on(lap, [0.0, 0.03, 0.0]), 1.04, 0.2, True, 14.5)
    assert cmd_in.wheel > cmd.wheel


def test_slower_ahead_of_a_tighter_curve():
    # a lap: long straights and one tight end (radius 10 cm) - the speed drops before the tight end
    straight = np.c_[np.arange(0, 0.8, 0.02), np.zeros(40)]
    a = np.linspace(-math.pi / 2, math.pi / 2, 16)
    tight = np.c_[0.8 + 0.1 * np.cos(a), 0.1 + 0.1 * np.sin(a)]
    back = np.c_[np.arange(0.8, 0, -0.02), np.full(40, 0.2)]
    a2 = np.linspace(math.pi / 2, 3 * math.pi / 2, 16)
    wide = np.c_[0.1 * np.cos(a2), 0.1 + 0.1 * np.sin(a2)]
    lap = np.vstack([straight, tight, back, wide])
    sh = MapShadow()
    far = sh.step(learner_on(lap, [0.1, 0.0, 0.0]), 1.0, 0.2, True, 14.5)
    near = sh.step(learner_on(lap, [0.6, 0.0, 0.0]), 1.04, 0.2, True, 14.5)
    assert far.speed == 14.5 and near.speed <= far.speed


def test_low_map_confidence_falls_back_to_the_lines_or_stops():
    lap = circle(0.25)
    sh = MapShadow()
    off = sh.step(learner_on(lap, [0.0, -0.15, 0.0]), 1.0, 0.2, True, 14.5)
    assert off.mode == "lines" and off.wheel is None            # 15 cm off the lap: the lines drive
    blind = sh.step(learner_on(lap, [0.0, -0.15, 0.0]), 1.04, 0.2, False, 14.5)
    assert blind.mode == "stop" and blind.speed == 0.0          # and no lane: stop
    sh.step(learner_on(lap, [0.0, 0.0, 0.0], fixes=2), 2.0, 0.2, True, 14.5)
    stale = sh.step(learner_on(lap, [0.0, 0.0, 0.0], fixes=2), 5.0, 0.2, True, 14.5)
    assert stale.mode == "lines" and "no visual fix" in stale.reason   # no fix for 3 s: not trusted
    none = MapShadow().step(SimpleNamespace(lap_path=None, centerline=None, pose=np.zeros(3), landmark_fixes=0),
                            0.0, 0.2, True, 14.5)
    assert none.mode == "lines" and "no learned lap" in none.reason
