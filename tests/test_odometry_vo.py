"""Visual odometry improvements (src/mobilcar/odometry_vo.py) and the ground-truth helpers (tools/odometry_gt.py,
tools/odometry_eval.py). The original room-map channels stay as they were (the baseline)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from mobilcar import odometry_vo as vo  # noqa: E402
from mobilcar.room_map import GroundForward, RoomHeading, TravelEstimate  # noqa: E402


def test_measured_car_values_are_used():
    m = vo.car_measured()
    assert m["camera_height_cm"] == 3.2 and m["camera_ahead_of_rear_axle_cm"] == 3.5 and m["wheelbase_cm"] == 4.4


def test_fisheye_ground_points_are_ahead_and_signed():
    cam = vo.FisheyeCamera(0.032, 0.035)
    g = cam.ground([[vo.LENS_CX, 300.0], [vo.LENS_CX, 230.0], [100.0, 300.0], [540.0, 300.0]])
    assert 0.07 < g[0, 0] < g[1, 0] < 0.4                 # lower row = nearer
    assert abs(g[0, 1]) < 0.003                           # centre column = straight ahead
    assert g[2, 1] > 0.0 > g[3, 1]                        # left of the picture = left (+y)
    assert np.isnan(cam.ground([[320.0, 150.0]])).all()   # above the horizon: not on the board
    # the same picture at 1280 x 720 gives the same ground point
    assert np.allclose(cam.ground([[2 * vo.LENS_CX, 600.0]], 1280), cam.ground([[vo.LENS_CX, 300.0]], 640))


def test_fisheye_bearings_bend_more_than_a_pinhole_at_the_side():
    cam = vo.FisheyeCamera(0.032, 0.035, horizon_row=vo.LENS_CY)   # level camera
    r = cam.level_rays([[600.0, vo.LENS_CY]])
    az = math.degrees(math.atan2(r[0, 0], r[0, 2]))
    pinhole = math.degrees(math.atan((600.0 - vo.LENS_CX) / vo.LENS_F))
    assert az > pinhole + 3.0                            # the wide lens: a side pixel is a wider angle


def _scene(psi, d, side=0.0, n=60, seed=1):
    rng = np.random.default_rng(seed)
    az = rng.uniform(-0.9, 0.9, n) + side
    r = rng.uniform(0.4, 2.5, n)
    el = rng.uniform(0.05, 0.5, n)
    X = np.column_stack([r * np.sin(az), -r * np.tan(el), r * np.cos(az)])
    cf = 0.035
    c = np.array([-d * math.sin(psi / 2) - cf * math.sin(psi), 0, d * math.cos(psi / 2) + cf * math.cos(psi) - cf])
    M = np.array([[math.cos(psi), 0, math.sin(psi)], [0, 1, 0], [-math.sin(psi), 0, math.cos(psi)]])
    X2 = (M @ (X - c).T).T
    return X / np.linalg.norm(X, axis=1, keepdims=True), X2 / np.linalg.norm(X2, axis=1, keepdims=True)


@pytest.mark.parametrize("psi,side", [(0.0, 0.6), (0.03, 0.0), (-0.05, -0.5)])
def test_epipolar_yaw_removes_the_parallax_of_driving_forward(psi, side):
    b1, b2 = _scene(psi, 0.007, side)
    plain = float(np.median(np.arctan2(b2[:, 0], b2[:, 2]) - np.arctan2(b1[:, 0], b1[:, 2])))
    est = vo.yaw_epipolar(b1, b2, 0.007, 0.035, plain)
    assert abs(est - psi) < 1e-4 < abs(plain - psi)


def test_travel_uses_no_command_and_keeps_reverse():
    tr = vo.TravelVO()
    assert tr.update(0.04, 0.5, -0.006, True) == pytest.approx(-0.006)   # reverse kept; command 0.5 m ignored
    assert tr.update(0.04, 0.5, None, True) == pytest.approx(-0.006)     # a gap: the last measured speed
    for _ in range(10):
        step = tr.update(0.04, 0.5, None, True)
    assert step == 0.0                                                   # after 0.3 s: nothing, not the command


class _Learner:
    def __init__(self):
        self.project = lambda p: np.column_stack([np.ones(len(p)) * 0.2, np.zeros(len(p))])
        self.heading = RoomHeading(165)
        self.forward = GroundForward(self.project)
        self.travel = TravelEstimate()


@pytest.mark.parametrize("variant", vo.VARIANTS)
def test_each_variant_installs_on_a_room_map(variant):
    L = _Learner()
    vo.install(L, variant)
    level = vo.VARIANTS.index(variant)
    assert isinstance(L.forward, vo.GroundForwardVO) == (level >= 1)
    assert isinstance(L.heading, vo.RoomHeadingVO) == (level >= 2)
    assert isinstance(L.travel, vo.TravelVO) == (level >= 3)
    if level >= 2:
        assert L.heading.epipolar == (variant == "epipolar")


def test_baseline_classes_are_unchanged():
    # the room map's own channels are the baseline: the pinhole room camera and its fitted gain stay
    from mobilcar import room_map
    assert (room_map.ROOM_F_PX, room_map.ROOM_YAW_GAIN, room_map.ROOM_CX) == (292.42, 1.1935, 343.5)
    assert vo.RoomHeadingVO.__mro__[1] is RoomHeading and vo.GroundForwardVO.__mro__[1] is GroundForward


def test_gt_chord_length_ignores_jitter():
    import odometry_eval as ev
    t = np.linspace(0, 2 * math.pi, 2000)
    x, y = 0.12 * np.cos(t), 0.12 * np.sin(t)                         # a 12 cm circle, 75.4 cm round
    rng = np.random.default_rng(0)
    xn, yn = x + rng.normal(0, 0.002, len(t)), y + rng.normal(0, 0.002, len(t))
    raw = np.sum(np.hypot(np.diff(xn), np.diff(yn)))
    chord = ev.chord_length(xn, yn)[-1]
    true = 2 * math.pi * 0.12
    assert raw > 1.5 * true                                           # frame-to-frame jitter adds a lot
    assert abs(chord - true) / true < 0.02


def test_gt_board_corners_from_edge_points():
    import odometry_gt as gt
    rng = np.random.default_rng(0)
    corners = np.array([[10.0, 20.0], [300.0, 40.0], [290.0, 450.0], [5.0, 430.0]])
    pts = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        s = rng.uniform(0.1, 0.9, 150)[:, None]
        pts.append(a + s * (b - a) + rng.normal(0, 0.5, (150, 2)))
    found, H = gt.fit_board(np.vstack(pts), (70, 100))
    assert min(np.min(np.linalg.norm(found - c, axis=1)) for c in corners) < 2.0
    assert max(np.min(np.linalg.norm(found - c, axis=1)) for c in corners) < 2.0
