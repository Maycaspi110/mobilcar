import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import odometry_arc as arc


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_quarter_circle(direction, side):
    d = direction * side * math.radians(6)
    x = side * .1 * math.sin(d)
    pose = (0.,)*4
    for _ in range(15):
        pose = arc.advance(pose, x, d)
    assert pose == pytest.approx((direction*.1, side*.1, d*15, .05*math.pi))


def test_straight_reverse():
    assert arc.advance((0.,)*4, -.01, 0) == (-.01, 0., 0., .01)


@pytest.mark.parametrize("angle", [-4, 0, 4])
def test_fit(angle):
    d = math.radians(angle)
    c, s = math.cos(d), math.sin(d)
    q = np.random.default_rng(34).uniform([.19, -.1], [.25, .1], (30, 2))
    p = q @ np.array([[c, s], [-s, c]]) + [.1*s, .1*(1-c)]
    q[:7, 1] += .035
    q[7] = np.nan
    assert arc.ground_fit(p, q) == pytest.approx((d, 22))
    assert arc.ground_fit(p[:5], q[:5]) is None
    assert arc.ground_fit(p[8:9].repeat(20, 0), q[8:9].repeat(20, 0)) is None
    assert arc.blend(d, None) == d
    assert arc.blend(d, (d+.04, 22)) == d
    assert arc.blend(d+.01, (d, 22)) == pytest.approx(d+.008)


def test_yaw_gap(tmp_path):
    t = np.arange(0, 3.01, .05)
    path = tmp_path/"track.csv"
    arc.ev.save_track([(a, i, 0, 0, 2*a, 0) for i, a in enumerate(t)], path)
    gt = tmp_path/"gt.csv"
    np.savetxt(gt, np.column_stack([t, t, t, -2*t, abs(t-1.5)>.4]), delimiter=",",
               header="t,x_cm,y_cm,yaw_rad,ok", comments="")
    report = arc.yaw_errors(path, gt, 0., (0., 3.))
    assert 0 < report["overlapping_windows"] <= 4
    assert report["rmse_deg"] < 1e-8
