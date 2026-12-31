"""31-12: the app's Obstacle Distance / Driving State / Lane Deviation (measured, never a command)."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mobilcar.avoid import AvoidConfig, ObstacleAvoider, Plan, Step  # noqa: E402
from mobilcar.city import CityState  # noqa: E402
from mobilcar.drive_state import driving_state  # noqa: E402
from mobilcar.lane_metrics import camera, deviation_stats, lane_deviation_cm  # noqa: E402


def to_pixels(ground, width=640):
    """Board points (forward, left m from the rear axle) -> fisheye pixels: the inverse of FisheyeCamera.ground."""
    cam = camera()
    g = np.asarray(ground, float)
    right, down, fwd = -g[:, 1], np.full(len(g), cam.h), g[:, 0] - cam.cf
    a = cam.pitch                                   # level -> camera (inverse of level_rays' rotation)
    y = down * math.cos(a) + fwd * math.sin(a)
    z = -down * math.sin(a) + fwd * math.cos(a)
    n = np.column_stack([right / z, y / z]).reshape(-1, 1, 2)
    return cv2.fisheye.distortPoints(n, cam.K(width), cam.D).reshape(-1, 2)


def lane(offset_left_m, slope=0.0, width=640):
    fwd = np.linspace(0.09, 0.28, 12)
    px = to_pixels(np.column_stack([fwd, offset_left_m + slope * fwd]), width)
    return np.column_stack([px[:, 1], px[:, 0], np.ones(len(px))])   # (row, column, evidence)


def test_lane_deviation_sign_and_size():
    assert abs(lane_deviation_cm(lane(0.0), "TRACKING", 0.9, 640)) < 0.2
    d = lane_deviation_cm(lane(0.02), "TRACKING", 0.9, 640)          # the lane centre 2 cm to the LEFT
    assert abs(d - 2.0) < 0.3                                        # = the car 2 cm RIGHT of it: +
    d = lane_deviation_cm(lane(-0.015, slope=0.1), "TRACKING", 0.9, 640)
    assert abs(d - (-1.5 + 0.1 * 1.75)) < 0.3                        # taken at the car's centre (1.75 cm ahead)
    assert abs(lane_deviation_cm(lane(0.02, width=320), "TRACKING", 0.9, 320) - 2.0) < 0.3


def test_lane_deviation_is_na_when_not_reliable():
    assert lane_deviation_cm(lane(0.0), "HOLD", 0.9, 640) is None
    assert lane_deviation_cm(lane(0.0), "TRACKING", 0.2, 640) is None
    assert lane_deviation_cm(lane(0.0)[:2], "TRACKING", 0.9, 640) is None
    assert lane_deviation_cm(None, "TRACKING", 0.9, 640) is None
    assert deviation_stats([None, None])["measured"] == 0
    s = deviation_stats([1.0, -1.0, None, 3.0])
    assert s["measured"] == 3 and abs(s["rmse_cm"] - math.sqrt(11 / 3)) < 1e-9 and s["max_abs_cm"] == 3.0


def test_driving_state_follows_the_drive_priorities():
    av = ObstacleAvoider(AvoidConfig(go_around=True))
    assert driving_state("TRACKING", 15.0, "", av) == ("LANE FOLLOWING", "following the right lane")
    assert driving_state("TRACKING", 0.0, "red light", av) == ("STOPPED", "red light")
    av.state, av.reason = "BYPASS", "going round: out (round it on the left)"
    av.plan = Plan(-1, [Step(-1, 1, 5, "out"), Step(1, 1, 5, "back in")])
    av.step_i = 0
    assert driving_state("TRACKING", 15.0, "", av)[0] == "GOING ROUND"
    av.step_i = 1
    assert driving_state("TRACKING", 15.0, "", av)[0] == "RETURNING TO LANE"
    assert driving_state("TRACKING", 0.0, "pedestrian crossing", av) == ("STOPPED", "pedestrian crossing")
    av.state, av.reason, av.block_reason = "BLOCKED", "road blocked: waiting (no room inside the road)", "no room"
    assert driving_state("TRACKING", 0.0, "", av) == ("WAITING", "road blocked: waiting (no room inside the road)")
    av.state, av.reason = "DRIVE", "object ahead: slow"
    assert driving_state("TRACKING", 13.0, "", av) == ("SLOWING", "object ahead: slow")
    assert driving_state("LOST", 0.0, "", None)[0] == "STOPPED"


def test_the_app_shows_the_three_readings():
    from tools.city_app import PAGE
    for i in ("m_obs", "m_state", "m_dev", "m_nob"):
        assert f'id="{i}"' in PAGE
    city = CityState()
    city.set_metrics({"obstacle_cm": 4.2, "lane_dev_cm": None, "drive_state": "WAITING",
                      "no_bypass_reason": "needs 6 cm of reverse, only 0 cm behind known free"})
    m = city.status()["metrics"]
    assert m["obstacle_cm"] == 4.2 and m["lane_dev_cm"] is None and "reverse" in m["no_bypass_reason"]
