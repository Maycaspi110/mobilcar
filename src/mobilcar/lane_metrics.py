"""Lane deviation (31-12, the city app and the run report): how far the car's centre is from the centre of the lane
it drives in (the right lane), in cm, from the lane detector's centre points and the calibrated camera.

The detector (ASG4) gives the lane's centre as image points (row, column, evidence). The calibrated fisheye camera
(mobilcar.odometry_vo.FisheyeCamera: S13b lens, 3.2 cm high, 3.5 cm ahead of the rear axle, May's ruler) puts them
on the board (forward, left metres from the rear axle). A straight line through the points 7.5-30 cm ahead, taken
at the car's centre (1.75 cm ahead of the rear axle), gives the lane centre's offset there.

Sign: + = the car is to the RIGHT of the lane's centre, - = to the left. None (shown as n/a) when the detection is
not reliable: the drive is not tracking the lane, the confidence is low, or too few points span too short a stretch.
It is measured, not a correction: nothing here changes a command.
"""
from __future__ import annotations

import numpy as np

CAR_CENTRE_M = 0.0175        # the car's centre ahead of the rear axle ((front 5.5 - rear 2.0) / 2 cm)
NEAR_M, FAR_M = 0.075, 0.30  # the stretch of the board the points are taken from (the detector's reliable band)
MIN_CONF = 0.42              # as the room map's lane measurement (demo18.Demo18Drive.measure)
MIN_POINTS = 3
MIN_SPAN_M = 0.04
MAX_ABS_M = 0.12             # further off than this is not a lane-centre reading (a wrong line)

_cam = None


def camera():
    global _cam
    if _cam is None:
        from .odometry_vo import FisheyeCamera, car_measured
        m = car_measured()
        _cam = FisheyeCamera(m.get("camera_height_cm", 3.2) / 100, m.get("camera_ahead_of_rear_axle_cm", 3.5) / 100)
    return _cam


def lane_deviation_cm(points, state: str, confidence: float, width: int, cam=None) -> float | None:
    """points: the detector's lane-centre points (row, column, evidence) in a picture `width` pixels wide (16:9)."""
    if points is None or state != "TRACKING" or confidence < MIN_CONF:
        return None
    pts = np.asarray(points, float)
    if pts.ndim != 2 or len(pts) < MIN_POINTS:
        return None
    g = (cam or camera()).ground(pts[:, [1, 0]], width)
    ok = np.isfinite(g).all(axis=1) & (g[:, 0] >= NEAR_M) & (g[:, 0] <= FAR_M) & (np.abs(g[:, 1]) <= 0.17)
    if pts.shape[1] > 2:
        ok &= pts[:, 2] >= 0.8
    g = g[ok]
    if len(g) < MIN_POINTS or np.ptp(g[:, 0]) < MIN_SPAN_M:
        return None
    b, a = np.polyfit(g[:, 0], g[:, 1], 1)                 # left offset = a + b * forward
    left = a + b * CAR_CENTRE_M                              # where the lane centre is, at the car's centre
    if abs(left) > MAX_ABS_M:
        return None
    return float(left * 100.0)                               # centre to the left of the car = the car is right: +


def deviation_stats(values) -> dict:
    """mean / mean |.| / max |.| / RMSE (cm) over the frames that had a reading, and the share of frames that had."""
    v = np.array([x for x in values if x is not None], float)
    n = len(values)
    if not len(v):
        return {"frames": n, "measured": 0, "share": 0.0}
    return {"frames": n, "measured": int(len(v)), "share": len(v) / max(1, n), "mean_cm": float(v.mean()),
            "mean_abs_cm": float(np.abs(v).mean()), "max_abs_cm": float(np.abs(v).max()),
            "rmse_cm": float(np.sqrt(np.mean(v ** 2))), "sd_cm": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
