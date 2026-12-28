"""Final project: stop for an object on the road, back up, go around (mobilcar/avoid.py) and reverse bytes."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from mobilcar.avoid import AvoidConfig, ObstacleAvoider  # noqa: E402
from mobilcar.car_link import asg4_bytes  # noqa: E402
from mobilcar.config import CarConfig  # noqa: E402
from mobilcar.obstacle_detector import BoardObstacle, BoardObstacleDetector  # noqa: E402

NEAR = [BoardObstacle(100, 200, 150, True, 0.2, 0.6)]          # more free road on the right


def _run(av, t0, t1, obstacles, wheel=60.0, speed=16.0, dt=0.04):
    out, t = [], t0
    while t < t1 - 1e-9:
        out.append((round(t, 2), av.state, *av.update(t, wheel, speed, obstacles)))
        t += dt
    return out, t


ROUND = AvoidConfig(go_around=True, brake_s=0.0)                 # the stop / back up / go round version
FAR = [BoardObstacle(100, 200, 110, False, 0.2, 0.6)]          # in the path, not near yet


def test_default_stops_brakes_and_waits_until_the_object_is_taken_away():
    av = ObstacleAvoider()
    rows, t = _run(av, 0.0, 2.0, [])
    rows, t = _run(av, t, t + 0.12, NEAR)                          # 3 frames: confirmed
    assert av.state == "STOP" and rows[-1][3] < 0                  # moving: a short brake first
    rows, t = _run(av, t, t + 3.0, NEAR)                           # still there: it stays stopped
    assert av.state == "HOLD" and all(r[3] <= 0 for r in rows)
    assert all(r[3] == 0.0 for r in rows if r[0] >= rows[0][0] + 0.2)   # no backing up, no going round
    rows, t = _run(av, t, t + 0.4, [])                             # taken away: it drives on, slowly at first
    assert av.state == "DRIVE" and rows[-1][3] == AvoidConfig().caution_speed
    rows, t = _run(av, t, t + 1.2, [])
    assert rows[-1][3] == 16.0


def test_an_object_further_away_slows_it_down():
    av = ObstacleAvoider()
    rows, t = _run(av, 0.0, 0.2, FAR)
    assert rows[0][3] == 16.0 and rows[-1][3] == AvoidConfig().caution_speed and av.state == "DRIVE"
    rows, t = _run(av, t + 1.5, t + 1.7, [])                       # not seen for a while: normal speed again
    assert rows[-1][3] == 16.0


def test_drive_stop_back_wait_and_go_on_when_the_road_is_cleared():
    av = ObstacleAvoider(ROUND)
    rows, t = _run(av, 0.0, 2.0, [])                               # driving: history of wheel 60
    assert all(r[3] == 16.0 for r in rows)
    rows, t = _run(av, t, t + 0.12, NEAR)                          # 3 frames: confirmed
    assert av.state == "STOP" and rows[-1][3] == 0.0
    rows, t = _run(av, t, t + 0.7, NEAR)
    assert av.state == "BACK"
    rows, t = _run(av, t, t + 0.5, NEAR)
    back = rows[int(0.3 / 0.04):]                                 # after the speed controller's tap
    assert all(r[3] < 0 for r in back) and all(r[2] == 60.0 for r in back)   # backwards, the same wheel
    rows, t = _run(av, t, t + 0.6, NEAR)
    assert av.state == "WAIT"
    rows, t = _run(av, t, t + 1.2, [])                             # someone took it away
    assert av.state == "DRIVE" and rows[-1][3] == 16.0


def test_still_there_goes_round_on_the_freer_side_and_back_to_the_lane():
    av = ObstacleAvoider(ROUND)
    _, t = _run(av, 0.0, 2.0, [])
    rows, t = _run(av, t, t + 3.0, NEAR)                            # stop, back, wait: still there
    assert av.state == "AROUND"
    c = ROUND
    rows, t = _run(av, t, av.t0 + c.out_s - 0.05, NEAR)             # going out: the same object does not stop it
    assert av.state == "AROUND" and all(r[2] > 50 and r[3] > 0 for r in rows)   # right: freer
    rows, t = _run(av, t, t + c.pass_s + c.in_s + 0.2, [])
    assert av.state == "DRIVE"
    assert any(r[2] < 50 for r in rows)                              # steered back in


def test_blocked_after_max_tries():
    av = ObstacleAvoider(AvoidConfig(max_tries=1, go_around=True, brake_s=0.0))
    _, t = _run(av, 0.0, 1.0, [])
    _, t = _run(av, t, t + 3.0, NEAR)                                # 1st try ... going round
    _, t = _run(av, t, t + 2.0, NEAR)                                # blocked again after going out
    assert av.state == "BLOCKED" and av.update(t, 60, 16, NEAR) == (50.0, 0.0)


def test_reverse_bytes_only_when_switched_on():
    cfg = CarConfig(command_map="asg4")
    assert asg4_bytes(cfg, 50, -45)[1] == 0x80                       # default: never below 0x80
    cfg.asg_reverse_max = 30
    ch2 = asg4_bytes(cfg, 50, -45)[1]
    assert 0x80 - 30 <= ch2 < 0x80 - cfg.asg_throttle_deadzone
    assert asg4_bytes(cfg, 50, 16)[1] > 0x80 and asg4_bytes(cfg, 50, 0)[1] == 0x80


def test_detector_finds_a_box_on_a_pink_board_and_not_the_lines():
    img = np.full((360, 640, 3), (205, 117, 191), np.uint8)          # the board's pink (BGR)
    img[:150] = (120, 125, 130)                                      # wall / floor far away
    cv2.line(img, (320, 359), (320, 200), (30, 25, 30), 8)           # a dash in the middle: not an object
    det = BoardObstacleDetector()
    for _ in range(3):
        assert det.detect(img) == []
    cv2.rectangle(img, (260, 150), (380, 300), (40, 200, 240), -1)   # a yellow box standing on the road
    obs = det.detect(img)
    assert obs and obs[0].near and 240 <= obs[0].x0 <= 280 and obs[0].y_base >= 280
