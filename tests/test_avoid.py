"""Final project: an object on the road: slow down, stop, plan a way round it (mobilcar/avoid.py), reverse bytes."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import sim_bypass  # noqa: E402

from mobilcar.avoid import AvoidConfig, ObstacleAvoider, plan_bypass  # noqa: E402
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


FAR = [BoardObstacle(100, 200, 110, False, 0.2, 0.6)]          # in the path, not near yet


def test_default_stops_brakes_and_waits_until_the_object_is_taken_away():
    av = ObstacleAvoider()
    rows, t = _run(av, 0.0, 2.0, [])
    rows, t = _run(av, t, t + 0.12, NEAR)                          # 3 frames: confirmed
    assert av.state == "STOP" and rows[-1][3] < 0                  # moving: a short brake first
    rows, t = _run(av, t, t + 3.0, NEAR)                           # still there: it looks, then stays stopped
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


def test_plan_backs_up_when_the_object_is_too_close_and_not_when_there_is_room():
    c = AvoidConfig()
    close = plan_bypass(5.0, -3.5, 3.5, -1, c)                      # right at the bumper
    assert close is not None and close.back_cm > 0 and close.steps[0].direction < 0
    far = plan_bypass(20.0, -1.5, 1.5, -1, c)
    assert far is not None and far.back_cm == 0 and far.side == -1
    assert [s.what for s in far.steps] == ["out", "straighten", "past it", "back in", "level"]
    assert far.steps[0].steer < 0 and far.steps[1].steer > 0       # left round it: out left, straighten right


def test_bypass_in_closed_loop_never_touches_the_object_and_comes_back_to_the_lane():
    # tests/sim_bypass.py: camera delay, a car faster / slower than it thinks, the object off the middle
    for lat, vf, rf, oy in [(0.3, 1.0, 1.0, 0.0), (0.5, 1.3, 0.9, -3.0), (0.5, 0.75, 1.1, 3.0),
                            (0.4, 1.0, 1.0, 1.5), (0.5, 1.3, 1.0, 0.0)]:
        # 20 s: stopped 2 cm from it, it backs up first (a slow car with a slow camera needs ~16 s to be back)
        r = sim_bypass.run(obj_y=oy, v_factor=vf, latency=lat, r_factor=rf, seconds=20.0)
        assert not r["hit"] and r["passed"], (lat, vf, rf, oy, r["final"])
        assert abs(r["final"][1]) < 2.0 and abs(r["final"][2]) < 10.0  # back in the lane, straight
        # it stopped at least 2 cm before it (30-12: it now comes up to 2 cm; with a camera delay of 0.5 s, more than
        # the 0.2-0.3 s measured on the car, it comes closer but never touches it)
        assert r["min_gap"] >= (2.0 if lat <= 0.4 else 0.5), (lat, vf, r["min_gap"])


def test_going_round_stays_inside_the_track():
    # 28-12 18:47 the car went round off the board. The car in its lane (solid line 5.8 cm left, the far solid line
    # 17.4 cm right, the dashes between): it goes round on the right, its body never over a solid line.
    for lat, vf, oy in [(0.3, 1.0, 0.0), (0.5, 1.3, -1.0), (0.5, 0.75, 1.0)]:
        r = sim_bypass.run(obj_y=oy, v_factor=vf, latency=lat, road=(-5.8, 17.4))
        assert not r["hit"] and r["passed"], (lat, vf, oy, r["final"], r["plan"])
        assert r["body"][0] >= -5.8 and r["body"][1] <= 17.4, r["body"]
        assert "right" in r["plan"]
    # a track too narrow to go round inside it: it waits, it does not leave the track or touch the object
    r = sim_bypass.run(obj_y=0.0, road=(-5.8, 5.8))
    assert not r["hit"] and not r["passed"]
    assert r["body"][0] >= -5.8 and r["body"][1] <= 5.8


def test_stop_only_never_moves_towards_the_object():
    r = sim_bypass.run(go_around=False, latency=0.3, v_factor=1.3)
    assert not r["hit"] and not r["passed"] and r["min_gap"] >= 2.0 and r["states"][-1] == "HOLD"
    r = sim_bypass.run(go_around=False, latency=0.5, v_factor=1.3)     # a slow camera and a fast car: closer
    assert not r["hit"] and not r["passed"] and r["min_gap"] >= 0.5 and r["states"][-1] == "HOLD"


def test_blocked_after_max_tries():
    av = ObstacleAvoider(AvoidConfig(max_tries=0, go_around=True))
    _, t = _run(av, 0.0, 1.0, [])
    _, t = _run(av, t, t + 3.0, NEAR)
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


def test_blocked_looks_again_and_goes_round_when_a_way_is_found():
    # 28-12 21:26: the first look found no way round (a false edge beside the car) and it waited a minute
    def obj(rl):
        return [BoardObstacle(280, 360, 350, True, 0.3, 0.3, 7.0, -2.5, 2.8, rl, 99.0)]
    av = ObstacleAvoider(AvoidConfig(go_around=True, retry_s=2.0))
    _, t = _run(av, 0.0, 1.0, [])
    for _ in range(80):
        av.update(t, 50, 15, obj(-3.4)); av.wait_plan(); t += 0.04
        if av.state == "BLOCKED":
            break
    assert av.state == "BLOCKED"
    for _ in range(150):
        av.update(t, 50, 0, obj(-99.0)); av.wait_plan(); t += 0.04
        if av.state == "BYPASS":
            break
    assert av.state == "BYPASS"


def test_goes_round_when_the_speed_controller_starts_backing_up_late():
    # 29-12: on the real car backing up starts ~1-1.5 s after it is told to (28-12 21:26: 0.8 s of reverse and the
    # object stayed at 6.3 cm). The camera's "moving" times the way back; the object on either side, in its lane.
    for oy, road, side in ((0.0, (-19.8, 8.2), "left"), (0.0, (-8.2, 19.8), "right"), (2.5, (-19.8, 8.2), "left"),
                           (-2.5, (-8.2, 19.8), "right")):
        r = sim_bypass.run(obj_y=oy, road=road, latency=0.4, seconds=20.0, back_delay=1.2, fwd_delay=0.2,
                           motion=True)
        assert not r["hit"] and r["passed"], (oy, road, r["plan"], r["final"])
        assert r["min_gap"] >= 2.0 and road[0] <= r["body"][0] and r["body"][1] <= road[1], (r["min_gap"], r["body"])
        assert side in r["plan"] and abs(r["final"][1]) < 2.0


def test_detector_sees_the_car_move():
    det = BoardObstacleDetector()
    still = np.full((360, 640, 3), (205, 117, 191), np.uint8)
    cv2.line(still, (100, 300), (500, 120), (30, 30, 30), 6)
    for _ in range(3):
        det.detect(still)
    assert not det.moving
    for k in range(3):
        det.detect(np.roll(still, 25 * (k + 1), axis=1))
    assert det.moving


DATA = ROOT / "tests" / "data" / "obstacles"


def _near_in(path) -> bool:
    det = BoardObstacleDetector()
    det.wheel = float(path.stem.rsplit("_w", 1)[1])                  # the steering of that frame (the strip bends)
    img = cv2.imread(str(path))
    for _ in range(12):                                              # it learns the board's colour over a few frames
        obs = det.detect(img)
    return any(o.near for o in obs)


def test_the_lamps_sheen_on_the_board_is_not_an_object():
    # 30-12 09:44: the car stopped twice (25.7 s, 47.4 s: the same place on both laps) with nothing on the road:
    # the ceiling lamp shining on the board. Real objects (the white earbuds case, 28-12) are still found.
    glare = sorted(DATA.glob("glare_*.jpg"))
    real = sorted(DATA.glob("earbuds_*.jpg")) + sorted(DATA.glob("object_*.jpg"))
    assert len(glare) == 5 and len(real) == 4
    assert [p.name for p in glare if _near_in(p)] == []
    assert [p.name for p in real if not _near_in(p)] == []


def test_detector_ignores_a_bright_pale_patch_but_finds_a_white_box():
    img = np.full((360, 640, 3), (205, 117, 191), np.uint8)          # the board's pink (BGR)
    img[:150] = (120, 125, 130)
    sheen = img.copy()
    cv2.ellipse(sheen, (320, 260), (70, 40), 0, 0, 360, (240, 205, 235), -1)   # the board, washed out by a lamp
    det = BoardObstacleDetector()
    for _ in range(5):
        assert not any(o.near for o in det.detect(sheen))
    box = img.copy()
    cv2.rectangle(box, (260, 150), (380, 300), (235, 235, 235), -1)  # a white box (the earbuds case is white)
    det = BoardObstacleDetector()
    for _ in range(5):
        obs = det.detect(box)
    assert obs and obs[0].near


def test_it_comes_up_to_2_cm_from_the_object_and_not_closer():
    # 30-12: stop 2 cm before the object, not as soon as it is "near" (16.5 cm). The camera's delay 0.2-0.3 s
    # (measured), the car as fast as it thinks, or faster / slower; never touching it.
    for lat, vf in ((0.2, 1.0), (0.3, 1.0), (0.3, 1.3), (0.3, 0.75)):
        r = sim_bypass.run(latency=lat, v_factor=vf, go_around=False)
        assert not r["hit"] and 2.0 <= r["min_gap"] <= 4.5, (lat, vf, r["min_gap"])
    r = sim_bypass.run(latency=0.5, v_factor=1.3, go_around=False)  # a much slower camera: closer, still no touch
    assert not r["hit"] and r["min_gap"] >= 0.5


def test_it_backs_up_only_into_the_stretch_it_has_just_driven():
    # 31-12: the front camera cannot see behind; the only space known free is where the car has just been. The
    # object right after the start (12-20 cm driven): any backing up stays inside that stretch, less 3 cm.
    for obj_x in (22.0, 30.0, 60.0):
        r = sim_bypass.run(obj_x=obj_x, latency=0.3)
        first_stop = next(i for i, s in enumerate(r["states"]) if s != "DRIVE")
        driven = r["trace"][first_stop][4]                                      # x when it stopped
        assert not r["hit"], obj_x
        assert r["back"] <= max(0.0, min(driven, 40.0) - 3.0) + 1.5, (obj_x, driven, r["back"], r["plan"])


def test_the_planner_respects_the_room_behind():
    c = AvoidConfig(go_around=True)
    assert plan_bypass(4.0, -3.0, 3.0, -1, c).back_cm == 6.0          # 4 cm ahead: it backs up 6 cm
    assert plan_bypass(4.0, -3.0, 3.0, -1, c, max_back=6.0).back_cm == 6.0
    assert plan_bypass(4.0, -3.0, 3.0, -1, c, max_back=5.0) is None   # less room behind than it needs: no plan
    assert plan_bypass(20.0, -3.0, 3.0, -1, c, max_back=0.0).back_cm == 0.0   # room in front: no backing up


def test_it_says_why_it_does_not_go_round():
    av = ObstacleAvoider(AvoidConfig(go_around=True))
    assert av._make_plan(4.0, -3.0, 3.0, -1, (-5.8, 17.4), 0.0) is None
    assert av.block_reason == "needs 6 cm of reverse, only 0 cm behind known free (the stretch it just drove)"
    av2 = ObstacleAvoider(AvoidConfig(go_around=True))
    assert av2._make_plan(20.0, -3.0, 3.0, -1, (-5.8, 5.8), float("inf")) is None
    assert av2.block_reason.startswith("no room inside the road: free beside it left 3 cm, right 3 cm")
    r = sim_bypass.run(obj_y=0.0, road=(-5.8, 5.8))              # a narrow track: it waits, it does not touch it
    assert r["states"][-1] in ("BLOCKED", "LOOK", "PLAN") and not r["hit"]
    av3 = ObstacleAvoider(AvoidConfig(go_around=False))
    _, t = _run(av3, 0.0, 1.0, [])
    _run(av3, t, t + 3.0, NEAR)
    assert av3.state == "HOLD" and "switched off" in av3.reason


def test_the_obstacle_distance_is_from_the_bumper():
    av = ObstacleAvoider(AvoidConfig())
    o = BoardObstacle(100, 200, 150, False, 0.2, 0.6, 12.0, -2.0, 2.0)
    av.update(0.0, 50.0, 15.0, [o])
    c = av.cfg
    assert abs(av.obstacle_cm - (12.0 - (c.front_cm - c.cam_x_cm))) < 1e-6 and not av.obstacle_est
    av.update(0.04, 50.0, 15.0, [])
    assert av.obstacle_cm is None


def test_the_camera_turn_is_off_by_default_and_still_goes_round_when_on():
    """31-12: the turn measured by the camera ends the turning steps only when switched on (off by default: the sim
    matrix fails fewer cases timed for an object that comes into view on the way)."""
    from mobilcar.avoid import AvoidConfig
    import sim_bypass as sb
    assert AvoidConfig().heading_feedback is False
    r = sb.run(obj_y=0.0, obj_x=60, latency=0.3, cfg=AvoidConfig(go_around=True, heading_feedback=True))
    assert r["passed"] and not r["hit"], r.get("plan_seen")
    assert r["heading_ends"], "the camera's turn ended no turning step"
