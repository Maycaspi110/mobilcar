"""Final project (branch The-finel-project): the simulated city (src/mobilcar/city.py) and its
traffic-control app (tools/city_app.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mobilcar.city import GREEN, RED, YELLOW, CityConfig, CityState  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_green_changes_nothing_red_stops():
    city = CityState(clock=Clock())
    assert city.apply(60.0, 20.0) == (60.0, 20.0, "")
    city.command(RED)
    assert city.apply(60.0, 20.0) == (60.0, 0.0, "red light")


def test_yellow_and_slow_zone_only_lower_the_speed():
    city = CityState(CityConfig(yellow_speed=13.0, slow_zone_speed=15.0), clock=Clock())
    city.command(YELLOW)
    assert city.apply(50.0, 20.0)[1:] == (13.0, "yellow light")
    assert city.apply(50.0, 10.0)[1:] == (10.0, "")          # never raises the speed
    city.command(GREEN)
    city.command("slow")
    assert city.apply(50.0, 20.0)[1:] == (15.0, "slow zone")
    city.command("slow")                                       # the button toggles
    assert city.apply(50.0, 20.0)[1:] == (20.0, "")


def test_pedestrian_stops_the_car_until_crossed():
    clk = Clock()
    city = CityState(CityConfig(pedestrian_s=4.0), clock=clk)
    city.command("pedestrian")
    assert city.apply(50.0, 20.0)[1:] == (0.0, "pedestrian crossing")
    clk.t += 3.9
    assert city.apply(50.0, 20.0)[1] == 0.0
    clk.t += 0.2
    assert city.apply(50.0, 20.0)[1:] == (13.0, "driving on slowly")   # gently at first ...
    clk.t += 1.6
    assert city.apply(50.0, 20.0)[1:] == (20.0, "")                    # ... then as before


def test_emergency_beats_everything_and_reset_clears():
    city = CityState(clock=Clock())
    city.command("emergency")
    city.command(GREEN)
    assert city.apply(50.0, 20.0)[1:] == (0.0, "emergency stop")
    city.command("reset")
    assert city.apply(50.0, 20.0)[1:] == (13.0, "driving on slowly")
    city.clock.t += 1.6
    assert city.apply(50.0, 20.0)[1:] == (20.0, "")


def test_timer_cycles_green_yellow_red():
    clk = Clock()
    city = CityState(CityConfig(cycle_green_s=10, cycle_yellow_s=2, cycle_red_s=5), clock=clk)
    city.command("timer")
    seen = []
    for dt in (0.0, 9.9, 0.2, 2.0, 4.8, 0.2):   # 0, 9.9, 10.1, 12.1, 16.9, 17.1 s
        clk.t += dt
        city.apply(50.0, 20.0)
        seen.append(city.light)
    assert seen == [GREEN, GREEN, YELLOW, RED, RED, GREEN]


def test_unknown_command_is_refused():
    with pytest.raises(ValueError):
        CityState().command("blue")


def test_app_buttons_status_and_video():
    from fastapi.testclient import TestClient
    from tools.city_app import CityApp

    city = CityState(clock=Clock())
    app = CityApp(city)
    c = TestClient(app.app)
    assert "City Traffic Control" in c.get("/").text
    assert c.post("/city/red").json()["light"] == RED
    assert c.post("/city/nope").status_code == 400
    city.apply(70.0, 18.0, "TRACKING")
    car = c.get("/status").json()["car"]
    assert car == {"wheel": 70.0, "speed": 0.0, "state": "TRACKING", "reason": "red light", "light": RED}
    app.publish(np.zeros((36, 64, 3), np.uint8))
    assert app._jpeg is not None and app._jpeg[:2] == b"\xff\xd8"     # a JPEG for /video


def test_drive_loop_stops_on_red_light():
    """tools/pink30/drive.py --city: on a recorded frame the drive loop sends speed 0 on red, and the log says why."""
    import cv2
    from mobilcar import asg_engine
    from mobilcar.config import load_config
    from tools.pink30 import drive as d30

    runs = sorted((ROOT / "outputs").glob("run_*/original.mp4"))
    if not runs:
        pytest.skip("no recorded run in outputs/")
    cap = cv2.VideoCapture(str(runs[-1]))
    frames = [cap.read()[1] for _ in range(30)]
    cap.release()
    if any(f is None for f in frames):
        pytest.skip("recorded run too short")
    cfg_path = ROOT / "config" / "steady_drive.json"
    d30._install_demo9(cfg_path)
    city = CityState(clock=Clock())
    pipe = d30.Demo30Pipeline(asg_engine.make_pipeline(load_config(cfg_path)), threaded_map=False,
                              enable_map=False, city=city)
    for k, f in enumerate(frames[:20]):
        pipe.step(f, k * 0.04, render=False)
    city.command(RED)
    res = pipe.step(frames[20], 0.8, render=True)
    assert res.command.speed == 0.0 and pipe.city_reason == "red light"
    assert pipe.rows[-1][-1] == 0.0                                    # the log has the speed the car got


# ---------------------------------------------------------------- the city simulator (tools/city_sim.py)
def _sim(clock=None):
    from tools.city_sim import CitySim
    city = CityState(clock=clock) if clock else CityState()
    return city, CitySim(city)


def _drive(sim, seconds):
    for _ in range(int(seconds * 30)):
        sim.step(1 / 30)


def test_sim_stops_at_the_stop_line_on_red_and_goes_on_green():
    city, sim = _sim()
    city.command("red")
    _drive(sim, 8)
    assert sim.car.v == 0
    assert 10 < sim.tr.ahead(sim.car.s, sim.tr.stop_s) < 40          # just before the white line
    assert city.status()["car"]["reason"].startswith("red light")
    city.command("green")
    _drive(sim, 1.5)
    assert sim.car.v > 100


def test_sim_waits_for_the_pedestrian_before_the_crossing():
    t = [0.0]
    city, sim = _sim(clock=lambda: t[0])
    while sim.tr.ahead(sim.car.s, sim.tr.cross_s) > 220:
        sim.step(1 / 30)
    city.command("pedestrian")
    _drive(sim, 3)
    assert sim.car.v == 0 and 30 < sim.tr.ahead(sim.car.s, sim.tr.cross_s) < 50
    t[0] += city.cfg.pedestrian_s + 0.5                               # the pedestrian has crossed
    _drive(sim, 1.5)
    assert sim.car.v > 100


def test_sim_slows_at_the_bumps_and_backs_up_for_an_obstacle():
    city, sim = _sim()
    while sim.tr.ahead(sim.car.s, sim.tr.bump_s[0]) > 20:
        sim.step(1 / 30)
    _drive(sim, 0.5)
    assert sim.car.v < 0.5 * sim.V_MAX
    city.command("obstacle")
    seen = []
    for _ in range(240):
        sim.step(1 / 30)
        if not seen or seen[-1] != sim.car.state:
            seen.append(sim.car.state)
    assert seen[-2:] == ["BACKING UP", "WAITING"]
    assert city.status()["car"]["speed"] == 0 or sim.car.state == "WAITING"
    city.command("obstacle")                                          # removed
    _drive(sim, 1.5)
    assert sim.car.state == "DRIVING" and sim.car.v > 100
    assert sim.render(1.0).shape == (780, 580, 3)


def test_fixed_places_red_stops_at_the_line_and_the_pedestrian_waits_for_the_car():
    # 28-12: with the car's place on the map known, the light and the pedestrian are in their places
    t = [0.0]
    city = CityState(CityConfig(), clock=lambda: t[0])
    far = {"stop_cm": 150.0, "cross_cm": 150.0, "sure": 1.0}
    city.apply(50.0, 15.0, place=far)
    city.command("red")
    assert city.apply(50.0, 15.0, place=far)[1] == 15.0                       # far from the stop line: drives
    assert city.apply(50.0, 15.0, place={**far, "stop_cm": 60.0})[1] == 13.0  # near: slower
    assert city.apply(50.0, 15.0, place={**far, "stop_cm": 20.0})[1:] == (0.0, "red light: stopped at the stop line")
    assert city.apply(50.0, 15.0)[1] == 0.0                                   # place not known: stops at once
    city.command("green")
    t[0] += 1.6                                                               # past the gentle start after the stop
    city.apply(50.0, 15.0, place=far)                                         # the place is known again
    city.command("pedestrian")
    assert city.status()["pedestrian_waiting"] and city.status()["pedestrian_s"] == 0.0
    assert city.apply(50.0, 15.0, place={**far, "cross_cm": 80.0})[1] == 15.0  # he waits at the zebra
    t[0] += 1.0
    assert city.apply(50.0, 15.0, place={**far, "cross_cm": 40.0})[1] == 15.0  # the car is near: he starts
    assert city.status()["pedestrian_s"] > 0
    assert city.apply(50.0, 15.0, place={**far, "cross_cm": 20.0})[1:] == (0.0, "pedestrian crossing")
    sp = 0.0
    while sp == 0.0 and t[0] < 20.0:                                          # every frame until he has crossed
        t[0] += 0.04
        sp = city.apply(50.0, 15.0, place={**far, "cross_cm": 20.0})[1]
    assert sp == 13.0                                                         # crossed: on again, gently
    t[0] += 1.6
    assert city.apply(50.0, 15.0, place={**far, "cross_cm": 20.0})[1] == 15.0


def test_the_map_finds_the_car_from_its_turns():
    # driving the drawn road at 17 cm/s (told 15: the speed is not exact), the camera's turn = the road's turn
    import math
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.city_sim import Track
    from tools.city_view import CarLocator
    tr = Track()
    loc = CarLocator(tr)
    true_i, dt = 300.0, 0.05
    for k in range(int(25 / dt)):
        step = -17.0 * dt * loc.pts_cm                                   # driving the -1 way round
        a0 = loc.A[int(true_i) % loc.n]
        true_i = (true_i + step) % loc.n
        turn = loc.A[int(true_i) % loc.n] - a0                            # + = right on the map, driving +1
        turn = math.remainder(turn, 2 * math.pi)
        loc.update(k * dt, 50.0, 15.0, 15.0, yaw=-turn)                   # the camera's yaw: + = left
    i, sure = loc.estimate()
    gap = min(abs(i - true_i), loc.n - abs(i - true_i)) / loc.pts_cm
    assert loc.direction == -1 and sure > 0.35 and gap < 15.0, (loc.direction, sure, gap)


def test_oncoming_car_keeps_the_car_a_little_right_and_ends():
    clk = Clock()
    city = CityState(CityConfig(oncoming_s=4.0, oncoming_nudge=6.0), clock=clk)
    city.command("oncoming")
    wheels = []
    for _ in range(45):
        wheels.append(city.apply(50.0, 15.0)[0])
        clk.t += 0.1
    assert max(wheels) > 55.0 and max(wheels) <= 56.0 and min(wheels) == 50.0   # only a little, only right
    assert city.apply(50.0, 15.0) == (50.0, 15.0, "") and city.status()["oncoming"] is None
    city.command("oncoming")
    clk.t += 2.0
    assert city.apply(50.0, 0.0)[0] == 50.0                    # standing still: no steering


def test_crowd_and_cyclist_wait_for_the_car_and_then_all_cross():
    clk = Clock()
    city = CityState(CityConfig(pedestrian_s=4.0), clock=clk)
    far = {"stop_cm": 300.0, "cross_cm": 150.0}
    city.apply(50.0, 15.0, place=far)
    city.command("crowd")
    st = city.status()
    assert st["pedestrian_waiting"] and len(st["crossers"]) >= 4
    assert sum(q["kind"] == "bike" for q in st["crossers"]) == 1
    assert city.apply(50.0, 15.0, place=far)[1] == 15.0        # far away: the car drives on
    near = {"stop_cm": 300.0, "cross_cm": 20.0}
    assert city.apply(50.0, 15.0, place=near)[1:] == (0.0, "pedestrian crossing")
    longest = max(q["delay"] + 4.0 / q["speed"] for q in st["crossers"])
    clk.t += longest - 0.1
    assert city.apply(50.0, 15.0, place=near)[1] == 0.0        # someone is still on the zebra
    clk.t += 0.2
    assert city.apply(50.0, 15.0, place=near)[1] == 13.0
    clk.t += 1.6
    assert city.apply(50.0, 15.0, place=near)[1] == 15.0


def test_live_city_starts_things_by_itself_and_reset_stops_it():
    clk = Clock()
    city = CityState(clock=clk)
    city.command("live")
    n0 = len(city.events)
    for _ in range(600):                                       # 60 s
        city.apply(50.0, 15.0)
        clk.t += 0.1
    assert len(city.events) - n0 >= 4
    city.command("reset")
    assert not city.status()["live"]


def test_driver_view_draws_on_a_frame():
    from tools import city_hud
    img = np.full((360, 640, 3), 120, np.uint8)
    for wheel, speed in ((50, 14), (0, 14), (100, -45)):
        out = img.copy()
        city_hud.hud(out, wheel, speed)
        city_hud.car_front(out, 300, 250, 5.0)
        city_hud.cyclist(out, 200, 240, 60, -1)
        city_hud.person(out, 400, 240, 60, True, 1.0)
        assert out.shape == img.shape and (out != img).any()


def first_move(city, clk, place=None, limit_s=10.0):
    """Frames at 25 a second until the city lets the car move: the speed it then gets."""
    for _ in range(int(limit_s * 25)):
        clk.t += 0.04
        sp = city.apply(50.0, 15.0, place=place)[1]
        if sp > 0:
            return sp
    return 0.0


def test_stopped_for_a_pedestrian_it_stays_stopped_wherever_the_map_now_puts_it():
    # 30-12: the distance to the zebra is the map's estimate, taken round the lap: a stop a little past the zebra,
    # or the estimate moving on while standing, read as "a lap away" and the car drove on while he crossed
    clk = Clock()
    city = CityState(CityConfig(pedestrian_s=4.0), clock=clk)
    near = {"stop_cm": 300.0, "cross_cm": 20.0}
    city.apply(50.0, 15.0, place={"stop_cm": 300.0, "cross_cm": 150.0})
    city.command("pedestrian")
    assert city.apply(50.0, 15.0, place=near)[1:] == (0.0, "pedestrian crossing")
    for cross in (238.0, 5.0, 150.0):                          # past it (round the lap), under it, far: still stops
        clk.t += 0.5
        assert city.apply(50.0, 15.0, place={"stop_cm": 300.0, "cross_cm": cross})[1] == 0.0
    clk.t += 0.5
    assert city.apply(50.0, 15.0, place=None)[1] == 0.0        # the place not known: still stops
    # every frame (25 a second) until he has crossed: then it goes on gently, wherever the map puts it
    assert first_move(city, clk, place={"stop_cm": 300.0, "cross_cm": 238.0}) == 13.0


def test_green_while_the_pedestrian_still_crosses_keeps_the_car_stopped():
    clk = Clock()
    city = CityState(CityConfig(pedestrian_s=4.0), clock=clk)
    city.command(RED)
    assert city.apply(50.0, 15.0)[1:] == (0.0, "red light")
    city.command("pedestrian")
    city.command(GREEN)
    clk.t += 1.0
    assert city.apply(50.0, 15.0)[1:] == (0.0, "pedestrian crossing")
    assert first_move(city, clk) == 13.0                       # crossed: on again, gently


def test_stopped_at_a_red_light_it_waits_for_green_even_if_the_map_moves_on():
    clk = Clock()
    city = CityState(clock=clk)
    city.command(RED)
    assert city.apply(50.0, 15.0, place={"stop_cm": 20.0, "cross_cm": 200.0})[1] == 0.0
    clk.t += 0.5
    assert city.apply(50.0, 15.0, place={"stop_cm": 240.0, "cross_cm": 190.0})[1] == 0.0   # "a lap away"
    city.command(YELLOW)
    clk.t += 0.1
    assert city.apply(50.0, 15.0, place={"stop_cm": 240.0, "cross_cm": 190.0})[1] == 13.0


def test_emergency_also_stops_backing_up_and_the_lane_cannot_undo_a_stop():
    clk = Clock()
    city = CityState(clock=clk)
    city.command("emergency")
    assert city.apply(50.0, -45.0)[1] == 0.0                   # reverse while going round: stopped
    assert city.apply(100.0, 30.0)[1] == 0.0                   # whatever the lane driver asks


def test_many_events_at_once_the_strongest_wins_and_each_must_clear():
    """02-01: several events at the same time (slow zone + cyclist/crowd + oncoming car + red + pedestrian, then the
    emergency stop): the car never drives while any stop is on; it moves again only when every stop has cleared,
    gently, and a slow zone still on keeps it slow."""
    clk = Clock()
    city = CityState(CityConfig(pedestrian_s=3.0), clock=clk)
    for c in ("slow", "oncoming", "crowd", RED, "pedestrian"):
        city.command(c)
    for _ in range(25):                                          # one second: stopped all along
        clk.t += 0.04
        assert city.apply(50.0, 20.0)[1] == 0.0
    city.command("emergency")
    city.command(GREEN)
    clk.t += 5.0                                                 # the pedestrian has crossed; emergency still on
    assert city.apply(50.0, 20.0)[1:] == (0.0, "emergency stop")
    city.command("emergency")                                    # the button toggles it off
    sp = first_move(city, clk, limit_s=15.0)
    assert 0.0 < sp <= 15.0                                      # on again, no faster than the slow zone
