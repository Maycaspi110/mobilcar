"""The simulated city of the final project (branch The-finel-project): traffic light, pedestrian, slow zone,
emergency stop. Nothing here is physical: the traffic-control app (tools/city_app.py) sets the state, and on
every frame CityState.apply() says what the car may do and why. Real objects come from the camera, not from here.

Thread-safe: the app's web server changes the state while the drive loop reads it.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass

GREEN, YELLOW, RED = "green", "yellow", "red"


@dataclass
class CityConfig:
    yellow_speed: float = 13.0        # top speed on yellow (the car's slowest steady speed)
    slow_zone_speed: float = 15.0     # top speed in a slow zone (e.g. a school)
    pedestrian_s: float = 4.0         # how long a pedestrian takes to cross (the car waits)
    cycle_green_s: float = 10.0       # automatic traffic light (timer mode)
    cycle_yellow_s: float = 2.0
    cycle_red_s: float = 5.0
    # fixed places (28-12, May: the light and the pedestrian in their places): with the car's place on the map known,
    # a red light stops it AT the stop line, and a pedestrian waits at the zebra crossing until the car comes near,
    # then crosses in front of it. Distances along the road ahead of the car, cm.
    stop_at_cm: float = 22.0          # stop when the line / the crossing is this close (the camera is ~0.4 s late)
    ped_start_cm: float = 45.0        # the pedestrian starts crossing when the car is this close
    ped_wait_s: float = 60.0          # ... and gives up waiting after this long
    # a more living city (28-12, May): cars coming the other way, a crowd and a cyclist on the zebra, and a "live"
    # mode that starts such things by itself. Drawn in the app (camera and map); only the car's reaction is real.
    oncoming_s: float = 4.0           # an oncoming car: from far ahead to past the car
    oncoming_nudge: float = 14.0      # ... the car keeps right (wheel %, + = right) while it passes (30-12: 6 was
                                      # too little to see; it turns right as the car comes, holds, then back)
    bike_speed: float = 2.2           # a cyclist crosses this many times faster than a pedestrian
    live_every_s: tuple = (6.0, 12.0) # live city: the next event after this many seconds (random)
    # 30-12: once stopped for a red light or a pedestrian it STAYS stopped until the light is green / the crossing
    # is over, wherever the map now puts it (the distance to the line / zebra is the map's estimate, taken round
    # the lap: a stop a little past it, or the estimate moving on while standing, read as "a lap away" and the car
    # drove on through the crossing). After any stop it goes on gently: at most resume_speed for resume_s.
    resume_s: float = 1.5
    resume_speed: float = 13.0


class CityState:
    def __init__(self, cfg: CityConfig | None = None, clock=time.monotonic):
        self.cfg = cfg or CityConfig()
        self.clock = clock
        self._lock = threading.Lock()
        self.light = GREEN
        self.timer = False              # True: the light changes by itself (green -> yellow -> red -> green)
        self._timer_t0 = 0.0
        self.pedestrian_until = 0.0     # clock time until which a pedestrian is on the crossing
        self.pedestrian_waiting = 0.0   # clock time until which a pedestrian waits at the crossing for the car
        self.crossers = [self._one("person")]   # who crosses: kind, along the road (px), delay, speed, way
        self.cross_t0 = 0.0             # clock time the crossing started
        self.oncoming_until = 0.0       # clock time until which an oncoming car passes
        self.live = False               # the city starts events by itself
        self._live_next = 0.0
        self._rng = random.Random(7)
        self.slow_zone = False
        self.emergency = False
        self.obstacle = False           # the simulator's "place an obstacle" button (the real car uses its camera)
        self.source = "live car"        # what drives: "live car", "replay" or "simulator" (shown on the page)
        self.last = {"wheel": 50.0, "speed": 0.0, "state": "", "reason": "", "light": GREEN}
        self.metrics: dict = {}         # the drive's measured readings for the app (obstacle, state, lane deviation)
        self.events: deque = deque(maxlen=40)   # (clock time, text): the page's event log
        self._t_start = clock()
        self.places = False             # the drive knows where on the map the car is (fixed places)
        self.place = None
        self._last_reason = ""
        self.held = ""                  # "red" / "pedestrian": stopped for it, until the light is green / it crossed
        self._resume_until = 0.0        # after a stop: drive on gently until this clock time

    @staticmethod
    def _one(kind: str, off: float = 0.0, delay: float = 0.0, speed: float = 1.0, way: int = 1) -> dict:
        return {"kind": kind, "off": off, "delay": delay, "speed": speed, "way": way}

    def _cross_s(self) -> float:
        """How long the whole group takes to cross."""
        return max(q["delay"] + self.cfg.pedestrian_s / q["speed"] for q in self.crossers)

    def _crossing(self, who: list, label: str, now: float) -> str:
        """Someone (a group) at the zebra: they wait for the car when its place is known, else cross now."""
        self.crossers = who
        if self.places:
            self.pedestrian_waiting = now + self.cfg.ped_wait_s
            return f"{label} waiting at the zebra crossing"
        self.pedestrian_until, self.cross_t0 = now + self._cross_s(), now
        return f"{label} crossing ({self._cross_s():.1f} s)"

    def _crowd(self) -> list:
        r = self._rng
        who = [self._one("person", r.uniform(-14, 14), r.uniform(0, 1.6), r.uniform(0.8, 1.15), r.choice((1, -1)))
               for _ in range(r.randint(3, 5))]
        who.append(self._one("bike", r.uniform(-10, 10), r.uniform(0.3, 1.2), self.cfg.bike_speed, r.choice((1, -1))))
        return who

    def _event(self, cmd: str, now: float) -> str:
        """The new events (also started by the live city)."""
        if cmd == "oncoming":
            self.oncoming_until = now + self.cfg.oncoming_s
            return "A car coming the other way"
        if cmd == "crowd":
            return self._crossing(self._crowd(), "A crowd and a cyclist", now)
        if cmd == "bike":
            return self._crossing([self._one("bike", 0.0, 0.0, self.cfg.bike_speed, self._rng.choice((1, -1)))],
                                  "A cyclist", now)
        return self._crossing([self._one("person")], "Pedestrian", now)

    def log(self, text: str) -> None:
        """One line of the page's event log."""
        self.events.append((round(self.clock() - self._t_start, 1), text))

    # ------------------------------------------------------------------ the app's buttons
    def command(self, cmd: str) -> dict:
        """One button of the app. Returns the new state (for the page)."""
        now = self.clock()
        with self._lock:
            if cmd in (GREEN, YELLOW, RED):
                self.light, self.timer = cmd, False
                text = f"Traffic light set to {cmd}"
            elif cmd == "timer":
                self.timer, self._timer_t0 = not self.timer, now
                if self.timer:
                    self.light = GREEN
                text = "Traffic light on automatic cycle" if self.timer else "Traffic light on manual"
            elif cmd in ("pedestrian", "crowd", "bike", "oncoming"):
                text = self._event(cmd, now)
            elif cmd == "live":
                self.live, self._live_next = not self.live, now + 2.0
                text = "Live city on: things happen by themselves" if self.live else "Live city off"
            elif cmd == "slow":
                self.slow_zone = not self.slow_zone
                text = "Slow zone on" if self.slow_zone else "Slow zone off"
            elif cmd == "emergency":
                self.emergency = not self.emergency
                text = "EMERGENCY STOP" if self.emergency else "Emergency stop released"
            elif cmd == "obstacle":
                self.obstacle = not self.obstacle
                text = "Obstacle placed on the road" if self.obstacle else "Obstacle removed"
            elif cmd == "reset":
                self.light, self.timer, self.pedestrian_until, self.pedestrian_waiting = GREEN, False, 0.0, 0.0
                self.oncoming_until, self.live = 0.0, False
                self.slow_zone = self.emergency = self.obstacle = False
                self.held = ""
                text = "City reset"
            else:
                raise ValueError(f"unknown city command: {cmd}")
            self.events.append((round(now - self._t_start, 1), text))
        return self.status()

    def _timer_light(self, now: float) -> str:
        c = self.cfg
        k = (now - self._timer_t0) % (c.cycle_green_s + c.cycle_yellow_s + c.cycle_red_s)
        return GREEN if k < c.cycle_green_s else YELLOW if k < c.cycle_green_s + c.cycle_yellow_s else RED

    # ------------------------------------------------------------------ every frame
    def apply(self, wheel: float, speed: float, state: str = "", note: str = "",
              place: dict | None = None) -> tuple[float, float, str]:
        """(wheel, speed, reason) after the city's rules. speed is only ever lowered, never raised (a red light
        also stops backing up); reason is "" when the city changed nothing. note: shown on the page instead
        when the city changed nothing (e.g. "obstacle ahead: stopping"). place: where the car is (the map,
        tools/city_view.CityView.places): {"stop_cm", "cross_cm"} along the road ahead; None = not known, then a
        red light or a pedestrian stops the car at once, wherever it is."""
        now = self.clock()
        c = self.cfg
        with self._lock:
            self.places = place is not None
            self.place = place
            if self.timer:
                self.light = self._timer_light(now)
            self._tick(now)
            if place is not None and now < self.pedestrian_waiting and place["cross_cm"] <= c.ped_start_cm:
                self.pedestrian_waiting = 0.0                      # the car is near: they cross now
                self.pedestrian_until, self.cross_t0 = now + self._cross_s(), now
                self.events.append((round(now - self._t_start, 1), "Crossing at the zebra"))
            reason = ""
            crossing = now < self.pedestrian_until
            if self.held == "red" and self.light != RED:
                self.held = ""
            if self.held == "pedestrian" and not crossing:
                self.held = ""
            red_here = self.light == RED and (self.held == "red" or place is None or place["stop_cm"] <= c.stop_at_cm)
            ped_here = crossing and (self.held == "pedestrian" or place is None or place["cross_cm"] <= c.stop_at_cm)
            stop = True
            if self.emergency:
                speed, reason = 0.0, "emergency stop"
            elif ped_here:                                          # also on green: someone is on the zebra
                self.held = "pedestrian"
                speed, reason = 0.0, "pedestrian crossing"
            elif red_here:
                self.held = "red"
                speed, reason = 0.0, "red light" if place is None else "red light: stopped at the stop line"
            else:
                stop = False
            if stop:
                self._resume_until = now + c.resume_s
            elif now < self._resume_until and speed > c.resume_speed:
                speed, reason = c.resume_speed, "driving on slowly"
            elif self.light == RED and place is not None and place["stop_cm"] < 80.0 and speed > c.yellow_speed:
                speed, reason = c.yellow_speed, "red light ahead"
            else:
                k = self._oncoming_k(now)
                if k is not None and speed > 0:                    # it passes on the left: keep a little right
                    nudge = c.oncoming_nudge * self.oncoming_profile(k)
                    if nudge > 0.5:
                        wheel, reason = min(100.0, wheel + nudge), "oncoming car: keeping right"
                if self.light == YELLOW and speed > c.yellow_speed:
                    speed, reason = c.yellow_speed, "yellow light"
                if self.slow_zone and speed > c.slow_zone_speed:
                    speed, reason = c.slow_zone_speed, "slow zone"
        self.report(wheel, speed, state, reason or note)
        return wheel, speed, reason

    def report(self, wheel: float, speed: float, state: str, reason: str) -> None:
        """What the car gets this frame (shown on the page); a new reason goes to the event log."""
        with self._lock:
            self.last = {"wheel": round(float(wheel), 1), "speed": round(float(speed), 1), "state": state,
                         "reason": reason, "light": self.light}
            if reason != self._last_reason:
                if reason:
                    self.events.append((round(self.clock() - self._t_start, 1), f"Car: {reason}"))
                elif self._last_reason:
                    self.events.append((round(self.clock() - self._t_start, 1), "Car: driving on"))
                self._last_reason = reason

    def tick(self) -> None:
        """The live city's clock (CityState.apply calls it every frame; the simulator calls it itself)."""
        with self._lock:
            self._tick(self.clock())

    def _tick(self, now: float) -> None:
        if self.live and now >= self._live_next:                   # the live city: something happens
            self._live_next = now + self._rng.uniform(*self.cfg.live_every_s)
            busy = now < self.pedestrian_until or now < self.pedestrian_waiting
            kind = "oncoming" if busy or self._rng.random() < 0.5 else \
                self._rng.choice(("pedestrian", "crowd", "bike"))
            if kind != "oncoming" or now >= self.oncoming_until:
                self.events.append((round(now - self._t_start, 1), self._event(kind, now)))

    @staticmethod
    def oncoming_profile(k: float) -> float:
        """0..1: how much the car keeps right while the oncoming car is k of its way (0 far ahead, 1 past):
        it starts turning as the car gets near (0.15), is fully right while it passes (0.4-0.8), then back."""
        def smooth(a, b):
            u = min(1.0, max(0.0, (k - a) / (b - a)))
            return u * u * (3 - 2 * u)
        return smooth(0.15, 0.4) * (1.0 - smooth(0.8, 1.0))

    def _oncoming_k(self, now: float):
        """How far the oncoming car got: 0 = far ahead, 1 = past the car; None = none."""
        if now >= self.oncoming_until:
            return None
        return 1.0 - (self.oncoming_until - now) / self.cfg.oncoming_s

    def set_metrics(self, metrics: dict) -> None:
        """The drive's readings this frame, shown in the app as they are (31-12): obstacle_cm (from the front
        bumper, None = none), obstacle_est, drive_state, drive_reason, no_bypass_reason, lane_dev_cm (None = n/a)."""
        with self._lock:
            self.metrics = dict(metrics)

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            return {
                "light": self.light,
                "timer": self.timer,
                "pedestrian_s": round(max(0.0, self.pedestrian_until - now), 1),
                "pedestrian_waiting": now < self.pedestrian_waiting,
                "crossers": [dict(q) for q in self.crossers],
                "cross_t": round(now - self.cross_t0, 2) if now < self.pedestrian_until else None,
                "oncoming": self._oncoming_k(now),
                "live": self.live,
                "place": None if self.place is None else {k: round(float(v), 1) for k, v in self.place.items()},
                "slow_zone": self.slow_zone,
                "emergency": self.emergency,
                "obstacle": self.obstacle,
                "source": self.source,
                "car": dict(self.last),
                "metrics": dict(self.metrics),
                "events": list(self.events)[-14:][::-1],
            }
