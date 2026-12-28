"""The simulated city of the final project (branch The-finel-project): traffic light, pedestrian, slow zone,
emergency stop. Nothing here is physical: the traffic-control app (tools/city_app.py) sets the state, and on
every frame CityState.apply() says what the car may do and why. Real objects come from the camera, not from here.

Thread-safe: the app's web server changes the state while the drive loop reads it.
"""

from __future__ import annotations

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
        self.slow_zone = False
        self.emergency = False
        self.obstacle = False           # the simulator's "place an obstacle" button (the real car uses its camera)
        self.source = "live car"        # what drives: "live car", "replay" or "simulator" (shown on the page)
        self.last = {"wheel": 50.0, "speed": 0.0, "state": "", "reason": "", "light": GREEN}
        self.events: deque = deque(maxlen=40)   # (clock time, text): the page's event log
        self._t_start = clock()
        self.places = False             # the drive knows where on the map the car is (fixed places)
        self.place = None
        self._last_reason = ""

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
            elif cmd == "pedestrian":
                if self.places:                 # the car's place is known: he waits at the zebra for the car
                    self.pedestrian_waiting = now + self.cfg.ped_wait_s
                    text = "Pedestrian waiting at the zebra crossing"
                else:
                    self.pedestrian_until = now + self.cfg.pedestrian_s
                    text = f"Pedestrian crossing ({self.cfg.pedestrian_s:g} s)"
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
                self.slow_zone = self.emergency = self.obstacle = False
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
            if place is not None and now < self.pedestrian_waiting and place["cross_cm"] <= c.ped_start_cm:
                self.pedestrian_waiting = 0.0                      # the car is near: he crosses now
                self.pedestrian_until = now + c.pedestrian_s
                self.events.append((round(now - self._t_start, 1), "Pedestrian crossing at the zebra"))
            reason = ""
            red_here = self.light == RED and (place is None or place["stop_cm"] <= c.stop_at_cm)
            ped_here = now < self.pedestrian_until and (place is None or place["cross_cm"] <= c.stop_at_cm)
            if self.emergency:
                speed, reason = 0.0, "emergency stop"
            elif red_here:
                speed, reason = 0.0, "red light" if place is None else "red light: stopped at the stop line"
            elif ped_here:
                speed, reason = 0.0, "pedestrian crossing"
            elif self.light == RED and place is not None and place["stop_cm"] < 80.0 and speed > c.yellow_speed:
                speed, reason = c.yellow_speed, "red light ahead"
            else:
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

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            return {
                "light": self.light,
                "timer": self.timer,
                "pedestrian_s": round(max(0.0, self.pedestrian_until - now), 1),
                "pedestrian_waiting": now < self.pedestrian_waiting,
                "place": None if self.place is None else {k: round(float(v), 1) for k, v in self.place.items()},
                "slow_zone": self.slow_zone,
                "emergency": self.emergency,
                "obstacle": self.obstacle,
                "source": self.source,
                "car": dict(self.last),
                "events": list(self.events)[-14:][::-1],
            }
