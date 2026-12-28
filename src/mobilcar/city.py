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


class CityState:
    def __init__(self, cfg: CityConfig | None = None, clock=time.monotonic):
        self.cfg = cfg or CityConfig()
        self.clock = clock
        self._lock = threading.Lock()
        self.light = GREEN
        self.timer = False              # True: the light changes by itself (green -> yellow -> red -> green)
        self._timer_t0 = 0.0
        self.pedestrian_until = 0.0     # clock time until which a pedestrian is on the crossing
        self.slow_zone = False
        self.emergency = False
        self.obstacle = False           # the simulator's "place an obstacle" button (the real car uses its camera)
        self.source = "live car"        # what drives: "live car", "replay" or "simulator" (shown on the page)
        self.last = {"wheel": 50.0, "speed": 0.0, "state": "", "reason": "", "light": GREEN}
        self.events: deque = deque(maxlen=40)   # (clock time, text): the page's event log
        self._t_start = clock()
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
                self.light, self.timer, self.pedestrian_until = GREEN, False, 0.0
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
    def apply(self, wheel: float, speed: float, state: str = "", note: str = "") -> tuple[float, float, str]:
        """(wheel, speed, reason) after the city's rules. speed is only ever lowered, never raised (a red light
        also stops backing up); reason is "" when the city changed nothing. note: shown on the page instead
        when the city changed nothing (e.g. "obstacle ahead: stopping")."""
        now = self.clock()
        c = self.cfg
        with self._lock:
            if self.timer:
                self.light = self._timer_light(now)
            reason = ""
            if self.emergency:
                speed, reason = 0.0, "emergency stop"
            elif self.light == RED:
                speed, reason = 0.0, "red light"
            elif now < self.pedestrian_until:
                speed, reason = 0.0, "pedestrian crossing"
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
                "slow_zone": self.slow_zone,
                "emergency": self.emergency,
                "obstacle": self.obstacle,
                "source": self.source,
                "car": dict(self.last),
                "events": list(self.events)[-14:][::-1],
            }
