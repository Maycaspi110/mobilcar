"""Final project (branch The-finel-project, 2026-12-28): stop for an object on the road, back up, drive around it.

The lane driving (Steady Drive) decides wheel and speed every frame; while an object is close in the car's path
(mobilcar.obstacle_detector.BoardObstacleDetector) this takes over:

    DRIVE --(object near, CONFIRM frames in a row)--> STOP --+--(go_around off, the default)--> HOLD --(clear)--> DRIVE
                                                             +--(go_around on)--> BACK --> WAIT --+--(clear)--> DRIVE
                                                                                                  +--> AROUND --> DRIVE
- Seen further away in the path (not near yet): speed at most CAUTION_SPEED, so it can stop in time.
- STOP: first a short brake (BRAKE_S of reverse, only if it was moving), then speed 0.
- HOLD (2026-12-28, first goal of the final project: see it and stop before it): it stays stopped until the
  object is taken away, then it drives on.
- STOP: speed 0 for STOP_S, so the car stands still.
- BACK: the last commands, replayed backwards: the same wheel, the car driving backwards, so it goes back along the
  way it came (BACK_S seconds of driving). Speed below 0 = reverse (car_link, CarConfig.asg_reverse_max).
- WAIT: speed 0 for WAIT_S; if the object is gone (someone took it away) the car simply drives on.
- AROUND: out to the side with more free road, past the object, back in; then the lane driving takes over again.
  An object seen near again on the way: STOP again; after MAX_TRIES the car stays stopped ("road blocked").
The times are first guesses for speed ~16 on the pink board; they are constants here so they are easy to tune.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class AvoidConfig:
    confirm: int = 3            # frames in a row with a near object before stopping
    go_around: bool = False     # False: stop and wait until the object is taken away (no backing up)
    brake_s: float = 0.15       # STOP: this long reverse first = the speed controller's brake (0 = off)
    caution_frames: int = 2     # an object in the path further away, this many frames in a row ...
    caution_speed: float = 13.0 # ... = at most this speed (the slowest the car still drives) ...
    caution_hold_s: float = 1.0 # ... for this long after it was last seen
    stop_s: float = 0.6
    back_s: float = 1.0         # seconds of the last driving to replay backwards
    back_speed: float = 45.0    # % of the reverse range (car_link: 0x80 - (deadzone .. asg_reverse_max))
    esc_tap_s: float = 0.12     # many RC speed controllers reverse only after "tap back, neutral, back": the first
                                # back tap only brakes; this tap + an equal neutral pause come first (0 = off)
    wait_s: float = 0.8
    clear_frames: int = 6       # frames in a row without a near object = the road is clear
    out_s: float = 0.9          # AROUND: steer out ...
    pass_s: float = 1.0         # ... straight past it ...
    in_s: float = 0.9           # ... and steer back in
    around_wheel: float = 38.0  # how far from straight (50) while going out / in
    around_speed: float = 15.0
    max_tries: int = 3
    history_s: float = 3.0


class ObstacleAvoider:
    def __init__(self, cfg: AvoidConfig | None = None):
        self.cfg = cfg or AvoidConfig()
        self.state = "DRIVE"
        self.t0 = 0.0
        self.seen = 0               # frames in a row with a near object
        self.clear = 0              # ... without
        self.side = 1               # +1 = go round on the right, -1 = on the left
        self.tries = 0
        self.history: deque[tuple[float, float, float]] = deque()   # (t, wheel, speed) sent while driving
        self.replay: list[tuple[float, float]] = []                 # BACK: (duration, wheel), newest first
        self.reason = ""
        self.braking = False
        self.far_seen = 0
        self.caution_until = -1.0
        self.moving = False         # the last command sent while driving had speed > 0

    def _enter(self, state: str, t: float) -> None:
        self.state, self.t0 = state, t

    def update(self, t: float, wheel: float, speed: float, obstacles) -> tuple[float, float]:
        """obstacles: this frame's BoardObstacle list (nearest first). Returns the (wheel, speed) to send."""
        c = self.cfg
        near = next((o for o in obstacles if o.near), None)
        self.far_seen = self.far_seen + 1 if obstacles else 0
        if self.far_seen >= c.caution_frames:
            self.caution_until = t + c.caution_hold_s
        self.seen = self.seen + 1 if near is not None else 0
        self.clear = self.clear + 1 if near is None else 0
        dt = t - self.t0

        # while turning out round it the object is still in sight: only a new block after that counts
        watching = self.state == "DRIVE" or (self.state == "AROUND" and dt >= c.out_s)
        if self.state == "AROUND" and not watching:
            self.seen = 0
        if watching and self.seen >= c.confirm:
            self.tries += 1
            if self.tries > c.max_tries:
                self._enter("BLOCKED", t)
            else:
                self.side = 1 if near.free_right >= near.free_left else -1
                self.braking = self.moving and c.brake_s > 0
                self._enter("STOP", t)
                dt = 0.0

        if self.state == "DRIVE":
            self.reason = ""
            if t < self.caution_until and speed > c.caution_speed:
                speed = c.caution_speed
                self.reason = "object ahead: slow"
            self.moving = speed > 0.0
            if speed > 0.0:
                self.history.append((t, wheel, speed))
                while self.history and t - self.history[0][0] > c.history_s:
                    self.history.popleft()
            return wheel, speed

        if self.state == "BLOCKED":
            self.reason = "road blocked: waiting"
            if self.clear >= c.clear_frames:
                self.tries = 0
                self._enter("DRIVE", t)
                return wheel, speed
            return 50.0, 0.0

        if self.state == "STOP":
            self.reason = "obstacle ahead: stopping"
            if dt >= c.stop_s:
                if not c.go_around:
                    self._enter("HOLD", t)
                    return 50.0, 0.0
                self.replay = self._backwards(c.back_s)
                self._enter("BACK", t)
            if self.braking and dt < c.brake_s:
                return 50.0, -c.back_speed                  # brake
            return 50.0, 0.0

        if self.state == "HOLD":
            self.reason = "obstacle ahead: stopped, waiting"
            if self.clear >= c.clear_frames:
                self.tries = 0
                self.history.clear()
                self.moving = False
                self._enter("DRIVE", t)
                self.reason = ""
                return wheel, speed
            return 50.0, 0.0

        if self.state == "BACK":
            self.reason = "obstacle ahead: backing up"
            if dt < c.esc_tap_s:
                return 50.0, -c.back_speed                  # the speed controller's "tap back"
            if dt < 2 * c.esc_tap_s:
                return 50.0, 0.0                            # ... neutral
            left = dt - 2 * c.esc_tap_s
            for dur, w in self.replay:
                if left < dur:
                    return w, -c.back_speed
                left -= dur
            self._enter("WAIT", t)
            return 50.0, 0.0

        if self.state == "WAIT":
            self.reason = "obstacle ahead: looking"
            if dt < c.wait_s:
                return 50.0, 0.0
            if self.clear >= c.clear_frames:
                self.tries = 0
                self.history.clear()
                self._enter("DRIVE", t)
                self.reason = ""
                return wheel, speed
            self._enter("AROUND", t)
            self.seen = 0
            dt = 0.0

        if self.state == "AROUND":
            self.reason = "going around the obstacle on the " + ("right" if self.side > 0 else "left")
            if dt < c.out_s:
                return 50.0 + self.side * c.around_wheel, c.around_speed
            if dt < c.out_s + c.pass_s:
                return 50.0, c.around_speed
            if dt < c.out_s + c.pass_s + c.in_s:
                return 50.0 - self.side * c.around_wheel, c.around_speed
            self.tries = 0
            self.history.clear()
            self._enter("DRIVE", t)
            self.reason = ""
            return wheel, speed
        return wheel, speed

    def _backwards(self, seconds: float) -> list[tuple[float, float]]:
        """The last `seconds` of driving, newest first, as (duration, wheel)."""
        h = list(self.history)
        out, total = [], 0.0
        for (t1, w1, _), (t0, _, _) in zip(reversed(h[1:]), reversed(h[:-1])):
            d = min(t1 - t0, 0.2)
            out.append((d, w1))
            total += d
            if total >= seconds:
                break
        if total < seconds:
            out.append((seconds - total, 50.0))       # not enough history: straight back for the rest
        return out
