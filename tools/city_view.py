"""The city map seen from above, for the real car (final project, branch The-finel-project, 2026-12-28): May's drawn
board (tools/city_sim.py's Track: the stop line and traffic light, the speed bumps, the zebra crossing), the car
where it probably is, and what the city and the camera put in front of it: the pedestrian, the object it found,
the way round it.

WHERE THE CAR IS is an estimate: the laptop has no camera above the board. CarLocator moves the car along the
drawn road by the speed it sends (cm/s, the avoider's measured speed or ~18 cm/s at speed 15) and pulls it a
little towards bends that match its steering. Measured on recorded runs (20261228_154521, 161925) the steering
alone does not tell where on the board it is, so the page lets May click on the map where the car really is
(and switch the direction). Shown as "estimated".
"""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from tools.city_sim import LANE, Track, W, H, _from_photo

BOARD_CM = 70.0                       # the board is 70 x 100 cm; the canvas is W x H pixels
PX_CM = W / BOARD_CM


class CarLocator:
    """A belief over the points of the drawn centre line (2 px apart), for one direction of driving."""

    def __init__(self, track: Track, direction: int = -1):
        self.tr = track
        self.n = len(track.p)
        d = np.gradient(track.p, axis=0)
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        k = np.gradient(ang) / 2.0                                   # 1 / px, + = to the right (screen, clockwise)
        ker = np.ones(31) / 31
        self.kappa = np.convolve(np.r_[k[-15:], k, k[:15]], ker, "valid")
        self.direction = direction                                   # +1 = clockwise on the map, -1 = the other way
        self.lock = threading.Lock()
        self.wheels: list[tuple[float, float]] = []
        self.straight = 46.0                                         # the wheel that drives straight (learned)
        self._t = None
        self._last_upd = -1.0
        self.place(track._s_at(*_from_photo(370, 1350)) / 2.0, spread=25.0)

    def place(self, i: float, spread: float = 6.0) -> None:
        """The car is at point i (May clicked there)."""
        idx = np.arange(self.n)
        dd = np.minimum(np.abs(idx - i), self.n - np.abs(idx - i))
        with self.lock:
            self.belief = np.exp(-0.5 * (dd / spread) ** 2)
            self.belief /= self.belief.sum()

    def flip(self) -> None:
        with self.lock:
            self.direction = -self.direction

    def update(self, t: float, wheel: float, speed: float, v_cm_s: float) -> None:
        """One command sent: move by speed x time, then (5 times a second) weigh bends that fit the steering."""
        if self._t is None:
            self._t = t
            return
        dt = min(0.2, max(0.0, t - self._t))
        self._t = t
        with self.lock:
            sh = self.direction * v_cm_s * dt * PX_CM / 2.0          # points to move (2 px each)
            if sh:
                i, f = int(math.floor(sh)), sh - math.floor(sh)
                b = (1 - f) * np.roll(self.belief, i) + f * np.roll(self.belief, i + 1)
                if abs(sh) > 0.05:                                   # the speed is not exact: it spreads
                    b = np.convolve(np.r_[b[-2:], b, b[:2]], [0.05, 0.2, 0.5, 0.2, 0.05], "valid")
                self.belief = b / b.sum()
            if speed > 5.0:
                self.wheels.append((t, wheel))
            while self.wheels and self.wheels[0][0] < t - 1.5:
                self.wheels.pop(0)
            if speed > 5.0 and len(self.wheels) > 10 and t - self._last_upd >= 0.2:
                self._last_upd = t
                wo = float(np.mean([w for _, w in self.wheels]))
                self.straight = 0.995 * self.straight + 0.005 * wo   # slowly: the trim (straight at ~43-46)
                pred = np.clip(self.straight + 6000.0 * self.direction * self.kappa, 0, 100)
                like = np.exp(-0.5 * ((wo - pred) / 28.0) ** 2) + 0.25   # weak: the steering is noisy
                self.belief *= like
                self.belief /= self.belief.sum()

    def estimate(self) -> tuple[int, float]:
        """(the most likely point, how sure: the belief within +-15 points of it, 0..1)."""
        with self.lock:
            i = int(np.argmax(self.belief))
            idx = (np.arange(i - 15, i + 16)) % self.n
            return i, float(self.belief[idx].sum())


class CityView:
    """Draws the map; the drive loop calls update() every frame, the app's thread calls render()."""

    def __init__(self, city):
        self.city = city
        self.tr = Track()
        self.board = self.tr.draw_board()
        self.loc = CarLocator(self.tr)
        self._lock = threading.Lock()
        self.info = {"obstacles": [], "state": "DRIVE", "reason": "", "plan": None, "speed": 0.0, "wheel": 50.0}
        self._shown: float | None = None
        self._ped_t0 = None

    # ---------------------------------------------------------------- from the drive loop
    def update(self, t: float, wheel: float, speed: float, v_cm_s: float, obstacles=(), state: str = "DRIVE",
               reason: str = "", plan=None) -> None:
        self.loc.update(t, wheel, speed, v_cm_s if speed >= 0 else -v_cm_s * 0.8)
        with self._lock:
            self.info = {"obstacles": list(obstacles), "state": state, "reason": reason, "plan": plan,
                         "speed": float(speed), "wheel": float(wheel)}

    # ---------------------------------------------------------------- from the page
    def click(self, fx: float, fy: float) -> None:
        """May clicked at (fx, fy) of the map (0..1): the car is at the nearest point of the road."""
        x, y = fx * W, fy * H
        i = int(np.argmin(np.hypot(self.tr.p[:, 0] - x, self.tr.p[:, 1] - y)))
        self.loc.place(i)
        self._shown = float(i)

    # ---------------------------------------------------------------- the picture
    def _pose(self, i: float):
        p, t, n = self.tr.at(i * 2.0)
        if self.loc.direction < 0:
            t, n = -t, -n
        return p, t, n

    def _ahead(self, cm: float):
        """The pose on the road `cm` ahead of the car (it follows the bends)."""
        return self._pose((self._shown + self.loc.direction * cm * PX_CM / 2.0) % self.loc.n)

    def render(self, now: float) -> np.ndarray:
        img = self.board.copy()
        tr, st = self.tr, self.city.status()
        with self._lock:
            info = dict(self.info)
        est, sure = self.loc.estimate()
        if self._shown is None:
            self._shown = float(est)
        m = self.loc.n
        d = (est - self._shown + m / 2) % m - m / 2                          # the shortest way round (points)
        self._shown = (self._shown + max(-6.0, min(6.0, d))) % m              # glide, do not jump
        p, t, n = self._pose(self._shown)

        # the traffic light on its post by the stop line
        lx, ly = tr.light_xy
        cv2.rectangle(img, (lx - 16, ly - 44), (lx + 16, ly + 44), (40, 40, 40), -1, cv2.LINE_AA)
        for k, (name, col) in enumerate((("red", (60, 60, 235)), ("yellow", (40, 210, 250)), ("green", (90, 200, 70)))):
            cv2.circle(img, (lx, ly - 28 + 28 * k), 11, col if st["light"] == name else (75, 75, 75), -1, cv2.LINE_AA)
        if st["slow_zone"]:
            cv2.putText(img, "SLOW ZONE", (W // 2 - 80, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 150, 230), 3,
                        cv2.LINE_AA)

        # the object the camera found, at its distance ahead of the car (and its side)
        for o in info["obstacles"][:2]:
            mid = (o.left_cm + o.right_cm) / 2
            half = max(3.5, (o.right_cm - o.left_cm) / 2) * PX_CM
            pa, ta, na = self._ahead(o.dist_cm + 3.6 + 3.5)
            c = pa + na * mid * PX_CM                                         # n = the car's right
            box = np.array([c + ta * 25 + na * half, c + ta * 25 - na * half, c - ta * 25 - na * half,
                            c - ta * 25 + na * half], np.int32)
            cv2.fillPoly(img, [box], (40, 120, 230), cv2.LINE_AA)
            cv2.polylines(img, [box], True, (0, 0, 220), 3, cv2.LINE_AA)
            lp = c + na * (half + 12)
            lp = (int(min(W - 150, max(5, lp[0]))), int(min(H - 30, max(45, lp[1]))))
            cv2.putText(img, f"OBJECT {o.dist_cm:.0f} cm", lp,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2, cv2.LINE_AA)

        # the pedestrian: crossing the road just in front of the car
        if st["pedestrian_s"] > 0:
            if self._ped_t0 is None:
                self._ped_t0 = now
            k = min(1.0, (now - self._ped_t0) / max(self.city.cfg.pedestrian_s, 0.1))
            for j in range(-3, 4):                                    # the zebra under him, 12 cm ahead
                q, _, nq = self._ahead(12.0 + 1.2 * j)
                cv2.line(img, tuple((q - nq * (LANE - 3)).astype(int)), tuple((q + nq * (LANE - 3)).astype(int)),
                         (250, 250, 250), 5)
            a, _, na = self._ahead(12.0)
            q = a + na * (LANE + 20) * (1 - 2 * k)
            x, y = int(q[0]), int(q[1])
            cv2.circle(img, (x, y - 22), 8, (40, 40, 40), -1, cv2.LINE_AA)
            cv2.line(img, (x, y - 14), (x, y + 4), (40, 40, 40), 4)
            sw = 6 if int(now * 4) % 2 else -6
            cv2.line(img, (x, y + 4), (x + sw, y + 18), (40, 40, 40), 3)
            cv2.line(img, (x, y + 4), (x - sw, y + 18), (40, 40, 40), 3)
        else:
            self._ped_t0 = None

        # the car (faded when the estimate is not sure)
        body = np.array([p + t * 22 + n * 13, p + t * 22 - n * 13, p - t * 22 - n * 13, p - t * 22 + n * 13], np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [body], (35, 35, 35), cv2.LINE_AA)
        cv2.circle(layer, tuple((p + t * 16 + n * 7).astype(int)), 3, (120, 230, 255), -1)
        cv2.circle(layer, tuple((p + t * 16 - n * 7).astype(int)), 3, (120, 230, 255), -1)
        if info["speed"] < 0:
            cv2.circle(layer, tuple((p - t * 20).astype(int)), 5, (255, 255, 255), -1)   # reversing light
        alpha = 0.45 + 0.55 * min(1.0, sure / 0.25)
        img = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
        if info["state"] not in ("DRIVE",) and info["reason"]:
            cv2.putText(img, info["reason"][:38], (14, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 180), 2,
                        cv2.LINE_AA)
        cv2.putText(img, "position: estimated (click the map where the car is)", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 60, 120), 1, cv2.LINE_AA)
        return img
