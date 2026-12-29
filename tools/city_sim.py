"""City simulator of the final project (branch The-finel-project): May's drawn track seen from above, with a
car that obeys the traffic-control app. It shows how the app will work with the real car, without the car.

    .venv\\Scripts\\python go.py city-sim        (or: python tools/city_sim.py [--port 8010])

The track: May's pink board (photo of 2026-12-28): a rounded rectangle with a dashed centre line, the right side
straight and the left side an S (it bends in at the middle). The markings are where she plans to draw them:
a white stop line on the left with the traffic light, yellow speed bumps on the right, a zebra crossing at the bottom.
The car drives the centre line clockwise. Its rules, the same ones planned for the real car:
- red light: it stops AT the stop line (a car already past the line drives on);
- yellow: slower; pedestrian: it stops BEFORE the crossing until the pedestrian has crossed;
- speed bumps: it slows down by itself; slow zone: slower everywhere; emergency stop: it stops at once;
- an obstacle on the road (the app's button): it stops before it and backs up by replaying its last
  commands backwards, then waits until the road is clear.
Pure NumPy + OpenCV drawing; the page is tools/city_app.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mobilcar.city import RED, YELLOW, CityState  # noqa: E402

W, H = 580, 780                       # canvas (pixels); the board is the whole canvas
LANE = 48                             # half a lane, pixels (centre line to an edge line)

# The dashed centre line of May's board, read off her photo (photo pixels, clockwise from the lower left).
_PHOTO_LINE = [(360, 1560), (352, 1480), (365, 1380), (400, 1260), (445, 1130), (480, 1000), (495, 900),
               (490, 800), (470, 680), (445, 560), (435, 440), (450, 330), (500, 255), (570, 210), (640, 188),
               (800, 180), (1000, 165), (1200, 152), (1300, 160), (1365, 215), (1382, 300), (1382, 600),
               (1382, 900), (1382, 1200), (1382, 1500), (1380, 1640), (1340, 1715), (1250, 1735), (1100, 1740),
               (900, 1722), (700, 1702), (530, 1684), (420, 1660), (372, 1615)]


def _from_photo(x: float, y: float) -> tuple[float, float]:
    return (x - 150) * 0.405, (y - 30) * 0.42
PINK = (196, 178, 232)                # BGR of the board
INK = (30, 24, 28)
WHITE = (250, 250, 250)
YEL = (40, 190, 235)


def _chaikin(pts: np.ndarray, n: int = 4) -> np.ndarray:
    for _ in range(n):
        q = 0.75 * pts + 0.25 * np.roll(pts, -1, axis=0)
        r = 0.25 * pts + 0.75 * np.roll(pts, -1, axis=0)
        pts = np.empty((2 * len(pts), 2))
        pts[0::2], pts[1::2] = q, r
    return pts


def _resample(pts: np.ndarray, step: float = 2.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    u = np.arange(0, total, step)
    closed = np.vstack([pts, pts[:1]])
    return np.c_[np.interp(u, s, closed[:, 0]), np.interp(u, s, closed[:, 1])]


class Track:
    """The centre line (clockwise on screen), its normals, and where the markings are (arc length, px)."""

    def __init__(self):
        key = [_from_photo(x, y) for x, y in _PHOTO_LINE]
        self.p = _resample(_chaikin(np.array(key, float)))
        d = np.gradient(self.p, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        self.t = d
        self.n = np.c_[-d[:, 1], d[:, 0]]           # right-hand normal on screen
        self.len = len(self.p) * 2.0
        self.stop_s = self._s_at(*_from_photo(440, 500))        # white stop line, left side (driving up)
        p, _, n = self.at(self.stop_s - 30)
        self.light_xy = tuple(int(v) for v in p + n * (LANE + 32))  # the light stands inside the loop
        self.bump_s = (self._s_at(*_from_photo(1382, 800)), self._s_at(*_from_photo(1382, 1050)))  # right side
        self.cross_s = self._s_at(*_from_photo(900, 1722))      # zebra crossing, bottom (driving left)

    def _s_at(self, x: float, y: float) -> float:
        return float(np.argmin(np.hypot(self.p[:, 0] - x, self.p[:, 1] - y))) * 2.0

    def at(self, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i = int(s / 2.0) % len(self.p)
        return self.p[i], self.t[i], self.n[i]

    def ahead(self, s: float, target: float) -> float:
        """Arc length from s forward to target (0 .. len)."""
        return (target - s) % self.len

    def curvature(self, s: float) -> float:
        a, b = self.at(s)[1], self.at(s + 30.0)[1]
        return float(a[0] * b[1] - a[1] * b[0])      # 2-D cross product: + = turning right (screen)

    def draw_board(self) -> np.ndarray:
        img = np.full((H, W, 3), PINK, np.uint8)
        pts = self.p
        line = [pts.astype(np.int32)]                # the road = a thick line: its two edges stay round in corners
        cv2.polylines(img, line, True, INK, 2 * LANE + 8, cv2.LINE_AA)
        cv2.polylines(img, line, True, PINK, 2 * LANE, cv2.LINE_AA)
        for k in range(0, len(pts), 14):             # dashed centre line
            a, b = pts[k], pts[min(k + 7, len(pts) - 1)]
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), INK, 3, cv2.LINE_AA)
        # stop line (white, across the lane) and the traffic light's post
        p, _, n = self.at(self.stop_s)
        cv2.line(img, tuple((p - n * LANE).astype(int)), tuple((p + n * LANE).astype(int)), WHITE, 7)
        # speed bumps (yellow bars)
        for s in np.linspace(*self.bump_s, 3):
            p, _, n = self.at(s)
            cv2.line(img, tuple((p - n * (LANE - 4)).astype(int)), tuple((p + n * (LANE - 4)).astype(int)), YEL, 9)
        # zebra crossing (white stripes along the road)
        for k in range(-3, 4):
            p, t, n = self.at(self.cross_s + 9 * k)
            cv2.line(img, tuple((p - n * (LANE - 3)).astype(int)), tuple((p + n * (LANE - 3)).astype(int)), WHITE, 5)
        return img


class Car:
    def __init__(self, track: Track):
        self.tr = track
        self.s = track._s_at(*_from_photo(370, 1350))           # start on the left side, below the stop line
        self.v = 0.0                                 # px per second
        self.history: list[tuple[float, float]] = [] # (ds, wheel) of the last seconds, for backing up
        self.backing = 0.0                           # px still to back up
        self.state = "DRIVING"
        self.side = 0.0                              # px to the right (an oncoming car passing)


class CitySim:
    V_MAX = 120.0          # px/s (top speed 16 % on the real car)
    ACC = 160.0            # px/s^2

    def __init__(self, city: CityState):
        self.city = city
        self.tr = Track()
        self.car = Car(self.tr)
        self.board = self.tr.draw_board()
        self.obstacle_s: float | None = None
        self.ped_t0: float | None = None

    # ------------------------------------------------------------------ one step of the car
    def step(self, dt: float) -> tuple[float, float, str]:
        self.city.tick()                                 # the live city starts things by itself
        st = self.city.status()
        car, tr = self.car, self.tr
        reason, v_goal = "", self.V_MAX
        if st["obstacle"] and self.obstacle_s is None:
            self.obstacle_s = (car.s + 220.0) % tr.len  # a box on the road, some way ahead
        if not st["obstacle"]:
            self.obstacle_s = None
        if st["light"] == YELLOW:
            v_goal, reason = 0.6 * self.V_MAX, "yellow light: slowing down"
        if st["slow_zone"]:
            v_goal, reason = min(v_goal, 0.5 * self.V_MAX), "slow zone"
        if tr.ahead(car.s, tr.bump_s[0]) < 70 or tr.ahead(car.s, tr.bump_s[0]) > tr.len - (tr.bump_s[1] - tr.bump_s[0]):
            v_goal, reason = min(v_goal, 0.4 * self.V_MAX), "speed bumps: slowing down"

        def stop_before(target: float, gap: float, why: str) -> None:
            nonlocal v_goal, reason
            d = tr.ahead(car.s, target) - gap
            if -gap <= d < 160:                      # up to the line itself; a car past the line drives on
                v_goal = min(v_goal, max(0.0, math.sqrt(2 * self.ACC * 0.8 * max(d, 0.0))))
                reason = why if d > 3 else why.replace("stopping", "waiting")

        if st["light"] == RED:
            stop_before(tr.stop_s, 22.0, "red light: stopping at the stop line")
        if st["pedestrian_s"] > 0:
            stop_before(tr.cross_s, 40.0, "pedestrian: stopping before the crossing")
        if self.obstacle_s is not None:
            d = tr.ahead(car.s, self.obstacle_s)
            if car.backing <= 0 and d < 75 and car.state != "WAITING":
                car.backing, car.state = 45.0, "BACKING UP"    # stop and back up
            if car.state != "DRIVING":
                v_goal = 0.0
                reason = "obstacle ahead: backing up" if car.state == "BACKING UP" else "obstacle ahead: waiting"
        elif car.state == "WAITING":
            car.state = "DRIVING"
        if st["emergency"]:
            v_goal, reason = 0.0, "emergency stop"
            car.v = 0.0

        wheel = float(np.clip(50.0 + 120.0 * tr.curvature(car.s), 0.0, 100.0))   # a bend of radius ~100 px = ~85
        if car.state == "BACKING UP":                # replay the last commands backwards
            back = min(car.backing, 60.0 * dt)
            car.backing -= back
            while back > 1e-6 and car.history:
                ds, w = car.history[-1]
                take = min(ds, back)
                car.s = (car.s - take) % tr.len
                back -= take
                wheel = w
                if take >= ds:
                    car.history.pop()
                else:
                    car.history[-1] = (ds - take, w)
            if car.backing <= 0:
                car.state = "WAITING"
            speed_pct = -10.0
        else:
            car.v += float(np.clip(v_goal - car.v, -self.ACC * 1.5 * dt, self.ACC * dt))
            car.v = max(0.0, car.v)
            ds = car.v * dt
            car.s = (car.s + ds) % tr.len
            if ds > 0:
                car.history.append((ds, wheel))
                while sum(h[0] for h in car.history) > 300:
                    car.history.pop(0)
            speed_pct = round(16.0 * car.v / self.V_MAX, 1)
        # a car coming the other way: keep a little right while it passes (as the real car does)
        k = st.get("oncoming")
        goal = 0.0
        if k is not None and car.v > 1 and car.state == "DRIVING":
            goal = math.sin(math.pi * min(1.0, max(0.0, (k - 0.3) / 0.65)))
            if goal > 0.1:
                wheel = min(100.0, wheel + self.city.cfg.oncoming_nudge * goal)
                reason = reason or "oncoming car: keeping right"
        car.side += (goal * 14.0 - car.side) * min(1.0, 4.0 * dt)  # px to the right of the centre line
        state = car.state if car.state != "DRIVING" else ("STOPPED" if car.v < 1 else "DRIVING")
        self.city.report(wheel, speed_pct, state, reason)
        return wheel, speed_pct, reason

    # ------------------------------------------------------------------ the picture
    def render(self, now: float) -> np.ndarray:
        img = self.board.copy()
        tr, car, st = self.tr, self.car, self.city.status()
        # traffic light next to the stop line
        lx, ly = tr.light_xy
        cv2.rectangle(img, (lx - 16, ly - 44), (lx + 16, ly + 44), (40, 40, 40), -1, cv2.LINE_AA)
        for k, (name, col) in enumerate((("red", (60, 60, 235)), ("yellow", (40, 210, 250)), ("green", (90, 200, 70)))):
            on = st["light"] == name
            cv2.circle(img, (lx, ly - 28 + 28 * k), 11, col if on else (75, 75, 75), -1, cv2.LINE_AA)
        # who crosses the zebra: one pedestrian, a crowd, a cyclist (each at its own pace)
        if st["pedestrian_s"] > 0:
            p, ta, n = tr.at(tr.cross_s)
            t_c = st.get("cross_t") or 0.0
            for j, who in enumerate(st.get("crossers") or []):
                k = min(1.0, max(0.0, (t_c - who["delay"]) * who["speed"] / max(self.city.cfg.pedestrian_s, 0.1)))
                q = p + n * (LANE + 20) * (1 - 2 * k) * who["way"] + ta * who["off"]
                x, y = int(q[0]), int(q[1])
                if who["kind"] == "bike":
                    d = n * 11 * who["way"]
                    for e in (-1, 1):
                        cv2.circle(img, tuple((q + d * e).astype(int)), 7, (40, 40, 40), 2, cv2.LINE_AA)
                    cv2.line(img, tuple((q - d).astype(int)), tuple((q + d).astype(int)), (30, 30, 210), 3)
                    cv2.circle(img, (x, y - 4), 7, (40, 150, 230), -1, cv2.LINE_AA)
                    cv2.circle(img, (x, y - 4), 4, (230, 230, 240), -1, cv2.LINE_AA)
                    continue
                col = ((190, 110, 45), (60, 60, 200), (60, 160, 70), (40, 170, 230), (150, 70, 150))[j % 5]
                cv2.circle(img, (x, y - 22), 7, (60, 60, 60), -1, cv2.LINE_AA)
                cv2.line(img, (x, y - 15), (x, y + 4), col, 5)
                sw = 6 if int(now * 4 + j) % 2 else -6
                cv2.line(img, (x, y + 4), (x + sw, y + 18), (60, 60, 60), 3)
                cv2.line(img, (x, y + 4), (x - sw, y + 18), (60, 60, 60), 3)
        # a car coming the other way, on the other side of the road
        k = st.get("oncoming")
        if k is not None:
            po, to, no = tr.at((car.s + (125.0 * (1.0 - k) - 8.0) * W / 70.0) % tr.len)   # cm -> px (board 70 cm)
            po = po - no * LANE * 0.6
            oc = np.array([po + to * 22 + no * 13, po + to * 22 - no * 13, po - to * 22 - no * 13,
                           po - to * 22 + no * 13], np.int32)
            cv2.fillPoly(img, [oc], (170, 60, 40), cv2.LINE_AA)
            for e in (7, -7):
                cv2.circle(img, tuple((po - to * 18 + no * e).astype(int)), 3, (200, 245, 255), -1)
        # obstacle box
        if self.obstacle_s is not None:
            p, t, n = tr.at(self.obstacle_s)
            box = np.array([p + t * 14 + n * 18, p + t * 14 - n * 18, p - t * 14 - n * 18, p - t * 14 + n * 18], np.int32)
            cv2.fillPoly(img, [box], (40, 120, 230), cv2.LINE_AA)
            cv2.polylines(img, [box], True, (0, 0, 200), 2, cv2.LINE_AA)
        # the car
        p, t, n = tr.at(car.s)
        p = p + n * car.side
        body = np.array([p + t * 22 + n * 13, p + t * 22 - n * 13, p - t * 22 - n * 13, p - t * 22 + n * 13], np.int32)
        cv2.fillPoly(img, [body], (35, 35, 35), cv2.LINE_AA)
        cv2.circle(img, tuple((p + t * 16 + n * 7).astype(int)), 3, (120, 230, 255), -1)
        cv2.circle(img, tuple((p + t * 16 - n * 7).astype(int)), 3, (120, 230, 255), -1)
        if car.state == "BACKING UP":
            cv2.circle(img, tuple((p - t * 20).astype(int)), 5, (255, 255, 255), -1)
        cv2.putText(img, "SIMULATOR", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 60, 120), 2, cv2.LINE_AA)
        return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until Ctrl+C)")
    a = ap.parse_args()
    from tools.city_app import CityApp
    city = CityState()
    city.source = "simulator"
    app = CityApp(city)
    app.start(a.port)
    sim = CitySim(city)
    city.log("Simulator started")
    print(f"City simulator: http://localhost:{a.port}   (Ctrl+C to stop)")
    t0 = last = time.monotonic()
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            now = time.monotonic()
            sim.step(min(0.1, now - last))
            last = now
            app.publish_map(sim.render(now))
            time.sleep(max(0.0, 1 / 30 - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    app.stop()


if __name__ == "__main__":
    main()
