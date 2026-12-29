"""The city map seen from above, for the real car (final project, branch The-finel-project, 2026-12-28): May's drawn
board (tools/city_sim.py's Track: the stop line and traffic light, the speed bumps, the zebra crossing), the car
where it probably is, and what the city and the camera put in front of it: the pedestrian, the object it found,
the way round it.

WHERE THE CAR IS (28-12 evening, May: "follow the car"): CarLocator matches the car's TURNS, measured by the
camera from the room above the board, against the drawn road's turns, in both directions, and moves the car by
the speed sent. A click on the map still puts it where May says. Shown faded until it is sure.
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
    """Where on the drawn road the car is, from how it TURNS: the camera measures every turn of the car from the
    room above the board (mobilcar.room_map.RoomHeading, the same as the live track map: ~99 % of frames), and the
    drawn road turns by a known amount between any two of its points. The turns of the last 15 / 30 / 45 cm driven
    are matched against the road's, for both directions at once (a belief over the centre line's points, 2 px
    apart, moved by the speed sent, x the travel scale learned from full laps). Without the camera's turn (a
    simulator, an old caller) the steering is used, weakly, as before."""

    EVERY_CM = 5.0                       # a match every this many cm driven
    STEP_CM, SPAN_CM, MIN_CM = 5.0, 150.0, 60.0   # the measured heading every 5 cm over the last 1.5 m (>= 0.6 m)
    SCALES = (0.8, 0.9, 1.0, 1.12, 1.25)          # the real distance / the one from the speed sent (x self.scale)
    SCALE_FIT, SCALE_RATE, SCALE_LIM = 0.03, 0.25, (0.45, 1.6)   # learn it from clear fits only, a bit each time
    TAU = 0.04                                    # the fit's cost -> likelihood: exp(-cost / TAU)

    def __init__(self, track: Track, direction: int = -1):
        self.tr = track
        self.n = len(track.p)
        d = np.gradient(track.p, axis=0)
        ang = np.unwrap(np.r_[np.arctan2(d[:, 1], d[:, 0]), math.atan2(d[0, 1], d[0, 0])])
        self.total = float(ang[-1] - ang[0])                         # one lap: +-2 pi
        self.A = ang[:-1]                                            # the road's heading, + = turning right
        k = np.gradient(self.A) / 2.0
        ker = np.ones(31) / 31
        self.kappa = np.convolve(np.r_[k[-15:], k, k[:15]], ker, "valid")
        self.lock = threading.Lock()
        self.pts_cm = PX_CM / 2.0                                    # points per cm
        uni = np.full(self.n, 1.0 / self.n)
        self.belief = {1: uni.copy(), -1: uni.copy()}
        self.score = {1: 0.0, -1: 0.0}                               # log evidence of each direction
        self.direction = direction
        self.forced = None                                           # May switched the direction by hand
        self.odo, self.yaw = 0.0, 0.0                                # cm driven forward, turned (rad, + = left)
        self.hist: list[tuple[float, float]] = [(0.0, 0.0)]          # (odo, yaw) every EVERY_CM
        self.next_cm = self.EVERY_CM
        self.wheels: list[tuple[float, float]] = []
        self.straight = 46.0
        self.uses_camera = False
        self.fit = 1.0
        self.scale = 1.0                                             # learned: the drawn cm per cm from the speed
        self.trav = 0.0                                              # points moved in all (the map car moves so)
        self._t = None
        self._last_upd = -1.0

    # ------------------------------------------------------------------ the page's buttons
    def place(self, i: float, spread: float = 6.0) -> None:
        """The car is at point i (May clicked there)."""
        idx = np.arange(self.n)
        dd = np.minimum(np.abs(idx - i), self.n - np.abs(idx - i))
        g = np.exp(-0.5 * (dd / spread) ** 2)
        with self.lock:
            for k in (1, -1):
                self.belief[k] = g / g.sum()

    def flip(self) -> None:
        with self.lock:
            self.forced = -self.direction
            self.direction = self.forced

    # ------------------------------------------------------------------ every frame
    def _road_turn(self, d: int, cm: float) -> np.ndarray:
        """For every point i: how much the road turned (rad, + = right) over the last `cm` driven to i in d."""
        lp = int(round(cm * self.pts_cm))
        j = np.arange(self.n) - d * lp
        wrap = np.floor_divide(j, self.n)
        return self.A - (self.A[j % self.n] + self.total * wrap)

    def update(self, t: float, wheel: float, speed: float, v_cm_s: float, yaw: float | None = None) -> None:
        """One frame: the command sent, its speed in cm/s (negative backing up) and the camera's turn since the
        last frame (rad, + = left; None = not measured)."""
        if self._t is None:
            self._t = t
            return
        dt = min(0.2, max(0.0, t - self._t))
        self._t = t
        with self.lock:
            ds = v_cm_s * dt
            sh = ds * self.scale * self.pts_cm                       # 28-12 20:48: the map ran ahead of the car
            self.trav += sh
            for d in (1, -1):
                if sh:
                    x = d * sh
                    i, f = int(math.floor(x)), x - math.floor(x)
                    b = (1 - f) * np.roll(self.belief[d], i) + f * np.roll(self.belief[d], i + 1)
                    if abs(sh) > 0.05:                               # the speed is not exact: it spreads
                        b = np.convolve(np.r_[b[-2:], b, b[:2]], [0.05, 0.2, 0.5, 0.2, 0.05], "valid")
                    self.belief[d] = b / b.sum()
            if yaw is not None:
                self.uses_camera = True
                self.yaw += yaw
            if ds < 0:                                               # backing up: start the turn history again
                self.hist = [(self.odo, self.yaw)]
                self.next_cm = self.odo + self.EVERY_CM
                return
            self.odo += ds
            if self.uses_camera:
                if self.odo >= self.next_cm:
                    self.next_cm = self.odo + self.EVERY_CM
                    self.hist.append((self.odo, self.yaw))
                    while len(self.hist) > 2 and self.hist[1][0] < self.odo - self.SPAN_CM - 10:
                        self.hist.pop(0)
                    self._match()
                return
            self._steering(t, wheel, speed)

    def _match(self) -> None:
        """The heading the camera measured over the last metre or so, against the road's heading behind every point
        (both directions, a few travel scales: the speed in cm/s is not exact). The absolute heading is unknown,
        so each fit takes away its own mean difference; the fit's spread is the cost."""
        h = np.array(self.hist)
        span = self.odo - h[0, 0]
        if span < self.MIN_CM:
            return
        u = np.arange(0.0, min(span, self.SPAN_CM), self.STEP_CM)               # cm back from now
        yaw_back = np.interp(self.odo - u, h[:, 0], h[:, 1])
        meas = -(yaw_back - self.yaw)                                          # heading then - now (+ = right)
        best = None
        cost = {}
        for d in (1, -1):
            cs = []
            for sc in self.SCALES:
                sc = sc * self.scale
                j = np.arange(self.n)[:, None] - d * np.round(sc * u[None, :] * self.pts_cm).astype(int)
                wrap = np.floor_divide(j, self.n)
                road = (self.A[j % self.n] + self.total * wrap) - self.A[:, None]   # then - now, per point
                z = np.exp(1j * (road - meas[None, :]))
                c = 1.0 - np.abs(z.mean(axis=1))                                 # 0 = the same shape
                cs.append(c)
            c = np.min(cs, axis=0)
            cost[d] = c
            k = int(np.argmin(c))
            if best is None or c[k] < best[0]:
                best = (float(c[k]), d, k, int(np.argmin([x[k] for x in cs])))
        self.fit = best[0]
        if best[0] < self.SCALE_FIT and span >= self.SPAN_CM * 0.8:   # a clear fit: how far did the car really go
            sc = self.SCALES[best[3]]
            self.scale = float(np.clip(self.scale * sc ** self.SCALE_RATE, *self.SCALE_LIM))
        for d in (1, -1):
            like = np.exp(-cost[d] / self.TAU)
            ev = float(np.sum(self.belief[d] * like))
            self.score[d] = 0.95 * self.score[d] + math.log(max(ev, 1e-300))
            b = self.belief[d] * like + 1e-6 / self.n
            self.belief[d] = b / b.sum()
        if self.forced is None:
            lead = self.score[1] - self.score[-1]
            if abs(lead) > 2.0:                                      # clearly one way (hysteresis)
                self.direction = 1 if lead > 0 else -1

    def _steering(self, t: float, wheel: float, speed: float) -> None:
        """No camera turn: weigh bends that fit the steering (weak, the steering is noisy)."""
        if speed > 5.0:
            self.wheels.append((t, wheel))
        while self.wheels and self.wheels[0][0] < t - 1.5:
            self.wheels.pop(0)
        if speed > 5.0 and len(self.wheels) > 10 and t - self._last_upd >= 0.2:
            self._last_upd = t
            wo = float(np.mean([w for _, w in self.wheels]))
            self.straight = 0.995 * self.straight + 0.005 * wo
            d = self.direction
            pred = np.clip(self.straight + 6000.0 * d * self.kappa, 0, 100)
            like = np.exp(-0.5 * ((wo - pred) / 28.0) ** 2) + 0.25
            self.belief[d] *= like
            self.belief[d] /= self.belief[d].sum()

    def estimate(self) -> tuple[int, float]:
        """(the most likely point, how sure: the belief within +-10 cm of it, 0..1), in the direction shown."""
        with self.lock:
            b = self.belief[self.direction]
            i = int(np.argmax(b))
            w = int(10 * self.pts_cm)
            idx = (np.arange(i - w, i + w + 1)) % self.n
            return i, float(b[idx].sum())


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
        self._trav = 0.0                     # the locator's travel at the last picture
        self._ped_t0 = None

    # ---------------------------------------------------------------- from the drive loop
    def update(self, t: float, wheel: float, speed: float, v_cm_s: float, obstacles=(), state: str = "DRIVE",
               reason: str = "", plan=None, yaw: float | None = None) -> None:
        self.loc.update(t, wheel, speed, v_cm_s if speed >= 0 else -v_cm_s * 0.8, yaw)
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

    # ---------------------------------------------------------------- the fixed places, for the drive
    SURE = 0.35                    # the map's belief within +-10 cm of its best point: at least this = known
    LANE_CM = LANE / 2 / PX_CM     # the car drives in the right-hand lane: this far right of the centre line

    def places(self) -> dict | None:
        """{"stop_cm", "cross_cm", "sure"}: the stop line and the zebra crossing along the road ahead of the car
        (cm), or None when the map does not know where the car is (no camera turn yet, or not sure)."""
        loc = self.loc
        if not loc.uses_camera:
            return None
        i, sure = loc.estimate()
        if sure < self.SURE:
            return None
        d = loc.direction

        def ahead(s_px: float) -> float:
            j = int(round(s_px / 2.0))
            return float(((j - i) * d) % loc.n) / loc.pts_cm

        return {"stop_cm": ahead(self.tr.stop_s), "cross_cm": ahead(self.tr.cross_s), "sure": sure}

    def car_frame(self, xy) -> tuple[float, float]:
        """A point of the map (px) seen from the car: (cm ahead, cm to the right), the car in its lane."""
        i, _ = self.loc.estimate()
        p, t, n = self._pose(float(i))
        car = p + n * self.LANE_CM * PX_CM
        v = (np.asarray(xy, float) - car) / PX_CM
        return float(v @ t), float(v @ n)

    def stop_line(self) -> tuple[np.ndarray, np.ndarray]:
        """The stop line's two ends on the map (px): across the whole road."""
        p, _, n = self.tr.at(self.tr.stop_s)
        return p - n * LANE, p + n * LANE

    def crossing(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The zebra crossing: its centre, the road's direction there and across it (px, unit vectors)."""
        return self.tr.at(self.tr.cross_s)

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
        m = self.loc.n
        trav = self.loc.trav
        step, self._trav = trav - self._trav, trav
        if self._shown is None:
            self._shown = float(est)
        # 28-12 20:48 the map car ran ahead: it chased every new guess. Now it moves only as far as the car drove
        # (the speed sent x the learned scale), and when the map is sure it comes nearer to the best point
        # slowly (a fifth of the way a picture, at most 4 cm), so it never races; a clear new fix far away jumps.
        self._shown = (self._shown + self.loc.direction * step) % m
        d = (est - self._shown + m / 2) % m - m / 2                          # the shortest way round (points)
        if sure >= 0.8 and abs(d) > 120:
            self._shown = float(est)
        elif sure >= self.SURE:
            lim = 4.0 * self.loc.pts_cm
            self._shown = (self._shown + float(np.clip(0.2 * d, -lim, lim))) % m
        p, t, n = self._pose(self._shown)
        p = p + n * LANE / 2                                                  # in its (right-hand) lane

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
            c = pa + na * (mid * PX_CM + LANE / 2)                            # n = the car's right (in its lane)
            box = np.array([c + ta * 25 + na * half, c + ta * 25 - na * half, c - ta * 25 - na * half,
                            c - ta * 25 + na * half], np.int32)
            cv2.fillPoly(img, [box], (40, 120, 230), cv2.LINE_AA)
            cv2.polylines(img, [box], True, (0, 0, 220), 3, cv2.LINE_AA)
            lp = c + na * (half + 12)
            lp = (int(min(W - 150, max(5, lp[0]))), int(min(H - 30, max(45, lp[1]))))
            cv2.putText(img, f"OBJECT {o.dist_cm:.0f} cm", lp,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2, cv2.LINE_AA)

        # the pedestrian: at the zebra crossing (fixed place) when the car's place is known, else just in front of it
        fixed = self.places() is not None
        walking = st["pedestrian_s"] > 0
        if walking or st.get("pedestrian_waiting"):
            if walking and self._ped_t0 is None:
                self._ped_t0 = now
            k = min(1.0, (now - self._ped_t0) / max(self.city.cfg.pedestrian_s, 0.1)) if walking else 0.0
            if fixed:
                a, ta_, na = self.crossing()
            else:
                a, ta_, na = self._ahead(12.0)
                for j in range(-3, 4):                                # the zebra under him, 12 cm ahead
                    q, _, nq = self._ahead(12.0 + 1.2 * j)
                    cv2.line(img, tuple((q - nq * (LANE - 3)).astype(int)), tuple((q + nq * (LANE - 3)).astype(int)),
                             (250, 250, 250), 5)
            t_c = st.get("cross_t")
            for j, who in enumerate(st.get("crossers") or [{"kind": "person", "off": 0.0, "delay": 0.0,
                                                            "speed": 1.0, "way": 1}]):
                kj = k if t_c is None and walking else (0.0 if t_c is None else min(1.0, max(
                    0.0, (t_c - who["delay"]) * who["speed"] / max(self.city.cfg.pedestrian_s, 0.1))))
                q = a + na * (LANE + 20) * (1 - 2 * kj) * who["way"] + ta_ * who["off"]   # across the road
                x, y = int(q[0]), int(q[1])
                col = (40, 40, 40) if walking else (90, 90, 90)
                if who["kind"] == "bike":                             # a cyclist: two wheels and the rider
                    for dx in (-10, 10):
                        cv2.circle(img, (x + dx, y + 12), 7, col, 2, cv2.LINE_AA)
                    cv2.line(img, (x - 10, y + 12), (x + 10, y + 12), (30, 30, 210), 3)
                    cv2.circle(img, (x, y - 14), 7, col, -1, cv2.LINE_AA)
                    cv2.line(img, (x, y - 8), (x, y + 10), (40, 150, 230), 4)
                    continue
                cv2.circle(img, (x, y - 22), 8, col, -1, cv2.LINE_AA)
                cv2.line(img, (x, y - 14), (x, y + 4), col, 4)
                sw = (6 if int(now * 4 + j) % 2 else -6) if walking else 3
                cv2.line(img, (x, y + 4), (x + sw, y + 18), col, 3)
                cv2.line(img, (x, y + 4), (x - sw, y + 18), col, 3)
            if not walking:
                cv2.putText(img, "waiting", (int(a[0]) - 30, int(a[1]) + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (90, 90, 90), 1, cv2.LINE_AA)
        else:
            self._ped_t0 = None

        # a car coming the other way, in the other lane (the city's "oncoming" event)
        kc = st.get("oncoming")
        if kc is not None:
            po, to, no = self._ahead(125.0 * (1.0 - kc) - 8.0)
            po = po - no * LANE / 2
            oc = np.array([po + to * 22 + no * 13, po + to * 22 - no * 13, po - to * 22 - no * 13,
                           po - to * 22 + no * 13], np.int32)
            cv2.fillPoly(img, [oc], (170, 60, 40), cv2.LINE_AA)
            for sgn in (7, -7):                                      # its headlights, towards the car
                cv2.circle(img, tuple((po - to * 18 + no * sgn).astype(int)), 3, (200, 245, 255), -1)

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
        return img
