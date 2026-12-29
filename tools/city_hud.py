"""The driver's view of the city (final project, branch The-finel-project): what tools/pink30/drive.py draws into
the camera picture of the app, on the laptop only (nothing here reaches the car).

- hud(): a dashboard: the steering wheel turning with the wheel sent, a speed gauge, the gear (D / R / P) and the
  turn arrows.
- car_front(): a car coming the other way, seen from the front (headlights on).
- cyclist() and person(): people on the zebra crossing (each with its own step, so a crowd does not march).

Sizes are in the car's scale (the RC car is ~10 cm long): a person ~8 cm tall, a car ~8.5 cm wide.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np


def _blend(out: np.ndarray, layer: np.ndarray, a: float) -> None:
    cv2.addWeighted(layer, a, out, 1.0 - a, 0, dst=out)


# ---------------------------------------------------------------------------------------------- people
def person(out: np.ndarray, x: int, base: int, tall: int, walking: bool = True, phase: float = 0.0,
           jacket=(190, 110, 45)) -> None:
    """A walking (or standing) person, feet at (x, base), `tall` px high."""
    u = max(1.0, tall / 10.0)
    ph = time.monotonic() * 7.0 + phase
    sw, arm = (math.sin(ph) * 1.3 * u, math.sin(ph) * 1.1 * u) if walking else (0.4 * u, 0.3 * u)
    cv2.ellipse(out, (x, base + int(0.3 * u)), (int(2.2 * u), max(1, int(0.5 * u))), 0, 0, 360, (30, 30, 30), -1,
                cv2.LINE_AA)
    hip = (x, int(base - 4.6 * u))
    for s_, c_ in ((sw, (70, 55, 45)), (-sw, (55, 42, 35))):
        knee = (int(x + s_ * 0.55), int(base - 2.3 * u))
        foot = (int(x + s_), base)
        cv2.line(out, hip, knee, c_, max(2, int(0.75 * u)), cv2.LINE_AA)
        cv2.line(out, knee, foot, c_, max(2, int(0.7 * u)), cv2.LINE_AA)
        cv2.line(out, foot, (foot[0] + int(0.7 * u), foot[1]), (25, 25, 25), max(2, int(0.45 * u)), cv2.LINE_AA)
    sh = (x, int(base - 7.6 * u))
    body = np.array([(x - 1.0 * u, sh[1]), (x + 1.0 * u, sh[1]), (x + 0.8 * u, hip[1]),
                     (x - 0.8 * u, hip[1])], np.int32)
    dark = tuple(int(c * 0.8) for c in jacket)
    for s_ in (-arm, arm):
        cv2.line(out, (x, sh[1] + int(0.4 * u)), (int(x + s_), int(sh[1] + 2.8 * u)), dark,
                 max(2, int(0.5 * u)), cv2.LINE_AA)
    cv2.fillPoly(out, [body], jacket, cv2.LINE_AA)
    cv2.circle(out, (x, int(sh[1] - 1.1 * u)), max(3, int(0.95 * u)), (150, 185, 225), -1, cv2.LINE_AA)
    cv2.ellipse(out, (x, int(sh[1] - 1.4 * u)), (max(3, int(0.98 * u)), max(2, int(0.7 * u))), 0, 180, 360,
                (40, 30, 25), -1, cv2.LINE_AA)


JACKETS = ((190, 110, 45), (60, 60, 200), (60, 160, 70), (40, 170, 230), (150, 70, 150), (90, 90, 90))


def cyclist(out: np.ndarray, x: int, base: int, tall: int, way: int = 1, phase: float = 0.0) -> None:
    """A person on a bicycle, wheels on the road at row `base`, riding to the right (way 1) or the left (-1)."""
    u = max(1.0, tall / 10.0)
    r = max(3, int(1.7 * u))                                            # wheel radius
    ra, rb = (x - int(2.4 * u * way), base - r), (x + int(2.4 * u * way), base - r)   # rear, front wheel centres
    cv2.ellipse(out, (x, base + int(0.3 * u)), (int(4.2 * u), max(1, int(0.5 * u))), 0, 0, 360, (30, 30, 30), -1,
                cv2.LINE_AA)
    for c_ in (ra, rb):
        cv2.circle(out, c_, r, (25, 25, 25), max(2, int(0.35 * u)), cv2.LINE_AA)
        cv2.circle(out, c_, max(1, r // 5), (150, 150, 150), -1, cv2.LINE_AA)
    crank = (x, base - r)
    seat = (x - int(0.8 * u * way), base - r - int(2.6 * u))
    bar = (x + int(1.9 * u * way), base - r - int(2.9 * u))
    frame = (30, 30, 210)
    for a, b in ((ra, crank), (crank, seat), (seat, ra), (crank, bar), (bar, rb), (seat, (bar[0], seat[1]))):
        cv2.line(out, a, b, frame, max(2, int(0.35 * u)), cv2.LINE_AA)
    ph = time.monotonic() * 9.0 + phase                                 # pedalling
    hip = (seat[0], seat[1] - int(0.3 * u))
    for s in (0.0, math.pi):
        ped = (int(crank[0] + 0.9 * u * math.cos(ph + s)), int(crank[1] + 0.9 * u * math.sin(ph + s)))
        knee = (int((hip[0] + ped[0]) / 2 + 0.9 * u * way), int((hip[1] + ped[1]) / 2 - 0.5 * u))
        cv2.line(out, hip, knee, (60, 45, 40), max(2, int(0.6 * u)), cv2.LINE_AA)
        cv2.line(out, knee, ped, (60, 45, 40), max(2, int(0.55 * u)), cv2.LINE_AA)
    sh = (hip[0] + int(1.1 * u * way), hip[1] - int(2.7 * u))             # leaning forward
    cv2.line(out, hip, sh, (40, 150, 230), max(3, int(1.1 * u)), cv2.LINE_AA)   # an orange shirt
    cv2.line(out, sh, (bar[0], bar[1] - int(0.2 * u)), (30, 120, 200), max(2, int(0.45 * u)), cv2.LINE_AA)
    head = (sh[0] + int(0.5 * u * way), sh[1] - int(1.2 * u))
    cv2.circle(out, head, max(3, int(0.9 * u)), (150, 185, 225), -1, cv2.LINE_AA)
    cv2.ellipse(out, (head[0], head[1] - int(0.2 * u)), (max(3, int(1.05 * u)), max(2, int(0.75 * u))), 0, 180, 360,
                (230, 230, 240), -1, cv2.LINE_AA)                       # a white helmet


# ---------------------------------------------------------------------------------------------- the oncoming car
def car_front(out: np.ndarray, cx: int, base: int, px_cm: float, colour=(170, 60, 40)) -> None:
    """A car seen from the front (coming towards the camera), its wheels on row `base`, centred at cx;
    px_cm: picture px per cm at its distance. ~8.5 cm wide, ~6 cm high (the scale of the 8 cm people)."""
    wd, hb, hr = 8.5 * px_cm, 3.2 * px_cm, 6.0 * px_cm                  # width, body top, roof (people: 8 cm)
    x0, x1 = int(cx - wd / 2), int(cx + wd / 2)
    ground = base
    cv2.ellipse(out, (cx, ground), (int(wd * 0.62), max(2, int(0.5 * px_cm))), 0, 0, 360, (25, 25, 25), -1,
                cv2.LINE_AA)
    for xw in (x0 + int(0.06 * wd), x1 - int(0.22 * wd)):              # tyres
        cv2.rectangle(out, (xw, ground - int(0.9 * px_cm)), (xw + int(0.16 * wd), ground), (20, 20, 20), -1)
    body = np.array([(x0, ground - int(0.5 * px_cm)), (x1, ground - int(0.5 * px_cm)), (x1, ground - int(hb)),
                     (x0, ground - int(hb))], np.int32)
    cv2.fillPoly(out, [body], colour, cv2.LINE_AA)
    cab = np.array([(x0 + int(0.06 * wd), ground - int(hb)), (x1 - int(0.06 * wd), ground - int(hb)),
                    (x1 - int(0.2 * wd), ground - int(hr)), (x0 + int(0.2 * wd), ground - int(hr))], np.int32)
    cv2.fillPoly(out, [cab], tuple(int(c * 0.85) for c in colour), cv2.LINE_AA)
    glass = np.array([(x0 + int(0.12 * wd), ground - int(hb) - 1), (x1 - int(0.12 * wd), ground - int(hb) - 1),
                      (x1 - int(0.23 * wd), ground - int(hr * 0.93)), (x0 + int(0.23 * wd), ground - int(hr * 0.93))],
                     np.int32)
    cv2.fillPoly(out, [glass], (70, 50, 40), cv2.LINE_AA)               # the windscreen
    cv2.line(out, (x0 + int(0.3 * wd), ground - int(hr * 0.85)), (x0 + int(0.4 * wd), ground - int(hb * 1.1)),
             (150, 130, 120), max(1, int(0.15 * px_cm)), cv2.LINE_AA)  # a reflection
    gy = ground - int(1.1 * px_cm)
    cv2.rectangle(out, (cx - int(0.18 * wd), gy - int(0.3 * px_cm)), (cx + int(0.18 * wd), gy + int(0.3 * px_cm)),
                  (30, 30, 30), -1)                                     # the grille
    cv2.rectangle(out, (x0, ground - int(0.65 * px_cm)), (x1, ground - int(0.35 * px_cm)), (200, 200, 205), -1)
    layer = out.copy()
    for hx in (x0 + int(0.14 * wd), x1 - int(0.14 * wd)):                # headlights, glowing
        cv2.circle(layer, (hx, gy), max(4, int(1.6 * px_cm)), (210, 245, 255), -1, cv2.LINE_AA)
    _blend(out, layer, 0.35)
    for hx in (x0 + int(0.14 * wd), x1 - int(0.14 * wd)):
        cv2.ellipse(out, (hx, gy), (max(2, int(0.55 * px_cm)), max(1, int(0.35 * px_cm))), 0, 0, 360,
                    (235, 255, 255), -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------------------------- the dashboard
def hud(out: np.ndarray, wheel: float, speed: float, max_speed: float = 30.0) -> None:
    """The driver's dashboard: steering wheel (turned by the wheel sent, 50 = straight, 0 / 100 = full lock),
    the speed gauge (speed %), the gear and the turn arrows."""
    h, w = out.shape[:2]
    # a dark dashboard edge along the bottom
    layer = out.copy()
    dash = np.array([(0, h), (0, int(0.9 * h)), (int(0.25 * w), int(0.86 * h)), (int(0.75 * w), int(0.86 * h)),
                     (w, int(0.9 * h)), (w, h)], np.int32)
    cv2.fillPoly(layer, [dash], (22, 22, 26), cv2.LINE_AA)
    _blend(out, layer, 0.55)

    # the steering wheel, its lower half under the picture
    c = (w // 2, int(h * 1.10))
    R = int(0.30 * h)
    ang = (float(wheel) - 50.0) / 50.0 * 120.0                          # full lock = 120 degrees
    layer = out.copy()
    cv2.circle(layer, c, R, (35, 35, 38), max(6, int(0.055 * h)), cv2.LINE_AA)   # the rim
    cv2.circle(layer, c, R, (70, 70, 75), max(2, int(0.012 * h)), cv2.LINE_AA)   # its shine
    for base in (180.0, 0.0, 90.0):                                     # spokes: left, right, down
        a = math.radians(base + ang)
        p = (int(c[0] + R * math.cos(a)), int(c[1] + R * math.sin(a)))
        cv2.line(layer, c, p, (45, 45, 50), max(5, int(0.04 * h)), cv2.LINE_AA)
    cv2.circle(layer, c, int(0.33 * R), (40, 40, 45), -1, cv2.LINE_AA)  # the hub
    cv2.circle(layer, c, int(0.12 * R), (150, 110, 60), -1, cv2.LINE_AA)
    a = math.radians(-90.0 + ang)                                       # the red top mark
    for dr in (-0.02, 0.02):
        pa = (int(c[0] + R * math.cos(a + dr)), int(c[1] + R * math.sin(a + dr)))
        cv2.circle(layer, pa, max(3, int(0.022 * h)), (40, 40, 220), -1, cv2.LINE_AA)
    _blend(out, layer, 0.88)

    # the speed gauge, bottom left
    g = (int(0.11 * w), int(0.93 * h))
    gr = int(0.11 * h)
    layer = out.copy()
    cv2.ellipse(layer, g, (gr, gr), 0, 180, 360, (15, 15, 18), -1, cv2.LINE_AA)
    _blend(out, layer, 0.7)
    cv2.ellipse(out, g, (gr, gr), 0, 180, 360, (200, 200, 205), 2, cv2.LINE_AA)
    k = max(0.0, min(1.0, abs(float(speed)) / max_speed))
    cv2.ellipse(out, g, (gr - 4, gr - 4), 0, 180, 180 + 180 * k,
                (60, 200, 90) if speed >= 0 else (60, 140, 240), 4, cv2.LINE_AA)
    for j in range(7):                                                  # ticks
        aj = math.radians(180 + 30 * j)
        cv2.line(out, (int(g[0] + (gr - 9) * math.cos(aj)), int(g[1] + (gr - 9) * math.sin(aj))),
                 (int(g[0] + gr * math.cos(aj)), int(g[1] + gr * math.sin(aj))), (200, 200, 205), 1, cv2.LINE_AA)
    an = math.radians(180 + 180 * k)
    cv2.line(out, g, (int(g[0] + (gr - 6) * math.cos(an)), int(g[1] + (gr - 6) * math.sin(an))),
             (40, 40, 230), 2, cv2.LINE_AA)
    cv2.circle(out, g, 3, (230, 230, 230), -1, cv2.LINE_AA)
    f = cv2.FONT_HERSHEY_SIMPLEX
    txt = f"{abs(speed):.0f}%"
    (tw, _), _ = cv2.getTextSize(txt, f, 0.5, 1)
    cv2.putText(out, txt, (g[0] - tw // 2, g[1] - 6), f, 0.5, (240, 240, 240), 1, cv2.LINE_AA)

    # the gear, bottom right, and the turn arrows beside the wheel
    gear = "R" if speed < -0.5 else ("P" if abs(speed) <= 0.5 else "D")
    col = {"R": (60, 140, 240), "P": (200, 200, 205), "D": (60, 200, 90)}[gear]
    gx, gy = int(0.89 * w), int(0.955 * h)
    cv2.rectangle(out, (gx - 16, gy - 24), (gx + 16, gy + 6), (15, 15, 18), -1, cv2.LINE_AA)
    cv2.rectangle(out, (gx - 16, gy - 24), (gx + 16, gy + 6), col, 2, cv2.LINE_AA)
    cv2.putText(out, gear, (gx - 8, gy), f, 0.7, col, 2, cv2.LINE_AA)
    blink = int(time.monotonic() * 3) % 2 == 0
    for side, on in ((-1, wheel < 40), (1, wheel > 60)):
        ax, ay = w // 2 + side * int(0.36 * h), int(0.92 * h)
        tri = np.array([(ax + side * 12, ay), (ax - side * 4, ay - 9), (ax - side * 4, ay + 9)], np.int32)
        cv2.fillPoly(out, [tri], (60, 220, 90) if (on and blink) else (60, 60, 65), cv2.LINE_AA)
