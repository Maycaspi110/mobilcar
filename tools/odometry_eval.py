r"""Visual odometry: run the room map's motion (map mode 19) on a recorded run as pure dead reckoning and compare it
with the ground truth from the overhead phone video (tools/odometry_gt.py).

No lap closure, no board-size scaling, no landmark fixes: the pose is what the camera measured, frame after frame.
The ground truth is used only here, to score: time offset (found from the turn rate), the start pose, the errors.

usage:
  tools/odometry_eval.py track RUN_DIR --variant baseline|improved [--out outputs/odometry/eval]
  tools/odometry_eval.py compare ODO.csv GT.csv [--label NAME] [--out outputs/odometry/eval]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "simulator"), str(ROOT / "vendor/asg4")]


# ---------------------------------------------------------------- odometry on a recorded run
def track(run: Path, variant: str, cfg: str = "config/universal_pink.json") -> list[tuple]:
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.board_topview import commands_path
    from mobilcar.config import load_config
    from mobilcar.room_map import RoomMapDrive

    pipe = make_pipeline(load_config(cfg))
    drive = RoomMapDrive.for_live(pipe, accelerate=False)
    drive.close()                                  # synchronous
    learner = drive.learner
    learner.board_cm = None                        # no scaling to the board's size
    learner._check_learning_closure = lambda *a, **k: None   # no lap closure: pure dead reckoning
    if variant != "baseline":
        from mobilcar import odometry_vo
        odometry_vo.install(learner, variant)
    rows = []
    video = cv2.VideoCapture(str(run / "original.mp4"))
    with commands_path(run).open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            ok, frame = video.read()
            if not ok:
                break
            if not int(row.get("processed") or 1):
                continue
            t = float(row["time"])
            result = pipe.step(frame, t, render=False)
            line, tier = drive.measure(result)
            drive.observe(result.frame, t, line, tier)
            drive.issued(t, float(row["wheel"]), float(row["speed"]))
            p = learner.pose
            rows.append((t, int(row["frame"]), float(p[0]), float(p[1]), float(p[2]), float(learner.distance)))
    return rows


def save_track(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "frame", "x_m", "y_m", "yaw_rad", "dist_m"])
        w.writerows([[f"{r[0]:.4f}", r[1]] + [f"{v:.5f}" for v in r[2:]] for r in rows])


# ---------------------------------------------------------------- comparison
def load_gt(path):
    g = np.genfromtxt(path, delimiter=",", names=True)
    ok = g["ok"] == 1
    # board picture: x right, y DOWN -> flip y so that +yaw = left (as the odometry)
    return dict(t=g["t"][ok], x=g["x_cm"][ok] / 100, y=-g["y_cm"][ok] / 100, yaw=-g["yaw_rad"][ok])


def load_odo(path):
    o = np.genfromtxt(path, delimiter=",", names=True)
    return dict(t=o["t"], x=o["x_m"], y=o["y_m"], yaw=o["yaw_rad"], dist=o["dist_m"])


def rate(t, yaw, grid, smooth=0.2):
    y = np.interp(grid, t, yaw)
    r = np.gradient(y, grid)
    k = max(1, int(smooth / (grid[1] - grid[0])))
    return np.convolve(r, np.ones(k) / k, mode="same")


def find_offset(gt, odo, search=(-45.0, 45.0), dt=0.05, smooth=0.8):
    """car time = phone time + offset, from the turn rate (the phone sees the car turn when its camera does)."""
    grid_g = np.arange(gt["t"][0], gt["t"][-1], dt)
    rg = rate(gt["t"], gt["yaw"], grid_g, smooth)
    oyaw = np.unwrap(odo["yaw"])
    best = (-np.inf, 0.0)
    for off in np.arange(search[0], search[1], dt):
        tt = grid_g + off
        m = (tt >= odo["t"][0]) & (tt <= odo["t"][-1])
        if m.sum() * dt < 15:
            continue
        ro = rate(odo["t"], oyaw, tt[m], smooth)
        c = np.corrcoef(rg[m], ro)[0, 1]
        if c > best[0]:
            best = (c, off)
    return best[1], best[0]


def chord_length(x, y, step=0.03):
    """distance along a noisy path: a walk in 3 cm chords (frame-to-frame jitter of the phone track would add
    ~2.4 %; a 3 cm chord on the tightest turn, R ~ 12 cm, is 0.3 % short). Linear in time between chords."""
    s = np.full(len(x), np.nan)
    px, py, L, k0 = x[0], y[0], 0.0, 0
    s[0] = 0.0
    for k in range(1, len(x)):
        d = math.hypot(x[k] - px, y[k] - py)
        if d >= step:
            L += d
            s[k] = L
            px, py = x[k], y[k]
    have = np.isfinite(s)
    return np.interp(np.arange(len(x)), np.nonzero(have)[0], s[have])


def se2(x, y, yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw), x], [math.sin(yaw), math.cos(yaw), y], [0, 0, 1.0]])


def compare(odo_csv: Path, gt_csv: Path, label: str, out: Path, offset=None, window=None) -> dict:
    gt, odo = load_gt(gt_csv), load_odo(odo_csv)
    corr = None
    if offset is None:
        offset, corr = find_offset(gt, odo)
    tg = gt["t"] + offset                                  # GT on the car's clock
    lo, hi = max(tg[0], odo["t"][0]), min(tg[-1], odo["t"][-1])
    if window is not None:                                 # (from, to) in car time: calibration / test halves
        lo, hi = max(lo, window[0]), min(hi, window[1])
    m = (odo["t"] >= lo) & (odo["t"] <= hi)
    t = odo["t"][m]
    G = {k: np.interp(t, tg, np.unwrap(gt[k]) if k == "yaw" else gt[k]) for k in ("x", "y", "yaw")}
    # drop GT gaps longer than 0.2 s (car not found in the phone video)
    gap = np.interp(t, tg[1:], np.diff(tg)) <= 0.2
    O = {k: odo[k][m] for k in ("x", "y", "yaw", "dist")}
    O["yaw"] = np.unwrap(O["yaw"])
    # start: the odometry put on the GT's start point, turned so that the chords of their first 10 cm agree.
    # (The GT heading is the car centre's motion: in a turn it is up to 10 deg off the rear axle's, and a start
    # heading error turns the whole path; the first 10 cm of each path are measured the same way.)
    s_g0 = np.interp(t, tg, chord_length(gt["x"], gt["y"]))
    k10 = int(np.searchsorted(s_g0 - s_g0[0], 0.10))
    chord_g = math.atan2(G["y"][k10] - G["y"][0], G["x"][k10] - G["x"][0])
    chord_o = math.atan2(O["y"][k10] - O["y"][0], O["x"][k10] - O["x"][0])
    T = se2(G["x"][0], G["y"][0], chord_g) @ np.linalg.inv(se2(O["x"][0], O["y"][0], chord_o))
    P = T @ np.vstack([O["x"], O["y"], np.ones_like(t)])
    ox, oy = P[0], P[1]
    # heading: the odometry's turn since the start, on the GT heading at the start (the same 10 cm chord offset:
    # GT yaw at k10 minus the odometry's turn over those 10 cm)
    yaw0 = float(G["yaw"][k10] - (O["yaw"][k10] - O["yaw"][0]))
    oyaw = O["yaw"] - O["yaw"][0] + yaw0
    e_pos = np.hypot(ox - G["x"], oy - G["y"])
    e_yaw = np.degrees(oyaw - G["yaw"])
    s_gt = np.interp(t, tg, chord_length(gt["x"], gt["y"])) 
    s_gt -= s_gt[0]
    s_odo = O["dist"] - O["dist"][0]
    # segment drift: every segment of D metres of real path, both started on the GT pose
    seg = {}
    for D in (0.5, 1.0, 2.0):
        errs = []
        for i in range(0, len(t), 3):
            j = np.searchsorted(s_gt, s_gt[i] + D)
            if j >= len(t) or not (gap[i:j + 1].all()):
                continue
            # start both on the same point and the same direction: the chord of their first 10 cm (the GT's
            # heading in a turn is the car centre's motion, up to 10 deg off the rear axle's)
            k = np.searchsorted(s_gt, s_gt[i] + 0.10)
            dg = math.atan2(G["y"][k] - G["y"][i], G["x"][k] - G["x"][i])
            do = math.atan2(oy[k] - oy[i], ox[k] - ox[i])
            Ti = se2(G["x"][i], G["y"][i], dg) @ np.linalg.inv(se2(ox[i], oy[i], do))
            pe = Ti @ np.array([ox[j], oy[j], 1.0])
            errs.append(np.hypot(pe[0] - G["x"][j], pe[1] - G["y"][j]) / D * 100)
        if errs:
            seg[f"{int(D * 100)}cm"] = {"n": len(errs), "median_pct": round(float(np.median(errs)), 2),
                                        "p90_pct": round(float(np.percentile(errs, 90)), 2),
                                        "max_pct": round(float(np.max(errs)), 2)}
    # heading after a real 360 deg turn
    turns = []
    for i in range(0, len(t), 3):
        j = np.searchsorted(np.abs(G["yaw"] - G["yaw"][i]) >= 2 * math.pi, True)
        idx = np.nonzero(np.abs(G["yaw"][i:] - G["yaw"][i]) >= 2 * math.pi)[0]
        if not len(idx):
            break
        j = i + idx[0]
        if gap[i:j + 1].all():
            turns.append(abs(math.degrees((oyaw[j] - oyaw[i]) - (G["yaw"][j] - G["yaw"][i]))))
    # speeds (0.2 s windows)
    def spd(s):
        w = 0.2
        j = np.searchsorted(t, t + w)
        j = np.minimum(j, len(t) - 1)
        return (s[j] - s) / np.maximum(t[j] - t, 1e-3)
    v_gt, v_odo = spd(s_gt), spd(s_odo)
    rep = {"label": label, "offset_s": round(float(offset), 3), "sync_corr": None if corr is None else round(float(corr), 3),
           "compared_s": round(float(t[-1] - t[0]), 2), "from_s": round(float(t[0]), 2), "to_s": round(float(t[-1]), 2),
           "gt_path_m": round(float(s_gt[-1]), 3), "odo_path_m": round(float(s_odo[-1]), 3),
           "distance_error_pct": round(float((s_odo[-1] - s_gt[-1]) / s_gt[-1] * 100), 2),
           "gt_turn_deg": round(float(math.degrees(G["yaw"][-1] - G["yaw"][0])), 1),
           "odo_turn_deg": round(float(math.degrees(oyaw[-1] - oyaw[0])), 1),
           "final_position_error_m": round(float(e_pos[-1]), 3),
           "final_drift_pct": round(float(e_pos[-1] / s_gt[-1] * 100), 2),
           "max_position_error_m": round(float(e_pos.max()), 3),
           "final_heading_error_deg": round(float(e_yaw[-1]), 1),
           "segment_drift": seg,
           "heading_error_after_360_deg": ({"n": len(turns), "median": round(float(np.median(turns)), 1),
                                            "max": round(float(np.max(turns)), 1)} if turns else None),
           "speed_median_gt_cm_s": round(float(np.median(v_gt[v_gt > 0.03]) * 100), 2),
           "speed_median_odo_cm_s": round(float(np.median(v_odo[v_odo > 0.03]) * 100), 2)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"cmp_{label}.npz", t=t, gx=G["x"], gy=G["y"], gyaw=G["yaw"], ox=ox, oy=oy, oyaw=oyaw,
             e_pos=e_pos, e_yaw=e_yaw, v_gt=v_gt, v_odo=v_odo, s_gt=s_gt, s_odo=s_odo)
    (out / f"cmp_{label}.json").write_text(json.dumps(rep, indent=1))
    return rep


# ---------------------------------------------------------------- plots (OpenCV, no extra package)
COL = {"gt": (40, 40, 40), "baseline": (40, 40, 220), "improved": (200, 120, 20)}


def _axes(img, x0, y0, w, h, xr, yr, title, xl, yl):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (180, 180, 180), 1)
    cv2.putText(img, title, (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for k in range(5):
        xv = xr[0] + (xr[1] - xr[0]) * k / 4
        yv = yr[0] + (yr[1] - yr[0]) * k / 4
        px = int(x0 + w * k / 4)
        py = int(y0 + h - h * k / 4)
        cv2.line(img, (px, y0 + h), (px, y0 + h + 4), (120, 120, 120), 1)
        cv2.putText(img, f"{xv:.3g}", (px - 12, y0 + h + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)
        cv2.line(img, (x0 + w, py), (x0 + w - 3, py), (120, 120, 120), 1)
        cv2.putText(img, f"{yv:.3g}", (x0 - 42, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)
    cv2.putText(img, xl, (x0 + w - 60, y0 + h + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1)
    cv2.putText(img, yl, (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1)

    def to(px_x, px_y):
        X = x0 + (np.asarray(px_x) - xr[0]) / (xr[1] - xr[0] + 1e-12) * w
        Y = y0 + h - (np.asarray(px_y) - yr[0]) / (yr[1] - yr[0] + 1e-12) * h
        return np.column_stack([X, Y]).astype(np.int32)
    return to


def plot(cmps: dict, out_png: Path, board_png: Path | None = None):
    """cmps: {variant: npz}. 6 panels: path, speed, heading, position error, heading error, segment drift."""
    W, H = 1500, 980
    img = np.full((H, W, 3), 255, np.uint8)
    g = next(iter(cmps.values()))
    # 1 path (board cm, y up)
    xs = np.r_[g["gx"], *[c["ox"] for c in cmps.values()]] * 100
    ys = np.r_[g["gy"], *[c["oy"] for c in cmps.values()]] * 100
    pad = 5
    xr, yr = (min(0, xs.min()) - pad, max(70, xs.max()) + pad), (min(-100, ys.min()) - pad, max(0, ys.max()) + pad)
    side = max(xr[1] - xr[0], yr[1] - yr[0])
    xr, yr = (xr[0], xr[0] + side), (yr[0], yr[0] + side)
    to = _axes(img, 60, 40, 420, 420, xr, yr, "path on the board (cm): black = phone (truth)", "x cm", "y cm")
    cv2.rectangle(img, tuple(to([0], [0])[0]), tuple(to([70], [-100])[0]), (230, 200, 230), 1)
    cv2.polylines(img, [to(g["gx"] * 100, g["gy"] * 100)], False, COL["gt"], 2, cv2.LINE_AA)
    for name, c in cmps.items():
        cv2.polylines(img, [to(c["ox"] * 100, c["oy"] * 100)], False, COL.get(name, (0, 160, 0)), 1, cv2.LINE_AA)
    y_leg = 480
    for name in ["gt", *cmps]:
        cv2.line(img, (70, y_leg), (100, y_leg), COL.get(name, (0, 160, 0)), 2)
        cv2.putText(img, "phone (truth)" if name == "gt" else name, (108, y_leg + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1)
        y_leg += 20

    def series(x0, y0, title, yl, key_gt, key, scale=1.0, absval=False):
        t = g["t"]
        vals = ([g[key_gt] * scale] if key_gt else []) + [c[key] * scale for c in cmps.values()]
        if absval:
            vals = [np.abs(v) for v in vals]
        lo = min(float(np.nanmin(v)) for v in vals)
        hi = max(float(np.nanmax(v)) for v in vals)
        to2 = _axes(img, x0, y0, 420, 230, (t[0], t[-1]), (lo, hi + 1e-9), title, "car time s", yl)
        if key_gt:
            cv2.polylines(img, [to2(t, vals[0])], False, COL["gt"], 2, cv2.LINE_AA)
        for (name, c), v in zip(cmps.items(), vals[1 if key_gt else 0:]):
            cv2.polylines(img, [to2(c["t"], v)], False, COL.get(name, (0, 160, 0)), 1, cv2.LINE_AA)

    series(560, 40, "speed (cm/s)", "cm/s", "v_gt", "v_odo", 100)
    series(1040, 40, "heading (deg, unwrapped)", "deg", "gyaw", "oyaw", 180 / math.pi)
    series(560, 340, "position error (cm), accumulated", "cm", None, "e_pos", 100)
    series(1040, 340, "heading error (deg), accumulated", "deg", None, "e_yaw", 1)

    # drift % along the run = position error / path driven so far
    t = g["t"]
    vals = [c["e_pos"] / np.maximum(c["s_gt"], 0.3) * 100 for c in cmps.values()]
    hi = max(10.0, max(float(np.nanmax(v)) for v in vals))
    to3 = _axes(img, 560, 650, 900, 250, (t[0], t[-1]), (0, hi), "drift % = position error / real path so far "
                "(from 0.3 m; line = 5 %)", "car time s", "%")
    cv2.polylines(img, [to3([t[0], t[-1]], [5, 5])], False, (0, 170, 0), 1)
    for (name, c), v in zip(cmps.items(), vals):
        cv2.polylines(img, [to3(c["t"], v)], False, COL.get(name, (0, 160, 0)), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_png), img)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("track")
    a1.add_argument("run")
    a1.add_argument("--variant", default="baseline")
    a1.add_argument("--out", default="outputs/odometry/eval")
    a2 = sub.add_parser("compare")
    a2.add_argument("odo")
    a2.add_argument("gt")
    a2.add_argument("--label", default="baseline")
    a2.add_argument("--offset", type=float)
    a2.add_argument("--window", type=float, nargs=2, help="car time from, to")
    a2.add_argument("--out", default="outputs/odometry/eval")
    a = ap.parse_args()
    if a.cmd == "track":
        run = Path(a.run)
        p = Path(a.out) / f"odo_{run.name}_{a.variant}.csv"
        save_track(track(run, a.variant), p)
        print(p)
    else:
        print(json.dumps(compare(Path(a.odo), Path(a.gt), a.label, Path(a.out), a.offset, a.window), indent=1))


if __name__ == "__main__":
    main()
