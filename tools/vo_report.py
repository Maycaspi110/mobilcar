r"""The visual odometry's accuracy, for the report (docs/VO_REPORT.md). Every number comes from recorded runs; the
odometry is the app's (tools/vo_replay.py: every camera frame). Raw odometry and the position after the visual
fixes are scored apart. Nothing is corrected or scaled to fit a reference.

References, and what each is good for:
  - the overhead phone video of run 12:49 (tools/odometry_gt.py): position, path length, speed, heading. The ONLY
    outside reference for the position. It is also the run the odometry was designed on (calibration data).
  - the car camera's own return to an earlier view (SIFT + RANSAC): the true turn of a lap = 360 deg + the view's
    rotation at the return. The same camera and the same room, but not the odometry's frame-to-frame chain.
  - standing still (manual run 18:27:31, no command): the truth is zero motion.
  - straight pushes (manual run 18:27:56) filmed from above (phone 18:30:36): the push length on the board, scaled by
    the road's width and the dashes' period on this board.

usage: tools/vo_report.py [--out outputs/odometry/report] [--img docs/img]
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
REPLAY = ROOT / "outputs" / "odometry" / "replay"
GT_1249 = ROOT / "outputs" / "odometry" / "gt" / "gt_phone_125105.csv"
LAP_RUNS = ("run_20261230_150948", "run_20261230_155635", "run_20261230_183217")   # autonomous laps, no objects
STAND_RUN = "web_manual_20261230_182731"
STRAIGHT_RUN = "web_manual_20261230_182756"
ROAD_CM, DASH_CM = 12.3, 4.2         # this board, line centre to line centre / one dash period (see phone_track)


# ------------------------------------------------------------------------------------------- statistics
def stats(v) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)), "sd": float(np.std(v, ddof=1))
            if len(v) > 1 else 0.0, "max_abs": float(np.max(np.abs(v))), "rmse": float(np.sqrt(np.mean(v ** 2)))}


def rnd(x, k=2):
    if isinstance(x, dict):
        return {a: rnd(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(b, k) for b in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


# ------------------------------------------------------------------------------------------- data
def load_replay(run: str) -> dict:
    p = REPLAY / run / "odometry_raw.csv"
    with p.open() as f:
        r = list(csv.DictReader(f))
    g = lambda k: np.array([float(x[k]) if x[k] not in ("", None) else np.nan for x in r])
    return {"t": g("t"), "rx": g("raw_x_m"), "ry": g("raw_y_m"), "ryaw": g("raw_yaw_rad"), "dist": g("raw_dist_m"),
            "mx": g("map_x_m"), "my": g("map_y_m"), "myaw": g("map_yaw_rad"), "phase": [x["phase"] for x in r],
            "speed_cmd": g("drive_speed"), "wheel": g("drive_wheel")}


def frame_times(run: str) -> np.ndarray:
    for name in ("commands.csv", "telemetry.csv"):
        p = ROOT / "outputs" / run / name
        if p.exists():
            with p.open() as f:
                return np.array([float(x["time"]) for x in csv.DictReader(f)])
    raise FileNotFoundError(run)


def signed_dist(o: dict) -> np.ndarray:
    """Path length with reverse counted as reverse (the raw distance counts forward motion only): the steps'
    projection on the heading."""
    dx, dy = np.diff(o["rx"]), np.diff(o["ry"])
    h = o["ryaw"][:-1]
    return np.r_[0.0, np.cumsum(dx * np.cos(h) + dy * np.sin(h))]


# ------------------------------------------------------------------------------------------- 1. the phone (12:49)
def score_against_gt(out: Path) -> dict:
    from tools import odometry_eval as ev
    o = load_replay("run_20261230_124940")
    rep = {}
    for which in ("raw", "map"):
        x, y, yaw = (o["rx"], o["ry"], o["ryaw"]) if which == "raw" else (o["mx"], o["my"], o["myaw"])
        p = out / f"track_124940_{which}.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "frame", "x_m", "y_m", "yaw_rad", "dist_m"])
            for k in range(len(o["t"])):
                w.writerow([f"{o['t'][k]:.4f}", k, f"{x[k]:.5f}", f"{y[k]:.5f}", f"{yaw[k]:.6f}", f"{o['dist'][k]:.5f}"])
        cmp = ev.compare(p, GT_1249, f"124940_{which}", out)
        z = np.load(out / f"cmp_124940_{which}.npz")
        t, e_pos = z["t"], z["e_pos"]
        gx, gy, gyaw, ox, oy, oyaw = z["gx"], z["gy"], z["gyaw"], z["ox"], z["oy"], z["oyaw"]
        s_gt, s_odo = z["s_gt"], z["s_odo"]
        moving = z["v_gt"] > 0.03
        dv = (z["v_odo"] - z["v_gt"])[moving] * 100
        # turn rate: both headings smoothed over 0.3 s (the phone's heading is noisy: +-6 deg in short windows)
        grid = np.arange(t[0] + 0.3, t[-1] - 0.3, 0.05)
        rg = np.degrees(ev.rate(t, gyaw, grid, 0.3))
        ro = np.degrees(ev.rate(t, oyaw, grid, 0.3))
        # ATE: the start-aligned error (as compare); and after the best rigid fit (rotation + shift, no scale)
        P, Q = np.c_[ox, oy], np.c_[gx, gy]
        mp, mq = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = (U @ Vt).T
        fit = (R @ (P - mp).T).T + mq
        e_fit = np.hypot(*(fit - Q).T)
        # RPE over 1 m and 2 m of real path: position (% of the segment) and heading (deg); all starts (they
        # overlap) and back-to-back segments (independent)
        rpe = {}
        for D in (1.0, 2.0):
            allp, allh, ind_p, ind_h = [], [], [], []
            nxt = 0.0
            for i in range(0, len(t)):
                j = int(np.searchsorted(s_gt, s_gt[i] + D))
                if j >= len(t):
                    break
                dg = math.atan2(gy[min(j, i + 5)] - gy[i], gx[min(j, i + 5)] - gx[i])
                # both segments put on the same start point and the same direction (their own chord of 10 cm)
                k10 = int(np.searchsorted(s_gt, s_gt[i] + 0.10))
                dg = math.atan2(gy[k10] - gy[i], gx[k10] - gx[i])
                do = math.atan2(oy[k10] - oy[i], ox[k10] - ox[i])
                c, s = math.cos(dg - do), math.sin(dg - do)
                vx, vy = ox[j] - ox[i], oy[j] - oy[i]
                ex = gx[i] + c * vx - s * vy - gx[j]
                ey = gy[i] + s * vx + c * vy - gy[j]
                pe = math.hypot(ex, ey) / D * 100
                he = math.degrees((oyaw[j] - oyaw[i]) - (gyaw[j] - gyaw[i]))
                allp.append(pe)
                allh.append(he)
                if s_gt[i] >= nxt:
                    ind_p.append(pe)
                    ind_h.append(he)
                    nxt = s_gt[j]
            rpe[f"{int(D)}m"] = {"overlapping": {"pos_pct": stats(allp), "heading_deg": stats(allh)},
                                 "independent": {"pos_pct": stats(ind_p), "heading_deg": stats(ind_h),
                                                 "values_pct": ind_p, "values_deg": ind_h}}
        rep[which] = {
            "window_s": [cmp["from_s"], cmp["to_s"]], "offset_s": cmp["offset_s"],
            "distance": {"gt_m": cmp["gt_path_m"], "odo_m": cmp["odo_path_m"], "error_pct": cmp["distance_error_pct"]},
            "speed_cm_s": {"gt_median": cmp["speed_median_gt_cm_s"], "odo_median": cmp["speed_median_odo_cm_s"],
                           "error": stats(dv)},
            "turn_rate_deg_s": {"error": stats(ro - rg), "gt_rms": float(np.sqrt(np.mean(rg ** 2)))},
            "turn_deg": {"gt": cmp["gt_turn_deg"], "odo": cmp["odo_turn_deg"],
                         "error": cmp["odo_turn_deg"] - cmp["gt_turn_deg"]},
            "ate_m": {"start_aligned": stats(e_pos), "best_fit_rigid": stats(e_fit)},
            "rpe": rpe,
            "final": {"position_error_m": cmp["final_position_error_m"], "drift_pct": cmp["final_drift_pct"],
                      "heading_error_deg": cmp["final_heading_error_deg"]},
            "series": {"t": t, "gx": gx, "gy": gy, "ox": ox, "oy": oy, "fx": fit[:, 0], "fy": fit[:, 1],
                       "e_pos": e_pos, "s_gt": s_gt, "s_odo": s_odo, "v_gt": z["v_gt"], "v_odo": z["v_odo"],
                       "gyaw": gyaw, "oyaw": oyaw, "grid": grid, "rg": rg, "ro": ro},
        }
    return rep


# ------------------------------------------------------------------------------------------- 2. laps (camera)
def lap_returns(run: str, o: dict, min_inliers: int = 80) -> list[dict]:
    """The car camera's returns to ONE view of the first lap (0.3 m after it starts driving): one return per lap,
    the best-matching frame of each run of matches. Laps between consecutive returns do not overlap."""
    from mobilcar.odometry_vo import FisheyeCamera
    cam = FisheyeCamera(0.032, 0.035)
    tf = frame_times(run)
    fr = np.searchsorted(tf, o["t"] - 1e-4)                  # the video frame of each odometry row
    moving = o["dist"] - o["dist"][0]
    ref = int(np.searchsorted(moving, 0.3))
    cand = [k for k in range(ref, len(o["t"]), 2) if moving[k] > moving[ref] + 1.6]
    want = {int(fr[ref])} | {int(fr[k]) for k in cand}
    cap = cv2.VideoCapture(str(ROOT / "outputs" / run / "original.mp4"))
    pics, i = {}, 0
    while i <= max(want):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            pics[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        i += 1
    sift, bf = cv2.SIFT_create(800), cv2.BFMatcher()
    kp_a, d_a = sift.detectAndCompute(pics[int(fr[ref])], None)
    pa = np.float32([p.pt for p in kp_a])
    w = pics[int(fr[ref])].shape[1]
    scores = []
    for k in cand:
        kp, d = sift.detectAndCompute(pics[int(fr[k])], None)
        n, res = 0, None
        if d is not None and len(kp) >= 60:
            pairs = [a for a, b in bf.knnMatch(d, d_a, k=2) if a.distance < 0.7 * b.distance]
            if len(pairs) >= 12:
                src = np.float32([kp[m.queryIdx].pt for m in pairs])
                dst = pa[[m.trainIdx for m in pairs]]
                _, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                n = int(inl.sum()) if inl is not None else 0
                if n >= min_inliers:
                    keep = inl.ravel().astype(bool)
                    b1, b2 = cam.level_rays(dst[keep], w), cam.level_rays(src[keep], w)
                    res = float(np.median(np.arctan2(b2[:, 0], b2[:, 2]) - np.arctan2(b1[:, 0], b1[:, 2])))
        scores.append((k, n, res))
    out, group = [{"i": ref, "inliers": None, "residual_deg": 0.0}], []
    for k, n, res in scores + [(None, 0, None)]:
        if n >= min_inliers:
            group.append((k, n, res))
        elif group:
            kb, nb, rb = max(group, key=lambda q: q[1])
            if moving[kb] - moving[out[-1]["i"]] > 1.6:       # a lap, not the same pass again
                out.append({"i": kb, "inliers": nb, "residual_deg": math.degrees(rb)})
            group = []
    return out


def hand_moves(o: dict) -> list[tuple[float, float]]:
    """(from, to) where the drive commanded a stop and the camera still turned > 20 deg after the 0.5 s coast-down:
    the car was lifted or carried (not autonomous driving)."""
    t, yaw, sp = o["t"], np.degrees(o["ryaw"]), o["speed_cmd"]
    out, i = [], 0
    while i < len(t):
        if sp[i] <= 0:
            j = i
            while j < len(t) and sp[j] <= 0:
                j += 1
            m = (t[i:j] >= t[i] + 0.5)
            if m.sum() > 2 and np.abs(np.diff(yaw[i:j][m])).sum() > 20:
                out.append((float(t[i]), float(t[j - 1])))
            i = j
        else:
            i += 1
    return out


def app_laps(run: str, o: dict) -> list[dict]:
    """The laps the app verifies (tools/vo_replay.py over every frame): from one return of the camera to the start
    view to the next. Back to back: they do not overlap. The raw turn is the app's; the turn after the visual fixes
    is read from the map pose at the same two moments."""
    with (REPLAY / run / "odometry_laps.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        t1 = float(r["t_end"])
        t0 = t1 - float(r["time_s"])
        i, j = int(np.searchsorted(o["t"], t0)), min(len(o["t"]) - 1, int(np.searchsorted(o["t"], t1)))
        true = float(r["true_deg"])
        map_turn = math.degrees(o["myaw"][j] - o["myaw"][i])
        out.append({"t0": t0, "t1": t1, "length_cm": float(r["length_cm"]), "true_deg": true,
                    "raw_deg": float(r["turn_deg"]), "raw_err_deg": float(r["err_deg"]),
                    "map_deg": map_turn, "map_err_deg": map_turn - true, "raw_closure_cm": float(r["closure_cm"]),
                    "map_closure_cm": math.hypot(o["mx"][j] - o["mx"][i], o["my"][j] - o["my"][i]) * 100,
                    "inliers": int(r["inliers"])})
    return out


def score_laps() -> dict:
    rep = {}
    for run in LAP_RUNS:
        o = load_replay(run)
        hm = hand_moves(o)
        laps = app_laps(run, o)
        for q in laps:
            q["moved_by_hand"] = any(not (h1 < q["t0"] or h0 > q["t1"]) for h0, h1 in hm)
        # a second, independent check: returns to ONE view of the first lap (also the learning lap)
        ret = lap_returns(run, o)
        first = []
        for a, b in zip(ret, ret[1:]):
            i, j = a["i"], b["i"]
            raw_turn = math.degrees(o["ryaw"][j] - o["ryaw"][i])
            k = max(1, round(abs(raw_turn) / 360))
            true = math.copysign(360 * k, raw_turn) + (b["residual_deg"] - a["residual_deg"])
            first.append({"t0": o["t"][i], "t1": o["t"][j], "turns": k, "length_cm": (o["dist"][j] - o["dist"][i]) * 100,
                          "true_deg": true, "raw_err_deg": raw_turn - true,
                          "map_err_deg": math.degrees(o["myaw"][j] - o["myaw"][i]) - true, "inliers": b["inliers"]})
        rep[run] = {"hand_moves": hm, "laps": laps, "first_view_returns": len(ret), "first_view_laps": first,
                    "seconds": float(o["t"][-1]), "distance_m": float(o["dist"][-1]),
                    "turn_deg": float(math.degrees(o["ryaw"][-1] - o["ryaw"][0]))}
    return rep


# ------------------------------------------------------------------------------------------- 3. standing still
def score_standstill() -> dict:
    o = load_replay(STAND_RUN)
    t = o["t"]
    pos = np.hypot(o["rx"] - o["rx"][0], o["ry"] - o["ry"][0]) * 100
    yaw = np.degrees(o["ryaw"] - o["ryaw"][0])
    dur = float(t[-1] - t[0])
    # the speed the app would show: distance over 0.5 s
    j = np.minimum(np.searchsorted(t, t + 0.5), len(t) - 1)
    v = (o["dist"][j] - o["dist"]) / np.maximum(t[j] - t, 1e-3) * 100
    return {"seconds": dur, "frames": int(len(t)), "distance_cm": float(o["dist"][-1] * 100),
            "position_drift_cm": float(pos[-1]), "position_drift_max_cm": float(pos.max()),
            "heading_drift_deg": float(yaw[-1]), "heading_drift_max_deg": float(np.abs(yaw).max()),
            "speed_shown_cm_s": stats(v), "map_position_drift_cm": float(
                np.hypot(o["mx"][-1] - o["mx"][0], o["my"][-1] - o["my"][0]) * 100),
            "series": {"t": t - t[0], "pos": pos, "yaw": yaw}}


# ------------------------------------------------------------------------------------------- 4. straight pushes
def pushes(run: str) -> list[tuple[int, int]]:
    """(first, last) frame index of each push: speed command != 0, joined when < 1.2 s apart in the same direction,
    and the car's own roll after it (until the next command or 1.5 s)."""
    with (ROOT / "outputs" / run / "telemetry.csv").open() as f:
        r = list(csv.DictReader(f))
    t = np.array([float(x["time"]) for x in r])
    sp = np.array([float(x["speed"]) for x in r])
    segs, i = [], 0
    while i < len(t):
        if sp[i] != 0:
            j = i
            while j < len(t) and sp[j] != 0:
                j += 1
            segs.append([i, j - 1, int(np.sign(sp[i]))])
            i = j
        else:
            i += 1
    joined = []
    for s in segs:
        if joined and s[2] == joined[-1][2] and t[s[0]] - t[joined[-1][1]] < 1.2:
            joined[-1][1] = s[1]
        else:
            joined.append(list(s))
    return [(a, b, d) for a, b, d in joined]


def phone_track(video: Path, ref_t: float = 9.0) -> dict:
    """The car in the overhead phone video, in the pixels of ONE reference frame (the phone is hand-held and moves:
    every frame is mapped to the reference by a SIFT homography of the board's lines, the car masked out). The car is
    its yellow body (the largest yellow blob). The scale is measured in the reference frame, along the car's
    straight, two ways: the road's width (the outer solid line's centre to the inner solid line's centre) and the
    dashes' period. Both measured on THIS board in the rectified view of run 12:49 (tools/odometry_gt.py, board
    70 x 100 cm): 12.3 cm (12.1-12.5; May's ruler: 11.7 cm between the lines, + one 0.5 cm line) and 4.2 cm."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, k = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k % 3 == 0:
            frames.append((k / fps, f))
        k += 1
    sift, bf = cv2.SIFT_create(1500), cv2.BFMatcher()

    def car(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 0] >= 12) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 90)).astype(np.uint8)
        n, lbl, st, c = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None, None
        b = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        return (c[b] if st[b, cv2.CC_STAT_AREA] >= 80 else None), (lbl == b)

    def feats(f, cm):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        msk = np.full(g.shape, 255, np.uint8)
        if cm is not None:
            msk[cv2.dilate(cm.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0] = 0
        return sift.detectAndCompute(g, msk)

    ri = min(range(len(frames)), key=lambda i: abs(frames[i][0] - ref_t))
    ref = frames[ri][1]
    _, rm = car(ref)
    kr, dr = feats(ref, rm)
    pr = np.float32([p.pt for p in kr])
    t, x, y, inl = [], [], [], []
    for tt, f in frames:
        c, cm = car(f)
        if c is None:
            continue
        kp, d = feats(f, cm)
        if d is None:
            continue
        pairs = [a for a, b in bf.knnMatch(d, dr, k=2) if a.distance < 0.7 * b.distance]
        if len(pairs) < 20:
            continue
        H, ok = cv2.findHomography(np.float32([kp[m.queryIdx].pt for m in pairs]), pr[[m.trainIdx for m in pairs]],
                                   cv2.RANSAC, 3.0)
        if H is None:
            continue
        q = cv2.perspectiveTransform(np.float32([[c]]), H)[0, 0]
        t.append(tt); x.append(q[0]); y.append(q[1]); inl.append(int(ok.sum()))
    # the scale, in the reference frame, rows 250-650 of the left straight
    g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(float)
    road, dash_x = [], []
    for yy in range(250, 651, 25):
        dark = np.where(g[yy, :200] < 80)[0]
        if len(dark) < 3:
            continue
        groups = [q for q in np.split(dark, np.where(np.diff(dark) > 3)[0] + 1) if len(q) >= 1]
        cents = [float(np.mean(q)) for q in groups]
        if len(cents) >= 3:
            road.append(cents[2] - cents[0])
            dash_x.append((yy, cents[1]))
        elif len(cents) == 2 and cents[1] - cents[0] > 80:          # a gap between dashes: solid lines only
            road.append(cents[1] - cents[0])
    ys = np.arange(120, 720)
    dy, dx = zip(*dash_x)
    xs = np.interp(ys, dy, dx).astype(int)
    prof = np.array([g[yy, max(0, xx - 4):xx + 5].min() for yy, xx in zip(ys, xs)])
    dark = prof < 90
    starts = ys[1:][dark[1:] & ~dark[:-1]]
    per = np.diff(starts)
    per = per[(per > 25) & (per < 55)]                              # one period (not a gap hidden by the car)
    road_px, dash_px = float(np.median(road)), float(np.median(per))
    return {"t": np.array(t), "x": np.array(x), "y": np.array(y), "inliers": np.array(inl), "fps": fps,
            "road_px": road_px, "dash_px": dash_px, "px_per_cm_road": road_px / ROAD_CM,
            "px_per_cm_dash": dash_px / DASH_CM, "dash_periods_px": per.tolist()}


def score_straight(phone: Path | None) -> dict:
    o = load_replay(STRAIGHT_RUN)
    tf = frame_times(STRAIGHT_RUN)
    sd = signed_dist(o)
    rows = []
    ps = pushes(STRAIGHT_RUN)
    for n, (a, b, d) in enumerate(ps):
        ta, tb = tf[a], tf[b]
        i = int(np.searchsorted(o["t"], ta - 0.05))
        nxt = tf[ps[n + 1][0]] - 0.05 if n + 1 < len(ps) else 1e9
        j = min(len(o["t"]) - 1, int(np.searchsorted(o["t"], min(tb + 1.5, nxt))))   # with the roll after it
        rows.append({"t0": float(ta), "t1": float(tb), "direction": "forward" if d > 0 else "reverse",
                     "odo_signed_cm": float((sd[j] - sd[i]) * 100),
                     "odo_turn_deg": float(math.degrees(o["ryaw"][j] - o["ryaw"][i])), "odo_i": i, "odo_j": j})
    rep = {"pushes": rows, "series": {"t": o["t"], "sd": sd}}
    if phone is None or not phone.exists():
        return rep
    ph = phone_track(phone)
    rep["phone"] = ph
    scale = 0.5 * (ph["px_per_cm_road"] + ph["px_per_cm_dash"])
    rep["phone_scale"] = {"road_px": ph["road_px"], "dash_px": ph["dash_px"], "px_per_cm_road": ph["px_per_cm_road"],
                          "px_per_cm_dash": ph["px_per_cm_dash"], "px_per_cm_used": scale,
                          "uncertainty_pct": abs(ph["px_per_cm_road"] - ph["px_per_cm_dash"]) / scale * 100}
    yy = np.array([np.median(ph["y"][max(0, k - 2):k + 3]) for k in range(len(ph["y"]))])   # 5-sample median
    along = -(yy - yy[0]) / scale                                     # cm along the straight (up = forward)
    # the time offset: the phone's velocity against the odometry's (0.3 s windows), over the whole phone video
    g = np.arange(ph["t"][0] + 0.15, ph["t"][-1] - 0.15, 0.05)
    vel = lambda tt, T, X: np.interp(tt + 0.15, T, X) - np.interp(tt - 0.15, T, X)
    pv = vel(g, ph["t"], along)
    best = (-2.0, 0.0)
    for off in np.arange(o["t"][0] - g[0], o["t"][-1] - g[-1], 0.02):
        c = np.corrcoef(pv, vel(g + off, o["t"], sd))[0, 1]
        if c > best[0]:
            best = (c, off)
    rep["phone_offset_s"], rep["phone_corr"] = best[1], best[0]
    off = best[1]
    for r in rows:
        a, b = o["t"][r["odo_i"]] - off, o["t"][r["odo_j"]] - off
        if a < ph["t"][0] or b > ph["t"][-1]:
            continue
        pa_, pb_ = float(np.interp(a, ph["t"], along)), float(np.interp(b, ph["t"], along))
        xa, xb = float(np.interp(a, ph["t"], ph["x"])), float(np.interp(b, ph["t"], ph["x"]))
        r["phone_cm"] = pb_ - pa_
        r["phone_side_cm"] = (xb - xa) / scale
        r["error_cm"] = r["odo_signed_cm"] - r["phone_cm"]
        r["error_pct"] = r["error_cm"] / abs(r["phone_cm"]) * 100 if abs(r["phone_cm"]) > 1 else None
    # speed: both over 0.2 s windows, on the phone's time grid, where either moves
    gs = np.arange(ph["t"][0] + 0.2, ph["t"][-1] - 0.2, 0.1)
    v_ph = (np.interp(gs + 0.1, ph["t"], along) - np.interp(gs - 0.1, ph["t"], along)) / 0.2
    v_od = (np.interp(gs + off + 0.1, o["t"], sd) - np.interp(gs + off - 0.1, o["t"], sd)) * 100 / 0.2
    mv = (np.abs(v_ph) > 3) | (np.abs(v_od) > 3)
    rep["speed_cm_s"] = {"error": stats((v_od - v_ph)[mv]), "phone_rms": float(np.sqrt(np.mean(v_ph[mv] ** 2))),
                         "phone_peak": float(np.max(np.abs(v_ph))), "odo_peak": float(np.max(np.abs(v_od)))}
    rep["speed_series"] = {"t": gs + off, "v_ph": v_ph, "v_od": v_od}
    rep["phone_along"] = {"t": ph["t"] + off, "cm": along}
    return rep


# ------------------------------------------------------------------------------------------- 5. live coverage
def live_coverage() -> dict:
    out = {}
    for run in ("run_20261230_171609", "run_20261230_173155", "run_20261230_180234", "run_20261230_180557",
                "run_20261230_183217"):
        p = ROOT / "outputs" / run / "odometry_raw.csv"
        if not p.exists():
            continue
        with p.open() as f:
            n = sum(1 for _ in f) - 1
        tf = frame_times(run)
        out[run] = {"camera_frames": int(len(tf)), "odometry_frames": n, "share": n / len(tf)}
    return out


# ------------------------------------------------------------------------------------------- charts (OpenCV)
def hexc(h: str):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


INK, INK2, GRID = hexc("#191919"), hexc("#666666"), hexc("#e6e6e6")
BLUE, ORANGE, AQUA = hexc("#257de0"), hexc("#f47230"), hexc("#00b894")
F = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, s, x, y, sc=0.45, c=INK, th=1, right=False):
    if right:
        x -= cv2.getTextSize(s, F, sc, th)[0][0]
    cv2.putText(img, s, (int(x), int(y)), F, sc, c, th, cv2.LINE_AA)


def _ticks(lo, hi, n=5):
    span = hi - lo if hi > lo else 1.0
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    return np.arange(math.ceil(lo / step) * step, hi + 1e-9, step)


def panel(img, x0, y0, w, h, title, xlabel, ylabel, series, xr=None, yr=None, equal=False, zero=False):
    """series: [(x, y, colour, label, kind)] kind 'line' or 'dots'."""
    xs = np.concatenate([np.asarray(s[0], float) for s in series])
    ys = np.concatenate([np.asarray(s[1], float) for s in series])
    ok = np.isfinite(xs) & np.isfinite(ys)
    xr = xr or (float(xs[ok].min()), float(xs[ok].max()))
    yr = yr or (float(ys[ok].min()), float(ys[ok].max()))
    if yr[1] - yr[0] < 1e-9:
        yr = (yr[0] - 1, yr[1] + 1)
    pad = 0.05 * (yr[1] - yr[0])
    yr = (yr[0] - pad, yr[1] + pad)
    if equal:                                                   # same cm per px both ways
        sx, sy = w / (xr[1] - xr[0]), h / (yr[1] - yr[0])
        s = min(sx, sy)
        cxm, cym = (xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2
        xr = (cxm - w / s / 2, cxm + w / s / 2)
        yr = (cym - h / s / 2, cym + h / s / 2)
    X = lambda v: x0 + (np.asarray(v, float) - xr[0]) / (xr[1] - xr[0]) * w
    Y = lambda v: y0 + h - (np.asarray(v, float) - yr[0]) / (yr[1] - yr[0]) * h
    _text(img, title, x0, y0 - 30, 0.55, INK, 1)
    _text(img, ylabel, x0, y0 - 10, 0.42, INK2)
    for v in _ticks(*yr):
        yy = int(Y(v))
        cv2.line(img, (x0, yy), (x0 + w, yy), (60, 60, 60) if (zero and abs(v) < 1e-9) else GRID, 1)
        _text(img, f"{v:g}", x0 - 6, yy + 4, 0.4, INK2, right=True)
    for v in _ticks(*xr):
        if xlabel == "lap" and abs(v - round(v)) > 1e-6:
            continue
        xx = int(X(v))
        cv2.line(img, (xx, y0 + h), (xx, y0 + h + 4), INK2, 1)
        _text(img, f"{v:g}", xx - 8, y0 + h + 18, 0.4, INK2)
    _text(img, xlabel, x0 + w, y0 + h + 36, 0.42, INK2, right=True)
    lx = x0 + 6
    for xs_, ys_, col, label, kind in series:
        xs_, ys_ = np.asarray(xs_, float), np.asarray(ys_, float)
        good = np.isfinite(xs_) & np.isfinite(ys_)
        if kind == "line":
            pts = np.c_[X(xs_), Y(ys_)]
            seg = np.split(np.arange(len(xs_)), np.where(~good)[0])
            for s_ in seg:
                s_ = s_[good[s_]]
                if len(s_) > 1:
                    cv2.polylines(img, [pts[s_].astype(np.int32)], False, col, 2, cv2.LINE_AA)
        else:
            for a, b in zip(X(xs_[good]), Y(ys_[good])):
                cv2.circle(img, (int(a), int(b)), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (int(a), int(b)), 4, col, -1, cv2.LINE_AA)
        if label:
            if kind == "line":
                cv2.line(img, (lx, y0 + 12), (lx + 22, y0 + 12), col, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, (lx + 11, y0 + 12), 4, col, -1, cv2.LINE_AA)
            _text(img, label, lx + 28, y0 + 16, 0.42, INK)
            lx += 40 + cv2.getTextSize(label, F, 0.42, 1)[0][0]


def canvas(w, h):
    return np.full((h, w, 3), 255, np.uint8)


def charts(gt: dict, laps: dict, stand: dict, straight: dict, img_dir: Path) -> list[str]:
    files = []
    # 1) the path, 12:49
    im = canvas(1500, 640)
    r, m = gt["raw"]["series"], gt["map"]["series"]
    panel(im, 70, 90, 620, 470, "Run 12:49: path against the overhead phone (start-aligned, no fit)", "x, m", "y, m",
          [(r["gx"], r["gy"], INK, "phone (truth)", "line"), (r["ox"], r["oy"], BLUE, "raw odometry", "line"),
           (m["ox"], m["oy"], ORANGE, "after visual fixes", "line")], equal=True)
    panel(im, 800, 90, 640, 470, "Position error along the path (ATE, start-aligned)", "true path, m", "error, cm",
          [(r["s_gt"], r["e_pos"] * 100, BLUE, "raw odometry", "line"),
           (m["s_gt"], m["e_pos"] * 100, ORANGE, "after visual fixes", "line")])
    files.append("vo_path_1249.png")
    cv2.imwrite(str(img_dir / files[-1]), im)
    # 2) speed, turn rate, distance, accumulated angle, 12:49
    im = canvas(1500, 1000)
    panel(im, 70, 90, 620, 340, "Speed (0.2 s windows)", "time, s", "cm/s",
          [(r["t"], r["v_gt"] * 100, INK, "phone (truth)", "line"), (r["t"], r["v_odo"] * 100, BLUE, "camera", "line")])
    panel(im, 820, 90, 620, 340, "Angular velocity (both smoothed 0.3 s)", "time, s", "deg/s (left = +)",
          [(r["grid"], r["rg"], INK, "phone (truth)", "line"), (r["grid"], r["ro"], BLUE, "camera", "line")], zero=True)
    panel(im, 70, 560, 620, 340, "Distance travelled", "time, s", "m",
          [(r["t"], r["s_gt"], INK, "phone (truth)", "line"), (r["t"], r["s_odo"], BLUE, "camera", "line")])
    panel(im, 820, 560, 620, 340, "Accumulated rotation", "time, s", "deg (left = +)",
          [(r["t"], np.degrees(r["gyaw"] - r["gyaw"][0]), INK, "phone (truth)", "line"),
           (r["t"], np.degrees(r["oyaw"] - r["oyaw"][0]), BLUE, "camera (raw)", "line")])
    files.append("vo_signals_1249.png")
    cv2.imwrite(str(img_dir / files[-1]), im)
    # 3) laps: lap error per lap, raw and map
    im = canvas(1500, 520)
    x0 = 70
    for run in LAP_RUNS:
        L = [q for q in laps[run]["laps"] if not q["moved_by_hand"]]
        if not L:
            continue
        k = np.arange(1, len(L) + 1)
        panel(im, x0, 110, 380, 330, f"Run {run[-6:-4]}:{run[-4:-2]}: error per lap", "lap", "deg (raw - true)",
              [(k - 0.12, [q["raw_err_deg"] for q in L], BLUE, "raw", "dots"),
               (k + 0.12, [q["map_err_deg"] for q in L], ORANGE, "after fixes", "dots")],
              xr=(0.5, len(L) + 0.5), yr=(-20, 20), zero=True)
        x0 += 480
    files.append("vo_laps.png")
    cv2.imwrite(str(img_dir / files[-1]), im)
    # 4) standing still and the straight pushes
    im = canvas(1500, 520)
    s = stand["series"]
    panel(im, 70, 110, 620, 330, "Standing still 23.7 s (truth: 0)", "time, s", "cm / deg",
          [(s["t"], s["pos"], BLUE, "position drift, cm", "line"), (s["t"], s["yaw"], ORANGE, "heading drift, deg", "line")],
          zero=True)
    st = straight["series"]
    ser = [(st["t"], st["sd"] * 100, BLUE, "camera, signed distance", "line")]
    if "phone_along" in straight:
        pa = straight["phone_along"]
        base = np.interp(pa["t"][0], st["t"], st["sd"] * 100)
        ser.append((pa["t"], base + pa["cm"], INK, "phone (truth)", "line"))
    panel(im, 820, 110, 620, 330, "Straight pushes (manual 18:27:56)", "time, s", "cm along the straight", ser)
    files.append("vo_stand_straight.png")
    cv2.imwrite(str(img_dir / files[-1]), im)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "report")
    ap.add_argument("--img", type=Path, default=ROOT / "docs" / "img")
    ap.add_argument("--phone-straight", type=Path, default=ROOT / "outputs" / "odometry" / "gt" / "phone_183036.mp4")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gt = score_against_gt(a.out)
    laps = score_laps()
    stand = score_standstill()
    straight = score_straight(a.phone_straight)
    files = charts(gt, laps, stand, straight, a.img)
    strip = lambda d: {k: v for k, v in d.items() if k not in ("series", "phone", "speed_series", "phone_along")}
    rep = {"gt_1249": {k: strip(v) for k, v in gt.items()}, "laps": laps, "standstill": strip(stand),
           "straight": strip(straight), "live_coverage": live_coverage(), "charts": files}
    (a.out / "vo_report.json").write_text(json.dumps(rnd(rep), indent=1, default=float))
    print(json.dumps(rnd(rep), indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
