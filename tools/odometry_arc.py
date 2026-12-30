"""Offline rear-axle experiment. Run python tools/odometry_arc.py RUN --gt PHONE.csv
Defaults for 20261230_124940 only. No commands, loop closure or path rescaling.
Control uses identical raw frames and missing-data policy, not the live controller.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odometry_eval as ev
from mobilcar import odometry_vo as vo


def advance(pose, x, d, arc=True):
    """x is the OLD body-frame forward projection, not distance along the arc."""
    a, b, h, length = pose
    if not math.isfinite(d) or abs(d) >= math.pi / 2:
        raise ValueError("invalid inter-frame rotation")
    y = x * math.tan(d / 2) if arc else 0.
    ds = x * d / math.sin(d) if arc and abs(d) > 1e-8 else x
    c, s = math.cos(h), math.sin(h)
    return a + c*x - s*y, b + s*x + c*y, h + d, length + abs(ds)


def ground_fit(old, new):
    """Static points, rear axle frame (+left). In the mid-heading frame
    lateral translation vanishes, so (Yo-Yn) = tan(d/2)*(Xo+Xn).
    These gates are experimental. Reject weak or spatially clustered support.
    """
    ok = (np.isfinite(old).all(1) & np.isfinite(new).all(1)
          & (old[:, 0] > .15) & (old[:, 0] < .30) & (abs(old[:, 1]) < .15)
          & (new[:, 0] > .09) & (new[:, 0] < .36))
    p, q = old[ok], new[ok]
    if len(p) < 8:
        return None
    angles = 2*np.arctan2(p[:, 1]-q[:, 1], p[:, 0]+q[:, 0])
    d = float(np.median(angles))
    dx = p[:, 0] - math.cos(d)*q[:, 0] + math.sin(d)*q[:, 1]
    keep = (abs(angles-d) < math.radians(.6)) & (abs(dx-np.median(dx)) < .003)
    if keep.sum() < max(8, .65*len(p)) or np.ptp(p[keep, 1]) < .04:
        return None
    return float(np.median(angles[keep])), int(keep.sum())


def blend(room, fit):
    if fit is None or abs(room-fit[0]) > math.radians(1):
        return room
    return room + .2*(fit[0]-room)


def track(run, out):
    m = vo.car_measured()
    cam = vo.FisheyeCamera(m["camera_height_cm"]/100, m["camera_ahead_of_rear_axle_cm"]/100,
                           f_scale=vo.focal_scale())
    room = vo.RoomHeadingVO(165, cam, False)
    pairs = []

    def project(px, width):
        pairs.append(cam.ground(px, width))
        return pairs[-1]

    floor = vo.GroundForwardVO(project)
    floor.zero_still = True
    travel = vo.TravelVO()
    poses = dict.fromkeys(("control", "arc", "fusion"), (0.,)*4)
    rows = {k: [] for k in poses}
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    prev, rate, missed = None, 0., 0
    try:
        with (run / "commands.csv").open(encoding="utf-8-sig") as f, (out/"angles.csv").open("w", newline="") as g:
            w = csv.writer(g)
            w.writerow("t frame room_deg board_deg support fused_deg yaw_source speed_source signed_cm_s fused_deg_s".split())
            for i, r in enumerate(csv.DictReader(f)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"video missing at row {i}")
                if not int(r.get("processed") or 1):
                    continue
                t, n = float(r["time"]), int(r["frame"])
                dt = t-prev if prev is not None else 0.
                if not math.isfinite(t) or (prev is not None and dt <= 0):
                    raise ValueError(f"invalid timestamp at {n}")
                prev = t
                d = room.update(frame)
                if d is not None and math.isfinite(d) and abs(d) <= max(.30, 5*dt) and abs(d) < 1.5:
                    src, missed = "room", 0
                    if dt > .001:
                        rate = .6*d/dt + .4*rate if rate else d/dt
                else:
                    missed += 1
                    src, d = "missing", None
                    if missed <= 3 and 0 < dt <= .15 and rate:
                        src, d = "carry", float(np.clip(rate*dt, -.35, .35))
                    else:
                        rate = 0.
                pairs.clear()
                x = floor.update(frame, d)
                step = travel.update(dt, 0., x, True)
                measured = x is not None and travel.since == 0
                fit = ground_fit(*pairs) if len(pairs) == 2 else None
                d = d or 0.
                fused = blend(d, fit) if measured and x != 0 and src == "room" else d
                # Freeze forward observations across arms to isolate rotation effects.
                for name in poses:
                    turn = fused if name == "fusion" else d
                    poses[name] = advance(poses[name], step, turn, name != "control")
                    rows[name].append((t, n, *poses[name]))
                speed_src = "floor" if measured else ("carry" if step else "missing")
                w.writerow([t, n, math.degrees(d) if src == "room" else "",
                            math.degrees(fit[0]) if fit else "", fit[1] if fit else 0,
                            math.degrees(fused), src, speed_src,
                            100*step/np.sinc(fused/np.pi)/dt if dt and speed_src != "missing" else "",
                            math.degrees(fused)/dt if dt and src != "missing" else ""])
            if cap.read()[0]:
                raise ValueError("video longer than command log")
    finally:
        cap.release()
    if not rows["arc"]:
        raise ValueError("no processed frames")
    for name in poses:
        ev.save_track(rows[name], out/f"{name}.csv")
    return list(poses)


def yaw_errors(path, gt, offset, window):
    """One-second relative yaw errors. Exclude gaps in either stream."""
    o, g = ev.load_odo(path), ev.load_gt(gt)
    g["t"] += offset
    start = max(window[0], o["t"][0], g["t"][0])
    end = min(window[1], o["t"][-1], g["t"][-1])
    t = np.arange(start, end-1, .1)
    for stream in (o, g):
        times = stream["t"]
        for i in np.flatnonzero(np.diff(times) > .2):
            t = t[(t+1 <= times[i]) | (t >= times[i+1])]
    if not len(t):
        return None

    def delta(stream):
        y = np.unwrap(stream["yaw"])
        return np.interp(t+1, stream["t"], y)-np.interp(t, stream["t"], y)

    e = np.degrees(delta(o)-delta(g))
    return dict(overlapping_windows=len(t), bias_deg=float(e.mean()),
                rmse_deg=float(np.sqrt(np.mean(e**2))), p95_abs_deg=float(np.percentile(abs(e), 95)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--offset", type=float, default=3.85)
    parser.add_argument("--window", type=float, nargs=2, default=(18.85, 33.85))
    parser.add_argument("--out", type=Path, default=Path("outputs/odometry/arc"))
    args = parser.parse_args()
    for label in track(args.run, args.out):
        if args.gt:
            path = args.out/f"{label}.csv"
            rep = ev.compare(path, args.gt, label, args.out, args.offset, args.window)
            rep["yaw_1s"] = yaw_errors(path, args.gt, args.offset, args.window)
            (args.out/f"report_{label}.json").write_text(json.dumps(rep, indent=2))
            print(label, rep["yaw_1s"], rep["segment_drift"], rep["heading_error_after_360_deg"])
