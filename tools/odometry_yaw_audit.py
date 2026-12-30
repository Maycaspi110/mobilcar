r"""Offline comparison of three yaw estimates from the same car recording.

Example (Windows, from the repository root):
  .venv\Scripts\python tools\odometry_yaw_audit.py outputs\run_20261230_124940
  .venv\Scripts\python tools\odometry_yaw_audit.py outputs\run_20261230_124940 --gt path\gt_PHONE.csv --offset 3.85

No live control, no loop closure, no scale fitting. Output goes to outputs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mobilcar.yaw_diagnostics import current_median, robust_rotation, sector_disagreement, window_errors


def audit(run, top):
    import cv2
    from mobilcar.odometry_vo import FisheyeCamera, car_measured, focal_scale
    from mobilcar.board_topview import commands_path

    m = car_measured()
    cam = FisheyeCamera(m["camera_height_cm"] / 100, m["camera_ahead_of_rear_axle_cm"] / 100,
                        f_scale=focal_scale())
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {run / 'original.mp4'}")
    rows, prev, prev_t = [], None, None
    try:
        with commands_path(run).open(newline="") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"video ended at CSV row {idx}; verify frame alignment")
                if row.get("frame") not in (None, "") and int(row["frame"]) != idx:
                    raise ValueError(f"CSV frame mismatch at row {idx}; verify frame alignment")
                if not int(row.get("processed") or 1):
                    continue
                t = float(row["time"])
                if not math.isfinite(t) or (prev_t is not None and t <= prev_t):
                    raise ValueError(f"invalid/non-increasing time at frame {idx}")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev is None:
                    prev, prev_t = gray, t
                    continue
                rec = dict(frame=idx, t0=prev_t, t1=t, raw_yaw=None, fb_yaw=None,
                           rotation_yaw=None, tracks=0, fb_tracks=0, rotation_inliers=0,
                           residual_deg=None, spread_ratio=None, sector_delta_deg=None)
                s = gray.shape[1] / 640
                mask = np.zeros_like(prev)
                mask[int(8*s):int(top*s)] = 255
                pts = cv2.goodFeaturesToTrack(prev, 150, 0.01, 8*s, mask=mask, blockSize=5)
                if pts is not None and len(pts) >= 10 and t-prev_t <= 0.2:
                    win = int(21*s) | 1
                    lk = dict(winSize=(win, win), maxLevel=4)
                    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
                    if nxt is not None and status is not None:
                        p, q = pts[:, 0], nxt[:, 0]
                        good = (status.ravel() == 1) & np.isfinite(q).all(axis=1)
                        p, q = p[good], q[good]
                        rec["tracks"] = len(p)
                        if len(p) >= 10:
                            a, b = cam.level_rays(p, gray.shape[1]), cam.level_rays(q, gray.shape[1])
                            rec["raw_yaw"] = current_median(a, b)
                            back, sb, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q.reshape(-1,1,2), None, **lk)
                            if back is not None and sb is not None:
                                g = ((sb.ravel() == 1) &
                                     (np.linalg.norm(back[:,0] - p, axis=1) <= 0.75*s) &
                                     (q[:,0] >= 0) & (q[:,0] < gray.shape[1]) &
                                     (q[:,1] >= 0) & (q[:,1] < int(top*s)))
                                a, b = a[g], b[g]
                                rec["fb_tracks"] = len(a)
                                rec["fb_yaw"] = current_median(a,b)
                                fit = robust_rotation(a,b) if len(a) >= 10 else None
                                if fit is not None:
                                    rec.update(rotation_yaw=fit.yaw, rotation_inliers=fit.inliers,
                                               residual_deg=fit.residual_deg, spread_ratio=fit.spread_ratio)
                                d = sector_disagreement(a,b)
                                rec["sector_delta_deg"] = None if d is None else math.degrees(d)
                rows.append(rec)
                prev, prev_t = gray, t
    finally:
        cap.release()
    if not rows:
        raise ValueError("No usable frame pairs")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--gt", type=Path, help="existing odometry_gt.py output; optional, scoring only")
    ap.add_argument("--offset", type=float, help="fixed car time minus phone time in seconds")
    ap.add_argument("--top", type=int, default=165, help="room ROI bottom at 640x360")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "yaw_audit")
    args = ap.parse_args()
    if args.gt is not None and args.offset is None:
        ap.error("--gt requires a pre-established --offset (do not fit per candidate)")
    rows = audit(args.run, args.top)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"{args.run.name}_yaw_pairs.csv"
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = {"pairs": len(rows),
              "available_pct": {k: 100*sum(r[k] is not None for r in rows)/len(rows)
                                for k in ("raw_yaw","fb_yaw","rotation_yaw")},
              "reference": "none; diagnostics only"}
    if args.gt is not None:
        gt = np.genfromtxt(args.gt, delimiter=",", names=True)
        valid = gt["ok"] == 1
        t = gt["t"][valid] + args.offset
        y = -gt["yaw_rad"][valid]
        report["reference"] = "phone direction of travel (not precise chassis heading)"
        report["fixed_offset_s"] = args.offset
        # Preserve the same split used in the existing 12:49 report.
        report["windows"] = {str(d): window_errors(rows, t, y, d) for d in (0.2, 0.5, 1.0)}
        if args.run.name == "run_20261230_124940":
            report["held_out_windows"] = {str(d): window_errors(
                [r for r in rows if r["t0"] >= 18.85 and r["t1"] <= 33.85], t,y,d)
                for d in (0.2, 0.5, 1.0)}
    dest = output.with_suffix(".json")
    dest.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(output)


if __name__ == "__main__":
    main()
