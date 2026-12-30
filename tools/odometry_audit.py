"""Visual odometry, stage A: audit one run's data before any motion is measured (offline, changes nothing).

What it checks (docs: the Visual Odometry brief, 30-12):
  * original.mp4: frame count, size, the file's nominal fps (not a time: board_topview.frame_times);
  * commands.csv: one row per original frame? the `frame` column without gaps or repeats, `time` increasing,
    the real frame interval (median, p95, max), video freezes (> FREEZE_S);
  * timing.csv: which frames it holds (only the processed ones) and that its times are arrival times;
  * repeated frames: a picture identical to the one before (mean grey difference < DUP_LEVEL) gives no motion
    and must not count as "standing still";
  * standstill: stretches where speed = 0 for >= STILL_S (the static test of the brief);
  * wheel: the commands used (for the wheel -> steering angle map).
usage: tools/odometry_audit.py RUN_DIR [RUN_DIR ...] [--out outputs/odometry]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.board_topview import commands_path  # noqa: E402

DUP_LEVEL = 0.3        # mean grey difference (0-255) on an 80 x 45 picture: below = the same picture again
FREEZE_S = 0.5         # frames further apart than this = the video stopped (board_topview.FREEZE_GAP_S)
STILL_S = 1.0          # speed 0 at least this long = a standstill stretch


def read_commands(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(newline="")))
    frame = np.array([int(r["frame"]) for r in rows])
    t = np.array([float(r["time"]) for r in rows])
    return {"frame": frame, "time": t, "wheel": np.array([float(r["wheel"]) for r in rows]),
            "speed": np.array([float(r["speed"]) for r in rows]),
            "processed": np.array([int(r.get("processed") or 1) for r in rows])}


def video_scan(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "nominal_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 2)}
    diffs, prev = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (80, 45), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
        diffs.append(np.nan if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    info["frames"] = len(diffs)
    info["diff"] = np.array(diffs)
    return info


def stretches(mask: np.ndarray, t: np.ndarray, min_s: float) -> list[tuple[float, float]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if t[j] - t[i] >= min_s:
            out.append((round(float(t[i]), 2), round(float(t[j]), 2)))
        i = j + 1
    return out


def audit(run: Path) -> dict:
    run = Path(run)
    rep: dict = {"run": run.name}
    vid = video_scan(run / "original.mp4")
    cmd = read_commands(commands_path(run))
    n = vid["frames"]
    rep["video"] = {k: vid[k] for k in ("frames", "width", "height", "nominal_fps")}
    fr, t = cmd["frame"], cmd["time"]
    gaps = np.setdiff1d(np.arange(fr.min(), fr.max() + 1), fr)
    rep["commands"] = {
        "rows": int(len(fr)), "first_frame": int(fr.min()), "last_frame": int(fr.max()),
        "missing_frames": int(len(gaps)), "repeated_frames": int(len(fr) - len(np.unique(fr))),
        "time_increasing": bool(np.all(np.diff(t) > 0)),
        "rows_minus_video_frames": int(len(fr) - n),
    }
    dt = np.diff(t)
    rep["frame_interval_ms"] = {"median": round(float(np.median(dt)) * 1e3, 1),
                                "p95": round(float(np.percentile(dt, 95)) * 1e3, 1),
                                "max": round(float(dt.max()) * 1e3, 1),
                                "real_fps": round(1.0 / float(np.median(dt)), 2)}
    rep["freezes"] = [(round(float(t[i]), 2), round(float(dt[i]), 2)) for i in np.where(dt > FREEZE_S)[0]]
    tp = run / "timing.csv"
    if tp.exists():
        trows = list(csv.DictReader(tp.open(newline="")))
        tf = np.array([int(r["frame"]) for r in trows])
        rep["timing"] = {"rows": len(trows), "columns": list(trows[0].keys()) if trows else [],
                         "only_processed_frames": bool(len(trows) < len(fr)),
                         "processed_in_commands": int(cmd["processed"].sum()),
                         "frames_match_processed": bool(set(tf) <= set(fr[cmd["processed"] == 1]) | {0})}
    # repeated pictures, on the frames commands.csv names (frame index = video frame index)
    diff = vid["diff"]
    dup = np.where(diff < DUP_LEVEL)[0]
    m = min(n, len(fr))
    driving = np.zeros(n, bool)
    driving[:m] = cmd["speed"][:m] > 0
    dup_drive = dup[driving[dup]]                # the same picture while driving = a repeated frame, not a stop
    rep["repeated_pictures"] = {"count": int(len(dup)), "share": round(len(dup) / max(1, n), 4),
                                "while_driving": int(len(dup_drive)),
                                "while_driving_share": round(len(dup_drive) / max(1, int(driving.sum())), 4),
                                "first_while_driving": [int(i) for i in dup_drive[:20]]}
    # standstill stretches (speed 0) and how much the picture moves there: speed 0 is a command, not a standstill
    # (30-12 09:44: the car still rolls after a stop, the speed controller backs up late, hands lift it)
    still = cmd["speed"][:m] == 0
    st = stretches(still, t[:m], STILL_S)
    rep["standstill"] = []
    for a, b in st:
        k = (t[:m] >= a) & (t[:m] <= b) & np.isfinite(diff[:m])
        rep["standstill"].append({"from_s": a, "to_s": b, "picture_motion_median": round(float(np.median(diff[:m][k])), 2)
                                  if k.any() else None})
    w = cmd["wheel"][cmd["speed"] != 0]
    rep["wheel_used"] = {"min": float(w.min()) if len(w) else None, "max": float(w.max()) if len(w) else None,
                         "share_full_lock": round(float(np.mean((w <= 2) | (w >= 98))), 3) if len(w) else None,
                         "share_straight_45_55": round(float(np.mean((w >= 45) & (w <= 55))), 3) if len(w) else None}
    rep["reverse_rows"] = int(np.sum(cmd["speed"] < 0))
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="outputs/odometry")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in a.runs:
        rep = audit(Path(r))
        (out / f"audit_{Path(r).name}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
