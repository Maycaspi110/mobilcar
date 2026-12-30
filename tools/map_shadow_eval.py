"""Shadow mode on a recording: what the map controller WOULD send, against what the drive sent (offline).

Runs the Live Odometry exactly as in the app (every camera frame, lap learning + visual localization, the arc
step) and mobilcar.map_follow.MapShadow on it; the drive's commands come from the run's commands.csv (what was
really sent). Nothing is sent anywhere.

    .venv\\Scripts\\python tools\\map_shadow_eval.py outputs\\RUN [--fix-filter]
Writes outputs/odometry/shadow/<run>_shadow.csv, _shadow.json, _shadow.png and _laps.csv.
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


def run(run_dir: Path, cfg: str, out: Path, fix_filter: bool = False) -> dict:
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.board_topview import commands_path
    from mobilcar.config import load_config
    from tools.odometry_live import OdometryCore, lane_cue, make_drive

    pipe = make_pipeline(load_config(cfg))

    def factory():
        d = make_drive(pipe, "arc", loop=True)
        d.learner.fix_filter = fix_filter
        return d

    core = OdometryCore(factory)
    rows = []
    video = cv2.VideoCapture(str(run_dir / "original.mp4"))
    with commands_path(run_dir).open() as f:
        for row in csv.DictReader(f):
            ok, frame = video.read()
            if not ok:
                break
            t = float(row["time"])
            res = pipe.step(frame, t, render=False)
            core.step(lane_cue(res), res.frame, t, float(row["wheel"]), float(row["speed"]))
            r = core.reading
            rows.append((t, float(row["wheel"]), float(row["speed"]), r["shadow_mode"] or "",
                         r["shadow_wheel"], r["shadow_speed"], r["phase"], r["speed_cm_s"], r["map_conf"]))
    out.mkdir(parents=True, exist_ok=True)
    name = run_dir.name + ("_kf" if fix_filter else "")
    with (out / f"{name}_shadow.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "drive_wheel", "drive_speed", "shadow_mode", "shadow_wheel", "shadow_speed", "phase",
                    "speed_cm_s", "map_conf"])
        w.writerows(rows)
    core.save(out)
    (out / "odometry_laps.csv").replace(out / f"{name}_laps.csv")
    (out / "odometry_raw.csv").replace(out / f"{name}_raw.csv")
    rep = summarize(rows, core.vlaps)              # laps between visual returns to the start view
    (out / f"{name}_shadow.json").write_text(json.dumps(rep, indent=1))
    plot(rows, out / f"{name}_shadow.png")
    return rep


def summarize(rows, laps) -> dict:
    t = np.array([r[0] for r in rows])
    dw = np.array([r[1] for r in rows])
    ds = np.array([r[2] for r in rows])
    mode = np.array([r[3] for r in rows])
    sw = np.array([np.nan if r[4] is None else r[4] for r in rows], float)
    ss = np.array([np.nan if r[5] is None else r[5] for r in rows], float)
    learned = np.array([r[6] == "localized" for r in rows])
    after = learned & (ds > 0)                              # after the lap is learned, while the drive drives
    rep = {"frames": len(rows), "learned_at_s": float(t[learned][0]) if learned.any() else None}
    if not after.any():
        return rep
    m = after & (mode == "map")
    rep["mode_share_pct"] = {k: round(100 * float(np.mean(mode[after] == k)), 1) for k in ("map", "lines", "stop")}
    if m.sum() > 10:
        e = sw[m] - dw[m]
        rep["wheel"] = {"mae": round(float(np.mean(np.abs(e))), 1), "p90_abs": round(float(np.percentile(np.abs(e), 90)), 1),
                        "bias": round(float(np.mean(e)), 1), "corr": round(float(np.corrcoef(sw[m], dw[m])[0, 1]), 3),
                        "same_side_pct": round(100 * float(np.mean(np.sign(sw[m] - 50) == np.sign(dw[m] - 50))), 1)}
        # lead: the shift (s) of the drive's wheel that best matches the shadow's (> 0: the map turns earlier)
        best = (None, -2.0)
        tm = t[m]
        for lag in np.arange(-1.0, 1.01, 0.04):
            dl = np.interp(tm + lag, t, dw)
            c = float(np.corrcoef(sw[m], dl)[0, 1])
            if c > best[1]:
                best = (float(lag), c)
        rep["wheel"]["map_leads_by_s"] = round(best[0], 2)
        rep["wheel"]["corr_at_lead"] = round(best[1], 3)
        big = np.flatnonzero(m)[np.abs(e) > 30]
        rep["abnormal_gaps"] = {"frames_over_30": int(len(big)), "pct": round(100 * len(big) / max(1, m.sum()), 1),
                                "first": [round(float(t[i]), 1) for i in big[:12]]}
        es = ss[m] - ds[m]
        rep["speed"] = {"mae": round(float(np.nanmean(np.abs(es))), 2), "slower_pct": round(100 * float(np.nanmean(es < -0.5)), 1)}
    rep["laps"] = [{k: round(v, 1) if isinstance(v, float) else v for k, v in lap.items()} for lap in laps]
    if laps:
        rep["laps_summary"] = {
            "n": len(laps),
            "length_cm_median": round(float(np.median([x["length_cm"] for x in laps])), 1),
            "err_deg_mean_abs": round(float(np.mean([abs(x["err_deg"]) for x in laps if not x.get("note")] or [0])), 2),
            "err_deg_max_abs": round(float(np.max([abs(x["err_deg"]) for x in laps if not x.get("note")] or [0])), 1),
            "moved_by_hand": sum(1 for x in laps if x.get("note")),
            "closure_cm_median": round(float(np.median([x["closure_cm"] for x in laps])), 1),
            "time_s_median": round(float(np.median([x["time_s"] for x in laps])), 2)}
    return rep


def plot(rows, path: Path) -> None:
    """The drive's wheel (white) and the shadow's (blue) over time; the band below: map / lines / stop."""
    t = np.array([r[0] for r in rows])
    W, H, top = 1400, 380, 20
    img = np.full((H, W, 3), (28, 15, 7), np.uint8)
    t0, t1 = t[0], t[-1]
    X = lambda tt: int(40 + (tt - t0) / max(t1 - t0, 1e-6) * (W - 60))
    Y = lambda w: int(top + (100 - w) / 100 * 280)
    for w in (0, 25, 50, 75, 100):
        cv2.line(img, (40, Y(w)), (W - 20, Y(w)), (71, 51, 32), 1)
        cv2.putText(img, str(w), (6, Y(w) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 210, 230), 1)
    for s in range(int(t0) // 10 * 10, int(t1) + 1, 10):
        cv2.putText(img, f"{s}s", (X(s) - 10, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 210, 230), 1)
    col = {"map": (255, 198, 100), "lines": (36, 165, 245), "stop": (68, 68, 239)}
    for i in range(1, len(rows)):
        cv2.line(img, (X(t[i - 1]), Y(rows[i - 1][1])), (X(t[i]), Y(rows[i][1])), (235, 235, 235), 1, cv2.LINE_AA)
        if rows[i][4] is not None and rows[i - 1][4] is not None:
            cv2.line(img, (X(t[i - 1]), Y(rows[i - 1][4])), (X(t[i]), Y(rows[i][4])), (255, 198, 100), 2, cv2.LINE_AA)
        if rows[i][3] in col:
            cv2.line(img, (X(t[i]), 316), (X(t[i]), 330), col[rows[i][3]], 1)
    cv2.putText(img, "wheel: drive (white) vs map controller in shadow mode (blue); band: map / lines (amber) / stop (red)",
                (40, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 240, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--config", default="config/universal_pink.json")
    ap.add_argument("--fix-filter", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "shadow")
    a = ap.parse_args()
    print(json.dumps(run(a.run, a.config, a.out, a.fix_filter), indent=1))
