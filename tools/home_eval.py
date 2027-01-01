r"""Automatic home, tested on recorded runs with ARTIFICIAL STARTS (2027-01-01): frames on straights and in the
middle of turns are taken as if the car had been put down there. From each, a FRESH odometry (no map learned
before, no future frame) runs with mobilcar.home, and its home passes are scored.

Reference (to score, never used by the car): the same run replayed from its first frame to its end, localized on
the lap it learned (that map uses the whole run, future included). A true return = the reference's position
along that lap passes the start's position again (1, 2, ... laps on). Scored per true return:
- hit: a confirmed pass within 25 cm of it along the lap (error = along-lap distance, + = past the start);
- miss: no pass for it; false: a pass more than 25 cm from any true return.
The reference is the car's own camera (a different estimate with future frames), not an outside measurement.

usage: tools/home_eval.py outputs/RUN [RUN2 ...] [--starts 4] [--laps 2.2] [--out outputs/odometry/home_eval]
writes OUT/<run>/home_eval.csv (one row per true return or false pass) and home_eval.json (the summary).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tools.vo_replay import CONFIG, rows_of  # noqa: E402

MATCH_M = 0.25


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def reference(run: Path, folder: Path):
    """Replay the whole run once: the lane cue of every frame (cached), the map pose and phase, the learned lap."""
    import cv2
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.config import load_config
    from tools.odometry_live import OdometryCore, lane_cue, make_drive
    cache = folder / "reference2.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    pipe = make_pipeline(load_config(ROOT / CONFIG))
    core = OdometryCore(lambda: make_drive(pipe, "arc", loop=True))
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    cues, rows = [], rows_of(run)
    for t, wheel, speed in rows:
        ok, frame = cap.read()
        if not ok:
            break
        res = pipe.step(frame, t, render=False)
        cue = lane_cue(res)
        cues.append(cue)
        core.step(cue, frame, t, wheel, speed)
    lap = core.lap()
    log = np.array([(r[0], r[5], r[6], r[7], 1.0 if r[8] == "localized" else 0.0, r[3], r[4]) for r in core.log])
    ref = {"cues": cues, "rows": rows[:len(cues)], "lap": lap, "log": log}
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(ref))
    return ref


def along(lap: np.ndarray, xy: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(np.vstack([lap, lap[:1]]), axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)[:-1]]
    i = np.argmin(np.linalg.norm(lap[None, :, :] - xy[:, None, :], axis=2), axis=1)
    return s[i], float(seg.sum())


SMOOTH_S = 2.5


def ref_progress(ref):
    """The reference position along the lap, per frame: the raw travel (smooth, locally exact) + the map's offset
    from it as a running median over +-2.5 s (a single visual fix's jump of the map does not move it).
    Returns (s in [0, L), L, unwrapped progress)."""
    log = ref["log"]
    t, d = log[:, 0], log[:, 6]
    s_map, L = along(ref["lap"], log[:, 1:3])
    prog_map = np.r_[0.0, np.cumsum((np.diff(s_map) + L / 2) % L - L / 2)]
    off = prog_map - d
    sm = np.empty_like(off)
    j0 = j1 = 0
    for i in range(len(t)):
        while t[j0] < t[i] - SMOOTH_S:
            j0 += 1
        while j1 < len(t) - 1 and t[j1 + 1] <= t[i] + SMOOTH_S:
            j1 += 1
        sm[i] = np.median(off[j0:j1 + 1])
    prog = d + sm
    return prog % L, L, prog


def pick_starts(ref, n: int, laps: float):
    """n frames on straights and n in turns: localized, moving, with `laps` laps of video after them."""
    log, rows = ref["log"], ref["rows"]
    t, yaw, loc = log[:, 0], log[:, 5], log[:, 4] > 0
    rate = np.degrees(np.gradient(np.unwrap(yaw), t))
    s, L, prog = ref_progress(ref)
    speed = np.array([r[2] for r in rows])
    ok = loc & (speed > 0)
    ok &= np.array([prog[-1] - prog[i] >= (laps - 0.9) * L for i in range(len(prog))])
    kinds = {"straight": ok & (np.abs(rate) < 20), "turn": ok & (np.abs(rate) > 60)}
    out = []
    for kind, mask in kinds.items():
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        chosen = []
        for i in idx[np.linspace(0, len(idx) - 1, 4 * n).astype(int)]:
            if all(abs(t[i] - t[j]) > 4.0 for j, _ in chosen):
                chosen.append((i, kind))
        out += chosen[:n]
    return out, s, L, prog


GEO_TOL = None                                   # --geo-tol: the road-shape tolerance (calibration runs only)


def one_start(run: Path, ref, f0: int, laps: float, s, L, prog):
    import cv2
    from tools.odometry_live import OdometryCore, make_drive
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.config import load_config
    pipe = make_pipeline(load_config(ROOT / CONFIG))
    core = OdometryCore(lambda: make_drive(pipe, "arc", loop=True))
    if GEO_TOL is not None:
        core.home.cfg.geo_tol_deg = GEO_TOL
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    for _ in range(f0):
        cap.grab()
    rows, cues = ref["rows"], ref["cues"]
    f, end = f0, len(cues)
    while f < end and prog[f] - prog[f0] < laps * L:
        ok, frame = cap.read()
        if not ok:
            break
        t, wheel, speed = rows[f]
        core.step(cues[f], frame, t, wheel, speed)
        f += 1
    t_of = ref["log"][:, 0]
    passes = []
    for p in core.home.passes:
        i = int(np.searchsorted(t_of, p["t"]))
        i = min(i, len(s) - 1)
        off = (p["raw_dist_m"] - p["home_at_m"])          # the matched view was taken this far after home
        base = ((s[i] - s[f0]) + L / 2) % L - L / 2
        e = base - off
        # 02-01: both home estimates scored on the same pass (the choice between them: calibration run only)
        alt = {k: (None if p.get(f"home_at_{k}_m") is None else float(base - (p["raw_dist_m"] - p[f"home_at_{k}_m"])))
               for k in ("peak", "centroid")}
        passes.append({"t": p["t"], "k": int(round((prog[i] - prog[f0]) / L)), "err_m": float(e), "inliers": p["inliers"],
                       "shape": p["road_shape_rms_deg"], "raw_heading_err_deg": p["raw_heading_err_deg"],
                       "err_peak_m": alt["peak"], "err_centroid_m": alt["centroid"], "method": p.get("method"),
                       "confirm_gap_cm": p.get("confirm_gap_cm"),
                       "t_detect": p.get("t_detect"), "t_confirm": p.get("t_confirm")})
    # a return counts only with room after it to be confirmed (the view's peak, then 40 cm of road shape)
    n_true = int((prog[f - 1] - prog[f0] - 0.3 * L) // L)
    passes = [q for q in passes if q["k"] <= n_true or abs(q["err_m"]) > MATCH_M]
    return passes, n_true, core.home.rejected, f - f0


def evaluate(run: Path, out: Path, n: int, laps: float) -> dict:
    folder = out / run.name
    ref = reference(run, folder)
    starts, s, L, prog = pick_starts(ref, n, laps)
    rows, summary = [], {"run": run.name, "lap_cm": round(L * 100, 1), "starts": []}
    for f0, kind in starts:
        passes, n_true, rejected, frames = one_start(run, ref, f0, laps, s, L, prog)
        rej = len(rejected)
        used = set()
        for k in range(1, n_true + 1):
            cand = [q for q in passes if q["k"] == k and abs(q["err_m"]) <= MATCH_M and id(q) not in used]
            q = min(cand, key=lambda x: abs(x["err_m"])) if cand else None
            if q is not None:
                used.add(id(q))
            rows.append({"run": run.name, "start_frame": int(f0), "start": kind, "lap": k,
                         "result": "hit" if q else "miss", "err_cm": None if q is None else round(q["err_m"] * 100, 1),
                         "t": None if q is None else q["t"], "inliers": None if q is None else q["inliers"],
                         "road_shape_rms_deg": None if q is None else q["shape"], **_extra(q)})
        for q in passes:
            if id(q) not in used:
                rows.append({"run": run.name, "start_frame": int(f0), "start": kind, "lap": int(q["k"]), "result": "false",
                             "err_cm": round(q["err_m"] * 100, 1), "t": q["t"], "inliers": q["inliers"],
                             "road_shape_rms_deg": q["shape"], **_extra(q)})
        summary["starts"].append({"frame": int(f0), "kind": kind, "true_returns": n_true, "passes": len(passes),
                                  "rejected_by_road_shape": rej, "frames": frames,
                                  "rejected_rms_deg": [x["road_shape_rms_deg"] for x in rejected],
                                  "pass_rms_deg": [q["shape"] for q in passes]})
        print(json.dumps(summary["starts"][-1], default=_np), flush=True)
    with (folder / "home_eval.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["none"])
        w.writeheader()
        w.writerows(rows)
    summary.update(score(rows))
    (folder / "home_eval.json").write_text(json.dumps(summary, indent=1, default=_np))
    return summary


def _med(v):
    v = [abs(x) for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def _extra(q) -> dict:
    """02-01: the pass's other columns: both home estimates, how it was confirmed, detection / confirmation."""
    if q is None:
        return {"err_peak_cm": None, "err_centroid_cm": None, "method": None, "confirm_gap_cm": None,
                "t_detect": None, "t_confirm": None}
    cm = lambda v: None if v is None else round(v * 100, 1)
    return {"err_peak_cm": cm(q["err_peak_m"]), "err_centroid_cm": cm(q["err_centroid_m"]), "method": q["method"],
            "confirm_gap_cm": q["confirm_gap_cm"], "t_detect": q["t_detect"], "t_confirm": q["t_confirm"]}


def score(rows) -> dict:
    hits = [r for r in rows if r["result"] == "hit"]
    true = [r for r in rows if r["result"] in ("hit", "miss")]
    first = [r for r in true if r["lap"] == 1]
    e = [abs(r["err_cm"]) for r in hits]
    return {"true_returns": len(true), "hits": len(hits), "misses": len(true) - len(hits),
            "false": sum(1 for r in rows if r["result"] == "false"),
            "success_pct": round(100 * len(hits) / len(true), 1) if true else None,
            "first_lap_pct": round(100 * sum(r["result"] == "hit" for r in first) / len(first), 1) if first else None,
            "err_cm_mean_abs": round(float(np.mean(e)), 1) if e else None,
            "err_cm_median_abs": round(float(np.median(e)), 1) if e else None,
            "err_cm_max_abs": round(float(np.max(e)), 1) if e else None,
            "err_peak_cm_median_abs": _med([r.get("err_peak_cm") for r in hits]),
            "err_centroid_cm_median_abs": _med([r.get("err_centroid_cm") for r in hits]),
            "confirmed_ahead": sum(1 for r in hits if r.get("method") == "approach"),
            "confirm_gap_cm_median": (None if not [r for r in hits if r.get("confirm_gap_cm") is not None] else
                                      float(np.median([r["confirm_gap_cm"] for r in hits
                                                       if r.get("confirm_gap_cm") is not None]))),
            "by_start": {k: {"true": sum(1 for r in true if r["start"] == k),
                             "hits": sum(1 for r in hits if r["start"] == k),
                             "false": sum(1 for r in rows if r["result"] == "false" and r["start"] == k)}
                         for k in ("straight", "turn")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--starts", type=int, default=4, help="per kind (straight / turn)")
    ap.add_argument("--laps", type=float, default=2.4)
    ap.add_argument("--geo-tol", type=float, default=None, help="calibration only: road-shape tolerance, deg")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "home_eval")
    a = ap.parse_args()
    global GEO_TOL
    GEO_TOL = a.geo_tol
    for run in a.runs:
        print(json.dumps(evaluate(run, a.out, a.starts, a.laps), default=_np))


if __name__ == "__main__":
    main()
