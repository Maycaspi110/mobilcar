r"""The run's report as one HTML page in the run folder (31-12): made after the drive (Finish Drive), never during it.

    .venv\Scripts\python tools\run_report_html.py outputs\run_YYYYMMDD_HHMMSS      -> report.html in that folder

It reads only what the run saved:
- commands.csv: the commands;
- timing.csv / timing_summary.json: frames the drive processed and skipped;
- drive_metrics.csv: lane deviation, the object's distance, the driving state and its reason;
- odometry_raw.csv / odometry_laps.csv: the camera's odometry, raw and after the visual fixes; the laps verified
  by the camera's return to the start view.

What is called an ERROR here has a reference. A lap's turn is scored against the camera's return to the start
view (360 deg + the view's rotation; the same camera, not an outside reference). The rest is MEASURED and is
shown as a measurement, with no error:
- speed, distance and path (no outside reference in a normal run);
- the gap between the raw odometry and the pose after the visual fixes (a difference between two estimates);
- the lane deviation (from the detected lane centre).
Missing files: that part says so.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def _rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _stats(v: list[float]) -> dict:
    v = [x for x in v if x is not None]
    if not v:
        return {}
    n = len(v)
    m = sum(v) / n
    s = sorted(v)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": m, "median": med, "sd": sd, "max_abs": max(abs(x) for x in v),
            "rmse": math.sqrt(sum(x * x for x in v) / n)}


def _events(states: list[tuple[float, str, str]]) -> list[tuple[float, str, str]]:
    """(t, label, reason) where the driving state changes: the stops, the waits and the going round."""
    out, prev = [], None
    for t, lab, why in states:
        if lab != prev:
            out.append((t, lab, why))
            prev = lab
    return out


def collect(run: Path) -> dict:
    cmd = _rows(run / "commands.csv")
    met = _rows(run / "drive_metrics.csv")
    odo = _rows(run / "odometry_raw.csv")
    laps = _rows(run / "odometry_laps.csv")
    det = _rows(run / "demo30_detection.csv")
    summ = json.loads((run / "timing_summary.json").read_text()) if (run / "timing_summary.json").exists() else {}
    r: dict = {"run": run.name, "folder": str(run.resolve()), "files": {n: (run / n).exists() for n in
               ("commands.csv", "timing.csv", "drive_metrics.csv", "odometry_raw.csv", "odometry_laps.csv",
                "demo30_detection.csv", "home_passes.csv", "original.mp4", "overlay.mp4")}}
    # 02-01: when the run was made: the folder's name (run_YYYYMMDD_HHMMSS), else the time commands.csv was saved
    import re
    from datetime import datetime
    m = re.search(r"(\d{8})_(\d{6})", run.name)
    if m:
        r["started"] = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
        r["started_ref"] = "start, from the run folder's name"
    elif (run / "commands.csv").exists():
        r["started"] = datetime.fromtimestamp((run / "commands.csv").stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        r["started_ref"] = "end, when the files were saved (a replay folder)"
    # 02-01: the lane lost: share of the drive's TIME in the state LOST (and HOLD: the last line held)
    if len(det) > 1:
        tt = [_f(x["time"]) for x in det]
        tot = lost = hold = 0.0
        for k in range(len(det) - 1):
            if tt[k] is None or tt[k + 1] is None:
                continue
            dt = max(0.0, min(tt[k + 1] - tt[k], 1.0))      # a gap over 1 s counts 1 s
            tot += dt
            lost += dt if det[k]["state"] == "LOST" else 0.0
            hold += dt if det[k]["state"] == "HOLD" else 0.0
        if tot > 0:
            r["lane_lost_pct"] = 100 * lost / tot
            r["lane_hold_pct"] = 100 * hold / tot
    # the drive: duration, commands, processed / skipped
    if cmd:
        t = [_f(x["time"]) for x in cmd]
        r["duration_s"] = (t[-1] - t[0]) if len(t) > 1 else 0.0
        r["camera_frames"] = len(cmd)
        r["processed_frames"] = sum(1 for x in cmd if x.get("processed") in ("1", "1.0"))
        sp = [_f(x["speed"]) for x in cmd]
        r["cmd_series"] = {"t": t, "speed": sp, "wheel": [_f(x["wheel"]) for x in cmd]}
    if summ:
        r["drive_processed"] = summ.get("processed_frames")
        r["drive_skipped"] = summ.get("skipped_frames")
        r["step_ms"] = summ.get("step_ms", {})
    # the odometry
    if odo:
        t = [_f(x["t"]) for x in odo]
        rx, ry = [_f(x["raw_x_m"]) for x in odo], [_f(x["raw_y_m"]) for x in odo]
        mx, my = [_f(x["map_x_m"]) for x in odo], [_f(x["map_y_m"]) for x in odo]
        ryaw = [_f(x["raw_yaw_rad"]) for x in odo]
        dist = [_f(x["raw_dist_m"]) for x in odo]
        # 02-01: the odometry map can be reset in the app (Reset): the raw odometry starts again at 0. Nothing is
        # computed across a reset (no speed or turn rate spans it); the distance and the turn are summed over the
        # parts; the lines break there.
        seg, s0 = [], 0
        for i in range(len(t)):
            if i and dist[i] is not None and dist[i - 1] is not None and dist[i] < dist[i - 1] - 0.02:
                s0 += 1
            seg.append(s0)
        d_off = y_off = 0.0
        dist_sum, yaw_sum = [], []
        for i in range(len(t)):
            if i and seg[i] != seg[i - 1]:
                d_off += dist[i - 1] or 0.0
                y_off += ryaw[i - 1] or 0.0
            dist_sum.append(None if dist[i] is None else dist[i] + d_off)
            yaw_sum.append(None if ryaw[i] is None else math.degrees(ryaw[i] + y_off))
        r["odo_resets"] = s0
        # speed over 0.5 s (the app's window), from the raw path along the heading
        sp, j = [], 0
        for i in range(len(t)):
            while t[i] - t[j] > 0.5 or seg[j] != seg[i]:
                j += 1
            if i == j or t[i] - t[j] < 0.15:
                sp.append(None)
                continue
            mid = 0.5 * (ryaw[i] + ryaw[j])
            sp.append(((rx[i] - rx[j]) * math.cos(mid) + (ry[i] - ry[j]) * math.sin(mid)) / (t[i] - t[j]) * 100)
        gap = [math.hypot(a - c, b - d) * 100 if None not in (a, b, c, d) else None
               for a, b, c, d in zip(rx, ry, mx, my)]
        # 02-01: turn rate over the same 0.5 s window, from the raw heading (left = +)
        rate, j = [], 0
        for i in range(len(t)):
            while t[i] - t[j] > 0.5 or seg[j] != seg[i]:
                j += 1
            rate.append(None if i == j or t[i] - t[j] < 0.15 else math.degrees(ryaw[i] - ryaw[j]) / (t[i] - t[j]))
        brk = lambda v: [None if i and seg[i] != seg[i - 1] else x for i, x in enumerate(v)]   # break the lines
        r["odo"] = {"t": t, "rx": brk(rx), "ry": brk(ry), "mx": brk(mx), "my": brk(my), "yaw_deg": yaw_sum,
                    "dist_m": dist_sum, "speed": sp, "gap_cm": brk(gap), "rate": rate}
        r["rate_stats"] = _stats([abs(v) for v in rate if v is not None])
        r["odo_frames"] = len(odo)
        r["distance_m"] = dist_sum[-1] if dist_sum else None
        r["turn_deg"] = (yaw_sum[-1] - yaw_sum[0]) if yaw_sum else None
        r["speed_stats"] = _stats([abs(v) for v in sp if v is not None])
        r["gap_end_cm"] = gap[-1] if gap else None
        r["fixes"] = int(_f(odo[-1].get("landmark_fixes")) or 0)
    if laps:
        L = [{"lap": int(_f(x["lap"])), "time_s": _f(x["time_s"]), "length_cm": _f(x["length_cm"]),
              "turn_deg": _f(x["turn_deg"]), "true_deg": _f(x["true_deg"]), "err_deg": _f(x["err_deg"]),
              "err_pct": _f(x["err_pct"]), "closure_cm": _f(x["closure_cm"]), "t_end": _f(x.get("t_end")),
              "note": x.get("note", "")} for x in laps]
        r["laps"] = L
        r["lap_err"] = _stats([q["err_deg"] for q in L if not q["note"]])
    # lane deviation, objects, states
    if met:
        dev = [_f(x["lane_dev_cm"]) for x in met]
        r["lane_dev"] = {"t": [_f(x["time"]) for x in met], "cm": dev}
        from mobilcar.lane_metrics import deviation_stats
        r["lane_dev_stats"] = deviation_stats(dev)
        obs = [_f(x["obstacle_cm"]) for x in met]
        r["obstacle"] = {"t": r["lane_dev"]["t"], "cm": obs}
        ev = _events([(_f(x["time"]), x["drive_state"], x["reason"]) for x in met])
        r["events"] = ev
        r["n_stops"] = sum(1 for _, lab, _w in ev if lab in ("STOPPING", "STOPPED"))
        r["n_obstacle_stops"] = sum(1 for _, lab, _w in ev if lab == "STOPPING")
        r["n_bypass"] = sum(1 for _, lab, _w in ev if lab == "GOING ROUND")
        r["n_returns"] = sum(1 for _, lab, _w in ev if lab == "RETURNING TO LANE")
        r["n_refusals"] = len({x["no_bypass_reason"] for x in met if x.get("no_bypass_reason")})
        r["refusal_reasons"] = sorted({x["no_bypass_reason"] for x in met if x.get("no_bypass_reason")})
    # Return to Home (2027-01-01, shadow mode): passes of home seen by the camera, returns, relocalization
    hp, hr, hl = _rows(run / "home_passes.csv"), _rows(run / "home_returns.csv"), _rows(run / "home_reloc.csv")
    if hp or hr or hl or (run / "home_summary.json").exists():
        P = [{k: _f(v) for k, v in x.items()} for x in hp if x.get("pass")]
        RT = [x for x in hr if x.get("n")]
        LC = [x for x in hl if x.get("n")]
        r["home"] = {"passes": P, "returns": RT,
                     "reloc_attempts": len(LC), "reloc_ok": sum(1 for x in LC if x.get("success") == "True"),
                     "pos": _stats([q["map_pos_err_cm"] for q in P]),
                     "head_raw": _stats([q["raw_heading_err_deg"] for q in P]),
                     "head_map": _stats([q["map_heading_err_deg"] for q in P]),
                     "drift": _stats([q["raw_closure_cm"] for q in P]),
                     "ret_time": _stats([_f(x.get("time_s")) for x in RT]),
                     "ret_dist": _stats([_f(x.get("distance_cm")) for x in RT]),
                     "ret_est": _stats([_f(x.get("est_err_cm")) for x in RT]),
                     "ret_vis": _stats([_f(x.get("visual_err_cm")) for x in RT])}
        # 02-01: which lap's end a home pass belongs to (the home is the start, where a lap ends): the nearest
        # lap end, within half that lap's time
        for q in r.get("laps", []):
            q["home_pass"] = None
        for p in P:
            if p.get("t") is None:
                continue
            best = None
            for q in r.get("laps", []):
                if q["t_end"] is None or q["home_pass"] is not None:
                    continue
                d = abs(p["t"] - q["t_end"])
                if d <= max(3.0, 0.5 * (q["time_s"] or 0)) and (best is None or d < best[0]):
                    best = (d, q)
            if best is not None:
                best[1]["home_pass"] = {"pass": int(p["pass"]), "dt": p["t"] - best[1]["t_end"]}
    return r


# ------------------------------------------------------------------------------------------------- the page
def _num(v, d=1, unit=""):
    return "n/a" if v is None else f"{v:.{d}f}{unit}"


def _decimate(*cols, n=1500):
    k = max(1, len(cols[0]) // n)
    if k == 1:
        return list(cols)
    # 02-01: keep the first point of every gap (None), so a line still breaks where the data breaks
    keep = set(range(0, len(cols[0]), k))
    for c in cols[1:]:
        keep |= {i for i in range(1, len(c)) if c[i] is None and c[i - 1] is not None}
    idx = sorted(keep)
    return [[c[i] for i in idx] for c in cols]


def page(r: dict) -> str:
    rows = []          # (quantity, value, reference): the summary table and the CSV export

    def row(name, value, ref="measured, no reference"):
        rows.append((name, value, ref))

    tiles = []         # the summary at the top: (label, value, small print)

    def tile(label, value, small=""):
        tiles.append((label, value, small))

    # ---- the summary tiles (02-01)
    tile("Date and time", r.get("started", "n/a"), r.get("started_ref", ""))
    tile("Duration", _num(r.get("duration_s"), 1, " s"), "commands.csv")
    tile("Distance", _num(r.get("distance_m"), 2, " m"), "camera odometry, raw")
    nl = len([q for q in r.get("laps", []) if not q["note"]])
    tile("Laps", f"{len(r.get('laps', []))}", "verified by the camera's return to the start view"
         + (f" ({len(r.get('laps', [])) - nl} moved by hand)" if nl != len(r.get("laps", [])) else ""))
    s = r.get("speed_stats", {})
    avg = (100 * r["distance_m"] / r["duration_s"]) if r.get("distance_m") and r.get("duration_s") else None
    tile("Average speed", _num(avg, 1, " cm/s"), "distance / duration (stops included)")
    tile("Top speed", _num(s.get("max_abs"), 1, " cm/s") if s else "n/a", "camera, 0.5 s window")
    if "n_stops" in r:
        tile("Stops / going round", f"{r['n_stops']} / {r['n_bypass']}", f"{r['n_obstacle_stops']} stops for objects")
    else:
        tile("Stops / going round", "n/a", "drive_metrics.csv missing")
    tile("Lane lost", _num(r.get("lane_lost_pct"), 1, " % of the time"),
         ("last line held " + _num(r.get("lane_hold_pct"), 1, " %")) if r.get("lane_hold_pct") is not None else
         "demo30_detection.csv missing")
    if r.get("drive_processed") is not None:
        tot = r["drive_processed"] + r["drive_skipped"]
        tile("Frames processed", f"{100 * r['drive_processed'] / max(1, tot):.0f} %",
             f"{r['drive_skipped']} of {tot} skipped ({100 * r['drive_skipped'] / max(1, tot):.0f} %)")
    elif r.get("camera_frames"):
        tile("Frames processed", f"{100 * r['processed_frames'] / r['camera_frames']:.0f} %",
             f"{r['camera_frames'] - r['processed_frames']} of {r['camera_frames']} repeated the last command")

    # ---- the table: every quantity with its reference (what is an error and what is a measurement)
    row("Date and time", r.get("started", "n/a"), r.get("started_ref", "n/a"))
    row("Duration", _num(r.get("duration_s"), 1, " s"))
    if r.get("camera_frames"):
        row("Camera frames / commands computed", f"{r['camera_frames']} / {r.get('processed_frames', 'n/a')}",
            "commands.csv")
    if r.get("drive_processed") is not None:
        tot = r["drive_processed"] + r["drive_skipped"]
        row("Frames the drive skipped", f"{r['drive_skipped']} of {tot} ({100 * r['drive_skipped'] / max(1, tot):.0f} %)",
            "timing (a skipped frame repeats the last command)")
    if r.get("odo_frames") and r.get("camera_frames"):
        sk = r["camera_frames"] - r["odo_frames"]
        row("Frames the odometry skipped", f"{max(0, sk)} of {r['camera_frames']} "
            f"({100 * max(0, sk) / r['camera_frames']:.0f} %)", "live odometry process")
    row("Distance (camera)", _num(r.get("distance_m"), 2, " m"))
    if s:
        row("Speed (camera, 0.5 s)", f"mean {s['mean']:.1f}, median {s['median']:.1f}, max {s['max_abs']:.1f} cm/s")
    rs = r.get("rate_stats", {})
    if rs:
        row("Turn rate (camera, 0.5 s)", f"mean |.| {rs['mean']:.1f}, max |.| {rs['max_abs']:.1f} deg/s")
    row("Accumulated turn (raw)", _num(r.get("turn_deg"), 0, " deg"))
    if r.get("odo_resets"):
        row("Odometry map resets (Reset in the app)", str(r["odo_resets"]),
            "distance and turn summed over the parts; nothing computed across a reset")
    le = r.get("lap_err", {})
    if le:
        row("Lap angle error (raw)", f"mean |.| {sum(abs(q['err_deg']) for q in r['laps'] if not q['note']) / le['n']:.1f} deg, "
            f"max {le['max_abs']:.1f} deg, {le['n']} laps", "the camera's return to the start view")
    else:
        row("Lap angle error", "n/a (no lap verified)", "the camera's return to the start view")
    row("Raw - corrected gap at the end", _num(r.get("gap_end_cm"), 0, " cm") +
        (f" ({r['fixes']} visual fixes)" if r.get("fixes") is not None else ""),
        "a difference between two estimates, not an error")
    ld = r.get("lane_dev_stats", {})
    if ld.get("measured"):
        row("Lane deviation", f"mean {ld['mean_cm']:+.1f}, mean |.| {ld['mean_abs_cm']:.1f}, max |.| {ld['max_abs_cm']:.1f}, "
            f"RMSE {ld['rmse_cm']:.1f} cm ({100 * ld['share']:.0f} % of frames readable)",
            "from the detected lane centre (+ = right of it)")
    else:
        row("Lane deviation", "n/a", "drive_metrics.csv missing or no reading")
    if r.get("lane_lost_pct") is not None:
        row("Lane lost / last line held", f"{r['lane_lost_pct']:.1f} % / {r['lane_hold_pct']:.1f} % of the time",
            "the drive's state (LOST / HOLD), demo30_detection.csv")
    if "n_stops" in r:
        row("Stops", f"{r['n_stops']} (for objects: {r['n_obstacle_stops']})", "driving states")
        row("Going round / back to the lane", f"{r['n_bypass']} / {r['n_returns']}", "driving states")
        row("Did not go round", f"{r['n_refusals']}" + (": " + "; ".join(r["refusal_reasons"])
                                                         if r["refusal_reasons"] else ""), "the avoider's reason")
    H = r.get("home")
    home_rows = []
    if H:
        def st(x, d=1, u=""):
            if not x:
                return "n/a"
            if x["n"] == 1:
                return f"{x['mean']:+.{d}f}{u} (1)"
            return f"mean {x['mean']:+.{d}f}{u}, max |.| {x['max_abs']:.{d}f}{u}, RMSE {x['rmse']:.{d}f}{u} ({x['n']})"
        ref = "the camera's return to the home view (SIFT + RANSAC), same camera"
        home_rows += [
            ("Raw odometry", "Raw Loop Closure Drift (position)", st(H["drift"], 1, " cm"), ref),
            ("Raw odometry", "Home Heading Error (raw)", st(H["head_raw"], 2, " deg"), ref),
            ("Corrected pose", "Home Position Error", st(H["pos"], 1, " cm"), ref),
            ("Corrected pose", "Home Heading Error (corrected)", st(H["head_map"], 2, " deg"), ref),
            ("Both", "Home passes verified", str(len(H["passes"])), "view match + lap travel + whole turns + forward"),
            ("Return Home", "Returns (Home Reached)", str(len(H["returns"])), "shadow mode: computed, not sent"),
            ("Return Home", "Return time / distance", ("n/a" if not H["ret_time"] else
             f"mean {H['ret_time']['mean']:.1f} s / {H['ret_dist']['mean']:.0f} cm"), "measured, no reference"),
            ("Return Home", "Return error, estimated", st(H["ret_est"], 1, " cm"), "the map's own estimate, not an error"),
            ("Return Home", "Return error vs the camera", st(H["ret_vis"], 1, " cm"),
             "stop point (predicted) vs the next home view peak; + = past home"),
            ("Relocalization", "Attempts / found", f"{H['reloc_attempts']} / {H['reloc_ok']}",
             "3 landmark matches that agree"),
            ("External reference", "Phone / outside camera", "none in this run", ""),
        ]
        conf = [q for q in H["passes"] if q.get("t_confirm") is not None and q.get("t_detect") is not None]
        if conf:
            gaps = [q.get("confirm_gap_cm") for q in conf if q.get("confirm_gap_cm") is not None]
            home_rows.append(("Both", "Detection / confirmation", f"{len(conf)} passes; confirmed "
                              + (f"{sum(1 for g in gaps if g < 0)} before home, gap median "
                                 f"{sorted(gaps)[len(gaps) // 2]:+.0f} cm" if gaps else "n/a"),
                              "t_detect = the home view's peak, t_confirm = the check passed; - = before home"))
    laps = r.get("laps", [])
    lap_data = []
    for q in laps:
        hp = q.get("home_pass")
        lap_data.append({"lap": q["lap"], "note": q["note"], "time_s": q["time_s"], "length_cm": q["length_cm"],
                         "turn_deg": q["turn_deg"], "true_deg": q["true_deg"], "err_deg": q["err_deg"],
                         "err_pct": q["err_pct"], "closure_cm": q["closure_cm"],
                         "home": (f"yes, pass {hp['pass']} ({hp['dt']:+.1f} s)" if hp else
                                  ("no" if H else "n/a"))})
    charts = {}
    if "odo" in r:
        o = r["odo"]
        t, sp, dist, yaw, gap, rate = _decimate(o["t"], o["speed"], o["dist_m"], o["yaw_deg"], o["gap_cm"], o["rate"])
        charts["speed"] = {"title": "Speed over time", "y": "cm/s", "x": "time, s",
                           "series": [{"name": "speed (camera, 0.5 s)", "x": t, "y": sp}]}
        charts["rate"] = {"title": "Turn rate over time (left = +)", "y": "deg/s", "x": "time, s", "zero": True,
                          "series": [{"name": "turn rate (camera, 0.5 s)", "x": t, "y": rate}]}
        charts["yaw"] = {"title": "Accumulated turn (raw, left = +)", "y": "deg", "x": "time, s",
                         "series": [{"name": "turn", "x": t, "y": yaw}]}
        charts["dist"] = {"title": "Distance travelled", "y": "m", "x": "time, s",
                          "series": [{"name": "distance (camera)", "x": t, "y": dist}]}
        rx, ry, mx, my = _decimate(o["rx"], o["ry"], o["mx"], o["my"])
        cm = lambda v: [None if x is None else x * 100 for x in v]
        charts["path"] = {"title": "Path from above: raw odometry and after the visual fixes", "y": "y, cm",
                          "x": "x, cm", "equal": True, "legend": True,
                          "series": [{"name": "raw odometry", "x": cm(rx), "y": cm(ry)},
                                     {"name": "after visual fixes", "x": cm(mx), "y": cm(my)}]}
        charts["gap"] = {"title": "Raw odometry - pose after visual fixes (a difference, not an error)", "y": "cm",
                         "x": "time, s", "series": [{"name": "gap", "x": t, "y": gap}]}
    if "lane_dev" in r:
        t, d = _decimate(r["lane_dev"]["t"], r["lane_dev"]["cm"])
        charts["dev"] = {"title": "Lane deviation (+ = right of the lane centre; gaps = n/a)", "y": "cm", "x": "time, s",
                         "zero": True, "series": [{"name": "deviation", "x": t, "y": d}]}
        t2, ob = _decimate(r["obstacle"]["t"], r["obstacle"]["cm"])
        charts["obs"] = {"title": "Object distance from the front bumper (gaps = nothing in the path)", "y": "cm",
                         "x": "time, s", "series": [{"name": "object", "x": t2, "y": ob}]}
    if laps:
        charts["laps"] = {"title": "Lap angle error (raw - true)", "y": "deg", "x": "lap", "dots": True, "zero": True,
                          "series": [{"name": "error", "x": [q["lap"] for q in laps], "y": [q["err_deg"] for q in laps]}]}
    if H and H["passes"]:
        P = H["passes"]
        charts["home"] = {"title": "Home passes: raw closure drift and corrected position error", "y": "cm", "x": "pass",
                          "dots": True, "legend": True,
                          "series": [{"name": "raw odometry", "x": [q["pass"] for q in P],
                                      "y": [q["raw_closure_cm"] for q in P]},
                                     {"name": "corrected pose", "x": [q["pass"] for q in P],
                                      "y": [q["map_pos_err_cm"] for q in P]}]}
        charts["homeh"] = {"title": "Home passes: heading error (raw - true)", "y": "deg", "x": "pass", "dots": True,
                           "zero": True, "legend": True,
                           "series": [{"name": "raw odometry", "x": [q["pass"] for q in P],
                                       "y": [q["raw_heading_err_deg"] for q in P]},
                                      {"name": "corrected pose", "x": [q["pass"] for q in P],
                                       "y": [q["map_heading_err_deg"] for q in P]}]}
    data = {"run": r["run"], "folder": r["folder"], "tiles": tiles, "summary": rows, "home": home_rows,
            "laps": lap_data, "events": [list(e) for e in r.get("events", [])],
            "files": [[n, ok] for n, ok in r["files"].items()], "charts": charts}
    return TEMPLATE.replace("{{RUN}}", html.escape(r["run"])).replace(
        "{{DATA}}", json.dumps(data, allow_nan=False, default=str).replace("</", "<\\/"))


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Run report {{RUN}}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{--bg:#030816;--text:#e6f1ff;--mute:#8fb0d8;--faint:#5f7fa8;--line:rgba(96,165,250,.18);--line2:rgba(96,165,250,.30);
  --accent:#38bdf8;--s1:#2aa8e6;--s2:#d98a0c;--grid:rgba(143,176,216,.14);--zero:rgba(143,176,216,.45);--r:16px;
  --panel:linear-gradient(160deg,rgba(14,30,64,.70),rgba(6,14,32,.62))}
 *{box-sizing:border-box}
 html{background:radial-gradient(1200px 700px at 70% -10%,rgba(56,189,248,.16),transparent 60%),
  radial-gradient(900px 600px at -10% 110%,rgba(129,140,248,.18),transparent 60%),var(--bg);min-height:100%}
 body{margin:0;color:var(--text);font:14px/1.5 "Segoe UI",system-ui,-apple-system,Arial,sans-serif}
 header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;padding:12px 22px;
  background:rgba(3,8,22,.78);backdrop-filter:blur(14px) saturate(140%);border-bottom:1px solid var(--line2)}
 header::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:1px;
  background:linear-gradient(90deg,transparent,#38bdf8,#a78bfa,transparent);opacity:.8}
 h1{font-size:18px;margin:0;font-weight:700;letter-spacing:2.5px;text-transform:uppercase;
  background:linear-gradient(90deg,#e0f2ff,#7dd3fc 45%,#c4b5fd);-webkit-background-clip:text;background-clip:text;color:transparent}
 .sub{color:var(--mute);font-size:12px;letter-spacing:.4px}
 .acts{display:flex;flex-wrap:wrap;gap:8px;margin-left:auto}
 button{appearance:none;padding:8px 12px;border-radius:10px;border:1px solid var(--line2);color:var(--text);cursor:pointer;
  background:linear-gradient(180deg,rgba(22,44,88,.65),rgba(10,24,52,.65));font:600 13px "Segoe UI",system-ui,sans-serif}
 button:hover{border-color:#38bdf8;box-shadow:0 0 18px rgba(56,189,248,.35)}
 button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
 button.danger{background:linear-gradient(180deg,rgba(239,68,68,.22),rgba(239,68,68,.08));border-color:rgba(239,68,68,.45);color:#fecaca}
 main{max-width:1240px;margin:0 auto;padding:18px 22px 40px}
 .panel{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:var(--r);margin-top:16px;
  box-shadow:0 12px 40px rgba(0,0,0,.45)}
 .ph{padding:11px 14px;border-bottom:1px solid var(--line)}
 .ph h2{margin:0;font-size:12px;font-weight:650;color:#7dd3fc;text-transform:uppercase;letter-spacing:2px}
 .pb{padding:12px 14px}
 .tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
 .tile{padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:rgba(2,6,16,.35)}
 .tile .l{color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:1px}
 .tile .v{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums;margin:2px 0}
 .tile .s{color:var(--faint);font-size:12px}
 table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
 td,th{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
 th{color:var(--mute);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.8px}
 td.v{font-weight:600} td.ref{color:var(--faint);font-size:12px} td.n{text-align:right} th.n{text-align:right}
 .scroll{max-height:420px;overflow:auto}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}
 .chart{border:1px solid var(--line);border-radius:12px;padding:10px 12px;position:relative;background:rgba(2,6,16,.35)}
 .chart h3{font-size:13px;margin:0 0 2px;font-weight:600} .chart .u{color:var(--mute);font-size:12px}
 .tip{position:absolute;pointer-events:none;background:#0b1730;border:1px solid var(--line2);color:var(--text);font-size:12px;
  padding:4px 8px;border-radius:6px;display:none;white-space:nowrap;z-index:2}
 .legend{font-size:12px;display:flex;gap:14px;margin:2px 0}.legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle;border-radius:2px}
 .note{color:var(--faint);font-size:12px;margin-top:8px}
 .bad{color:#fca5a5}
 a{color:#7dd3fc}
 #closed{display:none;max-width:560px;margin:18vh auto;text-align:center}
 svg text{fill:var(--mute)}
 @media print{
  :root{--text:#191919;--mute:#555;--faint:#666;--line:#ddd;--line2:#ccc;--s1:#1d6fb8;--s2:#c2570c;--grid:#e6e6e6;--zero:#999;--panel:#fff}
  html{background:#fff} header{position:static;background:#fff;backdrop-filter:none;border-color:#ccc} header::after{display:none}
  h1{color:#191919;background:none} .acts,.noprint{display:none!important} .panel{box-shadow:none;break-inside:avoid}
  .tile,.chart{background:#fff} .scroll{max-height:none;overflow:visible} .chart{break-inside:avoid} .ph h2{color:#191919}}
</style></head><body>
<header><div><h1>Run report</h1><div class="sub" id="hsub"></div></div>
 <div class="acts">
  <button onclick="savePdf()">Save as PDF</button><button onclick="dlHtml()">Download HTML</button>
  <button onclick="dlCsv()">Export CSV</button><button onclick="window.print()">Print Report</button>
  <button id="bLast" onclick="location.href='/last/report.html'">View Last Report</button>
  <button class="danger" onclick="closeReport()">Close Report</button></div></header>
<main id="main">
 <section class="panel"><div class="ph"><h2>Summary</h2></div><div class="pb"><div class="tiles" id="tiles"></div></div></section>
 <section class="panel"><div class="ph"><h2>Charts</h2></div><div class="pb"><div class="grid" id="charts"></div>
  <div class="note">Hover a chart to read values. Raw odometry is never corrected; "after visual fixes" is the map's pose.
  Neither is compared with an outside reference in a normal run.</div></div></section>
 <section class="panel"><div class="ph"><h2>Laps</h2></div><div class="pb scroll"><table id="laps"></table>
  <div class="note">A lap ends when the camera sees the start view again. True = 360&#176; x laps + the rotation between
  the start view and the return view, measured in the image (SIFT + RANSAC), the same camera. Angle error over 18&#176;
  is marked. Closure = the distance between the two estimated places of the returns. Home = a verified home pass at
  that lap's end (time from the lap end).</div></div></section>
 <section class="panel"><div class="ph"><h2>All quantities and their references</h2></div><div class="pb"><table id="sum"></table>
  <div class="note">An error is given only where there is a reference. Speed, distance, path, the raw - corrected gap
  and the lane deviation are measurements of this run, not errors.</div></div></section>
 <section class="panel"><div class="ph"><h2>Return to Home (shadow mode)</h2></div><div class="pb"><table id="home"></table>
  <div class="note">Raw odometry = never corrected. Corrected pose = the map after its visual fixes. Home = where the run
  started (or Set Home); its views are matched by the same camera, so these errors are against that view, not an outside
  measurement. Return Home ran in shadow mode: the car was not stopped by it.</div></div></section>
 <section class="panel"><div class="ph"><h2>Driving states</h2></div><div class="pb scroll"><table id="events"></table></div></section>
 <section class="panel"><div class="ph"><h2>Saved files</h2></div><div class="pb" id="files"></div></section>
</main>
<div id="closed" class="panel"><div class="pb"><h2 style="margin:6px 0">Report closed</h2>
 <p class="sub">The run and its report stay saved in:<br><span id="cfold"></span></p>
 <p class="sub">You can close this tab.</p></div></div>
<script>
const D = {{DATA}};
const SRC = '<!DOCTYPE html>\n' + document.documentElement.outerHTML;   // the page as saved, before drawing
const SERVED = location.protocol.startsWith('http');
const esc = s => String(s === null || s === undefined ? '' : s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f = (v, d, u) => v === null || v === undefined ? 'n/a' : (+v).toFixed(d) + (u || '');
const sg = (v, d) => v === null || v === undefined ? 'n/a' : (v >= 0 ? '+' : '\u2212') + Math.abs(v).toFixed(d);
document.getElementById('hsub').textContent = D.run + ' \u00b7 made after the drive from the run\'s own files';
document.title = 'Run report ' + D.run;
if(!SERVED) document.getElementById('bLast').style.display = 'none';
document.getElementById('tiles').innerHTML = D.tiles.map(t =>
  '<div class="tile"><div class="l">' + esc(t[0]) + '</div><div class="v">' + esc(t[1]) + '</div><div class="s">' + esc(t[2]) + '</div></div>').join('');
document.getElementById('sum').innerHTML = '<tr><th>Quantity</th><th>Value</th><th>Reference</th></tr>' +
  D.summary.map(r => '<tr><td>' + esc(r[0]) + '</td><td class="v">' + esc(r[1]) + '</td><td class="ref">' + esc(r[2]) + '</td></tr>').join('');
document.getElementById('home').innerHTML = '<tr><th>From</th><th>Quantity</th><th>Value</th><th>Reference</th></tr>' +
  (D.home.length ? D.home.map(r => '<tr><td>' + esc(r[0]) + '</td><td>' + esc(r[1]) + '</td><td class="v">' + esc(r[2]) +
   '</td><td class="ref">' + esc(r[3]) + '</td></tr>').join('') : '<tr><td colspan="4">no Return to Home files in this run</td></tr>');
document.getElementById('laps').innerHTML = '<tr><th>Lap</th><th class="n">Time s</th><th class="n">Length cm</th>' +
  '<th class="n">Raw turn</th><th class="n">True</th><th class="n">Angle error</th><th class="n">Error %</th>' +
  '<th class="n">Closure cm</th><th>Home</th></tr>' +
  (D.laps.length ? D.laps.map(q => '<tr><td>' + q.lap + (q.note ? ' (' + esc(q.note) + ')' : '') + '</td><td class="n">' +
   f(q.time_s, 1) + '</td><td class="n">' + f(q.length_cm, 0) + '</td><td class="n">' + f(q.turn_deg, 1) + '&#176;</td><td class="n">' +
   f(q.true_deg, 1) + '&#176;</td><td class="n' + (Math.abs(q.err_deg) > 18 ? ' bad' : '') + '">' + sg(q.err_deg, 1) +
   '&#176;</td><td class="n">' + sg(q.err_pct, 2) + '</td><td class="n">' + f(q.closure_cm, 0) + '</td><td>' + esc(q.home) +
   '</td></tr>').join('') : '<tr><td colspan="9">no lap verified by the camera in this run</td></tr>');
document.getElementById('events').innerHTML = '<tr><th class="n">Time s</th><th>State</th><th>Reason</th></tr>' +
  (D.events.length ? D.events.slice(0, 300).map(e => '<tr><td class="n">' + f(e[0], 1) + '</td><td>' + esc(e[1]) + '</td><td>' +
   esc(e[2]) + '</td></tr>').join('') : '<tr><td colspan="3">drive_metrics.csv missing</td></tr>');
document.getElementById('files').innerHTML = '<div class="sub">Folder: ' + esc(D.folder) + '</div><div class="note">' +
  D.files.map(x => x[1] && /\.csv$/.test(x[0]) ? '<a href="' + x[0] + '" download>' + x[0] + '</a>' : esc(x[0]) + (x[1] ? '' : ' (missing)')).join(' \u00b7 ') +
  '</div><div class="note">Everything is saved in that folder by itself. The buttons above only make extra copies.</div>';

/* ---- charts: thin lines, recessive grid, crosshair + tooltip ---- */
const CSSV = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function nice(lo, hi, n){ const span = hi - lo || 1, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 5, 10].map(m => m * p).find(s => span / s <= n) || 10 * p; const out = [];
  for(let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toFixed(10)); return out; }
function draw(key, c){
  const W = 540, H = 260, L = 50, R = 12, T = 10, B = 34, NS = 'http://www.w3.org/2000/svg', COL = ['var(--s1)', 'var(--s2)'];
  const box = document.createElement('div'); box.className = 'chart';
  box.innerHTML = '<h3>' + esc(c.title) + '</h3><div class="u">' + esc(c.y) + '</div>' +
    (c.series.length > 1 ? '<div class="legend">' + c.series.map((s, i) => '<span><i style="background:' + COL[i] + '"></i>' + esc(s.name) + '</span>').join('') + '</div>' : '');
  const pts = c.series.flatMap(s => s.x.map((x, i) => [x, s.y[i]])).filter(p => p[0] !== null && p[1] !== null);
  if(!pts.length){ box.innerHTML += '<div class="note">no data in this run</div>'; document.getElementById('charts').appendChild(box); return; }
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  let y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  if(c.zero){ y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  if(y1 - y0 < 1e-9){ y0 -= 1; y1 += 1; } const pad = (y1 - y0) * .06; y0 -= pad; y1 += pad;
  if(x1 - x0 < 1e-9){ x0 -= 1; x1 += 1; }
  if(c.dots){ x0 -= .5; x1 += .5; }
  if(c.equal){ const sx = (W - L - R) / (x1 - x0), sy = (H - T - B) / (y1 - y0), s = Math.min(sx, sy);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2; x0 = cx - (W - L - R) / s / 2; x1 = cx + (W - L - R) / s / 2;
    y0 = cy - (H - T - B) / s / 2; y1 = cy + (H - T - B) / s / 2; }
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.style.width = '100%';
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', c.title);
  let g = '';
  for(const v of nice(y0, y1, 5)) g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" style="stroke:' + (c.zero && Math.abs(v) < 1e-9 ? 'var(--zero)' : 'var(--grid)') + '"/><text x="' + (L - 6) + '" y="' + (Y(v) + 4) + '" font-size="11" text-anchor="end">' + v + '</text>';
  for(const v of nice(x0, x1, 6)) if((c.x !== 'lap' && c.x !== 'pass') || Number.isInteger(v)) g += '<text x="' + X(v) + '" y="' + (H - B + 16) + '" font-size="11" text-anchor="middle">' + v + '</text>';
  g += '<text x="' + (W - R) + '" y="' + (H - 4) + '" font-size="11" text-anchor="end">' + esc(c.x) + '</text>';
  c.series.forEach((s, k) => {
    if(c.dots){ s.x.forEach((x, i) => { if(s.y[i] !== null) g += '<circle cx="' + X(x) + '" cy="' + Y(s.y[i]) + '" r="6" fill="#0a1630" style="fill:var(--bg)"/><circle cx="' + X(x) + '" cy="' + Y(s.y[i]) + '" r="4.5" fill="' + COL[k] + '" style="fill:' + COL[k] + '"/>'; }); return; }
    let d = '', on = false;
    s.x.forEach((x, i) => { const y = s.y[i]; if(y === null || x === null){ on = false; return; } d += (on ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(y).toFixed(1); on = true; });
    g += '<path d="' + d + '" fill="none" style="stroke:' + COL[k] + '" stroke-width="2" stroke-linejoin="round"/>';
  });
  g += '<line class="cx" y1="' + T + '" y2="' + (H - B) + '" stroke-dasharray="3 3" style="display:none;stroke:var(--zero)"/>';
  svg.innerHTML = g; box.appendChild(svg);
  const tip = document.createElement('div'); tip.className = 'tip'; box.appendChild(tip);
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) / r.width * W, my = (e.clientY - r.top) / r.height * H;
    const xv = x0 + (mx - L) / (W - L - R) * (x1 - x0), yv = y0 + (1 - (my - T) / (H - T - B)) * (y1 - y0);
    const lines = []; c.series.forEach(s => { let bi = -1, bd = 1e18; s.x.forEach((x, i) => { if(x === null || s.y[i] === null) return;
      const dd = c.equal ? Math.hypot(x - xv, s.y[i] - yv) : Math.abs(x - xv); if(dd < bd){ bd = dd; bi = i; } });
      if(bi >= 0) lines.push(esc(s.name) + ': ' + (c.equal ? '(' + s.x[bi].toFixed(0) + ', ' + s.y[bi].toFixed(0) + ') cm' : s.y[bi].toFixed(2) + ' ' + esc(c.y) + ' at ' + s.x[bi].toFixed(1) + (c.x.startsWith('time') ? ' s' : ''))); });
    const cl = svg.querySelector('.cx'); cl.setAttribute('x1', mx); cl.setAttribute('x2', mx); cl.style.display = c.equal ? 'none' : '';
    tip.innerHTML = lines.join('<br>'); tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX - box.getBoundingClientRect().left + 12, box.clientWidth - 230) + 'px';
    tip.style.top = (e.clientY - box.getBoundingClientRect().top + 12) + 'px'; });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; svg.querySelector('.cx').style.display = 'none'; });
  document.getElementById('charts').appendChild(box);
}
for(const [k, c] of Object.entries(D.charts)) draw(k, c);

/* ---- the buttons: copies made in the browser (they work with no server and no internet) ---- */
function save(name, text, type){ const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); }
function dlHtml(){ save('report_' + D.run + '.html', SRC, 'text/html'); }
function savePdf(){ alert('In the print window choose "Save as PDF" as the printer.'); window.print(); }
const cq = v => { const s = v === null || v === undefined ? '' : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
function dlCsv(){
  const out = [['section', 'quantity', 'value', 'reference']];
  D.tiles.forEach(t => out.push(['summary', t[0], t[1], t[2]]));
  D.summary.forEach(r => out.push(['quantities', r[0], r[1], r[2]]));
  D.home.forEach(r => out.push(['return to home', r[0] + ': ' + r[1], r[2], r[3]]));
  out.push([]); out.push(['laps', 'lap', 'time_s', 'length_cm', 'raw_turn_deg', 'true_deg', 'err_deg', 'err_pct', 'closure_cm', 'home', 'note']);
  D.laps.forEach(q => out.push(['laps', q.lap, q.time_s, q.length_cm, q.turn_deg, q.true_deg, q.err_deg, q.err_pct, q.closure_cm, q.home, q.note]));
  for(const [k, c] of Object.entries(D.charts)){ out.push([]);
    out.push(['chart: ' + c.title, c.x].concat(c.series.map(s => s.name + ' (' + c.y + ')')));
    c.series[0].x.forEach((x, i) => out.push(['chart: ' + k, x].concat(c.series.map(s => s.y[i])))); }
  save('report_' + D.run + '.csv', out.map(r => r.map(cq).join(',')).join('\r\n'), 'text/csv'); }
async function closeReport(){
  if(SERVED){ try{ await fetch('/report/close', {method:'POST'}); }catch(e){} }
  document.getElementById('main').style.display = 'none'; document.querySelector('header').style.display = 'none';
  document.getElementById('cfold').textContent = D.folder; document.getElementById('closed').style.display = 'block';
  if(!SERVED) window.close(); }
if(SERVED) setInterval(() => fetch('/report/alive', {cache:'no-store'}).catch(() => {}), 30000);
</script></body></html>
"""


def make(run: Path) -> Path:
    r = collect(run)
    out = run / "report.html"
    out.write_text(page(r), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--open", action="store_true", help="open the report in the browser when it is made")
    a = ap.parse_args()
    out = make(a.run)
    print(out)
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
