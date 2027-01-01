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
    tim = _rows(run / "timing.csv")
    met = _rows(run / "drive_metrics.csv")
    odo = _rows(run / "odometry_raw.csv")
    laps = _rows(run / "odometry_laps.csv")
    summ = json.loads((run / "timing_summary.json").read_text()) if (run / "timing_summary.json").exists() else {}
    r: dict = {"run": run.name, "files": {n: (run / n).exists() for n in
               ("commands.csv", "timing.csv", "drive_metrics.csv", "odometry_raw.csv", "odometry_laps.csv",
                "original.mp4", "overlay.mp4")}}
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
        # speed over 0.5 s (the app's window), from the raw path along the heading
        sp, j = [], 0
        for i in range(len(t)):
            while t[i] - t[j] > 0.5:
                j += 1
            if i == j or t[i] - t[j] < 0.15:
                sp.append(None)
                continue
            mid = 0.5 * (ryaw[i] + ryaw[j])
            sp.append(((rx[i] - rx[j]) * math.cos(mid) + (ry[i] - ry[j]) * math.sin(mid)) / (t[i] - t[j]) * 100)
        gap = [math.hypot(a - c, b - d) * 100 if None not in (a, b, c, d) else None
               for a, b, c, d in zip(rx, ry, mx, my)]
        r["odo"] = {"t": t, "rx": rx, "ry": ry, "mx": mx, "my": my, "yaw_deg": [math.degrees(v) for v in ryaw],
                    "dist_m": dist, "speed": sp, "gap_cm": gap}
        r["odo_frames"] = len(odo)
        r["distance_m"] = dist[-1] if dist else None
        r["turn_deg"] = math.degrees(ryaw[-1] - ryaw[0]) if ryaw else None
        r["speed_stats"] = _stats([abs(v) for v in sp if v is not None])
        r["gap_end_cm"] = gap[-1] if gap else None
        r["fixes"] = int(_f(odo[-1].get("landmark_fixes")) or 0)
    if laps:
        L = [{"lap": int(_f(x["lap"])), "time_s": _f(x["time_s"]), "length_cm": _f(x["length_cm"]),
              "turn_deg": _f(x["turn_deg"]), "true_deg": _f(x["true_deg"]), "err_deg": _f(x["err_deg"]),
              "err_pct": _f(x["err_pct"]), "closure_cm": _f(x["closure_cm"]), "note": x.get("note", "")} for x in laps]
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
    return r


# ------------------------------------------------------------------------------------------------- the page
def _num(v, d=1, unit=""):
    return "n/a" if v is None else f"{v:.{d}f}{unit}"


def _decimate(*cols, n=1500):
    k = max(1, len(cols[0]) // n)
    return [c[::k] for c in cols]


def page(r: dict) -> str:
    rows = []

    def row(name, value, ref="measured, no reference"):
        rows.append(f"<tr><td>{html.escape(name)}</td><td class=v>{value}</td><td class=ref>{html.escape(ref)}</td></tr>")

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
    s = r.get("speed_stats", {})
    if s:
        row("Speed (camera, 0.5 s)", f"mean {s['mean']:.1f}, median {s['median']:.1f}, max {s['max_abs']:.1f} cm/s")
    row("Accumulated turn (raw)", _num(r.get("turn_deg"), 0, " deg"))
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
    if "n_stops" in r:
        row("Stops", f"{r['n_stops']} (for objects: {r['n_obstacle_stops']})", "driving states")
        row("Going round / back to the lane", f"{r['n_bypass']} / {r['n_returns']}", "driving states")
        row("Did not go round", f"{r['n_refusals']}" + (": " + "; ".join(html.escape(x) for x in r["refusal_reasons"])
                                                         if r["refusal_reasons"] else ""), "the avoider's reason")
    H = r.get("home")
    home_rows = ""
    if H:
        def hrow(group, name, value, ref):
            return (f"<tr><td>{group}</td><td>{html.escape(name)}</td><td class=v>{value}</td>"
                    f"<td class=ref>{html.escape(ref)}</td></tr>")

        def st(x, d=1, u=""):
            if not x:
                return "n/a"
            if x["n"] == 1:
                return f"{x['mean']:+.{d}f}{u} (1)"
            return f"mean {x['mean']:+.{d}f}{u}, max |.| {x['max_abs']:.{d}f}{u}, RMSE {x['rmse']:.{d}f}{u} ({x['n']})"
        ref = "the camera's return to the home view (SIFT + RANSAC), same camera"
        home_rows += hrow("Raw odometry", "Raw Loop Closure Drift (position)", st(H["drift"], 1, " cm"), ref)
        home_rows += hrow("Raw odometry", "Home Heading Error (raw)", st(H["head_raw"], 2, " deg"), ref)
        home_rows += hrow("Corrected pose", "Home Position Error", st(H["pos"], 1, " cm"), ref)
        home_rows += hrow("Corrected pose", "Home Heading Error (corrected)", st(H["head_map"], 2, " deg"), ref)
        home_rows += hrow("Both", "Home passes verified", str(len(H["passes"])), "view match + lap travel + whole turns + forward")
        home_rows += hrow("Return Home", "Returns (Home Reached)", str(len(H["returns"])), "shadow mode: computed, not sent")
        home_rows += hrow("Return Home", "Return time / distance", ("n/a" if not H["ret_time"] else
                          f"mean {H['ret_time']['mean']:.1f} s / {H['ret_dist']['mean']:.0f} cm"), "measured, no reference")
        home_rows += hrow("Return Home", "Return error, estimated", st(H["ret_est"], 1, " cm"), "the map's own estimate, not an error")
        home_rows += hrow("Return Home", "Return error vs the camera", st(H["ret_vis"], 1, " cm"),
                          "stop point (predicted) vs the next home view peak; + = past home")
        home_rows += hrow("Relocalization", "Attempts / found", f"{H['reloc_attempts']} / {H['reloc_ok']}",
                          "3 landmark matches that agree")
        home_rows += hrow("External reference", "Phone / outside camera", "none in this run", "")
    lap_rows = "".join(
        f"<tr><td>{q['lap']}{' (' + html.escape(q['note']) + ')' if q['note'] else ''}</td><td>{_num(q['time_s'])}</td>"
        f"<td>{_num(q['length_cm'], 0)}</td><td>{_num(q['turn_deg'])}</td><td>{_num(q['true_deg'])}</td>"
        f"<td>{q['err_deg']:+.1f}</td><td>{q['err_pct']:+.2f}</td><td>{_num(q['closure_cm'], 0)}</td></tr>"
        for q in r.get("laps", []))
    ev_rows = "".join(f"<tr><td>{t:.1f}</td><td>{html.escape(lab)}</td><td>{html.escape(w)}</td></tr>"
                      for t, lab, w in r.get("events", [])[:200])
    charts = {}
    if "odo" in r:
        o = r["odo"]
        t, sp, dist, yaw, gap = _decimate(o["t"], o["speed"], o["dist_m"], o["yaw_deg"], o["gap_cm"])
        charts["speed"] = {"title": "Speed (camera, 0.5 s window)", "y": "cm/s", "x": "time, s",
                           "series": [{"name": "speed", "x": t, "y": sp}]}
        charts["dist"] = {"title": "Distance travelled (camera)", "y": "m", "x": "time, s",
                          "series": [{"name": "distance", "x": t, "y": dist}]}
        charts["yaw"] = {"title": "Accumulated turn (raw, left = +)", "y": "deg", "x": "time, s",
                         "series": [{"name": "turn", "x": t, "y": yaw}]}
        charts["gap"] = {"title": "Raw odometry - pose after visual fixes (a difference, not an error)", "y": "cm",
                         "x": "time, s", "series": [{"name": "gap", "x": t, "y": gap}]}
        rx, ry, mx, my = _decimate(o["rx"], o["ry"], o["mx"], o["my"])
        charts["path"] = {"title": "Path from above (camera only)", "y": "y, cm", "x": "x, cm", "equal": True,
                          "series": [{"name": "raw odometry", "x": [v * 100 for v in rx], "y": [v * 100 for v in ry]},
                                     {"name": "after visual fixes", "x": [v * 100 for v in mx],
                                      "y": [v * 100 for v in my]}]}
    if "lane_dev" in r:
        t, d = _decimate(r["lane_dev"]["t"], r["lane_dev"]["cm"])
        charts["dev"] = {"title": "Lane deviation (+ = right of the lane centre; gaps = n/a)", "y": "cm", "x": "time, s",
                         "zero": True, "series": [{"name": "deviation", "x": t, "y": d}]}
        t2, ob = _decimate(r["obstacle"]["t"], r["obstacle"]["cm"])
        if any(v is not None for v in ob):
            charts["obs"] = {"title": "Object distance from the front bumper", "y": "cm", "x": "time, s",
                             "series": [{"name": "object", "x": t2, "y": ob}]}
    if r.get("laps"):
        L = r["laps"]
        charts["laps"] = {"title": "Lap angle error (raw - true)", "y": "deg", "x": "lap", "dots": True, "zero": True,
                          "series": [{"name": "error", "x": [q["lap"] for q in L], "y": [q["err_deg"] for q in L]}]}
    if H and H["passes"]:
        P = H["passes"]
        charts["home"] = {"title": "Home passes: raw closure drift and corrected position error", "y": "cm", "x": "pass",
                          "dots": True, "series": [{"name": "raw odometry", "x": [q["pass"] for q in P],
                                                    "y": [q["raw_closure_cm"] for q in P]},
                                                   {"name": "corrected pose", "x": [q["pass"] for q in P],
                                                    "y": [q["map_pos_err_cm"] for q in P]}]}
        charts["homeh"] = {"title": "Home passes: heading error (raw - true)", "y": "deg", "x": "pass", "dots": True,
                           "zero": True, "series": [{"name": "raw odometry", "x": [q["pass"] for q in P],
                                                     "y": [q["raw_heading_err_deg"] for q in P]},
                                                    {"name": "corrected pose", "x": [q["pass"] for q in P],
                                                     "y": [q["map_heading_err_deg"] for q in P]}]}
    files = ", ".join(f"{n} {'yes' if ok else 'missing'}" for n, ok in r["files"].items())
    return TEMPLATE.replace("{{RUN}}", html.escape(r["run"])).replace("{{ROWS}}", "".join(rows)) \
        .replace("{{LAPS}}", lap_rows or "<tr><td colspan=8>no lap verified</td></tr>") \
        .replace("{{EVENTS}}", ev_rows or "<tr><td colspan=3>drive_metrics.csv missing</td></tr>") \
        .replace("{{HOME}}", home_rows or "<tr><td colspan=4>no Return to Home files in this run</td></tr>") \
        .replace("{{FILES}}", html.escape(files)).replace("{{CHARTS}}", json.dumps(charts, allow_nan=False, default=str)
                                                          .replace("</", "<\\/"))


TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Run report {{RUN}}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{margin:0;background:#fff;color:#191919;font:14px/1.5 "Segoe UI",system-ui,sans-serif}
 main{max-width:1180px;margin:0 auto;padding:24px}
 h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px} .sub{color:#666}
 table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
 td,th{padding:6px 8px;border-bottom:1px solid #e6e6e6;text-align:left;vertical-align:top} th{color:#666;font-weight:600}
 td.v{font-weight:600} td.ref{color:#666;font-size:12px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px}
 .chart{border:1px solid #e6e6e6;border-radius:8px;padding:10px 12px;position:relative}
 .chart h3{font-size:13px;margin:0 0 2px;font-weight:600} .chart .u{color:#666;font-size:12px}
 .tip{position:absolute;pointer-events:none;background:#191919;color:#fff;font-size:12px;padding:3px 7px;border-radius:4px;display:none;white-space:nowrap}
 .legend{font-size:12px;color:#191919;display:flex;gap:14px;margin:2px 0}.legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}
 .note{color:#666;font-size:12px;margin-top:6px}
</style></head><body><main>
<h1>Run report</h1><div class="sub">{{RUN}} &middot; made after the drive from the run's own files</div>
<h2>Summary</h2>
<table><tr><th>Quantity</th><th>Value</th><th>Reference</th></tr>{{ROWS}}</table>
<div class="note">An error is given only where there is a reference. Speed, distance, path, the raw - corrected gap and
the lane deviation are measurements of this run, not errors.</div>
<h2>Charts</h2><div class="grid" id="charts"></div>
<h2>Laps verified by the camera</h2>
<table><tr><th>Lap</th><th>Time s</th><th>Length cm</th><th>Raw turn</th><th>True</th><th>Error deg</th><th>Error %</th><th>Closure cm</th></tr>{{LAPS}}</table>
<div class="note">True = 360 deg x laps + the rotation between the start view and the return view, measured in the image
(SIFT + RANSAC), the same camera. Closure = the distance between the two estimated places of the returns.</div>
<h2>Return to Home</h2>
<table><tr><th>From</th><th>Quantity</th><th>Value</th><th>Reference</th></tr>{{HOME}}</table>
<div class="note">Raw odometry = never corrected. Corrected pose = the map after its visual fixes. Home = where the run
started (or Set Home); its views are matched by the same camera, so these errors are against that view, not an outside
measurement. Return Home ran in shadow mode: the car was not stopped by it.</div>
<h2>Driving states</h2>
<table><tr><th>Time s</th><th>State</th><th>Reason</th></tr>{{EVENTS}}</table>
<div class="note">Files: {{FILES}}</div>
</main>
<script>
const CH = {{CHARTS}}, COL = ['#257de0', '#f47230'];
function nice(lo, hi, n){ const span = hi - lo || 1, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 5, 10].map(m => m * p).find(s => span / s <= n) || 10 * p; const out = [];
  for(let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toFixed(10)); return out; }
function draw(key, c){
  const W = 540, H = 260, L = 50, R = 12, T = 10, B = 34, NS = 'http://www.w3.org/2000/svg';
  const box = document.createElement('div'); box.className = 'chart';
  box.innerHTML = '<h3>' + c.title + '</h3><div class="u">' + c.y + '</div>' +
    (c.series.length > 1 ? '<div class="legend">' + c.series.map((s, i) => '<span><i style="background:' + COL[i] + '"></i>' + s.name + '</span>').join('') + '</div>' : '');
  const pts = c.series.flatMap(s => s.x.map((x, i) => [x, s.y[i]])).filter(p => p[0] !== null && p[1] !== null);
  if(!pts.length){ box.innerHTML += '<div class="note">no data</div>'; document.getElementById('charts').appendChild(box); return; }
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
  let g = '';
  for(const v of nice(y0, y1, 5)) g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="' + (c.zero && Math.abs(v) < 1e-9 ? '#999' : '#e6e6e6') + '"/><text x="' + (L - 6) + '" y="' + (Y(v) + 4) + '" font-size="11" fill="#666" text-anchor="end">' + v + '</text>';
  for(const v of nice(x0, x1, 6)) if((c.x !== 'lap' && c.x !== 'pass') || Number.isInteger(v)) g += '<text x="' + X(v) + '" y="' + (H - B + 16) + '" font-size="11" fill="#666" text-anchor="middle">' + v + '</text>';
  g += '<text x="' + (W - R) + '" y="' + (H - 4) + '" font-size="11" fill="#666" text-anchor="end">' + c.x + '</text>';
  c.series.forEach((s, k) => {
    if(c.dots){ s.x.forEach((x, i) => { if(s.y[i] !== null) g += '<circle cx="' + X(x) + '" cy="' + Y(s.y[i]) + '" r="6" fill="#fff"/><circle cx="' + X(x) + '" cy="' + Y(s.y[i]) + '" r="4.5" fill="' + COL[k] + '"/>'; }); return; }
    let d = '', on = false;
    s.x.forEach((x, i) => { const y = s.y[i]; if(y === null || x === null){ on = false; return; } d += (on ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(y).toFixed(1); on = true; });
    g += '<path d="' + d + '" fill="none" stroke="' + COL[k] + '" stroke-width="2" stroke-linejoin="round"/>';
  });
  g += '<line id="cx_' + key + '" y1="' + T + '" y2="' + (H - B) + '" stroke="#999" stroke-dasharray="3 3" style="display:none"/>';
  svg.innerHTML = g; box.appendChild(svg);
  const tip = document.createElement('div'); tip.className = 'tip'; box.appendChild(tip);
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) / r.width * W, xv = x0 + (mx - L) / (W - L - R) * (x1 - x0);
    const lines = []; c.series.forEach(s => { let bi = -1, bd = 1e18; s.x.forEach((x, i) => { if(x === null || s.y[i] === null) return;
      const dd = c.equal ? Math.hypot(x - xv, 0) : Math.abs(x - xv); if(dd < bd){ bd = dd; bi = i; } });
      if(bi >= 0) lines.push(s.name + ': ' + (c.equal ? '(' + s.x[bi].toFixed(0) + ', ' + s.y[bi].toFixed(0) + ')' : s.y[bi].toFixed(2) + ' ' + c.y + ' at ' + s.x[bi].toFixed(1))); });
    const cl = svg.querySelector('#cx_' + key); cl.setAttribute('x1', mx); cl.setAttribute('x2', mx); cl.style.display = '';
    tip.innerHTML = lines.join('<br>'); tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX - box.getBoundingClientRect().left + 12, box.clientWidth - 220) + 'px';
    tip.style.top = (e.clientY - box.getBoundingClientRect().top + 12) + 'px'; });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; svg.querySelector('#cx_' + key).style.display = 'none'; });
  document.getElementById('charts').appendChild(box);
}
for(const [k, c] of Object.entries(CH)) draw(k, c);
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
