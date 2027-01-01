r"""Return to Home on recorded runs, offline, in shadow mode (2027-01-01): the app's odometry (OdometryCore, every
frame, as tools/vo_replay.py) with mobilcar.home, Return Home asked again after each arrival.

The car in a recording never stopped for RTH: it drove on. So a return is scored where it WOULD have stopped
(the place of the stop command + the predicted stopping distance) against where the camera saw the home view
(the inlier peak of the next home pass): visual_err_cm in home_returns.csv, + = past home. That reference is the
same camera, not an outside measurement.

usage: tools/home_replay.py outputs/RUN [outputs/RUN2 ...] [--out outputs/odometry/home_replay] [--no-auto]
writes OUT/<run>/: odometry_raw.csv, odometry_laps*.csv (as vo_replay), home_passes.csv, home_returns.csv,
home_reloc.csv, home_summary.json, home_replay.json (step time with and without RTH).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tools.vo_replay import CONFIG, rows_of  # noqa: E402


def replay(run: Path, out: Path, auto: bool = True, home: bool = True) -> dict:
    import cv2
    import numpy as np
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.config import load_config
    from tools.odometry_live import OdometryCore, lane_cue, make_drive

    pipe = make_pipeline(load_config(ROOT / CONFIG))
    core = OdometryCore(lambda: make_drive(pipe, "arc", loop=True), home_auto=auto)
    home_ms = []
    orig = core.home.step

    def timed(*a, **k):
        t0 = time.perf_counter()
        orig(*a, **k)
        home_ms.append((time.perf_counter() - t0) * 1000)

    core.home.step = timed if home else (lambda *a, **k: None)   # 02-01 --no-home: the odometry alone
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    rows = rows_of(run)
    n, step_ms = 0, []
    for t, wheel, speed in rows:
        ok, frame = cap.read()
        if not ok:
            break
        res = pipe.step(frame, t, render=False)
        t0 = time.perf_counter()
        core.step(lane_cue(res), res.frame, t, wheel, speed)
        step_ms.append((time.perf_counter() - t0) * 1000)
        n += 1
    folder = out / run.name
    core.save(folder)
    h = core.home
    info = {"run": str(run), "frames": n, "seconds": round(rows[n - 1][0] - rows[0][0], 2),
            "visual_laps": len(core.vlaps), "home_passes": len(h.passes), "returns": len(h.returns),
            "reloc_attempts": len(h.reloc_eps), "reloc_ok": sum(1 for e in h.reloc_eps if e["success"]),
            "odometry_step_ms_mean": round(float(np.mean(step_ms)), 2),
            "rth_ms_mean": round(float(np.mean(home_ms)), 2) if home_ms else None,
            "rth_ms_p95": round(float(np.percentile(home_ms, 95)), 2) if home_ms else None,
            "odometry_step_ms_p95": round(float(np.percentile(step_ms, 95)), 2),
            "auto_return": auto, "home": home, "config": CONFIG}
    (folder / "home_replay.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "home_replay")
    ap.add_argument("--no-auto", action="store_true", help="do not ask Return Home (passes only)")
    ap.add_argument("--no-home", action="store_true", help="the odometry without RTH (its cost and effect)")
    a = ap.parse_args()
    for run in a.runs:
        print(json.dumps(replay(run, a.out, not a.no_auto, not a.no_home)))


if __name__ == "__main__":
    main()
