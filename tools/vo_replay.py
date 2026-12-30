r"""Replay the app's Live Odometry (tools/odometry_live.OdometryCore, variant "arc", lap learning + visual fixes)
over EVERY frame of a recorded run, offline. The same code as the app's odometry process; live it processed 40-60 %
of the camera frames (it drops a frame while busy), here none is dropped.

A run folder of the drive (commands.csv: time, frame, wheel, speed, processed) or of a manual web run
(telemetry.csv: time, frame, wheel, speed). Every frame of original.mp4 is used with its own time.

usage: tools/vo_replay.py outputs/RUN [outputs/RUN2 ...] [--out outputs/odometry/replay]
writes OUT/<run>/odometry_raw.csv (per frame: raw pose and distance, map pose, phase, fixes, command),
odometry_laps.csv (laps between visual returns to the start view) and replay.json (frames, seconds).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

CONFIG = "config/universal_pink_steady12.json"      # the lane detector of go.py city (fix 13): only its cue is used


def rows_of(run: Path) -> list[tuple[float, float, float]]:
    """(time, wheel, speed) of every frame of original.mp4, in order."""
    for name in ("commands.csv", "telemetry.csv"):
        p = run / name
        if p.exists():
            with p.open() as f:
                return [(float(r["time"]), float(r["wheel"]), float(r["speed"])) for r in csv.DictReader(f)]
    raise FileNotFoundError(f"{run}: no commands.csv or telemetry.csv")


def replay(run: Path, out: Path) -> dict:
    import cv2
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.config import load_config
    from tools.odometry_live import OdometryCore, lane_cue, make_drive

    pipe = make_pipeline(load_config(ROOT / CONFIG))
    core = OdometryCore(lambda: make_drive(pipe, "arc", loop=True))
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    rows = rows_of(run)
    n, t0 = 0, time.perf_counter()
    for t, wheel, speed in rows:
        ok, frame = cap.read()
        if not ok:
            break
        res = pipe.step(frame, t, render=False)
        core.step(lane_cue(res), res.frame, t, wheel, speed)
        n += 1
    folder = out / run.name
    core.save(folder)
    info = {"run": str(run), "frames_in_log": len(rows), "frames_used": n, "seconds": round(rows[n - 1][0] - rows[0][0], 2),
            "replay_s": round(time.perf_counter() - t0, 1), "visual_laps": len(core.vlaps), "config": CONFIG,
            "variant": "arc", "loop": True}
    (folder / "replay.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "replay")
    a = ap.parse_args()
    for run in a.runs:
        print(json.dumps(replay(run, a.out)))


if __name__ == "__main__":
    main()
