"""Visual odometry stage A: the run audit (tools/odometry_audit.py) finds repeated pictures while driving, real
frame times, freezes and standstill stretches."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]

import odometry_audit  # noqa: E402


def _run(tmp: Path) -> Path:
    run = tmp / "run_x"
    run.mkdir()
    vw = cv2.VideoWriter(str(run / "original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 90))
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (90, 400, 3), np.uint8)
    base = cv2.GaussianBlur(base, (9, 9), 0)
    times, speeds, x = [], [], 0
    t = 0.0
    for i in range(60):
        moving = 10 <= i < 50
        repeat = i in (20, 30)                       # the same picture again while driving
        if moving and not repeat:
            x += 4
        vw.write(np.ascontiguousarray(base[:, x:x + 160]))
        t += 0.6 if i == 40 else 0.035               # one freeze of 0.6 s
        times.append(t)
        speeds.append(13 if moving else 0)
    vw.release()
    with (run / "commands.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "frame", "wheel", "speed", "processed"])
        for i, (tt, sp) in enumerate(zip(times, speeds)):
            w.writerow([f"{tt:.3f}", i, 50, sp, 1])
    return run


def test_audit_finds_repeats_freezes_and_standstill(tmp_path):
    rep = odometry_audit.audit(_run(tmp_path))
    assert rep["video"]["frames"] == 60 and rep["commands"]["rows_minus_video_frames"] == 0
    assert rep["commands"]["missing_frames"] == 0 and rep["commands"]["time_increasing"]
    assert rep["repeated_pictures"]["first_while_driving"] == [20, 30]
    assert len(rep["freezes"]) == 1 and rep["freezes"][0][1] >= 0.5
    assert abs(rep["frame_interval_ms"]["median"] - 35.0) < 1.0
    # standing at the start (frames 0-9, 0.3 s: too short) and at the end (frames 50-59, 0.35 s): none >= 1 s
    assert rep["standstill"] == []
