"""Lap learning + visual localization on a recording, with the raw odometry kept apart (offline).

The map: Haim's RoomMap with the improved visual odometry (odometry_vo "arc"). It learns the lap on the first lap
and closes it only at a VISUAL return (SIFT match of the whole image to a keyframe of that lap); from then on it
re-anchors to the lap's visual landmarks (every ~35 cm). No board scaling (board_cm None), no forced closure.
The raw odometry: the same frame-by-frame motion (forward step, turn), integrated without any correction, so the
drift can be measured on it.

    .venv\\Scripts\\python tools\\odometry_loop.py outputs\\RUN
Writes outputs/odometry/loop/<run>_map.csv, _raw.csv (odometry_eval's track format) and _events.json.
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


def advance(pose, x, d):
    """The raw step: forward x in the frame's first pose, turn d, as an arc about the rear axle."""
    a, b, h = pose
    y = x * math.tan(d / 2) if abs(d) > 1e-9 and abs(d) < 1.5 else 0.0
    c, s = math.cos(h), math.sin(h)
    return (a + c * x - s * y, b + s * x + c * y, h + d)


class LoopTracker:
    """One map learner (closure + localization ON) and the raw odometry from the same measurements."""

    def __init__(self, pipe, variant: str = "arc"):
        from mobilcar import odometry_vo
        from mobilcar.room_map import RoomMapDrive

        self.drive = RoomMapDrive.for_live(pipe, accelerate=False)
        self.drive.close()
        self.m = self.drive.learner
        self.m.board_cm = None
        odometry_vo.install(self.m, variant)
        self.raw = (0.0, 0.0, 0.0)
        self.raw_dist = 0.0
        self.events: list[dict] = []
        self._fixes = 0
        self._phase = "learning"
        self.turn_by = {"measured": 0.0, "filled": 0.0}       # where the raw turn came from (rad)
        self.frames_by = {"measured": 0, "filled": 0}

    def step(self, result, frame, t, wheel, speed):
        m = self.m
        line, tier = self.drive.measure(result)
        m.last_step = None
        miss0 = m.missed_motion
        self.drive.observe(frame, t, line, tier)
        self.drive.issued(t, wheel, speed)
        if m.last_step is not None:
            x, d = m.last_step
            self.raw = advance(self.raw, x, d)
            self.raw_dist += max(x, 0.0)
            src = "filled" if m.missed_motion > miss0 else "measured"
            self.turn_by[src] += d
            self.frames_by[src] += 1
        phase = "tracking" if m.centerline is not None else "learning"
        if phase != self._phase:
            self.events.append({"t": t, "event": "lap learned (visual return)" if phase == "tracking" else "relearn",
                                "lap_m": float(getattr(m, "lap_distance", 0.0) or 0.0)})
            self._phase = phase
        if m.landmark_fixes > self._fixes:
            self.events.append({"t": t, "event": "landmark fix", "inliers": int(getattr(m, "last_inliers", 0))})
            self._fixes = m.landmark_fixes
        p = m.pose
        return (float(p[0]), float(p[1]), float(p[2]), float(m.distance)), (*self.raw, self.raw_dist), phase


def run(run_dir: Path, cfg: str, variant: str, out: Path, all_frames: bool = False, tag: str = ""):
    from mobilcar.asg_engine import make_pipeline
    from mobilcar.board_topview import commands_path
    from mobilcar.config import load_config

    pipe = make_pipeline(load_config(cfg))
    tr = LoopTracker(pipe, variant)
    rows_map, rows_raw, phases = [], [], []
    video = cv2.VideoCapture(str(run_dir / "original.mp4"))
    with commands_path(run_dir).open() as f:
        for row in csv.DictReader(f):
            ok, frame = video.read()
            if not ok:
                break
            if not all_frames and not int(row.get("processed") or 1):
                continue                     # as live: the odometry gets the frames the drive processed
            t = float(row["time"])
            res = pipe.step(frame, t, render=False)
            mp_, rw, ph = tr.step(res, res.frame, t, float(row["wheel"]), float(row["speed"]))
            rows_map.append((t, int(row["frame"]), *mp_))
            rows_raw.append((t, int(row["frame"]), *rw))
            phases.append(ph)
    from tools.odometry_eval import save_track
    out.mkdir(parents=True, exist_ok=True)
    save_track(rows_map, out / f"{run_dir.name}{tag}_map.csv")
    save_track(rows_raw, out / f"{run_dir.name}{tag}_raw.csv")
    learned = [e for e in tr.events if e["event"].startswith("lap learned")]
    summary = {"frames": len(rows_map), "learned_at_s": learned[0]["t"] if learned else None,
               "lap_m": learned[0]["lap_m"] if learned else None,
               "landmark_fixes": tr._fixes, "relearned": int(getattr(tr.m, "relearned", 0)),
               "last_failure": getattr(tr.m, "last_failure", None),
               "turn_deg_by_source": {k: round(math.degrees(v), 1) for k, v in tr.turn_by.items()},
               "frames_by_source": tr.frames_by, "events": tr.events}
    (out / f"{run_dir.name}{tag}_events.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--config", default="config/universal_pink.json")
    ap.add_argument("--variant", default="arc")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "loop")
    ap.add_argument("--all-frames", action="store_true", help="every video frame, not only the processed ones")
    a = ap.parse_args()
    s = run(a.run, a.config, a.variant, a.out, a.all_frames, "_all" if a.all_frames else "")
    print(json.dumps({k: v for k, v in s.items() if k != "events"}, indent=1))
    print("events:", [(round(e["t"], 1), e["event"]) for e in s["events"] if e["event"] != "landmark fix"][:12])
