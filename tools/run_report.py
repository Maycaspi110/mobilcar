r"""Run report: explains a recorded run in plain words, and (optional) lines it up with an overhead video.

    .venv\Scripts\python tools\run_report.py                                   (the newest outputs\run_*)
    .venv\Scripts\python tools\run_report.py outputs\run_20261221_112026
    .venv\Scripts\python tools\run_report.py outputs\run_20261221_112026 --overhead C:\Users\me\Downloads\IMG_1250.mov

What it tells you:
  - how long the run was and how fast THIS computer processed the camera (slow processing = late turns);
  - how much of the time the lane was tracked / held blind / lost;
  - the trouble moments: the car looked off the board (board_frac low) or lost the line,
    with the steering side, and whether they repeat once per lap (= the same turn every lap);
  - a lap time estimate from that repetition.
With --overhead it also saves one picture per trouble moment in <run>\report\: the overhead video on top,
the car's own camera (overlay.mp4) below, at the same moments. The time offset between the two videos is
taken from the phone video's creation time and the run folder's name; --offset overrides it (seconds of run
time at the start of the overhead video).

Reads only: commands.csv, demo30_detection.csv, timing_summary.json, overlay.mp4 (and the overhead video).
It never changes the run or any config.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAC_STEP_MS = 13.5            # The Golden Demo's processing time per frame (docs/RESULTS.md), the reference
OFF_BOARD = 0.70              # board_frac below this = the camera sees mostly floor: the car is at / past the edge
GAP_S = 1.0                   # trouble frames closer than this are one moment


def say(text: str = "") -> None:
    print(text)


def newest_run() -> Path:
    runs = sorted((ROOT / "outputs").glob("run_*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit("No outputs\\run_* folder yet.")
    return runs[-1]


def read_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def moments(det: list[dict]) -> list[dict]:
    """Group trouble frames (off the board or LOST) into moments."""
    bad = [r for r in det if float(r["board_frac"] or 1) < OFF_BOARD or r["state"] == "LOST"]
    out: list[dict] = []
    for r in bad:
        t = float(r["time"])
        if out and t - out[-1]["t1"] <= GAP_S:
            m = out[-1]
            m["t1"] = t
            m["rows"].append(r)
        else:
            out.append({"t0": t, "t1": t, "rows": [r]})
    for m in out:
        rows = m["rows"]
        m["lost"] = sum(r["state"] == "LOST" for r in rows)
        m["board_min"] = min(float(r["board_frac"] or 1) for r in rows)
        w = np.mean([float(r["wheel"]) for r in rows])
        m["side"] = "RIGHT" if w > 60 else "LEFT" if w < 40 else "straight"
        m["slow"] = np.mean([float(r["speed"]) for r in rows]) < 15
        before = [r for r in det if m["t0"] - 3.0 <= float(r["time"]) < m["t0"]]
        m["wheel_before"] = float(np.mean([float(r["wheel"]) for r in before])) if before else None
    return out


def lap_estimate(ms: list[dict]) -> float | None:
    """Median spacing of trouble moments that repeat (10-30 s apart) = one lap, if the same turn fails every lap."""
    starts = [m["t0"] for m in ms]
    gaps = [b - a for a, b in zip(starts, starts[1:]) if 10.0 <= b - a <= 30.0]
    return float(np.median(gaps)) if len(gaps) >= 2 else None


def overhead_offset(run: Path, video: Path, rows: list[dict]) -> float | None:
    """Run time at the start of the overhead video, from the phone's creation time and the run folder's name."""
    try:
        import av
        with av.open(str(video)) as c:
            created = c.metadata.get("creation_time") or c.streams.video[0].metadata.get("creation_time")
        start = datetime.fromisoformat(created.replace("Z", "+00:00"))
        run_start = datetime.strptime(run.name[4:19], "%Y%m%d_%H%M%S").astimezone(timezone.utc)
    except Exception:  # noqa: BLE001  no metadata: the caller asks for --offset
        return None
    return (start - run_start).total_seconds()


def overhead_frames(video: Path, times: list[float], width: int = 480) -> dict[float, np.ndarray]:
    import av
    want = sorted({round(t, 2) for t in times if t >= 0})          # the keys pictures() looks up
    got: dict[float, np.ndarray] = {}
    if not want:
        return got
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        i = 0
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            while i < len(want) and t >= want[i]:
                img = f.to_ndarray(format="bgr24")
                got[want[i]] = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                                          interpolation=cv2.INTER_AREA)
                i += 1
            if i >= len(want):
                break
    return got


def camera_frame(cap: cv2.VideoCapture, cmd: list[dict], t: float, width: int = 480) -> np.ndarray | None:
    """overlay.mp4 has one frame per commands.csv row: the row nearest to run time t."""
    if not cmd:
        return None
    k = int(np.argmin([abs(float(r["time"]) - t) for r in cmd]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cmd[k]["frame"]))
    ok, img = cap.read()
    if not ok:
        return None
    return cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def pictures(run: Path, video: Path, offset: float, ms: list[dict], cmd: list[dict]) -> list[Path]:
    """One picture per moment: 6 overhead frames on top, the car's camera at the same moments below."""
    plan = []
    for m in ms:
        a, b = m["t0"] - 1.5, m["t1"] + 1.0
        plan.append([round(a + (b - a) * i / 5, 2) for i in range(6)])
    ov = overhead_frames(video, [t - offset for ts in plan for t in ts])
    cap = cv2.VideoCapture(str(run / "overlay.mp4"))
    out_dir = run / "report"
    out_dir.mkdir(exist_ok=True)
    saved = []
    for n, (m, ts) in enumerate(zip(ms, plan), 1):
        top, bottom = [], []
        for t in ts:
            o = ov.get(round(t - offset, 2)) if (t - offset) >= 0 else None
            cam = camera_frame(cap, cmd, t)
            h_o = o.shape[0] if o is not None else 270
            top.append(label(o, f"overhead {t - offset:.1f}s") if o is not None
                       else label(np.zeros((h_o, 480, 3), np.uint8), "no overhead here"))
            c = cam if cam is not None else np.zeros((270, 480, 3), np.uint8)
            bottom.append(label(c, f"car camera, run {t:.1f}s"))
        h = max(i.shape[0] for i in top)
        top = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 0, cv2.BORDER_CONSTANT) for i in top]
        hb = max(i.shape[0] for i in bottom)
        bottom = [cv2.copyMakeBorder(i, 0, hb - i.shape[0], 0, 0, cv2.BORDER_CONSTANT) for i in bottom]
        sheet = np.vstack([np.hstack(top[:3]), np.hstack(top[3:]), np.hstack(bottom[:3]), np.hstack(bottom[3:])])
        p = out_dir / f"moment_{n:02d}_run{m['t0']:.0f}s.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        saved.append(p)
    cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", type=Path, help="outputs\\run_* folder (default: the newest)")
    ap.add_argument("--overhead", type=Path, help="phone video from above, of the same run")
    ap.add_argument("--offset", type=float, help="run time (s) at the start of the overhead video")
    a = ap.parse_args()
    run = (a.run if a.run else newest_run()).resolve()
    cmd = read_rows(run / "commands.csv")
    det = read_rows(run / "demo30_detection.csv")

    say(f"\n=== Run {run.name} ===")
    if not cmd:
        say("This run has no commands: no video came from the car (laptop not on the car's Wi-Fi?). Nothing to report.")
        return
    dur = float(cmd[-1]["time"])
    say(f"Driving time: {dur:.0f} s, {len(cmd)} camera frames ({len(cmd) / max(dur, 1e-6):.1f} per second arrived).")

    summ = run / "timing_summary.json"
    if summ.exists() and summ.stat().st_size:
        s = json.loads(summ.read_text())
        step = s.get("step_ms", {}).get("p50")
        proc = s.get("fps_proc_last")
        if step:
            say(f"This computer needed {step:.0f} ms per frame and steered on {proc:.0f} frames a second "
                f"(The Golden Demo on the Mac: {MAC_STEP_MS} ms, about 25 a second).")
            if step > 2 * MAC_STEP_MS:
                say(f"  -> SLOW: {step / MAC_STEP_MS:.1f}x slower than the Mac. Every turn starts later than the "
                    "settings expect, worst in the tightest turn. Close other programs, plug in the charger, "
                    "or drive from the Mac.")

    if not det:
        say("No demo30_detection.csv: this run was not made by tools/pink30/drive.py, so no lane details.")
        return
    n = len(det)
    cnt = {k: sum(r["state"] == k for r in det) for k in ("TRACKING", "HOLD", "LOST")}
    say(f"Lane: tracked {100 * cnt['TRACKING'] / n:.0f} % of the time, driving blind on the last decision "
        f"(HOLD) {100 * cnt['HOLD'] / n:.0f} %, lost {100 * cnt['LOST'] / n:.0f} %.")

    ms = moments(det)
    if not ms:
        say("No trouble moments: the camera saw the board the whole time and never lost the line.")
    else:
        say(f"\nTrouble moments ({len(ms)}): the camera saw mostly floor (the car at or past the board's edge) "
            "or lost the line:")
        for i, m in enumerate(ms, 1):
            extra = []
            if m["lost"]:
                extra.append(f"line LOST {m['lost']} frames")
            if m["slow"]:
                extra.append("slowed down")
            if m["wheel_before"] is not None and m["side"] == "RIGHT" and m["wheel_before"] < 40:
                extra.append("was steering LEFT just before: the right turn started late")
            if m["wheel_before"] is not None and m["side"] == "LEFT" and m["wheel_before"] > 60:
                extra.append("was steering RIGHT just before: the left turn started late")
            say(f"  {i}. run {m['t0']:5.1f}-{m['t1']:5.1f} s, turning {m['side']}, board seen as little as "
                f"{100 * m['board_min']:.0f} %" + (" - " + "; ".join(extra) if extra else ""))
        lap = lap_estimate(ms)
        if lap:
            say(f"\nThey repeat about every {lap:.1f} s: most likely the SAME turn fails on every lap, and "
                f"{lap:.1f} s is about one lap.")
            # Not a lap count: a lap with an exit does not count, and the car's camera alone cannot tell
            # how many laps stayed in the lane (2026-12-22: the user saw "5 laps" with exits on every lap).
            say(f"Pace if it had stayed in the lane: {60 / lap:.1f} laps a minute. This is NOT the number of laps "
                f"done: the car left the lane or lost the line {len(ms)} times, and a lap with an exit does not count.")
            say("Fix that one turn first; it is where the time and the exits go.")

    if a.overhead:
        if not a.overhead.exists():
            say(f"\nOverhead video not found: {a.overhead}")
            return
        off = a.offset if a.offset is not None else overhead_offset(run, a.overhead, cmd)
        if off is None:
            say("\nCould not read the overhead video's start time. Give it with --offset <run seconds>.")
            return
        say(f"\nOverhead video starts at run time {off:.1f} s"
            + ("" if a.offset is not None else " (from the file's creation time; --offset to correct it)") + ".")
        if ms:
            say("Saving pictures (overhead on top, car camera below) ...")
            for p in pictures(run, a.overhead, off, ms, cmd):
                say(f"  {p}")
    say("")


if __name__ == "__main__":
    main()
