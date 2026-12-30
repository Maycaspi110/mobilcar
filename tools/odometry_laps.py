r"""Visual odometry check without any outside camera: when the car's own camera sees the same picture again (room +
board, whole-image SIFT match with many inliers), the car is back at the same place with the same heading, so it
really turned 360 deg x k (plus the small heading difference the match measures). The odometry's turn over that
stretch is compared with it. Also the travelled distance per return (the lap length of the lane it drives).

usage: tools/odometry_laps.py RUN_DIR ODO_A.csv [ODO_B.csv ...] [--min-inliers 80]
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
sys.path[:0] = [str(ROOT / "src")]
from mobilcar.board_topview import commands_path  # noqa: E402
from mobilcar.odometry_vo import FisheyeCamera  # noqa: E402


def frames_by_index(run: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    out, i = {}, 0
    last = max(wanted)
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = f
        i += 1
    return out


def returns(run: Path, odo: dict, min_inliers: int, cam: FisheyeCamera) -> list[dict]:
    """(frame_a, frame_b, residual turn) for every return of the camera to an earlier view of the first lap."""
    sift = cv2.SIFT_create(800)
    bf = cv2.BFMatcher()
    t, fr, dist = odo["t"], odo["frame"].astype(int), odo["dist"]
    moving = dist - dist[0]
    refs = [int(np.searchsorted(moving, d)) for d in (0.3, 0.8, 1.3, 1.8)]
    refs = [k for k in refs if k < len(t)]
    # candidates: every 2nd odometry frame from 1.6 m after a reference on
    cand = [k for k in range(0, len(t), 2) if moving[k] > moving[refs[0]] + 1.6] if refs else []
    pics = frames_by_index(run, {int(fr[k]) for k in refs + cand})
    feats = {}

    def feat(k):
        if k not in feats:
            g = cv2.cvtColor(pics[int(fr[k])], cv2.COLOR_BGR2GRAY)
            kp, d = sift.detectAndCompute(g, None)
            feats[k] = (np.float32([p.pt for p in kp]), d) if d is not None and len(kp) >= 60 else None
        return feats[k]

    out = []
    for r in refs:
        fa = feat(r)
        if fa is None:
            continue
        scores = []
        for k in cand:
            if moving[k] < moving[r] + 1.6:
                continue
            fb = feat(k)
            if fb is None:
                scores.append((k, 0, None))
                continue
            pairs = [a for a, b in bf.knnMatch(fb[1], fa[1], k=2) if a.distance < 0.7 * b.distance]
            if len(pairs) < 12:
                scores.append((k, 0, None))
                continue
            src = fb[0][[m.queryIdx for m in pairs]]
            dst = fa[0][[m.trainIdx for m in pairs]]
            _, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            n = int(inl.sum()) if inl is not None else 0
            res = None
            if n >= min_inliers:
                keep = inl.ravel().astype(bool)
                w = pics[int(fr[k])].shape[1]
                b1, b2 = cam.level_rays(dst[keep], w), cam.level_rays(src[keep], w)
                # heading of the new frame relative to the reference (+ = turned left of it)
                res = float(np.median(np.arctan2(b2[:, 0], b2[:, 2]) - np.arctan2(b1[:, 0], b1[:, 2])))
            scores.append((k, n, res))
        # one return per lap: the best-matching frame in each run of frames above the threshold
        run_ = []
        for k, n, res in scores + [(None, 0, None)]:
            if n >= min_inliers:
                run_.append((k, n, res))
            elif run_:
                k_best, n_best, res_best = max(run_, key=lambda q: q[1])
                out.append({"ref_frame": int(fr[r]), "return_frame": int(fr[k_best]), "ref_i": r, "ret_i": k_best,
                            "inliers": n_best, "residual_deg": round(math.degrees(res_best), 2)})
                run_ = []
    return out


def load(path):
    o = np.genfromtxt(path, delimiter=",", names=True)
    return {"t": o["t"], "frame": o["frame"], "yaw": np.unwrap(o["yaw_rad"]), "dist": o["dist_m"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("odo", nargs="+")
    ap.add_argument("--min-inliers", type=int, default=80)
    ap.add_argument("--out", default="outputs/odometry/eval")
    a = ap.parse_args()
    run = Path(a.run)
    odos = {Path(p).stem.split("_")[-1]: load(p) for p in a.odo}
    first = next(iter(odos.values()))
    cam = FisheyeCamera(0.032, 0.035)
    ret = returns(run, first, a.min_inliers, cam)
    rep = {"run": run.name, "returns": len(ret), "variants": {}}
    for name, o in odos.items():
        errs, laps = [], []
        idx = {int(f): i for i, f in enumerate(o["frame"])}
        for r in ret:
            i, j = idx.get(r["ref_frame"]), idx.get(r["return_frame"])
            if i is None or j is None:
                continue
            d_odo = math.degrees(o["yaw"][j] - o["yaw"][i])
            k = round((d_odo - r["residual_deg"]) / 360)
            if k == 0:
                k = 1 if d_odo >= 0 else -1
            true = 360 * k + r["residual_deg"]
            errs.append(d_odo - true)
            laps.append((o["dist"][j] - o["dist"][i]) / abs(k))
        rep["variants"][name] = {
            "n": len(errs),
            "heading_error_per_lap_deg": {"median": round(float(np.median(errs)), 1) if errs else None,
                                          "mean": round(float(np.mean(errs)), 1) if errs else None,
                                          "max_abs": round(float(np.max(np.abs(errs))), 1) if errs else None},
            "lap_distance_m": {"median": round(float(np.median(laps)), 3) if laps else None,
                               "spread_pct": round(float((np.max(laps) - np.min(laps)) / np.median(laps) * 100), 1)
                               if laps else None}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"laps_{run.name}.json").write_text(json.dumps({**rep, "list": ret}, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
