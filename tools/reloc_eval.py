r"""Relocalization, scored against a reference (2027-01-02). The rules are compared on the SAME landmark matches.

    .venv\Scripts\python tools\reloc_eval.py outputs\odometry\home_replay\run_X [...] --ref outputs\odometry\home_eval

Input: home_reloc_log.json written by mobilcar.home during a replay (tools/home_replay.py): for every
relocalization check, every landmark of the learned lap that matched the frame (>= 35 RANSAC inliers): its place
on the lap, its pose and the heading it implies. The matching is the same for every rule, so the rules are
compared on identical evidence; only the decision differs:
- "3 agree" (the rule in use): 3 best matches within 2 s that move forward (<= 60 cm a step) with the same heading;
- "dead reckoning + 3 agree": the same, but only landmarks near where the car should be: the last trusted place on
  the lap + the raw travel since then, within 15 cm + 25 % of that travel (the raw odometry's drift bound used by
  the home detection);
- "dead reckoning + 2 agree": the same window, 2 matches that agree.

Reference (to score, never used by the car): the whole-run replay of tools/home_eval.py, its position along the
lap (raw travel + the map's offset as a running median over +-2.5 s). A relocalization is CORRECT if the landmark's
place is within 20 cm of the reference's place along the lap, WRONG otherwise. Same camera, not an outside
measurement. Episodes shorter than 1 s are left out (the map recovers by itself).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tools.home_eval import along, ref_progress  # noqa: E402

OK_M = 0.20
RULES = {"3 agree": (False, 3), "dead reckoning + 3 agree": (True, 3), "dead reckoning + 2 agree": (True, 2)}


def _cyc(a, L):
    return (a + L / 2) % L - L / 2


def decide(ep, gate: bool, need: int, span=0.60, head_deg=35.0, within=2.0):
    """(t, landmark x, y) of the first relocalization under the rule, or None."""
    L, hist = ep["L"], []
    for t, d, seen in ep["checks"]:
        cand = [m for m in seen if m[0] is not None]
        if gate:
            if ep["s0"] is None:
                return None
            pred = (ep["s0"] + (d - ep["d0"])) % L
            w = 0.15 + 0.25 * max(0.0, d - ep["d0"])
            cand = [m for m in cand if abs(_cyc(m[0] - pred, L)) <= w]
        if not cand:
            continue
        s, x, y, h, inl = max(cand, key=lambda m: m[4])
        hist.append((t, s, h, x, y))
        hh = [q for q in hist if t - q[0] <= within][-need:]
        if len(hh) < need:
            continue
        steps = [_cyc(hh[i + 1][1] - hh[i][1], L) for i in range(len(hh) - 1)]
        heads = [abs(np.degrees(np.arctan2(np.sin(hh[i + 1][2] - hh[i][2]), np.cos(hh[i + 1][2] - hh[i][2]))))
                 for i in range(len(hh) - 1)]
        if all(-0.05 <= q <= span for q in steps) and all(q <= head_deg for q in heads):
            return t, x, y
    return None


def score_run(folder: Path, ref_folder: Path) -> list[dict]:
    import pickle
    log = json.loads((folder / "home_reloc_log.json").read_text())
    eps = {int(r["n"]): r for r in csv.DictReader((folder / "home_reloc.csv").open())}
    ref = pickle.loads((ref_folder / folder.name / "reference2.pkl").read_bytes())
    s_ref, L_ref, _ = ref_progress(ref)
    t_ref = ref["log"][:, 0]
    out = []
    for ep in log:
        row = eps.get(int(ep["n"]), {})
        t_end = float(row["t_end"]) if row.get("t_end") else (ep["checks"][-1][0] if ep["checks"] else ep["t_start"])
        if t_end - ep["t_start"] < 1.0:
            continue
        r = {"run": folder.name, "n": ep["n"], "t_start": round(ep["t_start"], 2),
             "duration_s": round(t_end - ep["t_start"], 2), "checks": len(ep["checks"]),
             "recovered_by_map": row.get("recovered_by_map") == "True"}
        for name, (gate, need) in RULES.items():
            got = decide(ep, gate, need)
            if got is None:
                r[name] = "none"
                continue
            t, x, y = got
            s_lm, _ = along(ref["lap"], np.array([[x, y]]))
            i = min(int(np.searchsorted(t_ref, t)), len(s_ref) - 1)
            err = abs(_cyc(float(s_lm[0]) - s_ref[i], L_ref))
            r[name] = "correct" if err <= OK_M else "wrong"
            r[name + " err_cm"] = round(err * 100, 1)
            r[name + " after_s"] = round(t - ep["t_start"], 2)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="home_replay output folders (with home_reloc_log.json)")
    ap.add_argument("--ref", type=Path, default=ROOT / "outputs" / "odometry" / "home_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "odometry" / "reloc_eval.csv")
    a = ap.parse_args()
    rows = []
    for f in a.runs:
        rows += score_run(f, a.ref)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["none"])
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"episodes of 1 s or more: {n}")
    for name in RULES:
        c = sum(1 for r in rows if r.get(name) == "correct")
        wr = sum(1 for r in rows if r.get(name) == "wrong")
        print(f"  {name:26s} correct {c:3d} ({100 * c / max(1, n):4.1f} %)   wrong {wr:3d}   none {n - c - wr:3d}")


if __name__ == "__main__":
    main()
