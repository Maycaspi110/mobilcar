"""31-12: the run report (tools/run_report_html.py): one HTML page from the run's own files, errors only with a
reference, a missing file says so."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tools import run_report_html as rr  # noqa: E402


def _write(p: Path, head: str, rows: list) -> None:
    p.write_text(head + "\n" + "\n".join(",".join(str(v) for v in r) for r in rows) + "\n")


def test_a_report_from_a_small_run(tmp_path):
    n = 100
    _write(tmp_path / "commands.csv", "time,frame,wheel,speed,processed",
           [(i * 0.04, i, 50, 20, i % 2) for i in range(n)])
    (tmp_path / "timing_summary.json").write_text('{"processed_frames": 50, "skipped_frames": 50}')
    # a circle of radius 30 cm at 15 cm/s, raw and corrected 1 cm apart
    odo = []
    for i in range(n):
        t = i * 0.04
        a = 0.15 * t / 0.30
        x, y = 0.30 * math.sin(a), 0.30 * (1 - math.cos(a))
        odo.append((t, x, y, a, 0.15 * t, x + 0.01, y, i // 50))
    _write(tmp_path / "odometry_raw.csv", "t,raw_x_m,raw_y_m,raw_yaw_rad,raw_dist_m,map_x_m,map_y_m,landmark_fixes", odo)
    _write(tmp_path / "odometry_laps.csv", "lap,time_s,length_cm,turn_deg,true_deg,err_deg,err_pct,closure_cm,note",
           [(1, 12.0, 240, 355.0, 360.0, -5.0, -1.39, 20, ""), (2, 12.5, 250, 300.0, 360.0, -60.0, -16.7, 90, "moved by hand")])
    _write(tmp_path / "drive_metrics.csv",
           "time,lane_dev_cm,obstacle_cm,obstacle_est,drive_state,avoider_state,reason,no_bypass_reason,wheel,speed",
           [(i * 0.08, (1.0 if i % 3 else ""), (20 - i * 0.1 if i > 30 else ""), 0,
             "STOPPING" if 40 <= i < 45 else ("WAITING" if 45 <= i < 50 else "LANE FOLLOWING"),
             "", "object ahead" if 40 <= i < 50 else "", "no room inside the road" if 45 <= i < 50 else "", 50, 20)
            for i in range(50)])
    out = rr.make(tmp_path)
    page = out.read_text(encoding="utf-8")
    r = rr.collect(tmp_path)
    assert out.name == "report.html" and page.startswith("<!DOCTYPE html>")
    assert abs(r["speed_stats"]["median"] - 15.0) < 0.5
    assert r["lap_err"]["n"] == 1 and r["lap_err"]["max_abs"] == 5.0      # the lap moved by hand is not averaged
    assert r["n_obstacle_stops"] == 1 and r["n_refusals"] == 1
    assert abs(r["gap_end_cm"] - 1.0) < 0.01
    assert "50 of 100 (50 %)" in page and "not an error" in page and "no room inside the road" in page
    for k in ("speed", "dist", "yaw", "gap", "path", "dev", "obs", "laps"):
        assert f'"{k}"' in page


def test_missing_files_say_so(tmp_path):
    _write(tmp_path / "commands.csv", "time,frame,wheel,speed,processed", [(0, 0, 50, 0, 1), (0.04, 1, 50, 0, 1)])
    page = rr.make(tmp_path).read_text(encoding="utf-8")
    assert "drive_metrics.csv missing" in page and "no lap verified" in page
