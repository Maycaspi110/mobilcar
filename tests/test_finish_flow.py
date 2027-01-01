"""02-01: Finish Drive in the app: the stages, the report served from the run folder, errors with Retry."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from fastapi.testclient import TestClient  # noqa: E402

from mobilcar.city import CityState  # noqa: E402
from tools.city_app import CityApp  # noqa: E402


@pytest.fixture
def app(tmp_path):
    a = CityApp(CityState())
    a.outputs = tmp_path
    return a


def test_finish_once_then_stages_in_order(app, tmp_path):
    pressed = []
    app.on_finish = lambda: pressed.append(1)
    c = TestClient(app.app)
    assert c.get("/finish/status").json()["stage"] == "idle"
    assert c.post("/finish").json()["ok"]
    assert c.post("/finish").json()["ok"]                       # a second press does not stop twice
    assert pressed == [1]
    assert c.get("/finish/status").json()["stage"] == "stopping"
    app.run_folder = tmp_path
    for s in ("saving", "odometry", "report", "ready"):
        app.set_stage(s)
    st = c.get("/finish/status").json()
    assert st["stage"] == "ready" and list(st["times"]) == ["stopping", "saving", "odometry", "report", "ready"]
    assert st["folder"] == str(tmp_path)


def test_report_and_files_are_served_only_from_the_run_folder(app, tmp_path):
    run = tmp_path / "run_20270102_100000"
    run.mkdir()
    (run / "report.html").write_text("<html>report</html>", encoding="utf-8")
    (run / "commands.csv").write_text("time,frame\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    app.run_folder = run
    c = TestClient(app.app)
    r = c.get("/report/report.html")
    assert r.status_code == 200 and "report" in r.text and app.report_seen.is_set()
    assert "attachment" in c.get("/report/commands.csv").headers["content-disposition"]
    assert c.get("/report/..%2Fsecret.txt").status_code == 404
    assert c.get("/report/.hidden").status_code == 404
    assert c.get("/last/report.html").status_code == 200        # the newest report under outputs/
    assert c.get("/report/alive").json()["ok"]
    assert c.post("/report/close").json()["ok"] and app.closed.is_set()


def test_error_keeps_the_failed_step_and_retry_runs_again(app):
    runs = []
    app.on_finish = lambda: None
    c = TestClient(app.app)
    assert not c.post("/finish/retry").json()["ok"]              # nothing failed: no retry
    c.post("/finish")
    app.set_stage("saving")
    app.set_stage("report")
    app.set_stage("error", "The report could not be made (test).")
    st = c.get("/finish/status").json()
    assert st["stage"] == "error" and st["failed"] == "report" and "test" in st["error"]
    app.on_retry = lambda: runs.append(1)
    assert c.post("/finish/retry").json()["ok"]
    import time
    for _ in range(50):
        if runs:
            break
        time.sleep(0.02)
    assert runs == [1]


def test_make_report_failure_is_an_error_not_a_hang(app, tmp_path):
    from tools.pink30.drive import _make_report
    missing = tmp_path / "no_such_run"
    _make_report(app, missing)
    assert app.finish_state["stage"] == "error"
    assert app.finish_state["failed"] == "report"


def test_make_report_on_a_tiny_run(app, tmp_path):
    from tools.pink30.drive import _make_report
    run = tmp_path / "run_20270102_101010"
    run.mkdir()
    (run / "commands.csv").write_text("time,frame,wheel,speed,processed\n0.0,0,50,0,1\n0.04,1,50,10,1\n",
                                      encoding="utf-8")
    _make_report(app, run)
    assert app.finish_state["stage"] == "ready"
    html = (run / "report.html").read_text(encoding="utf-8")
    for b in ("Save as PDF", "Download HTML", "Export CSV", "Print Report", "Close Report", "View Last Report"):
        assert b in html
    assert "http://" not in html.split("<script>")[0] and "https://" not in html   # nothing from the internet
