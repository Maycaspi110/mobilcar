"""Web app (S11): phone UI for driving, racing and recording, over one `DriveSession`.

    python -m app.web.server [--source sim|video|real] [--track video] [--video data/raw/sample_fpv.mp4]
        [--real-config app/real/config/real_car.yaml]
        [--controller pd|pp] [--config app/control/config/tuned_real_comp.yaml] [--host 0.0.0.0] [--port 8000] [--no-client-watchdog]
        [--race-client-watchdog]

The page works on a phone (touch pads) and on a laptop (cockpit layout, keyboard driving:
W/A/S/D or arrows, Space/Esc = KILL). A page that goes silent for 1 s kills manual driving;
during an autonomous race it only shows "phone link lost" (`--race-client-watchdog` kills).

Open http://<laptop-ip>:8000 on the phone (USB tethering: the laptop's address on the
tethering interface; allow the port in the Windows firewall for it), or http://localhost:8000.

Endpoints
- `GET /`                 single touch page (static/index.html)
- `GET /video.mjpg`       live overlay, MJPEG
- `WS  /ws`               client -> server: {"type": "joy", "wheel", "speed"}, {"type": "ping"},
                          any message may carry "cap" (0..100 %: the speed cap, also applied in a race),
                          {"type": "cmd", "cmd": "kill|arm|manual|idle|race|record|stop_record"},
                          {"type": "view", "view": "lines|clean"} (the live video: overlay or camera only);
                          server -> client: status JSON at 10 Hz
- `POST /api/<cmd>`       same commands over HTTP (kill, arm, manual, idle, race, record, stop_record)
- `GET /api/status`, `GET /api/bundles`, `GET /api/bundle/<id>` (zip download)
- `GET /api/latest_run`    the newest run folder in the output folder (outputs/ or `--races-dir`): its id and
                           files (original.mp4, overlay.mp4, commands.csv, timing.csv, detection csv, ...)
- `GET /api/latest_run/<file>`  download one of those files (only names from that listing)

Laptop-local kill: in the server's console, press k, space or Enter (the phone -> laptop
link can fail; the client watchdog also kills when the phone goes silent while driving
manually). Malformed WebSocket messages are ignored; they never close the link.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse

from app.car_interface import VideoFileCar
from app.pipeline import Pipeline
from app.web.session import DriveSession, SessionConfig

STATIC = Path(__file__).parent / "static"
RUN_FILE_SUFFIXES = (".mp4", ".csv", ".json", ".txt", ".log", ".png")   # what a run folder may offer for download
RUN_FILE_FIRST = ("original.mp4", "overlay.mp4", "commands.csv", "telemetry.csv", "timing.csv")
REVERSE_MAX = 30       # CH2 units below 0x80 at full reverse (forward goes to +38): kept gentle on purpose
COMMANDS = ("kill", "arm", "manual", "idle", "race", "record", "stop_record")


def run_command(s: DriveSession, cmd: str, source: str = "web") -> dict:
    if cmd == "kill":
        return {"ok": True, "kill_ms": round(s.kill(source), 2)}
    if cmd == "arm":
        s.arm()
    elif cmd == "manual":
        return {"ok": s.manual()}
    elif cmd == "idle":
        s.idle()
    elif cmd == "race":
        return {"ok": s.start_race()}
    elif cmd == "record":
        return {"ok": True, "name": s.start_recording()}
    elif cmd == "stop_record":
        s.stop_recording()
    else:
        raise KeyError(cmd)
    return {"ok": True}


def parse_message(text: str | None) -> dict | None:
    """One WebSocket text message as a dict, or None when it is not a JSON object."""
    if not text:
        return None
    try:
        msg = json.loads(text)
    except ValueError:
        return None
    return msg if isinstance(msg, dict) else None


def latest_run(root: Path) -> dict | None:
    """The newest run folder directly under `root` (main project `run_*` or web app `web_*`) that has
    at least one downloadable file, as {"id", "files": [{"name", "size"}]}; None when there is none.
    "Newest" = the most recent file change inside the folder, so a run still being written counts."""
    best: tuple[float, Path, list[Path]] | None = None
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    except OSError:
        return None
    for d in dirs:
        files = [p for p in d.iterdir()
                 if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in RUN_FILE_SUFFIXES]
        if not files:
            continue
        mtime = max(p.stat().st_mtime for p in files)
        if best is None or mtime > best[0]:
            best = (mtime, d, files)
    if best is None:
        return None
    _, d, files = best
    files.sort(key=lambda p: (RUN_FILE_FIRST.index(p.name) if p.name in RUN_FILE_FIRST else len(RUN_FILE_FIRST), p.name))
    return {"id": d.name, "files": [{"name": p.name, "size": p.stat().st_size} for p in files]}


def create_app(session: DriveSession) -> FastAPI:
    app = FastAPI(title="Amazing Race")
    app.state.session = session

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return session.snapshot()

    @app.post("/api/{cmd}")
    def command(cmd: str):
        if cmd not in COMMANDS:
            raise HTTPException(404, f"unknown command {cmd}")
        return run_command(session, cmd)

    @app.get("/api/bundles")
    def bundles():
        return session.bundles()

    @app.get("/api/bundle/{name}")
    def bundle(name: str):
        try:
            z = session.bundle_zip(name)
        except FileNotFoundError:
            raise HTTPException(404, "no such bundle") from None
        return FileResponse(z, media_type="application/zip", filename=z.name)

    @app.get("/api/latest_run")
    def latest():
        return latest_run(session.cfg.races_dir) or {"id": None, "files": []}

    @app.get("/api/latest_run/{filename}")
    def latest_file(filename: str):
        run = latest_run(session.cfg.races_dir)
        # only a name from the listing is served: no path ("..", "/") can get through
        if run is None or filename not in {f["name"] for f in run["files"]}:
            raise HTTPException(404, "no such file in the latest run")
        return FileResponse(session.cfg.races_dir / run["id"] / filename, filename=f"{run['id']}_{filename}")

    @app.get("/video.mjpg")
    async def video():
        async def frames():
            seq = 0
            while True:
                seq, jpg = await asyncio.to_thread(session.wait_jpeg, seq, 1.0)
                if session._stop.is_set():
                    return
                if jpg is not None:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        session.heartbeat()

        async def push():
            try:
                while True:
                    await sock.send_text(json.dumps(session.snapshot(), default=float))
                    await asyncio.sleep(0.1)
            except Exception:  # noqa: BLE001  socket gone: the receive loop ends the handler
                return

        pusher = asyncio.create_task(push())
        try:
            while True:
                raw = await sock.receive()
                if raw.get("type") == "websocket.disconnect":
                    break
                msg = parse_message(raw.get("text"))
                if msg is None:
                    continue                      # malformed message: ignore it, keep the link
                kind = msg.get("type")
                if kind == "joy":
                    try:
                        session.joystick(float(msg.get("wheel", 50)), float(msg.get("speed", 0)))
                    except (TypeError, ValueError):
                        continue
                elif kind == "view":
                    session.heartbeat()
                    session.set_view(str(msg.get("view", "")))
                elif kind == "cmd" and msg.get("cmd") in COMMANDS:
                    session.heartbeat()
                    # off the event loop: a command can block (car lock, recorder queue) and a
                    # blocked loop would also stall the HTTP /api/kill fallback and the push
                    res = await asyncio.to_thread(run_command, session, msg["cmd"])
                    await sock.send_text(json.dumps({"reply": msg["cmd"], **res}))
                else:
                    session.heartbeat()
                if "cap" in msg:                  # the page's speed cap also caps the race (S13r)
                    try:
                        session.set_race_cap(float(msg["cap"]))
                    except (TypeError, ValueError):
                        pass
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            pusher.cancel()

    return app


def local_kill_thread(session: DriveSession) -> threading.Thread:
    """Console kill on the laptop: k / space / Enter kills, a arms again."""
    def loop():
        try:
            import msvcrt  # Windows: single key, no Enter needed
            while not session._stop.is_set():
                if msvcrt.kbhit():
                    ch = msvcrt.getwch().lower()
                    if ch == "\x03":                  # Ctrl+C: getwch swallows it, so pass it on to stop the server
                        print("[Ctrl+C] stopping", flush=True)
                        session.kill("Ctrl+C")
                        import _thread
                        _thread.interrupt_main()
                        return
                    if ch in ("k", " ", "\r"):
                        print(f"[local kill] {session.kill('laptop key'):.1f} ms", flush=True)
                    elif ch == "a":
                        session.arm()
                        print("[armed]", flush=True)
                session._stop.wait(0.02)
        except ImportError:
            for line in sys.stdin:
                if line.strip().lower() == "a":
                    session.arm()
                else:
                    print(f"[local kill] {session.kill('laptop key'):.1f} ms", flush=True)

    th = threading.Thread(target=loop, name="local-kill", daemon=True)
    th.start()
    return th


def controller_cfgs(config: Path | None, controller: str) -> dict:
    """Pipeline kwargs from a tuned controller file (same loading as eval_sim / benchmark); {} = defaults.
    S13r: the web app ignored the tuned configs, so a real race ran the code-default gains."""
    if not config:
        return {}
    from app.control.pd_image import PDImageConfig
    from app.control.pure_pursuit import PurePursuitConfig
    from app.control.selector import SelectorConfig
    from app.vision.bev import SanityConfig
    from app.vision.edge_track import EdgeTrackConfig
    from app.vision.lane_detector import DetectorConfig
    out = {"edge_cfg": EdgeTrackConfig.from_yaml(config),
           "pd_cfg": PDImageConfig.from_yaml(config), "pp_cfg": PurePursuitConfig.from_yaml(config),
           "sel_cfg": SelectorConfig.from_yaml(config, controller), "sanity_cfg": SanityConfig.from_yaml(config)}
    det_over = DetectorConfig.overrides(config)     # S14v: optional `detector:` section; absent = real.yaml
    if det_over:
        out["det_cfg"] = replace(DetectorConfig.from_yaml(), **det_over)
    return out


def build_session(source: str, *, track: str = "video", video: Path | None = None, controller: str = "pd",
                  seed: int = 0, cfg: SessionConfig | None = None, real_config: Path | None = None,
                  config: Path | None = None) -> DriveSession:
    """`config`: a tuned controller file (e.g. app/control/config/tuned_real_comp.yaml); None = code defaults."""
    pipe = Pipeline(controller=controller, **controller_cfgs(config, controller))
    if source == "sim":
        from app.sim import track_gen
        from app.sim.noise_model import NoiseModel
        from app.sim.sim_car import SimCar
        from app.sim.vehicle import CarParams

        car_p = replace(CarParams.from_yaml(), latency_s=0.1)
        trk = track_gen.get_track(track, lane_w=car_p.lane_w_m)
        rng = np.random.default_rng(seed)

        def make_car():
            return SimCar(trk, car_p, rng=rng, noise_model=NoiseModel.load(), fps=25.0, proc_s="measured",
                          duration_s=24 * 3600.0, texture_seed=seed)
        car = make_car()
        s = DriveSession(car, pipe, cfg, make_car=make_car, truth=lambda: _sim_truth(s.car),
                         lap_count=lambda: s.car.ref.laps)
        return s
    if source == "video":
        path = video or Path("data/raw/sample_fpv.mp4")
        return DriveSession(VideoFileCar(path), pipe, cfg, make_car=lambda: VideoFileCar(path))
    if source == "real":
        from app.real.config import RealCarConfig
        from app.real.real_car import RealCar

        rcfg = RealCarConfig.from_yaml(real_config) if real_config else RealCarConfig.from_yaml()
        if cfg is not None and cfg.allow_reverse and not rcfg.mapping.reverse_max:
            rcfg = replace(rcfg, mapping=replace(rcfg.mapping, reverse_max=REVERSE_MAX))   # reverse is opt-in
        car = RealCar(rcfg)
        cfg = replace(cfg or SessionConfig(), realtime=False)   # frames arrive in real time: never pace them
        return DriveSession(car, pipe, cfg, truth=car.stats)
    raise ValueError(source)


def _sim_truth(car) -> dict:
    t = car.truth()
    return {"sim_cte_cm": round(100 * t["sim_cte_m"], 1), "sim_v_mps": round(t["sim_v_mps"], 2),
            "sim_exits": t["sim_exits"], "sim_laps": t["sim_laps"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("sim", "video", "real"), default="sim",
                    help="real = the car over its WiFi (laptop already joined the car AP)")
    ap.add_argument("--real-config", type=Path, help="real_car.yaml override (default app/real/config)")
    ap.add_argument("--track", default="video")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--controller", choices=("pd", "pp"), default="pd")
    ap.add_argument("--config", type=Path, help="tuned controller file, e.g. app/control/config/tuned_real_comp.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--races-dir", type=Path, default=Path("races"),
                    help="folder for recordings and for the download list (run_web.py in the project root uses outputs/)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-client-watchdog", action="store_true",
                    help="do not kill when the phone goes silent (laptop-only use)")
    ap.add_argument("--allow-reverse", action="store_true",
                    help="real car only: S / Down key drives backwards in manual mode (off by default; the reverse "
                         "byte is untested on the car)")
    ap.add_argument("--no-race", action="store_true",
                    help="turn the page's autonomous race off. Always off with --source real: its controller "
                         "is not The Golden Demo (run 2026-12-21 15:55 drove the car at speed 27 off the "
                         "board); the real car's autonomous run is go.py race")
    ap.add_argument("--race-client-watchdog", action="store_true",
                    help="a silent phone also kills a running race (default: manual driving only)")
    a = ap.parse_args()
    if a.allow_reverse and a.source != "real":
        ap.error("--allow-reverse only works with --source real (the simulator car cannot drive backwards)")
    cfg = SessionConfig(require_client=not a.no_client_watchdog, race_client_kill=a.race_client_watchdog,
                        races_dir=a.races_dir, allow_reverse=a.allow_reverse, race_enabled=not a.no_race and a.source != "real")
    session = build_session(a.source, track=a.track, video=a.video, controller=a.controller, seed=a.seed,
                            cfg=cfg, real_config=a.real_config, config=a.config).start()
    local_kill_thread(session)
    print(f"web app on http://{a.host}:{a.port}  (console: k/space/Enter = kill, a = arm)", flush=True)
    import uvicorn
    try:
        uvicorn.run(create_app(session), host=a.host, port=a.port, log_level="warning")
    finally:
        session.close()


if __name__ == "__main__":
    main()
