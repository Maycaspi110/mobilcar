# Phone web app

A simple web page for a smartphone or a laptop browser: live video with the overlay, manual driving, an emergency stop, and downloads of the run files. Code: [simulator/app/web/](../simulator/app/web/) (FastAPI, one HTML page). It is a separate program from the autonomous driver; it does not change the driving logic in `src/mobilcar`, `vendor/asg4` or `tools/pink30`.

## Run it

With the real car, the short way is `.venv\Scripts\python go.py`: it joins the car's Wi-Fi, opens the page in Chrome, and turns on the Windows Mobile hotspot ([tools/hotspot.ps1](../tools/hotspot.ps1)). The car's Wi-Fi did not let a phone reach the laptop, so the phone joins the laptop's hotspot (name and password are shown in the message window) and opens `http://192.168.137.1:8000`. The hotspot is turned off at the end.

From the project root, once:

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Then, every time (Windows):

```powershell
.venv\Scripts\python run_web.py
```

Mac / Linux: `.venv/bin/python run_web.py`.

Open <http://localhost:8000> on the laptop. For a phone, join the same Wi-Fi (or USB tethering), allow Python in the Windows firewall when asked, and open `http://<laptop-ip>:8000` (`ipconfig` shows the address).

By default the car is a **simulator** (no real car, nothing is sent over the network). Options (all passed to the server, `run_web.py --help` lists them):

| Option | Meaning |
|---|---|
| `--port 8080` | another port |
| `--no-client-watchdog` | laptop-only use: do not stop the car when the page goes silent |
| `--source video --video file.mp4` | a recorded video instead of the simulator |
| `--source real` | the real car over its Wi-Fi. `run_web.py` first checks that the laptop is on the car's network (`172.16.11.x`) and stops with a clear message if it is on another Wi-Fi (`--no-net-check` skips it). Only with the car on a block or the track and someone ready to press KILL |
| `--allow-reverse` | real car only: manual driving may reverse (see below). Off by default |
| `--races-dir DIR` | where recordings and the download list live (default `outputs/`) |

## What is on the page

| Control | What it does |
|---|---|
| **KILL** (big red button, or `Space` / `Esc`) | speed 0 at once, sent by WebSocket and by HTTP; stays killed until **ARM** (`E`). Also: `k`, space or Enter in the server's console |
| **Manual** (`M`) | manual driving. Hold `W`/`Up` for throttle, `A D` / `Left Right` to steer, `S`/`Down` brakes (with `--allow-reverse`: hold it to back up, gently). `1`-`0` set the speed cap, `Q` cruises. Touch pads on a phone |
| **Race 60s** (`R`) | the autonomous 60 s run (simulator or video source) |
| **Stop** (`X`) | back to idle |
| **Rec** (`C`) | record a bundle (`web_manual_*`) |
| **קווים / נקי** (top-left of the video, or `V`) | the live video: with lane lines and the HUD (default, also in manual) or the clean camera. Display only; recordings keep both. The race window of `go.py race` has the same `V` key |
| **Downloads** | the files of the newest run folder in `outputs/` and the zips of the web app's own bundles |

Safety: if the page goes silent for 1 s during manual driving, the car is killed. If the joystick is silent for 0.5 s, speed is 0 (dead man). No camera frame for 0.5 s sends speed 0.

## Reverse (optional, manual only)

`run_web.py --source real` (reverse is on by default with the real car; `--no-reverse` turns it off; calling `server.py` directly needs `--allow-reverse`): holding `S` / Down in manual mode drives backwards, up to 30 % of the reverse range, whatever the speed cap is; releasing stops the car. Details:

- It is off unless you pass the flag, and the simulator source refuses the flag. A race (autonomous driving) never reverses; the Golden Demo is untouched and stays forward-only, as the SRS says.
- Tested: the byte mapping and the session (unit tests). **Not tested on the real car.** The assumption is that throttle byte `CH2` below `0x80` (neutral) means reverse, as the packet code in `simulator/app/real/protocol.py` says; the first reverse step and the dead zone may differ from forward. The first try: car on a block, wheels in the air, a low reverse cap.
- The maximum is `REVERSE_MAX` in `simulator/app/web/server.py` (30 units below neutral; forward goes up to 38).

## Downloads

The **Downloads** panel (always open on a laptop; tap the "Downloads" bar on a phone) lists the newest folder in `outputs/` and gives one link per file:

- a main-project run `outputs/run_<date>_<time>/`: `original.mp4`, `overlay.mp4`, `commands.csv`, and any `timing.csv`, detection csv or other log in the folder;
- a web-app recording `outputs/web_manual_<date>_<time>/`: `original.mp4`, `overlay.mp4`, `telemetry.csv` (`time,frame,wheel,speed`), `debug.csv`, `summary.json`.

"Newest" is the folder with the most recent file change. Only `.mp4 .csv .json .txt .log .png` files are offered, and only names that appear in the list (no other path can be requested). The zip links below it are the older whole-bundle download.

API: `GET /api/latest_run` (list), `GET /api/latest_run/<file>` (download).

## Known differences from the main project

- The web app's own recordings use `telemetry.csv` (4 columns), the main project's runs use `commands.csv` (`time,frame,wheel,speed,processed`). Both are offered for download as they are.
- "Race 60s" uses the simulator's own controller (`simulator/app/pipeline.py`), not the Golden Demo pipeline (`tools/pink30/drive.py`). The Golden Demo is started from its launcher and writes `outputs/run_*`; this page then only downloads its files.
- Lap counting works with the simulator only (the page shows N/A otherwise).

## Tests

```powershell
cd simulator
..\.venv\Scripts\python -m pytest app/tests/test_web.py -q
```

34 tests: server and endpoints (including the download list and path-traversal checks), kill and watchdogs, and the page script under Node (skipped when Node is not installed). `pytest.ini` at the project root does not collect these.
