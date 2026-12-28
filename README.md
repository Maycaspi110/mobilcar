# mobilcar: autonomous FPV RC car (Ex4: The Amazing Race)

> **Branch `The-finel-project`:** the final project, a city simulation run from an app on the laptop, with real object detection. Goal, stages and results: [final_project/README.md](final_project/README.md).

A laptop watches the live video of a mini RC car, finds the lane, and steers the car around the track with no human in the loop.

**The Golden Demo** (side camera, with the car's own camera in the top-right corner):

https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37

| Original camera | Overlay (lane centre + Wheel / Speed) |
|---|---|
| [Drive: 01_pink_2026-12-14_21-16_GOLDEN_DEMO_4laps / original.mp4](https://drive.google.com/file/d/1gK12RAy4z6uVwEKoT2kcVbJNaFQTXAHj/view?usp=share_link) | [Drive: 01_pink_2026-12-14_21-16_GOLDEN_DEMO_4laps / overlay.mp4](https://drive.google.com/file/d/1HQEM1f812eqaNh-PmJ1VdEeC6zhq5IgA/view?usp=share_link) |

**Best run (2026-12-14, 21:16, The Golden Demo):** **4 laps in the first 60 s** (overhead video), 78.8 s of driving, 0 stops. Videos and CSV of the 10 best runs (pink and white boards): [Google Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link).

## Repository map
Start here: this README (problem, scope, quick start), then the assignment checklist below.

| Folder / file | What it is | Status |
|---|---|---|
| [run.py](run.py), [run_demo17.py](run_demo17.py), [run_web.py](run_web.py) | Command-line entries: overlay on a video, live car, simulator; phone web app | active |
| [src/mobilcar/](src/mobilcar/) | Detection, control, overlay, recording, car link | active |
| [tools/](tools/) | Demo drivers (The Golden Demo runs [tools/pink30/drive.py](tools/pink30/drive.py)), simulator bench, replay and analysis tools ([README](tools/README.md)) | active |
| [config/](config/) | Parameters (JSON), one file per version ([README](config/README.md)). [config/archive/](config/archive/) holds the oldest versions | active; archive = history |
| [demo_run/](demo_run/) | Double-click launchers, one folder per board, plus the simulator launchers ([README](demo_run/README.md)); the final one is [demo_run/pink_board/The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command) | active |
| [car_calibration/](car_calibration/) | Measure a car: launchers, tools and results ([README](car_calibration/README.md)) | active |
| [simulator/](simulator/) | Our board simulator (camera, car model, tracks, referee) | active |
| [tests/](tests/) | pytest unit tests | active |
| [races/](races/) | Recorded races: CSV in git, videos on Drive ([README](races/README.md)) | active (results) |
| [docs/](docs/) | SRS, simulation review, simulator, algorithm, training, testing, results, [phone web app](docs/WEB_APP.md) | active |
| [vendor/asg4/](vendor/asg4/) | Vendored detection and control code from ASG4_OOP | active (dependency) |
| [extras/](extras/) | Extra work: live track mapping, with the GIF shown below | extra |
| outputs/ | Run output folder, created when a run is saved; not in git | generated |
| [archive/](archive/) | Older work, kept for the record ([README](archive/README.md)): [archive/demos/](archive/demos/) (49 old launchers), [archive/frozen_pink_1215/](archive/frozen_pink_1215/) (frozen copy of the 12:15 code of 2026-12-13), [archive/run_demo10.py](archive/run_demo10.py) | historical |
| [docs/HISTORY.md](docs/HISTORY.md) | The old long README: version-by-version development log | historical |

Root files: [requirements.txt](requirements.txt), [pytest.ini](pytest.ini). AI tools: see [AGENTS.md](AGENTS.md).

## Assignment checklist (Ex4 To Do 1-11)
| # | To Do | Answered by | Evidence |
|---|---|---|---|
| 1 | Repository, problem and scope | This README, sections "The problem" and "Scope" | ok |
| 2 | SRS | [docs/SRS.md](docs/SRS.md) | ok |
| 3 | Review of simulations | [docs/SIMULATIONS.md](docs/SIMULATIONS.md) | ok |
| 4 | Optimal simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) section 0 and [simulator/](simulator/) | ok |
| 5 | Control loop in the simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) section 8, video [docs/media/sim_warren_lap.mp4](docs/media/sim_warren_lap.mp4), [docs/ALGORITHM.md](docs/ALGORITHM.md) | ok |
| 6 | Overlay on a real car video | Quick start step 1 ([run.py](run.py)); [The Golden Demo overlay video](https://drive.google.com/file/d/1HQEM1f812eqaNh-PmJ1VdEeC6zhq5IgA/view); overlay videos of the races are on Drive, linked from [races/](races/) | ok: overlay videos of the real car are on the public Drive folder |
| 7 | Training mechanism and benchmark | [docs/TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) | ok: in the simulator the referee counts laps and exits (sim referee). On the real car, laps and exits are counted by hand from the overhead phone video ([races/](races/): overhead videos of runs 01, 02, 06, 09). The Golden Demo: 4 laps in 60 s, 0 exits (overhead video). Run 2026-12-13 13:23: 0 exits (seen by eye at the run). The other real-car runs: not measured (no overhead count recorded yet) |
| 8 | Testing strategy | [docs/TESTING.md](docs/TESTING.md) and [tests/](tests/) | ok |
| 9 | Recorded races: original video, overlay video, CSV | [races/](races/) (CSV in git) and the [Drive folder](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) linked there | ok: CSV in git, videos on the public Drive folder |
| 10 | Recorded class demo | [The Golden Demo video](https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37) at the top of this README | ok: The Golden Demo video is the recorded class demo |
| 11 | Conclusions | [docs/RESULTS.md](docs/RESULTS.md) | ok |

## The problem
An FPV mini RC car streams its camera over WiFi. The system must drive it around the track for as many laps as possible in 1 minute without leaving the lane. To pass, it must complete one full lap in under 1 minute.

## Scope
- **In scope:** the live camera stream, lane detection, steering and speed commands (forward only), an overlay video, a CSV of all commands, and the same pipeline on recorded videos and in a simulator.
- **Out of scope:** reverse, obstacles, other cars on the track.

## Quick start
You need Python 3.9 or newer and a Mac or Linux laptop.

```bash
git clone https://github.com/Haim-Barby/mobilcar
cd mobilcar
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The launchers and the commands below use `.venv`, so create it once with the command above.

**Windows** (PowerShell; we tested on a Mac only): install with `py -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`, then use `.venv\Scripts\python` wherever this README says `.venv/bin/python`. The `.command` launchers are Mac-only, so run the command inside them instead, e.g. The Golden Demo: `.venv\Scripts\python tools\pink30\drive.py --drive --no-map --config config\universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0`.

Before a run with the real car, connect the laptop to the car's Wi-Fi.

**1. Overlay on a video (no car needed).** This draws the lane centre in yellow and writes Wheel and Speed on every frame.
```bash
.venv/bin/python run.py --video path/to/fpv_video.mp4 --show --record
```

**2. Simulator.** Our board simulator is included ([simulator/](simulator/)). Double-click [demo_run/simulator/demo3_sim_universal.command](demo_run/simulator/demo3_sim_universal.command) or see [docs/SIMULATOR.md](docs/SIMULATOR.md) section 0.

**Windows, one command for the real car: [go.py](go.py).** It joins the car's Wi-Fi, opens the live camera, shows messages in Hebrew in a window on top (with a red stop button), and goes back to the previous Wi-Fi at the end.

| Command | What it does |
|---|---|
| `.venv\Scripts\python go.py` | live camera in Chrome + manual driving; the phone joins the laptop's hotspot and opens `http://192.168.137.1:8000` |
| `.venv\Scripts\python go.py race` | **Steady Drive**, the main autonomous run (chosen 2026-12-23): The Golden Demo's command with the settings of fix 10 below ([config/steady_drive.json](config/steady_drive.json), the same as `config/universal_pink_steady10.json`); the camera window shows STEADY DRIVE; at the end the same short report |
| `.venv\Scripts\python go.py race --golden` | The Golden Demo, exactly [The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command) (checked 2026-12-21: offline replay, 0 of 1746 frames differ from commit 01d4823); at the end a short report (trouble moments, the pace if it had stayed in the lane - not a count of clean laps -, a drift score) and the run's folder opens |
| `.venv\Scripts\python go.py race any` | the same on a light board of any colour with dark lines ([tools/pink30/any_board.py](tools/pink30/any_board.py)) |
| `.venv\Scripts\python go.py race --fix 2 --speed 24` | a try at the drift after the top-left corner (`--fix 1/2/3/4`, configs `universal_pink_far / _corner / _kp30 / _rightlock`; car scores 2026-12-21: regular 42, fix 1 50, fix 2 52, fix 3 26) and a higher top speed |
| `.venv\Scripts\python go.py race --fix 5` | after a blind full-lock hold, back on the line after 1 good frame instead of 3 (`config/universal_pink_quick.json`; offline replay of the friend's board 2026-12-21 21:47: HOLD 39 % -> 24.5 %) |
| `.venv\Scripts\python go.py race --fix 6 --speed 24` | fix 2 + fix 5 + slower in bends (floor 18) and faster on straights (up to the cap), like the friend's car in her video (`config/universal_pink_brake.json`) |
| `.venv\Scripts\python go.py race --fix 7` | fix 5 + the delay model at 0.30 s (`config/universal_pink_steady7.json`); in the simulator calibrated to this car (`tools/sim_lap.py --latency 0.2 --speed-scale 1.8 --max-speed 22`, boards pink_a / pink_b / x_friend2): lane exits 59 -> 42, lap 12.2 -> 11.4 s |
| `.venv\Scripts\python go.py race --fix 8` | fix 7 + a steering trim (`car.asg_steer_trim -9`, `config/universal_pink_steady8.json`): this car drives straight at Wheel ~43, not 50 (4 runs), so it rode ~2 cm right of the dashes and turned right late. Simulator with that pull (`SIM_PULL=7`): exits 84 -> 62 |
| `.venv\Scripts\python go.py race --fix 9` | fix 8 with the trim at -6 (-9 over-corrected: straight moved from Wheel ~43 to ~54) + no steering against a sharp turn the dashes show ahead (`asg.curve.turn_clamp`, `clamp_allow 0`; `config/universal_pink_steady9.json`): at the S (left bend, then right corner) ASG4 still followed the old left bend and kicked the wheel left just before the corner (run 2026-12-22 18:47, 84.4 s) |
| `.venv\Scripts\python go.py race --fix 10` | fix 9 + slower at full lock / blind hold (15 instead of 20) and before sharp turns (13 instead of 16) (`config/universal_pink_steady10.json`): fix 9 still left the board at the right corner right after the left U (run 2026-12-22 19:22). Simulator: exits 62 -> 48, lap 11.4 -> 12.4 s; forcing an earlier turn there was worse (69-80) |
| `.venv\Scripts\python go.py test` | mini car test (wheels, a small push), step by step |
| `.venv\Scripts\python go.py race --fix 11` | fix 10 + full right as in The Golden Demo: the trim fades out at full lock (`car.asg_steer_trim_fade`, `config/universal_pink_steady11.json`; fix 10's full right was 0xDA, not 0xE0) |
| `.venv\Scripts\python go.py race --fix 12 --speed 20.5` | fix 11 + stays slow (13) for 0.8 s after a sharp bend is seen (`asg.sharp_slow_s`, `asg.sharp_k 3`, `config/universal_pink_steady12.json`); the bend was seen on single frames only, so the car went through it at 21-22. Simulator: exits 48 -> 40, lap 12.4 -> 14.1 s. Best on the car 2026-12-27 14:33: 4.0 laps a minute pace |
| `.venv\Scripts\python go.py race --fix 13 --speed 20.5` | fix 12 + floor guard (`tools/pink30/drive.py --floor-guard`): driving blind at a lock towards the floor beyond the board, it steers to the other lock (idea from a friend's car). Offline on runs 14:33 and 16:31 it fired only where the car left the board |
| | the autonomous run gets high priority on Windows (`go.py run(..., high=True)`): run 14:01 took 37 ms a frame with other programs open |
| `.venv\Scripts\python go.py test --lock` | is there more right steering than full right today (0xE0 vs 0xFF)? needed before `--fix 4` |
| `.venv\Scripts\python go.py stop` | stops the car from a second terminal |

Run report and overhead-video comparison: `tools/run_report.py outputs/run_... --overhead VIDEO`.

**Phone web app (manual driving, KILL, downloads).** `.venv\Scripts\python run_web.py` (Windows) or `.venv/bin/python run_web.py`, then open <http://localhost:8000>. Simulator car by default; see [docs/WEB_APP.md](docs/WEB_APP.md).

**3. The real car.** Connect the laptop to the car's WiFi, put the car on the track, and double-click
[demo_run/pink_board/The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command). Press `q` or Ctrl+C to stop.

Each run is saved in `outputs/run_<date>_<time>/`:
- `original.mp4`: the camera video
- `overlay.mp4`: the same video with the overlay
- `commands.csv`: one row per video frame: `time,frame,wheel,speed,processed`

## Videos (May Caspi): the real car from above and from its own camera, fixes 7-9 (2026-12-22)
**Google Drive folder:** <https://drive.google.com/drive/folders/1ri2O8B_a-8NH2SU_ASEzmrAbCXNJEaLO?usp=drive_link>

Phone videos from above of my runs on the pink board, good ones and less good ones, in the order of the fixes:

| File | Run | What you see |
|---|---|---|
| `1_fix7_18-12_leaves_at_corner.mp4` | `--fix 7` | drives on the dashes, leaves the board at the top-left right corner |
| `2_fix8_18-50_better_still_exits.mp4` | `--fix 8` (steering trim) | better; still leaves the lane at the right corner after a left bend |
| `3_19-06a.mp4`, `3_19-06b.mp4` | 19:06 | more tries |
| `4_fix9_19-25_best.mp4` | `--fix 9` | the best so far |
| `5_fix9_19-27.mp4` | 19:27 | a clean lap, then it leaves the board at the right corner right after the left U (the reason for `--fix 10`) |
| `6_fix9_19-22_car_camera_overlay.mp4` | `--fix 9`, run `outputs/run_20261222_192204` | the car's own camera with the lines, the wheel and the speed drawn on it |
| `7_fix9_19-22_car_camera_clean.mp4` | the same run | the car's own camera, clean |

Videos are not kept in git (`*.mp4` is ignored); they are in this Drive folder.

## Demos
| Folder | What it is |
|---|---|
| [demo_run/pink_board/](demo_run/pink_board/) | **The Golden Demo** (final version), plus the base version and two earlier steps |
| [demo_run/simulator/](demo_run/simulator/) | Donkey Car Simulator (2 tracks) and our own board simulator |
| [demo_run/white_board/](demo_run/white_board/), `black_*_board/` | Other boards (the black boards were tested in the simulator only) |
| [car_calibration/](car_calibration/) | Measure a new car before driving it: delay, straight-ahead, turning circles |

Every launcher is listed in [demo_run/README.md](demo_run/README.md).

## Documents (assignment To Do list)
| # | Item | Where |
|---|---|---|
| 1 | Problem and scope | this README |
| 2 | SRS | [docs/SRS.md](docs/SRS.md) |
| 3 | Review of simulations | [docs/SIMULATIONS.md](docs/SIMULATIONS.md) |
| 4 | Our simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) |
| 5 | Control loop | [docs/ALGORITHM.md](docs/ALGORITHM.md) |
| 6 | Overlay | Quick start step 1 and [races/](races/) |
| 7 | Training and benchmark | [docs/TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) |
| 8 | Testing strategy | [docs/TESTING.md](docs/TESTING.md) |
| 9 | Recorded races | [races/](races/) |
| 10 | Class demo | [The Golden Demo video](https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37) |
| 11 | Results and conclusions | [docs/RESULTS.md](docs/RESULTS.md) |

## Extra: building the track map in real time
While it drives, the car also builds a map of the track from its own camera, with no map given in advance. After one lap the map closes and is saved, and the car keeps driving on it. Click the animation for the full video (86 s); details and the map from the real car are in [extras/live_track_mapping/](extras/live_track_mapping/).

[![Live track mapping in the simulator](extras/live_track_mapping/live_mapping.gif)](extras/live_track_mapping/live_mapping_simulator.mp4)

The full development log (every version, old demos and benchmarks) is in [docs/HISTORY.md](docs/HISTORY.md).

## Project layout
```
README.md  requirements.txt  pytest.ini
run.py  run_demo17.py   command-line entries (video / live car / simulator)

demo_run/         double-click launchers, one folder per board          (README inside)
car_calibration/  measure a car: launchers, tools and results            (README inside)
docs/             SRS, simulation review, simulator, algorithm, training, testing, results, history
races/            recorded races (CSV in git, videos on Drive)
extras/           extra work: live track mapping

src/mobilcar/     detection, control, overlay, recording, car link
config/           parameters (JSON), one file per version                 (README inside)
simulator/        our board simulator (camera, car model, tracks, referee)
vendor/asg4/      the lane engine used by src/mobilcar/asg_engine.py
tools/            demo drivers, simulator bench, replay and analysis     (README inside)
tests/            pytest unit tests

archive/          older demos and code, kept for the record              (README inside)
```

## Tests
```bash
.venv/bin/python -m pytest
```

## What we used
Python, OpenCV, NumPy, pytest, and the Donkey Car Simulator (not in git; see [docs/SIMULATOR.md](docs/SIMULATOR.md)). The car receives Wheel / Speed over UDP on every processed frame (about 25 a second), re-sent by a 20 Hz heartbeat.
