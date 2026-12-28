# Final project: a city simulation run from an app, with real object detection

This branch (`The-finel-project`) extends Ex4 "The Amazing Race". In Ex4 one car follows a lane around a board as fast as it can.
In the final project the car drives through a **simulated city**: the traffic lights, the pedestrians and the speed zones are virtual,
run from a **traffic-control app** on the laptop, while **real objects** on the board are found by the car's camera.
The Ex4 hand-in stays as it is on `main`. Everything for the final project is added here.
(2026-12-28: the earlier ideas, a physical city or two cars at once, were dropped. Two cars need two laptops or a second Wi-Fi adapter.)

## Goal
1. **One command starts everything**: the car drives on its own (Steady Drive), and the traffic-control app opens on the laptop **next to the live video**.
2. **The app runs the city** (virtual, no physical props):
   - a traffic light: red / yellow / green, by hand or on a timer;
   - a pedestrian crossing: the car slows down and stops until the pedestrian has crossed;
   - a slow zone (e.g. a school): a lower top speed;
   - an emergency stop.
3. **The app shows what the car gets from the laptop**: Wheel %, Speed %, the state (driving / stopped / backing up) and **why** (red light, pedestrian, object ahead ...).
4. **Real objects**: an object of any colour or shape that blocks the lane ahead is found in the camera picture (classic image processing).
   The car stops and backs up, replaying the last seconds of commands backwards (the camera looks forward only; nothing is behind the car).
5. Later, if there is time: a stop line drawn on the board, so that the car stops for a red light at the right place.

All of it uses classic image processing with OpenCV and NumPy, which are already in `requirements.txt`. No neural network (no YOLO) and no new libraries.

## How we work
- Every feature is first tested **on recorded video** (no car), then in the simulator, and only then on the real car.
- A change stays only if it **improves the numbers** on the same recordings (before vs. after).
- The lane driving is the Ex4 one: `go.py race` (Steady Drive, `config/steady_drive.json`) with fixes 11-13 (see the main [README](../README.md)).

## Stages
| # | Stage | Status |
|---|---|---|
| 1 | Lane image accuracy, measured on recorded runs | done (2026-12-28), see below |
| 2 | Object detection on recorded video: extend `src/mobilcar/obstacle_detector.py` | next: needs recordings with objects |
| 3 | The traffic-control app: live video + city buttons + what the car gets, opened by one command | first version done (2026-12-28), see below |
| 4 | The car's reactions: red light, pedestrian, slow zone, emergency stop; an object ahead = stop and back up | planned |
| 5 | Simulator, then the real car; video and documentation | planned |

## Stage 1: lane image accuracy (2026-12-28)
We replayed four recorded runs of 2026-12-27 offline through Steady Drive's detection: 14:33, 16:31, 13:50 and 13:20, pink board, 60-90 s each.
Only frames with the car on the board count (the board is at least 60 % of the near picture).

| | Lane detected (tier 0-1) | Far point jumps (> half a lane between frames) | Time per frame |
|---|---|---|---|
| Today | 72.8 % | 69 (2.9 % of frame pairs) | ~25 ms replayed alone (16-19 ms live) |

**Why detection fails** (12 failed frames looked at by eye, run 14:33):

| Cause | Frames |
|---|---|
| A line left the picture: the car is near the board's edge and sees one line only | 5 |
| A sharp bend: the line curves out of the picture | 2 |
| Motion blur | 2 |
| A hand in the picture (someone moving the car) | 2 |
| Many lines together (the S) | 1 |

There is no glare (almost no white pixels on the board), and the board is about as bright in failed frames as in good ones, so shadows are not the cause.
Failed frames are about 15 % blurrier.

**Three enhancer changes, each tested alone** on the same four runs:

| Change | Detected | Jumps | Kept? |
|---|---|---|---|
| A: keep small dash pieces (`min_blob_area_sm` 180 -> 90) | 72.8 % | 69 | no, no change |
| B: darker ink (`gamma_ink` 1.45 -> 1.8) | 72.4 % | 74 | no, worse |
| C: higher black level (`black_frac` 0.15 -> 0.25) | 72.9 % | 77 | no, more jumps |

None was kept. The picture is not the problem. The car drifts away from the dashed line until the line is out of view, and a better picture cannot show a line the camera does not see.

## Stage 3: the traffic-control app (first version, 2026-12-28)
**Run it with the car:**
```
python go.py city
```
This is the autonomous run of fix 13, slowly (top speed 16), with the city's rules. The app opens by itself in the browser at http://localhost:8010.

**Try it without the car**, on a recorded run played at its own pace (the app opens by itself):
```
python go.py city-try
```

**The city simulator** (no car): May's pink board seen from above (its shape taken from her photo of 2026-12-28:
a rounded rectangle, straight on the right, an S on the left), with a car that obeys the app.
```
python go.py city-sim
```
You press the buttons and watch what the car does on the track (`tools/city_sim.py`):
- red light: it stops **at the white stop line**; a car already past the line drives on; green: it goes;
- pedestrian: it stops **before the crosswalk** while the pedestrian walks across, then goes;
- yellow speed bumps: it slows down by itself; yellow light and slow zone: slower; emergency stop: it stops at once;
- obstacle (simulator only; the real car will find real objects with its camera): it stops before it,
  **backs up by replaying its last commands backwards**, and waits until the obstacle is removed.
Keyboard: R / Y / G lights, A auto cycle, P pedestrian, S slow zone, O obstacle, Space emergency stop, X reset.

What the page has (in English): where the picture comes from (live car / simulator), and
- the car's video with the lines (the same overlay as the camera window), and the city's traffic light drawn in its top right corner;
- 🚦 **traffic light**: red / yellow / green by hand, or ⏱ automatic (green 10 s, yellow 2 s, red 5 s);
- 🚶 **pedestrian crossing**: the car stops for 4 s;
- 🐢 **slow zone**: top speed 15; 🛑 **emergency stop**; ↺ **reset**;
- 🚗 **what the car gets from the laptop**: Wheel % (and which way), Speed %, driving or standing, and why.
- 📋 **event log**: every button pressed and every change in what the car does ("Car: red light", "Car: driving on").

Rules (`src/mobilcar/city.py`, `CityConfig`):

| | The car |
|---|---|
| red light, pedestrian on the crossing, emergency stop | speed 0 |
| yellow light | at most 13 |
| slow zone | at most 15 |

The city only ever lowers the speed and never touches the wheel, so the lane driving stays Steady Drive's.
Code: `src/mobilcar/city.py` (the rules, thread-safe), `tools/city_app.py` (the page, FastAPI, already in `requirements.txt`),
`tools/pink30/drive.py --city` (applies the rules on every frame and serves the page). The simulator: `tools/city_sim.py`. Tests: `tests/test_city.py` (11, the simulator's stops included).
Checked on run 14:33 replayed in real time: green = speed 20.5; red = speed 0, "red light"; pedestrian = speed 0 for 4 s.

**May's board (2026-12-28)**: a pink board with black edge lines and a dashed centre line, straight on the right and an S on the left.
Still to be drawn on it: a white stop line (left), yellow speed bumps (right) and a crosswalk (bottom).
These are real markings that the camera can find: white stripes across the lane, and strong yellow.
Next: stop for a red light **at the stop line**, and slow down at the bumps and the crosswalk by themselves.

## Stage 2: object detection (next)
What exists: `src/mobilcar/obstacle_detector.py` finds orange/red cones (`cone_mask`) and objects darker than the road (`generic_mask`).
It finds where an object touches the ground, projects it to a top view, and confirms it over 2 frames in a row.
It is used only by the older pipeline (`src/mobilcar/pipeline.py`, the simulator), not by `tools/pink30/drive.py`, and it is off by default.
Reverse exists only in manual driving (key S, at most 30 steps below 0x80).

Plan:
- an obstacle = a region **inside the lane** that is neither the board's colour nor a painted line, taken from the **original** picture (not the enhancer's);
- ignore shadows, the lines, and everything outside the lane; confirm over several frames in a row;
- distance from the point where the object touches the floor;
- a red box on the overlay.

### Recordings needed (manual driving, `python go.py`, press **Rec** on the page)
Drive slowly towards each object standing in the lane and stop just before it:
- dark (a phone, a wallet);
- light (a white cup or box);
- coloured (a blue bottle, a green toy);
- large (a bag, a standing book);
- the board's colour (something pink or red): the hardest case;
- one recording with **no** object, to check that nothing is found when nothing is there.

Each recording is saved in `outputs/web_*` (`original.mp4` = the car's camera).
