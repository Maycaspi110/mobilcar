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
| 2 | Object detection on recorded video: extend `src/mobilcar/obstacle_detector.py` | second version (2026-12-28), see below |
| 3 | The traffic-control app: live video + city buttons + what the car gets, opened by one command | first version done (2026-12-28), see below |
| 4 | The car's reactions: red light, pedestrian, slow zone, emergency stop; an object ahead = slow down, stop before it, wait | second version (2026-12-28); to check on the real car |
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

## Stage 2 + 4: any object on the road: see it, stop before it, go round it (2026-12-28)
**With the car** (first goal: see the object in front and stop before it):
```
python go.py obstacles
```
the autonomous run (fix 13, medium speed 16) + object detection. `python go.py city` has it switched on too.
**Without the car**, on May's recording of objects: `python go.py obstacles-try`.

**Why the second version.** In run `outputs/run_20261228_154204` (May's video 15:44) the car hit the earbuds case.
That run had no object detection switched on, and the first version would not have stopped in time either: it took
the tan case for a painted line (dark and small far away) and found only its shadow, 0.3 s before the crash. And on
clean laps it would have stopped every 1-2 seconds for the board's far edge and for dashes (39-112 times a run).

**What counts as an obstacle: anything** standing on the road in front of the car, of any colour. Classic OpenCV only
(`BoardObstacleDetector` in `src/mobilcar/obstacle_detector.py`), about 4 ms a frame.
- "Paint" is poured over the board from the strip in front of the car; it stops at colour edges and at anything that is
  not the board's colour, but runs over the painted lines. In every column the first rows it did not reach are where
  the road ends.
- A painted line is thin, dark and has board round it; far away it is thinner than 7 px. A small dark object far away
  (the earbuds case) is therefore not a line any more.
- An obstacle is a short **flat** stretch of the road's end (its base on the board) with a **step** next to it: the
  road goes on clearly further on both sides, or a big step on one side in the middle of the picture (an object next
  to a lane line).
- Not an obstacle: the board's far edge (right above its "base" is still bright board colour), jags in that edge.
- Only in the strip the car drives through; near = it stands at row 124 of 180 or lower (~16 cm); 3 frames in a row.

**Measured** (a stop = 3 near frames in a row):

| run | result |
|---|---|
| `run_20261228_154204`, the crash on the earbuds case | seen from 34.96 s (video time), stop at 35.2 s; the crash was at ~35.75 s |
| `web_manual_20261228_144409`, objects | the red bottle, the white box, the cup, the earbuds case: all stopped for |
| `run_20261228_154521`, laps without objects (130 s) | 5 stops, 4 of them at the start with a leg in front of the car (version 1: 95) |
| `run_20261227_143347` / `143624` / `170653` / `171324`, laps | 0 / 0 / 6 / 1 stops (version 1: 43 / 39 / 81 / 112) |
| `drive.py --video outputs/run_20261228_154204 --obstacles` (the whole program) | brake at video frame 880 (35.2 s), then speed 0 until the end |

**What the car does** (`src/mobilcar/avoid.py`, `ObstacleAvoider`):
1. an object in the path further away: speed at most 13, until 1 s after it is gone; meanwhile its distance in
   the picture gives the car's real speed in cm/s (only frames from 0.5 s after a speed change: the camera is late);
2. near: **stop**: a short brake (0.15 s of reverse, only if it was moving), then speed 0;
3. **look** (1.2 s, standing still): if it was taken away, it drives on; else it measures the object (distance,
   left and right edge, from the frames of the last half second);
4. `go.py obstacles`: it **waits** until the object is taken away.
   `go.py city` (`drive.py --go-around`): it **plans a way round** (`plan_bypass`, in a thread, ~1 s): a small
   simulation of the car (rear axle, turning radius at full lock 14 / 16 cm, a bit more than measured, its
   outline 7.5 x 4.8 cm) tries every manoeuvre of the shape
   *back straight -> back with the wheels turned away from the side (the nose turns towards it: the angle is
   fixed) -> out at full lock -> straighten -> past it -> back in -> level* and keeps the shortest one that keeps
   2 cm from the object (taken as at least 7 x 7 cm: the camera sees only its base). Both sides are planned; the
   cheaper wins (the left, the overtaking side, or the one with more room, by 10 %). Then it drives the plan,
   each step for its length / the measured speed; something near in front again (from "past it" on): stop, look,
   plan again; after 3 tries, or when there is no way round: "road blocked", it waits.
   A red light or a pedestrian half way round: it stops, and the plan waits (`ObstacleAvoider.pause`).

**Tested in a closed loop** (`tests/sim_bypass.py`, no pictures: the car's kinematics, a box on the road, a
detector that sees it with the camera's delay): 90 of 90 runs go round without touching it and end in the lane,
straight (delay 0.3 / 0.4 / 0.5 s; the car 0.75 / 1.0 / 1.3 x as fast as it thinks; its turning radius 0.9 / 1.0 x;
the object 0 / 1.5 / 3 cm off the middle either way). It stops 2.6-5.5 cm before the object. Not yet on the car.

### The app: one screen (`go.py city`)
`tools/city_app.py`: **the car's camera** | **the city from above** | the buttons.
- In the camera picture (on the laptop only, `drive.py` `_draw_city`, `_draw_obstacles`): the traffic light by the
  road (and a stop line on red), on "Pedestrian" a zebra and a pedestrian walking across in front of the car, a
  **red box round every object** with its distance ("OBJECT 12 cm - STOP"), and what the car does.
- From above (`tools/city_view.py`): May's drawn board (as in `go.py city-sim`), the traffic light, the car, the
  pedestrian crossing in front of it, the object at its measured distance ahead.
  **Where the car is, is an estimate**: speed x time along the road, pulled a little towards bends that fit the
  steering. On recorded runs the steering alone did not show where on the board it was, so: **click on the map
  where the car really is** (e.g. at the start), and "Direction" switches the way it drives.
- `go.py city-try` / `obstacles-try`: the same screen on a recording (no car); `go.py city-sim`: the map only.

### 28-12 evening: after the run 18:47 (`outputs/run_20261228_184706`)
What went wrong: the car hit the headphones case, did not slow down for it, went round it off the board, the
traffic light and the pedestrian were not in fixed places, the map did not follow the car, and the camera opened
twice (a window and the app).
- **Seeing the case.** (1) It stood where the car was going in a right bend, outside the straight strip the
  detector looked at: the strip now bends with the steering (`BoardObstacleDetector.path_centre`, the car's arc at
  full lock 12.5 / 14.6 cm). (2) Close up the round case has no flat base: a second test finds a **bite out of the
  board** (where the board's end comes nearer than round it; things behind the board's far edge take no bite; a
  bite of pale bright board = board cut off by a thick line, not a thing). On the 18:47 recording it now stops at
  16 cm on the first approach (it hit the case before) and stops on the second; on 8 recordings the stops for
  nothing stayed about as before (about one more per run; most new ones are real things: a phone, a cable, a hand).
- **Going round only inside the track.** Beside the object the detector finds the track's edges (the first solid
  painted line, or where the board ends: `road_edges`); the plan keeps the car's whole body inside them (with
  room for a car that turns tighter than planned), backing up to fix the angle if needed, and **waits** when there
  is no room. Closed-loop simulation (`tests/sim_bypass.py`, 54 cases of delay / speed / turning errors): never
  touches the object, never over the line, back in its lane. The speed is now measured across the slow-down on
  the way in (it was not, and a faster car swung out further than planned).
- **Slower:** `go.py city` drives at 14.5 (was 16), 13 near an object.
- **The camera only in the app:** no second window; a **Finish drive** button in the app stops and saves the run.
- **The map follows the car** (`CarLocator`): the camera measures every turn of the car from the room above the
  board (`RoomHeading`, the live track map's), and the last 1.5 m of turns are matched to the drawn road's,
  both directions at once and a few travel scales. On recording 16:19 the bottles (in one place on the board)
  came out in the same place on the map every lap, within about 10-15 cm, for 90 s; it found the direction by
  itself. A click on the map still corrects it.
- **Fixed places:** when the map is sure where the car is, a red light stops it **at the stop line** (slower from
  80 cm before), and a pedestrian **waits at the zebra crossing** until the car is 45 cm away, then crosses
  while the car waits before the crossing. In the camera picture the light, the stop line, the zebra and the
  pedestrian are drawn **where they are on the board** (they come nearer as the car drives). When the map is not
  sure, it is as before (stops at once; drawn as signs by the road).
- Offline test: `drive.py --video RUN --city --city-script 30:pedestrian,50:red,64:green` (the map follows the
  recorded speeds; the trace goes to `city_trace.csv`).

### Recordings used (manual driving, `python go.py`, press **Rec** on the page)
- `outputs/web_manual_20261228_144409`: a red bottle, a white box, a cottage-cheese cup, an earbuds case;
- `outputs/web_manual_20261228_143911`: the clean board.


## 28-12 night: after the run 20:48

- **It stopped by the headphones case and waited 45 s.** The camera saw only a small piece of the case's base, so the
  plan thought there was no room. Now the object's width includes the columns beside it where the board ends near
  (the rest of the case), and the road may be used up to half the car over the solid line and 1 cm from the board end.
  On the 20:48 video, 16 of the 20 stop frames now have a way round (reverse first, then round it). It still stops
  at least 2 cm before (tests/test_avoid.py).
- **No summary window at the end** of an obstacles / city run (the Wi-Fi windows stay).
- **The map car:** it moves only as far as the car drove, with a distance scale learned from the camera's turns
  (on 20:48: 1.3), and comes to the best guess slowly when the map is sure, so it does not race ahead.

## 28-12 night: after the run 21:26, and a more living city

- **It stopped well but did not go round (107.9 s, a minute of "ROAD BLOCKED").** Most frames had a way round, but
  the road's edge was taken from the strictest frame (one false edge 3.4 cm beside the car was enough), and from
  BLOCKED it never tried again. Now the edge is the middle of the frames, and BLOCKED looks and plans again after
  2 s (up to max_tries). Replayed on the 21:26 video: it goes round on the right ~3 s after stopping.
- **Driver's view** (tools/city_hud.py, drawn in the app's camera only): a steering wheel that turns with the
  wheel sent, a speed gauge, the gear (D / R / P) and the turn arrows.
- **New city events** (buttons in the app): *Oncoming car* (C), coming in the other lane in the camera and on the
  map; while it passes the car keeps a little right (at most +6 % wheel, only while driving normally, never while
  going round). *Crowd + bike* (W), 3-5 people and a cyclist on the zebra; *Cyclist* (B); *Live city* (L), the city
  starts these by itself every 6-12 s. The car waits until everyone has crossed.

## 29-12: why it stopped but did not go round, and the fix

- **The speed controller starts backing up late.** In the 21:26 run the car was told to back up for 0.8 s and the
  object stayed at 6.3 cm: it never moved. In the 17:49 run it moved only 1.1-1.5 s after the reverse began. The
  plan was timed as if it moved at once, so it backed up nothing, turned into the object's corner and stopped again.
  Now the detector says when the picture moves (`BoardObstacleDetector.moving`), and a reverse step is timed from
  the first motion seen (at most 3 s of waiting). From reverse to forward it first stands still, then times the
  forward step from its first motion too.
- **The real car is slower than assumed:** on the approaches of 20:48 / 21:26 (speed 13) 9-12 cm/s; `v_cm_s` is now
  14 at speed 15 (was 18). It is still measured on every approach when the object is seen early.
- **2 cm round the object** (`margin_cm` 2.0), also while passing its corner.
- Test (tests/sim_bypass.py, a speed controller that starts backing up 1.2 s late): old code 0 of 36 cases, now 27
  of 36 (all 12 at the right speed; the rest: an object seen only at 14 cm with the speed 20-25 % off).
  The 17:49 run was not on the board (board = 0 %: the camera saw the room), so it says nothing about the track.

## 30-12: it stopped for nothing, and now it comes up to 2 cm

- **The false object (run 20261230_094418, 25.7 s and 47.4 s, the same place on both laps):** the ceiling lamp
  shining on the board. There the board loses its colour (its hue, ~0.4 of its saturation, 30-70 brighter); the
  detector took the hole in the board for an object. Every real object of 28-12 / 29-12 was darker than the board
  there. `BoardObstacleDetector` drops an "object" that is mostly the board's hue, washed out and brighter
  (GLARE_*). On the recordings: the 156 false near frames of 094418 -> 4, and no stop at all; the real objects of
  212643 (white earbuds case), 212247, 184706, 171538: nothing lost. Frames in `tests/data/obstacles/`.
- **Where it stops:** not as soon as the object is "near" (16.5 cm) but 2 cm before it: it comes up slowly and brakes
  when the object, carried on by the measured speed once it is under the picture, will be 2 cm from the bumper
  (`AvoidConfig.stop_gap_cm`, `stop_lead_s` 0.4: the picture still moves ~0.3 s after the brake). Simulator: 2.0-3.0 cm
  with the measured camera delay.
- **Going round from 2 cm:** looking again (BLOCKED), the object hides the lines; a side it cannot see keeps the edge
  seen on the way in (before, it planned over the solid line). On the way out, the object straight ahead at the
  bumper = not out far enough: stop, look, plan again. Simulator, reverse starting 1.2 s late, 36 cases: 36/36 at the
  measured delay (0.3 s); 34/36 at 0.2 and 0.4 s (an object put down 14 cm in front of a car 20 % slower than it
  thinks; seen from 60 cm: all pass).
- **App:** the pictures come one by one (`/frame/video`, `/frame/map`), so after a break in the connection the camera
  comes back by itself. An oncoming car: the car keeps clearly right (wheel +14, smooth) while it passes.
