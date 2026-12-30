# Visual odometry for the room map: measured and improved (branch `odometry-vo`, 2026-12-30)

The room map (map mode 19, `run.py --map-drive 19`, `src/mobilcar/room_map.py`) builds the track map in one lap
from the car's camera, and `tools/pink20/drive.py` then drives by that map. The map experiment of 28-12 did not
work: the map was 25-27 % too short. Since the map is only as good as the car's measured motion, this work
measures that motion against an overhead phone video, and improves it. Driving is not changed. The map's own
code (lap closure, map following) is not changed.

The phone video is used **only to score**, never as an input. Every number below comes from pure dead reckoning,
with no lap closure, no scaling to the board's size and no landmark fixes (`tools/odometry_eval.py` turns them
off).

## Data
| what | file | note |
|---|---|---|
| car camera, autonomous run | `outputs/run_20261230_124940` | 640 x 360, 29.4 fps real (median 34 ms, p95 71 ms), 0.9 % repeated pictures, no freeze |
| overhead phone video | WhatsApp Video 2026-12-30 at 12.51.05 | 464 x 832, 60 fps, 30 s, held by hand; covers car time 3.85-33.85 s (found from the turn rate, correlation 0.91) |
| car camera, manual tests | `outputs/web_manual_20261230_130144` | 1280 x 720, 81.7 s; **no** overhead video of it; reverse was logged as speed 0 (fixed, below) |
| morning runs | `run_20261230_094418`, `_094931`, `_100116` | false stops and backing up; no reliable returns to the same view, so not used as a test |
| the 3 phone videos of 12:48 | | filmed before any car recording of that time (`run_20261230_124140` has 0 frames): no pair |

The car and the board, measured by May with a ruler: `config/odometry/car.json` (wheelbase 4.4 cm, camera 3.2 cm
high, 3.5 cm ahead of the rear axle, lane 11.7 cm between the lines).

**The board in these videos is not the traced `pink_b` track** (C-shaped, 304 cm, 71 dashes). It is a rounded
rectangle with one wavy side. Its lap in the right lane, measured from the phone video: **247.5 cm**.

## Ground truth from the phone video (`tools/odometry_gt.py`)
1. Every frame is matched to a reference frame (SIFT on the floor + board, one plane, RANSAC homography).
2. The board's 4 edges, collected from all frames, give the corners of the 70 x 100 cm board.
3. The car is the non-pink blob on the pink board, tracked frame to frame. Outliers (> 1.5 cm from their
   neighbours) are dropped, and the result is smoothed over 0.2 s.
4. Height: the phone's focal length (1012 px) and its height (101 cm) come from the homography. The blob
   (taken as 2.5 cm above the board) is moved down to the board along the phone's ray.
5. Heading = the direction of motion of the car's centre, which is 2.2 cm ahead of the rear axle. In the
   tightest turn this is up to 10 deg off the rear axle's heading, a bounded error that does not add up.
   (Solving the rear axle and its heading together was tried, and it made the track noisier.)

Check of the ground truth against the ruler: the lane measures 12.1-12.5 cm between the line centres in the 4
directions, which is 11.75 cm between the lines (minus the 0.5 cm line width). May's ruler gives 11.7 cm. The path
length is taken in 3 cm chords, because the frame-to-frame jitter of the blob would add 2.4 %.

The stickers (pink at the front, blue at the back) are not visible in the WhatsApp-compressed video, where the car
is about 30 px long. The original phone file would make the heading exact.

## What the original code does (baseline)
- **Heading (room above the board):**
  Δψ = 1.1935 · median[ atan((u₂−343.5)/292.42) − atan((u₁−343.5)/292.42) ].
  This is a pinhole lens with a gain that was fitted on laps of 13-12.
- **Forward travel (board):** LK flow of points 7-30 cm ahead of the rear axle, through a *second* pinhole
  (f 278, cx 320, camera 3.6 cm ahead). Then forward = median over the points of (old − R(Δψ)·new)ₓ.
- **Missing frames:** the speed command times a learned ratio. This uses the command as a speed.

## What was found, and changed (`src/mobilcar/odometry_vo.py`; the original classes are untouched)
Each change was measured on its own (table below):

1. **The near board band undercounts.** Measured 7-12 cm ahead, the flow gives 68 % of the real travel; 12-18 cm
   gives 91 %; 18-30 cm gives 99.6 %. Near the car the board moves up to 18 px a frame, blurred.
   → forward travel is read 15-30 cm ahead (`GroundForwardVO`).
   The lines along the travel direction were suspected (the aperture problem). A corner-only filter was tested and
   did not help: 0.87 on straights.
2. **One lens model for both channels.** The S13b checkerboard fisheye (f 286.8, cx 314.05, cy 169.05 at 640 x 360,
   k1..k4 0.1682 −0.0276 −0.0202 0.0097) is used for the room bearings and the ground points, with the measured
   height and camera position. This replaces the two pinholes and the fitted gain 1.19 (`FisheyeCamera`,
   `RoomHeadingVO`).
3. **Camera only.** No command model for missing frames (it carries the last measured speed 0.3 s, then 0),
   reverse is kept, and the board's flow under 0.3 px counts as standing (`TravelVO`). On this run it changes
   almost nothing; it matters for manual runs with reverse.

Tested and **not** used:
- **Yaw corrected for the parallax of the car's own motion** (epipolar, 1-DoF + pitch, `yaw_epipolar`). It is
  exact on synthetic scenes (tests). On the real run it over-corrects: −10.6 deg a lap against +4.1 without it. The
  0.7 cm a frame is too short a baseline for room points 1-3 m away.
- **A lens focal-length scale.** Fitted on the first half of the run, the heading wanted ×1.017. On the second
  half, ×1.0 was better (−1.5 deg a lap against about −7). That is noise, not a lens error, so the lens is
  left as calibrated.

## Results (run 12:49 against the phone, 30 s, 6.34 m, 970 deg of turning)
| variant | distance error | turn (true 970°) | heading error per real lap (median of 91 overlapping windows, see note) | final drift | drift over 1 m, median / p90 | drift over 2 m, median |
|---|---|---|---|---|---|---|
| baseline (original) | −9.2 % | 1024° | +13.4° | 6.7 % | 9.8 / 15.9 % | 8.2 % |
| + measured camera position | −9.2 % | 1024° | +13.4° | 6.7 % | 9.9 / 15.9 % | 8.2 % |
| + forward 15-30 cm ahead | +2.2 % | 1024° | +13.4° | 6.1 % | 7.7 / 13.8 % | 6.8 % |
| + one fisheye lens | −0.9 % | 998° | +4.1° | 5.8 % | 7.4 / 12.4 % | 6.0 % |
| **improved** (+ camera only) | **−0.8 %** | **998°** | **+4.1°** | **5.7 %** | **7.4 / 12.4 %** | **6.0 %** |
| (epipolar, not used) | −1.2 % | 948° | −10.6° | 3.6 % | 8.8 / 15.5 % | 9.4 % |

**Note on the "91".** The phone video holds 6.34 m and 970° of turning: about 2.6 laps of 2.475 m. The 91 are
start points (every few frames) whose car comes back to the same board point (±1 cm) after one lap; the windows
overlap, so they are **not 91 laps** and not independent: in 30 s there are only about 1.6 independent laps
(2.6 laps minus the one lap each window spans). The median over them is a smoothing of the same ~2.6 laps.
The worst window (25°) is above the 18° goal; the goal is met by the median only.

Calibration half (car time 3.85-18.85 s), where the decisions were made, against the test half (18.85-33.85 s):
| | half | distance | final drift (3.1-3.2 m) | 1 m drift median / p90 | heading per lap |
|---|---|---|---|---|---|
| baseline | calibration | −8.8 % | 3.5 % | 9.4 / 13.6 % | +17.6° |
| baseline | test | −9.5 % | 3.1 % | 7.0 / 15.0 % | +8.0° |
| improved | calibration | +0.1 % | 3.0 % | 5.4 / 10.0 % | +5.6° |
| improved | test | −1.4 % | 3.6 % | 9.8 / 12.0 % | −1.5° |

Also checked with the car's camera alone on the same run: 10 returns to the same view (whole-image SIFT, ≥ 80
inliers) give +7.2° a lap (baseline +21°), and a lap distance of 2.435 m (phone: 2.475 m).

Manual run 13:01 (no phone video: plausibility only):
- Standing (0-2 s, 28.5-30.5 s, 64-67.5 s): 0.0 cm and ≤ 0.2° in both versions.
- Reverse with the wheel full left (38-43 s; the command log shows speed 0): −26.5 cm and −129° (a right turn,
  as it should be) in both versions.
- Full right circle at speed 30: baseline 34 cm for 373°, a radius of 5.2 cm, impossible for this car.
  The improved 7.9 cm first reported here was **wrong**: its window (43.7-47.7 s) did not match the full-lock
  stretch. Corrected below.

### The turn radius (checked again, 2026-12-30)
Only the stretches where the wheel was really at full lock (from `telemetry.csv`), the true turn from the car's
camera itself (the end frame matched to the start frame, SIFT + homography, 115-139 inliers):
| | full lock (s) | true turn (camera) | improved turn | improved distance | radius (rear axle) |
|---|---|---|---|---|---|
| right circle (wheel 100, speed 30) | 43.74-47.60 | −375.6° (43.5-48.2) | −352° in the stretch, −379.5° whole | 60.4 cm | **9.8 cm** |
| left circle (wheel 0, speed 30) | 75.74-80.30 | +348.4° (75.6-81.5) | +312° in the stretch, +352.9° whole | 54.6 cm | **10.0 cm** |

- The heading agrees with the camera's own return within 4.0-4.5° a circle (1 %).
- The tape measurement (`car_calibration`, circle.json): diameters of the rear axle's centre 23 cm (full left),
  19-20 cm (right): radii 11.5 and 9.5-10 cm. The odometry's 9.8 (right) and 10.0 (left) agree on the right and are
  13 % short on the left. The distance, not the angle, is the weak part in a spin: the ground band stalls for
  about 0.2 s twice in each circle (at 137°/s the board ahead is blurred), so the radius is a lower bound.
- The **13 cm** of the manufacturer's / collected table is a different point: the outer front wheel. With the rear
  axle at R, the outer front wheel turns at sqrt((R + track/2)² + wheelbase²) = sqrt((10 + 1.35)² + 4.4²) = 12.2 cm
  (right) and sqrt((11.5 + 1.35)² + 4.4²) = 13.6 cm (left). So 13 cm and ~10 cm are the same car.
- The phone run (autonomous, wheel ≤ 5 for 0.6 s at 13.8 s and 19.0 s) gives 16.1-16.5 cm: the steering there was
  still swinging to the lock (the command reaches the wheels ~0.5 s late), not a steady circle.

### The yaw method of the parallel research (`research/yaw-accuracy-audit`, ChatGPT), on the same frames
`tools/odometry_yaw_audit.py` run on the existing videos, same frames (`commands_path`, processed frames), the same
fixed sync (3.85 s), no closure. Three yaw estimates from the same tracks: the current median, the median after a
forward-backward check, and a robust 3-D rotation fit (separates the camera's tilt from the yaw).
| run 12:49 vs phone | available | total (true 970°) | calibration half (461°) | test half (509°) | 1 s windows MAE / p90, test half |
|---|---|---|---|---|---|
| current median | 95.9 % | +992° (+2.3 %) | +474° (+3.0 %) | +515° (+1.2 %) | 7.34 / 13.19° |
| + forward-backward | 97.2 % | +993° (+2.4 %) | +474° (+3.0 %) | +516° (+1.2 %) | 7.34 / 13.17° |
| 3-D rotation fit | 98.5 % | +989° (+2.0 %) | +472° (+2.5 %) | +515° (+1.0 %) | 7.30 / 12.80° |

Manual run 13:01, against the camera's own return: right circle −375.6° → median −381.0°, rotation fit −380.7°;
left circle +348.4° → +352.9° / +352.5°. Standing 0.5-10.9 s (raw flow, no standstill gate): −9.6° / −8.6°.

**Decision: not put in.** The rotation fit is better by 0.3-0.5 % of the turn (3-4° over 970°) and by 0.04° in the
local windows: smaller than the ground truth's own error (the phone heading is the direction of travel, ±6° in
0.2 s windows for every method: the error there is the reference, not the method). The left/right halves of the
room agree to 0.16° a frame (p90 0.39°), so the tilt it removes is small on this car. It stays in the research
branch; it can be tried again when there is a ground truth finer than the method.

![baseline vs improved against the phone](img/odometry_vo_compare.png)

### Against the goal (drift < 5 %, median < 3 %, heading < 18° after a real 360°)
- Heading after a real lap: **met**. Median +4.1° (phone) and +7.2° (car camera only), against 18°. The
  worst single lap is 25° in the phone test, partly the phone's own heading noise, and 8.2° in the camera test.
- Distance per lap: −1.1 % (median of the 91 overlapping one-lap windows: about 2.6 laps of data).
- Drift: **not met yet** over 1-2 m stretches (median 6-7 %). Over 3 m halves it is 3.0-3.6 %, and over the whole
  6.3 m it is 5.7 %. The local error is noise (the forward flow ±6 % per metre, the heading ±11° per metre,
  part of which is the ground truth itself). Most of the error left is not a bias.
- One run with a phone video is all the ground truth there is: the numbers above are from 30 s of driving.

## The manual recording (fixed)
`simulator/app/telemetry/recorder.py` clipped the speed to 0-100, so reverse (S key) was saved as 0 in
`telemetry.csv`. With reverse on (manual driving of the real car), the recorder now keeps the sign:
`RaceRecorder(signed_speed=...)`, set by the web session from `allow_reverse`. Races still log 0-100.

## Live in the app (the city app's map card), version 2 (2026-12-30 evening)
`go.py city` (and `go.py city-try`): the map card has **City / Live Odometry** and **Reset map**. One map only
(the comparison Haim / Improved / Both was removed from the app; the research variants stay in the code).

**Why the driving got worse in run 14:46, and the fix.** As two threads in the drive's own process the two maps
shared Python's lock (GIL) with the drive loop: the drive's step went from 49 ms (09:49) to 63 ms (p95 69 -> 128 ms),
the lane enhancer from ~9 to 20 ms, 47 % of the frames processed, the lane LOST 70 % of the time. On a replay at
25 fps: no map 38 ms, one map 40 ms, two maps 43-47 ms (p95 up to 75). Now the odometry runs in a **process of its
own, at low priority**, fed through shared memory, and draws its own map: on the same replay the step is the same
as with no map (57-58 vs 58-62 ms on that machine state), 399/400 frames measured. Run 15:09 (with it): LOST 0 %,
enhancer 13 ms.

**Every camera frame.** The odometry now gets every frame from the camera reader (`FrameReader` calls the
pipeline's optional `on_camera_frame`), not only the frames the drive had time for. Run 15:09, heading against the
camera's own returns to the same view (2, 3, 4 and 8 laps by distance):
| frames the odometry got | heading error per lap |
|---|---|
| the 47 % the drive processed (as before) | +21 to +34° |
| every frame | +6.8 to +8.1° (goal < 18°) |
While standing (2 s in that run) the heading moved 0.2°, so people moving in the room do not turn the map while the
car stands; on the 12:49 run the left and right halves of the room agree to 0.16° a frame (p90 0.39°).

**Lap learning and visual localization (Haim's, now on).** First lap: the path is learned and closes only at a
visual return (whole-image SIFT match to a keyframe of that lap, inliers >= 28); then a bank of visual landmarks
(~every 35 cm) re-anchors the car on the learned lap. No board scaling, no forced closure. The RAW odometry (the
same frame-by-frame steps, never corrected) is kept apart: the speed, turn rate, frame turn and distance come from
it (no jumps), the app shows its gap to the localized map ("Raw drift"), and `odometry_raw.csv` (raw + map, per
frame) is saved in the run folder. A fix moves the drawn car over 0.5 s (the map's own pose moves at once).
Run 12:49 against the phone (`tools/odometry_loop.py`):
| | final drift | position error after the lap is learned, median / p90 / end | heading error, median / end | heading after a real 360°, median |
|---|---|---|---|---|
| raw odometry | 5.59 % | 22.0 / 32.2 / 35.4 cm | 17.0 / 26.3° | 6.8° |
| localized map | **1.91 %** | **7.7 / 18.1 / 12.1 cm** | **9.8 / 18.0°** | **3.4°** |
The localized map has jumps (up to 27 cm in one fix; 50 cm drift p90 37 %): local segments are worse, the whole
lap is much better. The lap learned: 2.71 m (12:49) and 2.30 m (15:09), against about 2.4-2.5 m (camera returns:
2.386 m a lap in 15:09).

**The arc step** (research/vo-arc): each frame's step as an arc about the rear axle (`RoomMap.arc_motion`, on for
the live map, variant "arc"). Phone run 12:49: final drift 5.72 -> 5.59 %, 2 m 5.99 -> 5.78 %, 1 m 7.41 -> 7.48 %,
50 cm 9.81 -> 10.01 %. A small gain at long range in every window, the correct kinematics; kept. The ground yaw
fusion of that branch was mixed (worst lap 42.6 -> 44.2°): not used.

**The speed.** Against the phone (12:49): median 19.9 cm/s true, 20.1 measured (+1 %). Run 15:09 at motor command
10-14.5 %: median 18-19 cm/s, p90 24-27 cm/s; the camera's lap returns every ~12 s on a ~2.4 m lap agree
(about 20 cm/s). 29 cm/s at 13 % is a short peak (the car speeds up after a stop or in a straight), not the usual
speed; the command percent is not a speed.

**In the app now:** speedometer (cm/s from the camera; D / R / P; "n/a" when not measured), heading dial from the
start, turn rate, the frame's turn, total turn, steering (estimated from the turn and speed, wheelbase 4.4 cm),
turn radius, distance, position, map state (learning / lap, fixes), raw drift, the stop reason, confidence.

## How to run
```
.venv\Scripts\python tools\odometry_gt.py PHONE.mp4                              # ground truth (scoring only)
.venv\Scripts\python tools\odometry_eval.py track outputs\RUN --variant baseline  # or params / band / fisheye / improved / epipolar
.venv\Scripts\python tools\odometry_eval.py compare outputs\odometry\eval\odo_RUN_improved.csv outputs\odometry\gt\gt_PHONE.csv --label improved
.venv\Scripts\python tools\odometry_laps.py outputs\RUN ODO_A.csv ODO_B.csv       # check with the car's camera only
.venv\Scripts\python tools\odometry_audit.py outputs\RUN                          # frames, times, repeats, standstill
```
Tests: `tests/test_odometry_vo.py`, `tests/test_odometry_audit.py`, `simulator/app/tests/test_recorder.py`.

## Next
1. Done: the live map in the app with lap learning and visual localization (above). Next: the lap length on a run
   with a phone video (247.5 cm is a check, never a value to tune to), and smaller jumps at the fixes.
2. More ground truth. The original phone files (the stickers then give the exact rear axle and heading), and
   phone videos of the manual tests (straight, reverse, circles). With one 30 s run, a calibration/test split
   is thin.
3. The local noise: a fit over the whole band instead of the median of a few points, and the dash ends
   (4.28 cm apart on the old board; to be measured on this board) as a check on the distance.
4. Only after the map is shown to be right: driving by the map (`tools/pink20`).
