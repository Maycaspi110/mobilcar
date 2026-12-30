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
| variant | distance error | turn (true 970°) | heading error per real lap (91 returns to the same board point ±1 cm) | final drift | drift over 1 m, median / p90 | drift over 2 m, median |
|---|---|---|---|---|---|---|
| baseline (original) | −9.2 % | 1024° | +13.4° | 6.7 % | 9.8 / 15.9 % | 8.2 % |
| + measured camera position | −9.2 % | 1024° | +13.4° | 6.7 % | 9.9 / 15.9 % | 8.2 % |
| + forward 15-30 cm ahead | +2.2 % | 1024° | +13.4° | 6.1 % | 7.7 / 13.8 % | 6.8 % |
| + one fisheye lens | −0.9 % | 998° | +4.1° | 5.8 % | 7.4 / 12.4 % | 6.0 % |
| **improved** (+ camera only) | **−0.8 %** | **998°** | **+4.1°** | **5.7 %** | **7.4 / 12.4 %** | **6.0 %** |
| (epipolar, not used) | −1.2 % | 948° | −10.6° | 3.6 % | 8.8 / 15.5 % | 9.4 % |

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
- Full right circle at speed 30 (43.7-47.7 s): baseline 34 cm for 373°, a radius of 5.2 cm, impossible for this car.
  Improved 50 cm for 364°, a radius of 7.9 cm.

![baseline vs improved against the phone](img/odometry_vo_compare.png)

### Against the goal (drift < 5 %, median < 3 %, heading < 18° after a real 360°)
- Heading after a real lap: **met**. Median +4.1° (phone) and +7.2° (car camera only), against 18°. The
  worst single lap is 25° in the phone test, partly the phone's own heading noise, and 8.2° in the camera test.
- Distance per lap: −1.1 % (median of 91 laps).
- Drift: **not met yet** over 1-2 m stretches (median 6-7 %). Over 3 m halves it is 3.0-3.6 %, and over the whole
  6.3 m it is 5.7 %. The local error is noise (the forward flow ±6 % per metre, the heading ±11° per metre,
  part of which is the ground truth itself). Most of the error left is not a bias.
- One run with a phone video is all the ground truth there is: the numbers above are from 30 s of driving.

## The manual recording (fixed)
`simulator/app/telemetry/recorder.py` clipped the speed to 0-100, so reverse (S key) was saved as 0 in
`telemetry.csv`. With reverse on (manual driving of the real car), the recorder now keeps the sign:
`RaceRecorder(signed_speed=...)`, set by the web session from `allow_reverse`. Races still log 0-100.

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
1. Put the improved channels into the live map: `RoomMapDrive` with `odometry_vo.install(learner, "improved")`,
   display only. Then check that the map closes and that its lap is 247.5 cm without board scaling.
2. More ground truth. The original phone files (the stickers then give the exact rear axle and heading), and
   phone videos of the manual tests (straight, reverse, circles). With one 30 s run, a calibration/test split
   is thin.
3. The local noise: a fit over the whole band instead of the median of a few points, and the dash ends
   (4.28 cm apart on the old board; to be measured on this board) as a check on the distance.
4. Only after the map is shown to be right: driving by the map (`tools/pink20`).
