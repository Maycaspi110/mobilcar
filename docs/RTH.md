# Return to Home (RTH), stage 1: shadow mode (2027-01-01)

The car remembers where it started and can find its way back, with its own camera only: no GPS and no outside camera.
Code: [src/mobilcar/home.py](../src/mobilcar/home.py), run inside the live odometry process
([tools/odometry_live.py](../tools/odometry_live.py)). **Shadow mode:** RTH computes the speed it would send and shows it
in the app, but sends nothing to the car. The lane detector steers. Lights, pedestrians, objects and the emergency stop are
untouched.

## What it does
1. **Home.** Home is set at the first frame, or by Set Home (allowed only while the car stands). In the raw odometry it is
   X = 0, Y = 0, heading 0; it is also kept as the map's pose, in the map's frame. It stores 4 reference views (SIFT features)
   at 0, 3, 6 and 9 cm of travel. Home never moves by itself.
2. **Home Detected.** A pass of home is counted only when all of these hold:
   - a home view matches: ≥ 40 RANSAC inliers, with the view turned ≤ 20°;
   - the car is driving forward;
   - it has driven about a lap since the last pass: ≥ max(1 m, 60 % of the learned lap) and ≥ 3 s;
   - the raw turn since the last pass is a whole number of turns (±25 %);
   - the car is near home: ≤ 40 cm along the learned lap, or ≤ 60 cm in raw position before the lap is learned.

   Heading alone never counts as a pass, and each pass is counted once, at its inlier peak. Each pass stores the raw turn
   error and the raw closure (both before any map correction), plus the corrected pose's errors.
3. **Return Home.** It finds the distance left along the learned lap, in the driving direction; it never cuts across the
   board. It keeps the drive's speed, slows down over the last 40 cm, and stops at the stopping distance
   (speed × (0.3 s delay + 0.15 s) + 2 cm).
   - The stop needs the camera. If the camera does not see the home view at the map's arrival point, the car crawls on, at
     most 25 cm, until the home view peaks.
   - The app shows Home Reached with the estimated error; if the camera never sees home, it shows "Home not confirmed".
4. **Relocalization.** It starts when the map is not trusted: no visual fix for 2 s, off the lap, or the heading is off.
   - The current frame is compared with the lap's landmarks. A place counts as recognised after 3 matches that agree:
     moving forward, with the same heading.
   - During a return, the car crawls at most 50 cm on the lane, or stops at once if there is no lane. After 4 s stopped
     without recognising a place, the app shows Localization Lost and the car stays stopped.
   - It never drives blind and never reverses on an estimate.

## Automatic home (2027-01-01, second step)
The car is put down anywhere on the track, on a straight or in a turn, and started. Where it started is home, learned
anew in every run. There are no markers, no QR, no GPS, no outside camera and no manual setting.
- **Home data:**
  - (0, 0) and heading 0 in the raw odometry;
  - 4 camera views (SIFT features) from the first 9 cm;
  - the road's shape: the raw heading over the first 40 cm.
- **A return is counted when all of these hold:**
  - the camera sees a home view (≥ 40 inliers, the same direction);
  - the car is driving forward;
  - the raw heading has turned a whole number of times (±25 %);
  - the raw position is near the start, within a drift bound that grows with the distance driven (25 %, at least
    20 cm); or, once a lap is learned, the car is ≤ 40 cm from home along it;
  - after the view's peak, the heading over the next 40 cm matches the road's shape after home (RMS ≤ 35°).
- **Not used:** heading 0° alone, and any fixed distance or time.
- **The first return can be found at the end of the first lap**, before the map has learned the lap.
- **The map:** the house is drawn where home is, and a green ring with "Home Detected (n)" marks each verified return.
  While the road's shape is being checked, the app says so.

### Test with artificial starts ([tools/home_eval.py](../tools/home_eval.py))
- **Starts:** in each recorded run, 4 frames on straights and 4 in the middle of turns are treated as if the car had been
  put down there. From each, a fresh odometry with no prior map and no future frames runs for 2.4 laps.
- **Reference (scoring only):** the same run replayed from its first frame, localized on the lap it learned. It uses the
  future, and it comes from the car's own camera, not an outside measurement.
- **Scoring:**
  - a hit is a return detected within 25 cm along the lap;
  - a miss is a true return with no detection;
  - a false detection is one more than 25 cm from any true return. Those seen here were real returns detected 28 to 39 cm
    off; each counts as both a miss and a false detection.
- **Calibration and test were kept apart:** the road-shape tolerance was set on run 18:32 only, and the other runs are
  the test.

| runs | starts | true returns | found | missed | false | first lap | error (cm): median / p90 / max |
|---|---|---|---|---|---|---|---|
| 18:32 (calibration) | 8 | 16 | 16 (100 %) | 0 | 0 | 8/8 | 2.0 / 5.3 / 17.9 |
| 6 test runs | 44 | 81 | 65 (80.2 %) | 16 | 3 | 35/44 | 4.0 / 13.4 / 19.0 |
| test without 17:16 | 36 | 68 | 62 (91.2 %) | 6 | 2 | 33/36 | 4.0 / 13.0 / 17.1 |

Per test run:

| run | found | missed | false | first lap | median error (cm) |
|---|---|---|---|---|---|
| 31-12 18:34 | 16/16 | 0 | 0 | 100 % | 6.2 |
| 30-12 18:05 | 16/16 | 0 | 0 | 100 % | 4.9 |
| 30-12 12:49 | 4/4 | 0 | 0 | 100 % | 4.5 |
| 30-12 15:09 | 14/16 | 2 | 2 (at 28 and 39 cm) | 87.5 % | 3.6 |
| 30-12 15:56 | 12/16 | 4 | 0 | 75 % | 2.0 |
| 30-12 17:16 | 3/13 | 10 | 1 (at 32 cm) | 25 % | 4.0 |

- **Straights and turns:** starts on straights were found 35 of 41 times, starts in turns 30 of 40.
- **Sign of the error:** the mean signed error is −0.4 cm, so there is no bias.
- **Run 17:16:** the car kept losing the lane, and the raw heading measured only 0.26 of a turn for a whole lap. There, the
  whole-turn test stops the detection, so the result is misses, not false detections.
- **Run 15:09:** the reference itself is weak (its map was 35 to 58 cm from home in the first check).

## App
The Live Odometry card has:
- Return Home / Set Home / Cancel buttons;
- a house icon on the map;
- rows for the home state (Learning / Tracking / Home Detected / Returning Home / Relocalizing / Home Reached / Lost), the
  distance to home along the lap, the verified returns, the home confidence and the RTH command (marked *shadow*).

## Report
`report.html` has a Return to Home section. It keeps the raw odometry, the corrected pose and outside references apart:
- Raw Loop Closure Drift and the raw heading error;
- Home Position Error and heading error of the corrected pose;
- returns, with their time, distance and error;
- relocalization attempts and how many found a place.

## Checks
- **Unit and closed-loop tests.** [tests/test_home.py](../tests/test_home.py) has 12 tests. They simulate a car on a
  learned lap, with the pipeline delay and the roll-out after a stop.
- **Simulation grid.** 36 returns: true delay 0.3, 0.4 and 0.5 s (the model assumes 0.3), speeds 12, 20 and 30, and 4
  starting points. All 36 reached home, stopping 0.7 to 2.1 cm before it (the 2 cm margin), and all were confirmed by the
  camera. The ASG4 board simulator has no room scenery, so the SIFT matching cannot be tested in it.
- **Recordings.** Replayed with [tools/home_replay.py](../tools/home_replay.py), every frame, with Return Home pressed once a
  lap. The recorded car never stopped, so each return is scored where it would have stopped: the stop command's place plus
  the predicted stopping distance, against the next home-view peak. This is the same camera, not an outside reference.

  | run | home passes | returns | return error vs the camera (cm, + = past home) | raw closure per pass (cm) | corrected position error (cm) |
  |---|---|---|---|---|---|
  | 30-12 18:32 | 4 | 3 | −0.3, −2.0, −5.3 | 4.8 → 33.3 | 2.8 - 8.2 |
  | 30-12 12:49 | 2 | 1 | −3.4 | 19.9, 42.5 | 19.9, 3.3 |
  | 30-12 15:56 | 8 | 3 | +9.7, +12.0 (not confirmed), +11.7 | 38.6 → 109.4 | 14.2 - 47.3 |
  | 31-12 18:34 | 10 | 8 | +2.5 to +6.9 (1 not confirmed) | 10.5 → 105.0 | 4.0 - 10.7 |
  | 30-12 15:09 | 10 | refused | home 45 cm off the learned lap | 28 → 73 | 35 - 58 |
  | 30-12 17:16 | 2 | refused | home 34 cm off the learned lap | 58, 69 | 54 - 58 |

  - **Return error:** 15 returns had a camera reference. Median +5 cm, maximum 12 cm, 8 of 15 within 5 cm, and 14 of 16
    returns confirmed by the camera.
  - **Before the camera stop was added:** 18:34 stopped 9 to 16 cm short of home, and 15:56 stopped 14 to 22 cm short.
  - **Relocalization:** among the episodes of 1 s or longer, 10 of 49 recognised a place by themselves; the map recovered
    on its own in most of the others. In 15:09, 0 of 12 were recognised.
  - **Cost and effect on the existing odometry:** the replays show RTH adding 2.5 to 8 ms a frame on average. With RTH
    installed, odometry_raw.csv and the two lap files of 18:32 came out byte-identical.

## Known limits
- **Shadow only.** Nothing stops the real car at home yet. A physical mode must be added after validation; it is not in this
  stage.
- **Home off the lap.** If home is more than 15 cm off the learned lap, Return Home is refused. This happened in 15:09 and
  17:16.
- **Overshoot.** With the camera stop, the car ends about 5 cm past home on average.
- **Relocalization.** Against landmarks alone it recognised a place in only about one episode in five. Most of the time the
  map's own visual fixes recover it.
- **Cost.** RTH adds a few ms a frame to the odometry process, which takes back part of the earlier speed-up.
