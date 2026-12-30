# Visual odometry from the car's camera: accuracy report (part 2, the research add-on)

Branch `odometry-vo`, 2026-12-30. This report covers only the lecturer's add-on: the car's motion measured from
its own video. It covers distance, speed (optical flow), angular velocity, accumulated angle, the reconstructed
path and drift. The autonomous driving (part 1) is not changed by this work, and it is not scored here. The method
and how it was developed are in [ODOMETRY_VO.md](ODOMETRY_VO.md). The open items of part 1 are in
[TASKS_PART1.md](TASKS_PART1.md).

Every number comes from recorded runs. The rules for this report:
- The odometry was replayed over **every** camera frame, through the same code as the app (`OdometryCore`,
  [tools/vo_replay.py](../tools/vo_replay.py)).
- Nothing is corrected after the fact. Nothing is scaled to a reference, and no lap is forced to 360° or to a
  length.
- The **raw** odometry (frame to frame, never corrected) and the pose **after the visual fixes** (the learned lap
  and its landmarks) are scored separately.
- Every number in the tables is produced by [tools/vo_report.py](../tools/vo_report.py) (raw output:
  `outputs/odometry/report/vo_report.json`).

## 1. Setup

**The car and the board** (May's ruler, `config/odometry/car.json`):
- a mini FPV car: wheelbase 4.4 cm, length 6.8 cm;
- a fisheye camera 3.2 cm high and 3.5 cm ahead of the rear axle, 640 × 360 at about 25 frames a second;
- a pink board of 70 × 100 cm with a two-lane road. The road is 11.7 cm between its solid lines (12.3 cm from line
  centre to line centre), and the dashes repeat every 4.2 cm.

**The data used.** All runs are from 2026-12-30.

| run | what | length | reference | role |
|---|---|---|---|---|
| `run_20261230_124940` (12:49) | autonomous laps | 37.6 s, 3.0 turns | overhead phone video 12.51.05 (30 s, 60 fps) | **calibration**: the method's choices were made on it |
| `run_20261230_150948` (15:09) | autonomous laps | 150 s, 7 verified laps | the camera's returns to the start view | test (also used to choose how a lap ends, see §6) |
| `run_20261230_155635` (15:56) | autonomous laps; picked up by hand at 18-26 s | 140 s, 6 verified laps | the same | test (as 15:09) |
| `run_20261230_183217` (18:32) | autonomous, 5 laps | 73.5 s, 12.3 m | the same | **held out**: recorded after every choice was made |
| `web_manual_20261230_182731` | the car standing, no command | 23.7 s | truth = no motion | held out |
| `web_manual_20261230_182756` | manual pushes forward and back on the left straight | 64.8 s | overhead phone video 18.30.36 (34 s, 60 fps) | held out |

**Recordings check.** All the recordings were saved, including the last run (18:32, after the app hung on
"not connected" at Finish Drive):
- `original.mp4` reads to its last frame (1797 of 1797);
- `commands.csv` holds 1794 rows (1.45-73.49 s), and `timing.csv` covers the same span;
- the live odometry files are saved, and they match the app's screen.

Not used:
- phone video 18.30.28 (9 s): it shows only a corner of the board;
- phone video 17.26.24: the board is not in full view, so it cannot be rectified;
- run 17:16: no phone video of it.

There is no phone video of the standstill test or of the 5 laps.

## 2. Method

### 2.1 The odometry
One step per camera frame *k*, in the rear-axle frame: x forward, y to the left, yaw positive to the left.

**Heading.** Features of the room above the horizon are matched between frames *k−1* and *k*. Each feature is turned
into a level ray through the fisheye model (S13b checkerboard: f 286.8 px, centre (314.05, 169.05), k1-k4). The
heading step is the median of the change in the rays' bearing:

  Δψₖ = median_i [ atan2(bᵢ,ₖ,ₓ, bᵢ,ₖ,₂) − atan2(bᵢ,ₖ₋₁,ₓ, bᵢ,ₖ₋₁,₂) ]

**Forward travel (optical flow).**
- Board points 15-30 cm ahead are tracked with pyramidal Lucas-Kanade, checked forward and backward.
- They are projected to the ground (camera 3.2 cm high).
- The step is the median over the points: Δsₖ = median_i (pᵢ,ₖ₋₁ − R(Δψₖ)·pᵢ,ₖ)ₓ.
- A board flow under 0.3 px counts as standing (Δs = 0).
- A step outside −3 … +5 cm is refused.
- Reverse is kept. No speed command is used.

**Integration.** Each step is an arc about the rear axle, with lateral offset l = Δs·tan(Δψ/2):

  xₖ = xₖ₋₁ + Δs·cos ψ − l·sin ψ,  yₖ = yₖ₋₁ + Δs·sin ψ + l·cos ψ,  ψₖ = ψₖ₋₁ + Δψₖ

**Signals.**
- Distance D = Σ max(Δs, 0) (the app's counter). In the straight test, reverse is counted with its sign.
- Speed v = (the displacement along the heading over the last 0.5 s) / 0.5 s.
- Angular velocity ω = (ψ(t) − ψ(t−0.5 s)) / 0.5 s.
- The accumulated angle is Σ Δψ, never wrapped.

**After the visual fixes.**
1. On the first lap, the car learns the lap (keyframes along the path).
2. After that, a view that matches a keyframe moves the pose. The pose moves by a Kalman-style update, and a fix
   more than 3 σ away is refused.

The raw pose never gets these fixes.

### 2.2 The references and their limits
1. **Overhead phone (12:49).** It is the only outside reference for the position.
   - Each frame is mapped to the board in cm by a homography. The board's four edges give the 70 × 100 cm corners.
   - The car is the non-pink blob.
   - It scores the position, the path length and the speed well. It scores the heading only to about ±6° over
     short windows, because the heading is the direction of the blob's motion.
2. **The camera's return to the start view** (SIFT + RANSAC homography, ≥ 40 inliers, the view at most 20° from the
   start view). The true turn of a lap is 360° × n + (the view's rotation at this return − at the last one).
   - It is the same camera in the same room, but not the odometry's frame-to-frame chain. So an error that builds
     up frame by frame shows in full.
   - The lens model enters only through the ≤ 20° residual rotation.
   - The return's place along the track is only approximate. So the lap length and the closure distance carry a
     few cm of place error. The angle does not.
3. **Standing still.** The truth is zero.
4. **Overhead phone (18:30:36), straight pushes.** The phone was held by hand and moves. Every frame is mapped to
   one reference frame by a SIFT homography of the board's lines, with the car masked out, and the car is tracked
   in the reference frame.
   - The scale comes from the road's width (110.5 px / 12.3 cm = 8.98 px/cm) and the dash period
     (39.5 px / 4.2 cm = 9.40 px/cm). Both were measured on this board in the rectified view of 12:49. The mean
     9.19 px/cm is used; the two cues differ by **±2.3 %**.
   - The time offset comes from the correlation of the two velocity curves: 19.27 s, r = 0.94.
   - The phone gives no reliable heading in this test.

### 2.3 Metrics
| metric | definition |
|---|---|
| distance error | (D_odo − D_ref) / D_ref |
| speed error | v_odo − v_ref, 0.2 s windows, where the car moves (reference > 3 cm/s); RMSE, mean, SD |
| angular-velocity error | ω_odo − ω_ref, both from the heading over 0.3 s windows |
| lap angle error | raw turn between two returns − true turn (above) |
| ATE | ‖p_odo(t) − p_ref(t)‖, start-aligned (start point + the first 10 cm of direction, no scale); also after the best rigid fit (rotation + shift, no scale) |
| RPE over D (1 m, 2 m) | both segments put on the same start point and direction; end-point error / D (%), and heading change error (°). "Overlapping": every start; "independent": back-to-back segments only |
| end drift | final position error / path length |
| lap closure | ‖p(return) − p(previous return)‖: the place should repeat; an upper bound on the drift over that lap, including the return's place error |

## 3. Results

### 3.1 Standing still (23.7 s, 577 frames, held out)
| | raw | after fixes |
|---|---|---|
| distance | 0.0 cm | 0.0 cm |
| position drift (end / max) | 0.0 / 0.0 cm | 0.0 cm |
| heading drift (end / max) | 0.006° / 0.007° | same |
| speed shown | 0.0 cm/s on every frame | |

This is the expected result, by design. The standing gate (board flow < 0.3 px) zeroes the travel. The heading
drift is what the room's features give on their own: 0.006° in 23.7 s.

![standing and straight pushes](img/vo_stand_straight.png)

### 3.2 Straight pushes: distance and speed against the overhead phone (held out)
The camera's distance is signed and includes the roll after each command. The phone measures along the straight
in the reference frame. Scale uncertainty: ±2.3 %.

| push | phone (cm) | camera (cm) | error (cm) | error (% of the magnitude) | phone mean speed (cm/s) | camera mean speed (cm/s) | peak, phone / camera (cm/s) |
|---|---|---|---|---|---|---|---|
| 1 forward | 31.4 | 25.0 | −6.5 | **−20.6 %** | 15.0 | 11.9 | 33.0 / 23.8 |
| 2 reverse | −31.6 | −31.2 | 0.3 | −1.0 % | 7.5 | 7.4 | 13.8 / 14.8 |
| 3 forward (short) | 3.5 | 3.5 | 0.1 | +2.4 % | 5.7 | 5.9 | 8.5 / 7.1 |
| 4 forward | 33.3 | 25.1 | −8.3 | **−24.8 %** | 20.8 | 15.7 | 36.4 / 32.9 |
| 5 reverse | −41.9 | −43.8 | −1.9 | +4.4 % | 7.0 | 7.3 | 11.5 / 14.3 |
| 6 forward | after the end of the phone video | 35.1 | | | | | |

The mean speed is taken over the time the phone shows motion (> 2 cm/s).

- Over the whole push test, 0.2 s windows where the car moves (n = 158): the speed error is mean −1.5, median −0.7
  and SD 5.2 cm/s, so the **RMSE is 5.4 cm/s** (the phone's RMS speed is 14.4 cm/s).
- **The slow reverse pushes (7 cm/s) are accurate:** −1.0 % and +4.4 %. So is the short push: +2.4 %.
- **The fast forward bursts are undercounted by 21-25 %.** Both are pushes from a standstill with peaks of
  33-36 cm/s; there the camera sees 24-33 cm/s.

The cause is not proved. It fits the blur of the board 15-30 cm ahead at more than about 1.2 cm a frame. In
autonomous driving at a steady ~20 cm/s the distance is right (§3.3).

**The ruler.** May measured the pushes with a ruler (40 or 50 cm). It is not recorded which value goes with
which push, so the ruler is not used here. The phone gives 31-42 cm for the long pushes. That fits neither value
well, so the ruler values need to be confirmed (see §7).

**Heading on a straight.** The camera reports −5° on each forward push and +9° to +13° on each reverse push. The
phone shows a sideways shift of only −0.4 to +3.0 cm over 31-42 cm, but it gives no heading of its own in this
test. So the heading error on a straight is not measured here. The net raw turn over the whole test is +3.8°.

### 3.3 The phone run 12:49 (30 s, 6.34 m, 970° of turning; calibration data)
| | raw | after fixes |
|---|---|---|
| path length: phone 6.34 m, camera | 6.29 m (**−0.7 %**) | the same (fixes do not change the distance) |
| speed (0.2 s, n = 744): median phone / camera | 19.8 / 20.1 cm/s | |
| speed error: mean / SD / **RMSE** / max | −0.3 / 6.4 / **6.4** / 42 cm/s | the same |
| angular velocity error (0.3 s, n = 585): mean / SD / RMSE | 0.6 / 32.5 / **32.5 °/s** (the phone's RMS rate is 55 °/s) | 0.2 / 32.7 / 32.7 °/s |
| total turn: phone 970.1° | 997.6° (+27.5°, **+2.8 %**, about +10° a turn) | 987.9° (+17.8°) |
| ATE start-aligned: mean / median / RMSE / max | 15 / 11 / 19 / 40 cm | **7 / 6 / 9 / 25 cm** |
| ATE after a rigid fit: mean / RMSE / max | 10 / 11 / 23 cm | 7 / 8 / 20 cm |
| RPE 1 m, overlapping (n = 610): median / mean / max | 7.9 / 9.0 / 59 % | 9.0 / 13.9 / 155 % |
| RPE 1 m, independent (n = 6) | 3.0, 5.2, 11.2, 15.1, 13.9, 12.8 % | 3.0, 5.2, 1.8, 3.6, 31.4, 4.3 % |
| RPE 2 m, overlapping (n = 507): median / mean / max | 5.2 / 6.2 / 16 % | 5.2 / 6.4 / 45 % |
| RPE 2 m, independent (n = 3) | 4.0, 11.4, 1.4 % | 4.0, 2.5, 11.4 % |
| RPE heading 1 m, overlapping: median / SD | +1.8° / 11.4° | +0.2° / 11.4° |
| RPE heading 2 m, overlapping: median / SD | +4.8° / 10.1° | +0.7° / 9.8° |
| end drift (6.34 m) | 35 cm, **5.6 %**; heading +29.8° | 11 cm, **1.8 %**; heading +20.0° |

![path against the phone](img/vo_path_1249.png)

![speed, angular velocity, distance, accumulated angle](img/vo_signals_1249.png)

**Reading the table.**
- The distance and the mean speed are right to within 1 %.
- The speed error over 0.2 s (SD 6.4 cm/s) is mostly local noise of both signals. The phone's own spikes reach
  50 cm/s.
- The angular-velocity error (RMSE 32 °/s) is dominated by the phone's heading noise in sharp turns, where its
  rate swings to ±200 °/s. Its mean is near 0.
- The raw heading builds up +2.8 % over three turns. That is what makes the raw path rotate in the figure, and
  what gives the 35 cm end error.
- The visual fixes halve the ATE (RMSE 19 → 9 cm) and cut the end drift from 5.6 % to 1.8 %. Over 1 m, though,
  their jumps make the local RPE worse (the 155 % maximum is one jump inside a 1 m window).
- The overlapping RPE values are not independent. The independent windows are only 6 (1 m) and 3 (2 m), too few
  for a firm statistic.

### 3.4 The angle per lap (the camera's returns; 15 laps, back to back, none overlapping)
| run | lap | time (s) | length (cm) | true (°) | raw (°) | **raw error** | error after fixes | raw closure (cm, % of the lap) | closure after fixes (cm) | inliers |
|---|---|---|---|---|---|---|---|---|---|---|
| 15:09 | 1 | 52.1-64.0 | 271 | −370.5 | −361.1 | +9.4° | +0.9° | 8.5 (3.1 %) | 7.5 | 138 |
| 15:09 | 2 | 64.0-75.5 | 262 | −355.4 | −345.5 | +9.9° | −0.5° | 21.4 (8.2 %) | 7.7 | 138 |
| 15:09 | 3 | 75.5-87.4 | 272 | −360.3 | −353.9 | +6.4° | −0.7° | 14.5 (5.3 %) | 7.3 | 103 |
| 15:09 | 4 | 87.4-98.2 | 250 | −345.7 | −336.6 | +9.1° | −0.2° | 21.9 (8.8 %) | 10.7 | 136 |
| 15:09 | 5 | 98.2-112.6 | 272 | −373.0 | −365.0 | +8.0° | −0.5° | 7.4 (2.7 %) | 5.6 | 44 |
| 15:09 | 6 | 112.6-125.0 | 273 | −366.4 | −357.6 | +8.8° | +0.9° | 14.9 (5.4 %) | 2.9 | 80 |
| 15:09 | 7 | 125.0-140.4 | 266 | −349.6 | −349.1 | +0.5° | −1.6° | 11.6 (4.4 %) | 4.5 | 44 |
| 15:56 | 1 | 37.9-49.2 | 264 | −348.3 | −349.7 | −1.3° | −1.3° | 12.7 (4.8 %) | 9.8 | 100 |
| 15:56 | 2 | 49.2-60.7 | 259 | −365.4 | −363.9 | +1.4° | −1.2° | 13.2 (5.1 %) | 1.9 | 80 |
| 15:56 | 3 | 60.7-74.5 | 280 | −368.7 | −368.5 | +0.2° | −0.7° | 12.5 (4.4 %) | 4.4 | 99 |
| 15:56 | 4 | 74.5-111.0 | 269 | −343.8 | −344.8 | −1.0° | +1.1° | 12.3 (4.6 %) | 4.3 | 74 |
| 15:56 | 5 | 111.0-122.5 | 263 | −358.6 | −358.2 | +0.4° | −2.0° | 12.4 (4.7 %) | 2.5 | 68 |
| 15:56 | 6 | 122.5-135.0 | 269 | −367.0 | −366.7 | +0.3° | +0.5° | 7.5 (2.8 %) | 2.1 | 68 |
| 18:32 | 1 | 34.2-48.1 | 258 | −357.9 | −360.3 | −2.4° | +0.1° | 7.3 (2.8 %) | 1.8 | 174 |
| 18:32 | 2 | 48.1-62.2 | 255 | −360.6 | −361.5 | −0.9° | −0.7° | 7.2 (2.8 %) | 3.7 | 146 |

| statistic (15 laps) | mean | median | SD | max |
|---|---|---|---|---|
| raw error, signed | +3.25° | +0.53° | 4.66° | 9.9° |
| raw error, absolute | **4.00°** (1.1 %) | 1.42° | 3.98° | **9.9°** |
| after fixes, absolute | 0.86° | 0.73° | 0.52° | 2.05° |
| raw closure | 12.4 cm (4.7 %) | 12.4 cm (4.6 %) | 4.6 cm | 21.9 cm (8.8 %) |
| closure after fixes | 5.1 cm | 4.4 cm | 2.9 cm | 10.7 cm |

Per run (raw, absolute): 15:09 mean 7.4°, max 9.9° (the camera sees 2.1 % too little turn, lap after lap); 15:56 mean 0.8°, max
1.4°; **18:32 (held out) mean 1.7°, max 2.4°**.

No lap was moved by hand. The one pickup, in 15:56 at 18-26 s, came before the start view was taken.

The errors after the fixes are **not independent** of the reference: the fixes come from the same camera's views
of the same room. They show the map's consistency, not an outside accuracy.

![error per lap](img/vo_laps.png)

**Why the app verified only 2 laps in 18:32, while the map counted 5:**
- **Lap 1 is the learning lap** (it closed at 20.3 s after 2.76 m). Laps are verified against a view taken at the
  **first crossing of the start after learning** (34.2 s). Two laps then end at returns to that view: 48.1 s and
  62.2 s.
- The next return would be at about 76 s, and **the run ended at 73.5 s**.
- The "map lap 5" counts the passes of index 0 of the learned lap: 4.9 turns of heading. That count is not a
  verified lap.

A second check, independent of the app's choice, uses returns to a view taken 0.3 m after the start. It gives
the learning lap too: −0.7° over 16.4 s. It also gives two turns −3.9° (it missed one return) and one turn −1.4°.
These overlap the app's laps, so they are not counted as more laps.

**Why the app's screen showed a mean of 8.5° and a max of 16°.** The live odometry process got only **63 %** of
the camera frames in 18:32 (1123 of 1794; "skipped 663"). Its first lap came out +16.0°. Over every frame, the
same code gives −2.4° and −0.9°. The other runs today: 54 % (17:16), 22 % (17:31), 40 % (18:02), 45 % (18:05).
The screen's "raw drift 73 cm / 13°" is the gap between the raw pose and the map pose, not an error against a truth.
Over every frame that gap is 30 cm / −6.5°.

## 4. Summary
| quantity | reference | measured | absolute error | error (%) |
|---|---|---|---|---|
| distance, 12:49 (calibration) | 6.34 m (phone) | 6.29 m | 5 cm | −0.7 % |
| distance, slow reverse pushes (n = 2) | 31.6, 41.9 cm (phone) | 31.2, 43.8 cm | 0.3, 1.9 cm | −1.0, +4.4 % |
| distance, fast forward pushes (n = 2) | 31.4, 33.3 cm (phone) | 25.0, 25.1 cm | 6.5, 8.3 cm | −20.6, −24.8 % |
| mean speed, 12:49 | 19.8 cm/s | 20.1 cm/s | 0.3 cm/s | +1.5 % |
| speed, 0.2 s windows, 12:49 | phone | RMSE 6.4 cm/s | | |
| speed, 0.2 s windows, pushes | phone | RMSE 5.4 cm/s | | |
| angular velocity, 0.3 s windows, 12:49 | phone | RMSE 32 °/s, mean +0.6 °/s | | (the phone's own heading noise is part of it) |
| total turn, 12:49 | 970° | 998° (raw) / 988° (fixes) | 27.5° / 17.8° | +2.8 % / +1.8 % |
| angle per lap, 15 laps (raw) | camera returns | mean abs 4.0°, median 1.4°, SD 4.0°, max 9.9° | | 1.1 % mean |
| angle per lap, 18:32 held out (raw) | camera returns | −2.4°, −0.9° | 1.7° mean | 0.5 % |
| ATE, 12:49 (RMSE) | phone | raw 19 cm / fixes 9 cm | | |
| RPE 1 m, 12:49 (median, overlapping) | phone | raw 7.9 % / fixes 9.0 % | | |
| RPE 2 m, 12:49 (median, overlapping) | phone | raw 5.2 % / fixes 5.2 % | | |
| end drift, 12:49 | phone | raw 35 cm / fixes 11 cm | | 5.6 % / 1.8 % |
| lap closure, 15 laps (raw) | the same place | mean 12.4 cm, max 21.9 cm | | 4.7 % mean, 8.8 % max |
| standing 23.7 s | 0 | 0.0 cm, 0.006° | | |

## 5. The goals
| goal | result | met? |
|---|---|---|
| heading error < 18° in every lap | raw max 9.9° over 15 laps; 12:49 about +10° a turn against the phone | **met** |
| mean heading error < 7.2° (2 %) a lap | raw 4.0° over all laps; 18:32 1.7°; 15:56 0.8°; 15:09 7.4° | met overall and on 2 of 3 runs; **not on 15:09** (7.4°) |
| mean < 3.6° (1 %) | 18:32 and 15:56 yes; all 15 laps 4.0° | **partly** |
| position drift < 5 % in every segment | raw 1 m windows up to 15 % (independent) and 59 % (overlapping); lap closures up to 8.8 % | **not met** |
| median drift < 3 % | raw RPE 1 m 7.9 %, 2 m 5.2 %; closure median 4.6 %; end drift 5.6 % raw, 1.8 % after the fixes | **not met** for the raw odometry; met only by the end drift after the fixes |
| distance | −0.7 % at the driving speed; −21 to −25 % in fast forward bursts | met at the driving speed, **not** in fast bursts |

## 6. Limits
1. **Little outside ground truth.**
   - Only one run (12:49, 30 s) has an overhead reference for the position, and it is the calibration run. So the
     ATE, RPE and speed numbers are not from held-out data.
   - The held-out phone data is the straight test: 5 pushes.
2. **The lap angles' reference is the same camera.** It is independent of the frame-to-frame chain, but not of the
   lens or of the room. An error that would rotate every view the same way would not show. The rotation scale
   also differs between runs: the camera sees 2.1 % too little turn in 15:09, none in 15:56 and 0.5 % too much
   in 18:32. Against the phone at 12:49 it sees 2.8 % too much.
3. **15:09 and 15:56 are not fully held out.** How a lap ends (the visual return, the 20° and lap-length checks)
   was decided while looking at these two runs. Only 18:32 was recorded after every choice.
4. **The two returns of a lap are not at exactly the same place**, so the closure distance is an upper bound that
   includes the return's place error (a few cm).
5. **The phone's heading is noisy** (±6° over short windows, more in sharp turns). This inflates the angular-velocity
   and RPE-heading errors.
6. **The straight test's scale** (±2.3 %) and the timing of each push's end (the roll) limit the push errors to
   about ±1 cm. Push 6 is past the phone video's end.
7. **The live app processes only 22-63 % of the frames.** The numbers here are for every frame (offline replay of
   the recorded video). The live laps differ, by up to +16° in 18:32.
8. Small samples: 15 laps, 5 pushes, one standstill. The SD and max are given, not confidence intervals.

## 7. Conclusions
- **Angle.**
  - Over every frame, the camera's raw heading is within 10° in each of 15 laps.
  - On the held-out run (18:32) it is within 2.4°.
  - The rotation scale changes from run to run: −2.1 % in 15:09, 0 % in 15:56, +0.5 % in 18:32, and +2.8 % against
    the phone in 12:49. That points to a physical change between the runs, possibly the camera's tilt on its
    mount. This is not proved.
- **Distance and speed.**
  - At the driving speed (~20 cm/s) the optical flow gives the distance to 1 % and the mean speed to 1.5 %.
  - Slow reverse is within 1-4 %.
  - Fast forward bursts (> 30 cm/s peaks) are undercounted by about a fifth. This is the main measured weakness of
    the forward channel.
- **Path and drift.**
  - The raw path drifts 5.6 % over 6.3 m, mostly by its heading.
  - Over 1-2 m the raw drift is 5-8 % (median), above the 5 % / 3 % goals.
  - The visual fixes keep the map pose within 9 cm RMSE and cut the end drift to 1.8 %, at the cost of small jumps.
- **Live vs replay.** The method on every frame is much better than what the live app got today, because the live
  process drops frames. Scoring a run should be done on the recorded video with
  [tools/vo_replay.py](../tools/vo_replay.py).

**Open question for May.** In the straight test, which ruler distance (40 or 50 cm) went with each push? The phone
gives 31.4 / 31.6 / 3.5 / 33.3 / 41.9 cm for pushes 1-5.

## 8. Reproduce
```
.venv\Scripts\python tools\vo_replay.py outputs\run_20261230_183217 outputs\web_manual_20261230_182731 outputs\web_manual_20261230_182756   # every frame
.venv\Scripts\python tools\vo_report.py          # all tables (outputs\odometry\report\vo_report.json) and the 4 figures (docs\img\vo_*.png)
```
The phone videos are copied, not moved, to `outputs/odometry/gt/` (`phone_183036.mp4`). The 12:49 phone reference is
`outputs/odometry/gt/gt_phone_125105.csv` (`tools/odometry_gt.py`). Do not run these while the car is driving.

**For a new experiment:**
1. Drive as usual (the app records `original.mp4` and `commands.csv`).
2. Film it from above, keeping the whole board in view, so that `tools/odometry_gt.py` can rectify it.
3. Afterwards, run `tools/vo_replay.py outputs\RUN`.
