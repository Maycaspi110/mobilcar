# Mobilcar — Visual Odometry implementation brief for Claude

**Date:** 2026-12-30  
**Repository:** `https://github.com/Maycaspi110/mobilcar`  
**Purpose:** Offline visual odometry from the car's onboard camera. Do not integrate into the live driving loop until offline evaluation passes.

## 1. Goal and acceptance criteria

Reconstruct the car trajectory `(x, y, heading)` from `original.mp4` using camera images. Use `timing.csv` for frame timestamps and `commands.csv` only as an optional steering/control prior, not as visual ground truth.

Targets:
- Translation drift: endpoint position error divided by travelled distance <5% for every evaluated segment; median <3%.
- Relative pose error (RPE): evaluate overlapping 1 m windows so local errors cannot cancel over a full lap.
- Heading closure: after a true 360° lap, absolute heading error <18°.
- Weak frames: report percentage with fewer than 20 reliable ground-feature pairs; investigate if >10%.
- Real-time integration is out of scope until offline processing is correct and later proven to run below 40 ms/frame.

## 2. Known system data (verify against the checked-out branch)

- Camera height: nominally 3.2 cm above the board (reported range 3.1–3.4 cm).
- Camera position: approximately 3.6 cm ahead of the rear axle.
- Horizontal field of view: approximately 98°.
- Working image: 320×180; reported `fx ≈ 143.4 px`, principal point near image centre, horizon near row 96.
- Original recording: 640×360, nominal file rate around 23.9 fps; frame arrival is irregular, reportedly 10–30 fps.
- Wheelbase: 4.4 cm.
- Typical speed: approximately 9–14 cm/s at normal throttle commands.
- Board lap length: approximately 3.10 m.
- Each run should contain `original.mp4`, `commands.csv` (`wheel`, `speed`, `time`) and `timing.csv` (frame timing).
- Example run to inspect first: `20261230_094418`.

Do not silently assume these values are all mutually consistent. Compare them with `simulator/app/sim/config/car_real_board.yaml`, the current camera/detector configuration, and the latest `car_calibration/results` files. In particular, resolve any mismatch between stated turn radii and the repository's calibration records.

## 3. Mandatory repository audit before coding

1. Read `AGENTS.md`, `README.md`, `docs/`, the camera/board configuration, calibration files, and the existing motion-estimation code.
2. Search for and understand existing components such as `GroundMotionMeter`, `RoomMap`, `SpeedMeter`, phase-correlation/bird's-eye code, and the display-only mapping code. Reuse or benchmark existing code; do not create a competing implementation without measuring the baseline.
3. Locate the exact run directory and inspect the actual CSV headers, time units, frame count, duplicate-frame behavior, and video dimensions. Do not assume row `n` in one CSV is automatically synchronized with frame `n` in another.
4. Before implementation, write a short audit table: assumption, evidence/file, verified value, uncertainty, required action.
5. Do not modify `drive.py`, steering logic, or live control behavior in the first stages.

## 4. Important geometry and sign conventions

Choose one documented world convention and enforce it in tests. A suggested convention is `X = forward`, `Y = right`, `theta = signed yaw`; document whether positive yaw means left or right and test both directions.

### 4.1 Background motion is the inverse of vehicle motion

For ground points projected into the camera/vehicle frame, track static board points from frame `k` to `k+1` and fit:

`q_i = R_bg @ p_i + t_bg`

This is the transform of the static background coordinates between camera frames. The vehicle's ego-motion is the inverse transform:

`T_vehicle = inverse(T_bg)`

Do not use `R_bg`, `t_bg`, `abs(t_bg)`, or the background yaw directly as the vehicle motion. Verify signs using a short known forward movement and known left/right turns. The signed forward speed should be computed from the vehicle translation projected onto the forward axis, not from translation magnitude. This is essential for reverse.

### 4.2 The camera is not at the rear axle

The camera is reported to be about `a = 3.6 cm` ahead of the rear axle. The no-side-slip constraint in a bicycle model applies at the rear axle, not at the camera centre.

If `p_camera = p_rear + R(theta) * [a, 0]^T`, then convert every camera pose to the rear-axle pose before applying the no-lateral-slip constraint or comparing to an overhead reference:

`p_rear = p_camera - R(theta) * [a, 0]^T`

During a turn, the camera centre has a lateral velocity component caused by this lever arm (`omega * a`). Therefore a fixed 0.3 cm lateral-residual gate applied directly at the camera centre can reject correct turning observations. Apply the kinematic constraint at the rear axle after lever-arm correction, and make thresholds depend on measurement uncertainty and `dt`.

### 4.3 Ground-plane projection must be calibrated

The proposed approximation

`X = h * f / (v - v0)`  
`Y = (u - u0) * X / f`

is only valid under its pinhole/level-camera assumptions. Treat it as a baseline, not a guaranteed model under pitch, roll, or lens distortion. Prefer calibrated intrinsics plus distortion correction and an explicit camera-to-ground-plane mapping. The camera is very wide (about 98°), so compare a normal OpenCV distortion model with the fisheye model and select using held-out reprojection error. Store the selected model and image resolution in `config/odometry_camera.json`.

Calibration must use the same camera, focus, mounting and image pipeline as the run. If frames are resized, scale `fx`, `fy`, `cx`, and `cy` consistently. Do not undistort the whole frame unnecessarily if `undistortPoints` on selected features is sufficient.

### 4.4 Far-field yaw formula needs per-feature bearings

The shortcut `dtheta = atan(du / f)` is only a small-motion/near-principal-point approximation. With a 98° field of view, it can be biased for features near the image edges.

For each undistorted feature, calculate its bearing from the principal point, e.g. `alpha = atan2(u - cx, fx)`, then calculate the signed bearing change between frames using the agreed convention. Use robust inlier selection and a median/weighted robust estimate. Reject features on moving objects. Test for pitch/roll contamination; do not claim that horizontal flow is automatically independent of vehicle pitch.

## 5. Steering and timestamp interpretation

- `wheel` is a servo/steering command, not automatically a physical tire angle `delta`. Build a calibrated mapping `delta = g(wheel)` from measured steering/turning data, including centre value, dead zone, nonlinearity and left/right asymmetry. Do not insert raw wheel bytes into `tan(delta)`.
- Verify the wheelbase and turn radii from the current calibration files. The model `omega = v * tan(delta) / L` uses signed rear-axle longitudinal speed and the actual steering angle.
- `commands.csv` speed is a throttle/control command unless proven otherwise. Do not use it as measured cm/s ground truth. Calibrate command-to-speed separately if it is needed as a model prior.
- Use `timing.csv` for actual frame intervals, but inspect whether it records exposure/capture time or packet arrival time. Align commands and video with a measured synchronization offset/latency. Do not assume the CSV row index is the frame index.
- When a video frame is duplicated, do not feed a false zero-motion visual measurement into the filter. Skip the visual update, accumulate elapsed time from the last unique frame, and propagate the model over the full interval.

## 6. Implementation strategy — staged, offline first

Create a new offline module, suggested path `src/mobilcar/odometry.py`, and runner `tools/odometry_run.py`. Create an evaluator `tools/odometry_eval.py` and tests under `tests/`. Keep names consistent with the existing project conventions after the audit.

### Stage A — data and calibration audit

- Parse one run and report frame count, timestamps, time gaps, duplicate frames, image sizes, CSV columns, and synchronization assumptions.
- Calibrate camera intrinsics/distortion and camera-to-ground projection.
- Produce `config/odometry_camera.json` and visual diagnostics of corrected straight board lines / ground-plane projections.
- Calibrate effective height/scale from a measured straight segment. A 0.1 cm height error at 3.2 cm is already about a 3.1% scale error, so do not rely only on nominal height.

### Stage B — ground-motion channel alone

- Detect Shi–Tomasi features only on board pixels, distributed across a grid (initially about 8×4 cells, target around 150 points).
- Track with pyramidal Lucas–Kanade and forward-backward verification. Start with a 21×21 window and 3 pyramid levels, then measure rather than assume these parameters are optimal.
- Project matched points to ground coordinates; fit a 2-D rigid transform using RANSAC + Kabsch/least squares.
- Export signed camera ego-motion and rear-axle-corrected motion. Report inlier count, residuals, per-cell coverage and uncertainty.
- Produce plots of visual speed and signed displacement. Do not compare cm/s directly to a throttle percentage in `commands.csv`.

### Stage C — far-field rotation channel alone

- Detect/track features above the board horizon in static background regions.
- Estimate yaw from calibrated per-feature bearings (or a justified robust rotation model), with confidence and inlier count.
- Compare the far-field yaw against ground-plane yaw on clean straight/turn segments. Report disagreement; do not fuse yet.

### Stage D — model and fusion

- Implement the bicycle model using calibrated `delta = g(wheel)`, signed rear-axle speed and actual timestamps.
- First output independent trajectories: ground-only, far-field-yaw + ground-speed, command-model-only, and fused.
- Only after separate channels pass basic tests, tune an EKF (state e.g. `x, y, theta, v, omega`) with measured noise/covariance. Preserve raw measurements and innovations so filtering cannot hide a failing sensor.
- Integrate with midpoint integration using the actual `dt`.

### Stage E — evaluation

Write `tools/odometry_eval.py` to produce:
- a table per run with travelled distance, endpoint position error, drift percentage, heading closure error, 1 m RPE statistics, speed RMSE when true speed is available, weak-frame percentage, and runtime;
- plots of reference vs estimated path, heading, speed, channel disagreement, inliers and residuals;
- a CSV `odometry.csv` with timestamp, rear-axle `x`, `y`, `theta`, signed `v`, `omega`, ground-pair count, far-field-pair count, inlier ratios and confidence/flags.

Align each run once at its initial pose only. For 1 m RPE, compare relative transforms over each window; do not independently realign every segment in a way that removes accumulated drift.

## 7. Test plan and physical data collection

### Tests that do not require an overhead phone

1. **Static:** car stationary for 10 seconds. Expected integrated movement approximately zero; log false motion and yaw noise.
2. **Measured straight:** mark a 50 cm line on the board, drive forward through it at two normal speeds, repeat in reverse if supported. Measure the rear-axle start/end positions with a ruler. This calibrates scale and sign.
3. **Steering calibration:** collect short arcs at several left/right wheel commands, at low speed. Measure the rear-axle path radius; derive physical steering angle using `delta = atan(L/R)` and construct the wheel-command lookup table.
4. **Turns:** run left and right circles/curves at more than one speed; include both directions and, if feasible, reverse. Check yaw sign, radius and camera lever-arm correction.

### Overhead phone — independent ground truth only

The phone is **not** mounted on the moving car and is **not** needed by the odometry algorithm. Mount it rigidly above the entire 70×100 cm board, pointing straight down, with all four board corners visible and margin around them. Record continuously while the car's own onboard camera records `original.mp4`.

- Place two high-contrast coloured markers on the car roof along the centreline: one directly above the rear axle and one toward the front. Measure their separation. A single dot gives position but not heading; two separated markers provide heading.
- Lock the phone's focus/exposure/zoom if possible; avoid digital zoom, stabilisation-induced cropping, camera movement and people/objects crossing the board. Use 60 fps if available; otherwise use the highest stable frame rate.
- Measure the board dimensions and compute a homography from its four corners to board coordinates in centimetres.
- Synchronize the two recordings with a distinctive motion sequence: hold still, make a short forward move, stop, then start the test. Align timestamps using that event and refine by marker motion.
- Record 3 runs of 3 laps; include left/right turns and reverse trials if the car can safely perform them. Keep one run for calibration and the rest held out for evaluation.

The overhead video is ground truth for validation only. Do not feed its coordinates to the odometry estimator.

## 8. Required deliverables and stop conditions

Before coding the complete estimator, deliver:
1. Repository/data audit and resolved coordinate conventions.
2. Camera calibration file and diagnostics.
3. Ground-channel-only CSV/plots and static + straight test results.
4. Far-field-yaw-only CSV/plots and comparison against ground yaw.
5. Only then, the fused estimator and full evaluation report.

Do not proceed to EKF tuning or live `drive.py` integration while the ground channel has unresolved sign/scale errors, the far-field channel has unexplained yaw bias, or the camera-to-rear-axle correction is missing. Do not claim the <5% target until it is met on held-out runs, not merely on the calibration run.