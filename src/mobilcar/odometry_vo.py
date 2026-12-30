"""Visual odometry improvements for the room map (map mode 19), measured against the overhead phone video.

The original components (room_map.RoomHeading, room_map.GroundForward, room_map.TravelEstimate) are not changed:
they are the baseline. install(learner, variant) swaps in the improved ones on one RoomMap object, for the
offline evaluation (tools/odometry_eval.py). Nothing here sends a command or touches driving.

Conventions (as room_map / lap_map): rear axle frame, x forward, y LEFT, yaw + = left, metres, radians.

What is measured and why (run 2026-12-30 12:49 + phone video 12.51.05, see docs/ODOMETRY_VO.md):
  * ground flow 7-12 cm ahead of the rear axle counts only 68 % of the real travel (the board moves up to 18 px a
    frame there, blurred), 12-18 cm 91 %, 18-30 cm 100 %: the forward travel is read from the far band.
  * the camera: one fisheye model (S13b checkerboard, the simulator's lens: f 286.8, cx 314.05, cy 169.05 at
    640 x 360, k1..k4 0.1682 -0.0276 -0.0202 0.0097) for the room AND the ground, instead of two pinholes
    (f 278 / cx 320 for the ground, f 292 / cx 343.5 x gain 1.19 for the room).
  * May's ruler (config/odometry/car.json): camera 3.2 cm high, 3.5 cm ahead of the rear axle, wheelbase 4.4.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .lap_map import rotation

ROOT = Path(__file__).resolve().parents[2]

# S13b fisheye at 640 x 360 (simulator/app/sim/render.py LENS_F / LENS_CX / LENS_CY / LENS_K)
LENS_F, LENS_CX, LENS_CY = 573.6 / 2, 628.1 / 2, 338.1 / 2
LENS_K = (0.1682, -0.0276, -0.0202, 0.0097)
HORIZON_ROW = 192.0           # car_real_board.yaml cam_vp_y: the level horizon (pitch up 4.6 deg)


def focal_scale() -> float:
    """the lens's focal length relative to the S13b checkerboard value, from config/odometry/camera.json
    (calibrated on the first half of run 2026-12-30 12:49, tools/odometry_eval.py); env MOBILCAR_VO_FOCAL_SCALE
    overrides it for the calibration search."""
    import os
    if os.environ.get("MOBILCAR_VO_FOCAL_SCALE"):
        return float(os.environ["MOBILCAR_VO_FOCAL_SCALE"])
    p = ROOT / "config" / "odometry" / "camera.json"
    return float(json.loads(p.read_text()).get("focal_scale", 1.0)) if p.exists() else 1.0


def car_measured() -> dict:
    p = ROOT / "config" / "odometry" / "car.json"
    return json.loads(p.read_text()) if p.exists() else {}


class FisheyeCamera:
    """pixels (640 x 360 frame, or any size of the same 16:9 picture) -> level bearings and ground points."""

    def __init__(self, height_m: float, ahead_m: float, horizon_row: float = HORIZON_ROW, roll: float = 0.0,
                 f_scale: float = 1.0):
        self.h, self.cf = height_m, ahead_m
        self.f = LENS_F * f_scale
        self.pitch = math.atan((horizon_row - LENS_CY) / self.f)        # + = camera looks up
        self.roll = roll
        self.D = np.array(LENS_K, float)
        self._K = {}

    def K(self, width: int) -> np.ndarray:
        s = width / 640.0
        if width not in self._K:
            self._K[width] = np.array([[self.f * s, 0, LENS_CX * s], [0, self.f * s, LENS_CY * s], [0, 0, 1.0]])
        return self._K[width]

    def level_rays(self, px, width: int = 640) -> np.ndarray:
        """unit rays in the car's level frame: (right, down, forward)."""
        p = np.asarray(px, np.float64).reshape(-1, 1, 2)
        n = cv2.fisheye.undistortPoints(p, self.K(width), self.D).reshape(-1, 2)
        x, y = n[:, 0], n[:, 1]
        if self.roll:
            c, s = math.cos(self.roll), math.sin(self.roll)
            x, y = c * x - s * y, s * x + c * y
        a = self.pitch
        down = y * math.cos(a) - math.sin(a)
        fwd = y * math.sin(a) + math.cos(a)
        r = np.column_stack([x, down, fwd])
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def ground(self, px, width: int = 640) -> np.ndarray:
        """(forward, left) metres from the rear axle of the board points seen at pixels px (NaN above horizon)."""
        r = self.level_rays(px, width)
        s = np.where(r[:, 1] > 1e-3, self.h / np.maximum(r[:, 1], 1e-3), np.nan)
        return np.column_stack([s * r[:, 2] + self.cf, -s * r[:, 0]])


def yaw_epipolar(b1: np.ndarray, b2: np.ndarray, d_fwd: float, cf: float, psi0: float) -> float | None:
    """frame-to-frame yaw (+ = left) from room bearings, free of the parallax of the car's own forward motion.

    b1, b2: unit level rays (right, down, forward) of the same room points in the old and the new frame. The camera
    moved d_fwd forward with the rear axle and turned by psi about it, so the camera centre moved by
    c = (cf sin psi_r ..) in the old frame (see below). The epipolar constraint b2' R' [c] x b1 ... is solved in
    one unknown (psi, the car does not roll or pitch on the flat board; a pitch wobble is fitted as a second
    unknown q). The translation's size does not matter, only its direction: points at any range are used.
    """
    if len(b1) < 8:
        return None

    def residuals(psi, q):
        # new camera frame = old one turned by psi to the left (about the down axis) and pitched by q
        # turning left: the heading rotates from +forward toward -right
        cs, sn = math.cos(psi), math.sin(psi)
        Ry = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]])          # old -> new axes for a left turn psi
        cq, sq = math.cos(q), math.sin(q)
        Rx = np.array([[1, 0, 0], [0, cq, -sq], [0, sq, cq]])
        R = Rx @ Ry
        # camera centre in the old frame: rear axle forward d, then the camera cf ahead along the new heading
        c = np.array([-(d_fwd * math.sin(psi / 2) + cf * math.sin(psi)), 0.0,
                      d_fwd * math.cos(psi / 2) + cf * (math.cos(psi) - 1.0)])
        if np.linalg.norm(c) < 1e-6:
            # no translation: pure rotation -> residual = angle between R b1 and b2
            return np.linalg.norm((R @ b1.T).T - b2, axis=1)
        tx = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
        # point X = l1 b1 in the old frame; in the new frame R (X - c): b2 ~ R (l1 b1 - c)
        # => b2 . (R (c x b1)) = 0   (coplanarity of b1, c and R' b2)
        Rb2 = (R.T @ b2.T).T
        e = np.einsum("ij,ij->i", Rb2, (tx @ b1.T).T)
        return e / np.linalg.norm(np.cross(c / np.linalg.norm(c), b1), axis=1).clip(1e-3)

    # robust 2-D search: psi around the plain estimate, q small
    best = None
    for psi in psi0 + np.linspace(-0.03, 0.03, 31):
        for q in np.linspace(-0.02, 0.02, 9):
            r = residuals(psi, q)
            cost = float(np.median(np.abs(r)))
            if best is None or cost < best[0]:
                best = (cost, psi, q)
    # refine
    _, psi, q = best
    step_p, step_q = 0.002, 0.005
    for _ in range(25):
        improved = False
        for dp, dq in ((step_p, 0), (-step_p, 0), (0, step_q), (0, -step_q)):
            r = residuals(psi + dp, q + dq)
            cost = float(np.median(np.abs(r)))
            if cost < best[0]:
                best = (cost, psi + dp, q + dq)
                psi, q = psi + dp, q + dq
                improved = True
        if not improved:
            step_p /= 2
            step_q /= 2
            if step_p < 1e-5:
                break
    return float(psi)


# ---------------------------------------------------------------- the improved channels
from .room_map import GroundForward, RoomHeading, TravelEstimate   # noqa: E402  (the baseline, unchanged)


class RoomHeadingVO(RoomHeading):
    """the room channel with fisheye bearings (no fitted gain) and, optionally, the parallax-free yaw."""

    def __init__(self, top: int, camera: FisheyeCamera, epipolar: bool):
        super().__init__(top)
        self.cam, self.epipolar = camera, epipolar
        self.d_fwd = 0.0              # last forward step of the rear axle (m), for the translation's direction
        self.still = False            # the room did not move (median flow < STILL_PX)
        self.last_flow_px = 0.0

    STILL_PX = 0.25

    def update(self, frame) -> float | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, self.gray = self.gray, gray
        if previous is None or previous.shape != gray.shape:
            return None
        s = gray.shape[1] / 640.0
        mask = np.zeros_like(gray)
        mask[int(8 * s):int(self.top * s)] = 255
        points = cv2.goodFeaturesToTrack(previous, 150, 0.01, 8 * s, mask=mask, blockSize=5)
        if points is None or len(points) < 10:
            self.missed += 1
            return None
        win = int(21 * s) | 1
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(win, win), maxLevel=4)
        good = status.ravel() == 1 if status is not None else np.zeros(len(points), bool)
        if good.sum() < 10:
            self.missed += 1
            return None
        p1, p2 = points[good, 0], tracked[good, 0]
        self.last_flow_px = float(np.median(np.linalg.norm(p2 - p1, axis=1))) / s
        b1 = self.cam.level_rays(p1, gray.shape[1])
        b2 = self.cam.level_rays(p2, gray.shape[1])
        # bearing about the vertical: pixels move right when the car turns left (+yaw = left)
        turn = np.arctan2(b2[:, 0], b2[:, 2]) - np.arctan2(b1[:, 0], b1[:, 2])
        median = np.median(turn)
        inliers = np.abs(turn - median) < max(0.0075, 0.3 * abs(median))
        if inliers.mean() < 0.5:
            self.missed += 1
            return None
        plain = float(np.median(turn[inliers]))
        self.ok += 1
        if not self.epipolar:
            return plain
        psi = yaw_epipolar(b1[inliers], b2[inliers], self.d_fwd, self.cam.cf, plain)
        return plain if psi is None else psi


class GroundForwardVO(GroundForward):
    """the board channel: fisheye ground points, read only where the flow is reliable (BAND_M ahead)."""

    BAND_M = (0.15, 0.30)
    GATE_M = (-0.03, 0.05)            # a frame: 3 cm back (reverse) .. 5 cm forward

    def __init__(self, project, top=215, bottom=352, band=None, gate=None):
        super().__init__(project, top, bottom)
        self.band = band or self.BAND_M
        self.gate = gate or self.GATE_M
        self.last_flow_px = 0.0
        self.zero_still = False
        self.heading_ref = None

    STILL_PX = 0.3

    def update(self, frame, turn: float | None) -> float | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, self.gray = self.gray, gray
        self.last_near = 0
        if previous is None or previous.shape != gray.shape or turn is None:
            return None
        s = gray.shape[1] / 640.0
        mask = np.zeros_like(gray)
        mask[int(self.top * s):int(self.bottom * s)] = 255
        points = cv2.goodFeaturesToTrack(previous, 150, 0.015, 5 * s, mask=mask, blockSize=5)
        if points is None or len(points) < 4:
            self.missed += 1
            return None
        win = int(17 * s) | 1
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(win, win), maxLevel=4)
        back, sb, _ = cv2.calcOpticalFlowPyrLK(gray, previous, tracked, None, winSize=(win, win), maxLevel=4)
        fb_err = np.linalg.norm(back - points, axis=2).ravel() if back is not None else np.full(len(points), 99.0)
        good = ((status.ravel() == 1) & (sb.ravel() == 1) & (fb_err < 1.0 * s)
                if status is not None and sb is not None else np.zeros(len(points), bool))
        if good.sum() < 4:
            self.missed += 1
            return None
        self.last_flow_px = float(np.median(np.linalg.norm(tracked[good, 0] - points[good, 0], axis=1))) / s
        old, new = self.project(points[good, 0], gray.shape[1]), self.project(tracked[good, 0], gray.shape[1])
        near = ((old[:, 0] > self.band[0]) & (old[:, 0] < self.band[1]) & (np.abs(old[:, 1]) < 0.15)
                & np.isfinite(old).all(1) & np.isfinite(new).all(1))
        n_near = int(near.sum())
        if n_near < 3:
            self.missed += 1
            return None
        forward = float(np.median((old[near] - new[near] @ rotation(turn).T)[:, 0]))
        if self.zero_still and self.last_flow_px < self.STILL_PX:
            forward = 0.0                 # the board does not move under the camera: standing (LK noise only)
        if not self.gate[0] < forward < self.gate[1]:
            self.missed += 1
            return None
        self.ok += 1
        self.last_near = n_near
        if self.heading_ref is not None:
            self.heading_ref.d_fwd = forward          # the next room step's translation direction
        return forward


class TravelVO(TravelEstimate):
    """forward travel from the camera only: no command model. A missing reading carries the last measured
    speed for up to CARRY_S, then counts 0. Reverse (negative travel) is kept."""

    CARRY_S = 0.3

    def __init__(self):
        super().__init__()
        self.v = 0.0
        self.since = 0.0

    def update(self, dt, model_m, forward, on_board, reliable=True):
        if forward is not None and math.isfinite(forward) and abs(forward) <= max(0.030, 0.65 * dt):
            if dt > 1e-3:
                self.v = forward / dt if self.since == 0 else forward / max(dt, 1e-3)
            self.since = 0.0
            return forward
        self.since += dt
        if dt > 0:
            self.predicted_frames += 1
        if self.since > self.CARRY_S:
            self.v = 0.0
        step = self.v * dt
        self.predicted_m += abs(step)
        return step


VARIANTS = ("params", "band", "fisheye", "improved", "epipolar", "arc")


def install(learner, variant: str) -> None:
    """swap the improved channels into one RoomMap (offline evaluation). Each step adds one change:
    params   = the original channels with May's measured camera position (3.5 cm ahead, was 3.6)
    band     = + forward travel read 15-30 cm ahead only (the near band undercounts: 68 %)
    fisheye  = + one fisheye camera for the room and the ground (no fitted room gain 1.19)
    improved = + camera only: no command model for missing frames, reverse kept, no travel while standing
    arc      = improved + each frame's step along an arc about the rear axle (RoomMap.arc_motion), not a straight
               line then a turn (research/vo-arc, ChatGPT). Run 12:49 vs the phone: final drift 5.72 -> 5.59 %,
               2 m drift 5.99 -> 5.78 %, 1 m 7.41 -> 7.48 % (in every window the long range is a little better)
    epipolar = improved + the yaw corrected for the parallax of the car's own motion (TESTED, NOT USED: on the real
               runs it over-corrects, -10.6 deg a lap against +4.1 without it; the frame-to-frame baseline of
               0.7 cm is too short for the room's 1-3 m)"""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    m = car_measured()
    h = m.get("camera_height_cm", 3.2) / 100
    cf = m.get("camera_ahead_of_rear_axle_cm", 3.5) / 100
    level = VARIANTS.index(variant)
    if level < 2:
        base_project = learner.project
        shift = cf - 0.036                       # the PredictModel's cam_forward_m

        def project(points, width=640):
            return base_project(points) + np.array([shift, 0.0])
    else:
        cam = FisheyeCamera(h, cf, f_scale=focal_scale() if variant in ("improved", "epipolar", "arc") else 1.0)
        learner.vo_camera = cam

        def project(points, width=640):
            return cam.ground(points, width)
    if level == 0:
        learner.project = lambda p: project(p)
        learner.forward.project = lambda p: project(p)
        return
    learner.project = lambda p: project(p)
    learner.forward = GroundForwardVO(project, learner.forward.top, learner.forward.bottom)
    if level >= 2:
        learner.heading = RoomHeadingVO(learner.heading.top, cam, epipolar=variant == "epipolar")
        learner.forward.heading_ref = learner.heading
    if level >= 3:
        learner.travel = TravelVO()
        learner.forward.zero_still = True
    if variant == "arc":
        learner.arc_motion = True
