"""Obstacle detection in the camera image with ground-plane projection to bird's-eye view.

Detects road obstacles (e.g. orange/red traffic cones) in the cropped camera
frame, finds both endpoints of the obstacle's base where it touches the road,
projects those base endpoints into bird's-eye coordinates through Roi.frame_to_bird(),
confirms detections across consecutive frames, and marks whether each obstacle
overlaps the planned driving corridor.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import math

import numpy as np

from .config import ObstacleConfig
from .lane_detector import Detection
from .roi import Roi


@dataclass
class Obstacle:
    bird_x: float                                  # center x of base in bird's-eye pixels
    bird_y: float                                  # y of base in bird's-eye pixels (ground contact)
    width_px: float                                # estimated base width in bird's-eye pixels
    left_x: float                                  # left base endpoint x in bird's-eye pixels
    right_x: float                                 # right base endpoint x in bird's-eye pixels
    confidence: float                              # 0..1 detection confidence
    base_left_frame: tuple[float, float] = (0.0, 0.0)   # left base endpoint in cropped camera frame
    base_right_frame: tuple[float, float] = (0.0, 0.0)  # right base endpoint in cropped camera frame
    bbox_frame: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h) in cropped camera frame
    frames_seen: int = 1                           # consecutive confirmed frames
    in_path: bool = False                          # True if base overlaps the driving corridor


@dataclass
class _Track:
    obs: Obstacle
    frames_seen: int
    missed: int = 0


class ObstacleDetector:
    def __init__(self, cfg: ObstacleConfig, vehicle_half_corridor_px: float = 65.0):
        self.cfg = cfg
        self.vehicle_half_corridor_px = float(vehicle_half_corridor_px)
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._tracks.clear()

    def cone_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Binary mask of orange/red obstacle pixels (rejects grey/white paint and shadows)."""
        c = self.cfg
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        hue_ok = (h <= c.h_low_max) | (h >= c.h_high_min)
        mask = (hue_ok & (s >= c.s_min) & (v >= c.v_min)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask

    def generic_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Binary mask of any-color solid 3D objects contrasting against a light road surface.
        Estimates the local road background via morphological closing at 1/4 scale (covers
        objects up to ~140 px wide and runs very fast), then applies morphological opening
        to erase thin painted lane lines while keeping solid 3D objects."""
        c = self.cfg
        fh, fw = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (max(1, fw // 4), max(1, fh // 4)), interpolation=cv2.INTER_AREA)
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_bg)
        bg = cv2.resize(bg_small, (fw, fh), interpolation=cv2.INTER_LINEAR)
        delta = cv2.subtract(bg, frame_bgr)  # saturated uint8 subtraction; no wrapped negative differences
        diff = cv2.max(cv2.max(delta[..., 0], delta[..., 1]), delta[..., 2])
        mask = (diff >= c.any_color_diff_min).astype(np.uint8) * 255
        k_sz = max(5, int(c.any_color_open_px) | 1)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask

    def _raw_detections(
        self,
        frame_bgr: np.ndarray,
        roi: Roi,
        horizon_row: int,
        det: Detection | None = None,
    ) -> list[Obstacle]:
        c = self.cfg
        fh, fw = frame_bgr.shape[:2]
        bw, bh = roi.bird_size
        cone = self.cone_mask(frame_bgr)
        mask = cv2.bitwise_or(cone, self.generic_mask(frame_bgr)) if c.any_color else cone
        min_ground_y = max(roi.top_row, int(horizon_row))
        if c.any_color:
            min_ground_y += int(c.horizon_ignore_px)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        found: list[Obstacle] = []

        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < c.min_area_px:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if h < c.min_height_px:
                continue
            if w / max(h, 1) > c.max_aspect_ratio:
                continue

            # Base of the obstacle = where it touches the road (bottom of the component).
            y_base = y0 + h - 1
            if y_base < min_ground_y or y_base >= fh:
                continue

            # Measure base width from the lowest 25% of rows of this blob.
            comp = labels[y0:y0 + h, x0:x0 + w] == i
            if c.any_color:
                is_cone = float(np.mean(cone[y0:y0 + h, x0:x0 + w][comp] > 0)) >= 0.30
                if not is_cone and (area / max(w * h, 1)) < c.any_color_min_fill:
                    continue
            base_band_start = max(0, int(h * 0.75))
            _, bx = np.nonzero(comp[base_band_start:])
            if len(bx) == 0:
                continue
            x_left_f = float(x0 + int(bx.min()))
            x_right_f = float(x0 + int(bx.max()))
            y_base_f = float(y_base)

            # Project BOTH base endpoints onto the bird's-eye ground plane.
            bird_pts = roi.frame_to_bird(np.array([[x_left_f, y_base_f], [x_right_f, y_base_f]], dtype=np.float32))
            bx_l = float(min(bird_pts[0, 0], bird_pts[1, 0]))
            bx_r = float(max(bird_pts[0, 0], bird_pts[1, 0]))
            by = float(0.5 * (bird_pts[0, 1] + bird_pts[1, 1]))
            width_bird = bx_r - bx_l
            center_bird = 0.5 * (bx_l + bx_r)

            if not (0.0 <= by < bh):
                continue
            if c.any_color and by < 0.15 * bh:
                continue
            if not (c.min_width_bird_px <= width_bird <= c.max_width_bird_px):
                continue
            if not (-bw <= center_bird <= 2.0 * bw):
                continue

            if c.any_color:
                is_cone = float(np.mean(cone[y0:y0 + h, x0:x0 + w][comp] > 0)) >= 0.30
                if not is_cone:
                    # Reject room/wall objects extending from above the horizon or sitting on dark/off-paper floor
                    if y0 <= min_ground_y:
                        continue
                    band_y0 = max(0, y_base - 8)
                    band_y1 = min(fh, y_base + 2)
                    l_x0, l_x1 = max(0, x0 - 14), max(0, x0 - 2)
                    r_x0, r_x1 = min(fw, x0 + w + 2), min(fw, x0 + w + 14)
                    side_vals = []
                    if l_x1 > l_x0:
                        side_vals.append(float(np.mean(frame_bgr[band_y0:band_y1, l_x0:l_x1])))
                    if r_x1 > r_x0:
                        side_vals.append(float(np.mean(frame_bgr[band_y0:band_y1, r_x0:r_x1])))
                    if side_vals and max(side_vals) < 125.0:
                        continue
                if not is_cone and det is not None and width_bird < 22.0:
                    # Ignore thick hand-drawn lane lines sitting right on a detected lane boundary
                    on_boundary = False
                    for bp in (det.left_poly, det.right_poly, det.outer_left_poly, det.outer_right_poly):
                        if bp is not None and abs(center_bird - float(np.polyval(bp, by))) <= 12.0:
                            on_boundary = True
                            break
                    if on_boundary:
                        continue

            mean_s = float(np.mean(hsv[y0:y0 + h, x0:x0 + w, 1][comp]))
            area_score = min(1.0, area / max(c.min_area_px * 4.0, 1.0))
            sat_score = min(1.0, max(0.0, (mean_s - c.s_min) / 100.0))
            conf = float(np.clip(0.55 + 0.30 * area_score + 0.15 * sat_score, 0.0, 1.0))

            found.append(Obstacle(
                bird_x=center_bird,
                bird_y=by,
                width_px=width_bird,
                left_x=bx_l,
                right_x=bx_r,
                confidence=conf,
                base_left_frame=(x_left_f, y_base_f),
                base_right_frame=(x_right_f, y_base_f),
                bbox_frame=(x0, y0, w, h),
                frames_seen=1,
                in_path=False,
            ))
        return found

    def _overlaps_path(self, obs: Obstacle, det: Detection | None) -> bool:
        """True if the obstacle's ground base overlaps the current lane / driving corridor."""
        if det is None or det.poly is None:
            return False
        y = obs.bird_y
        xc = float(np.polyval(det.poly, y))
        xl = float(np.polyval(det.left_poly, y)) if det.left_poly is not None else (xc - det.half_lane)
        xr = float(np.polyval(det.right_poly, y)) if det.right_poly is not None else (xc + det.half_lane)
        # Reject obstacles completely outside the lane boundaries (e.g. off-road cones).
        if obs.right_x < xl or obs.left_x > xr:
            return False
        # Check overlap with the vehicle corridor centered on the planned lane center.
        corr_l = xc - self.vehicle_half_corridor_px
        corr_r = xc + self.vehicle_half_corridor_px
        return obs.right_x >= corr_l and obs.left_x <= corr_r

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi: Roi,
        det: Detection | None,
        horizon_row: int = 0,
    ) -> list[Obstacle]:
        """Detect, project, confirm across frames, and evaluate path overlap."""
        c = self.cfg
        if not c.enabled:
            self._tracks.clear()
            return []

        raw = self._raw_detections(frame_bgr, roi, horizon_row, det=det)

        # Associate raw detections with existing tracks (nearest in bird's-eye space).
        matched_tracks: set[int] = set()
        new_tracks: list[_Track] = []
        for obs in raw:
            best_idx = None
            best_dist = c.match_dist_bird_px
            for idx, tr in enumerate(self._tracks):
                if idx in matched_tracks:
                    continue
                dx = obs.bird_x - tr.obs.bird_x
                dy = obs.bird_y - tr.obs.bird_y
                # As the car drives forward, bird_y increases; tolerate slightly more dy than dx.
                dist = float(np.hypot(dx, 0.5 * dy))
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                frames_seen = tr.frames_seen + 1
                obs.frames_seen = frames_seen
                obs.confidence = float(min(1.0, obs.confidence + 0.05 * min(frames_seen - 1, 4)))
                new_tracks.append(_Track(obs, frames_seen, missed=0))
            else:
                new_tracks.append(_Track(obs, 1, missed=0))

        # Keep briefly missed tracks so single-frame flicker doesn't drop confirmation.
        for idx, tr in enumerate(self._tracks):
            if idx not in matched_tracks and tr.missed < c.track_memory_frames:
                new_tracks.append(_Track(tr.obs, tr.frames_seen, missed=tr.missed + 1))

        self._tracks = new_tracks

        confirmed: list[Obstacle] = []
        for tr in self._tracks:
            if tr.frames_seen >= c.confirm_frames and tr.missed == 0:
                tr.obs.in_path = self._overlaps_path(tr.obs, det)
                confirmed.append(tr.obs)
        confirmed.sort(key=lambda o: -o.bird_y)  # nearest (largest bird_y) first
        return confirmed



# ---------------------------------------------------------------------------------------------------------------
# Final project (branch The-finel-project, 2026-12-28): ANY object standing on the pink board in front of the car.
# Classic OpenCV only, about 6 ms a frame.
#
# How: the board is a smooth surface and every object has an outline. "Paint" is poured from the strip in front of
# the car; it spreads over the board (and over the thin dark painted lines) but stops at colour edges. In every
# column the first rows the paint did not reach, seen from the car, are where the road ends ("free"). An object is
# a short FLAT stretch of that line (its base on the board) with a STEP next to it: the road goes on clearly
# further on both sides, or (an object next to a lane line) a big step on one side, in the middle of the picture.
# Three things that look the same are not objects:
#   - a painted line: thin and dark, with board round it (a dark seam on an object is not a line, and far away
#     a line is thinner than 7 px: the earbuds case is tan and a little darker than the board, and it was taken
#     for a line, so the paint ran over it: the crash of run 20261228_154204, May's video 15:44);
#   - the board's far edge (the floor beyond): right above its "base" is still bright board colour, the rim the
#     paint did not reach; above an object's base is the object (or its dark shadow);
#   - a jag in that edge: not flat, or no real step.
# Measured (3 near frames in a row = a stop) on runs without objects in the lane: 20261228_154521 (130 s) 5 stops,
# 4 of them with a leg in front of the car at the start (was 95); 20261227_143347 / 143624 / 170653 / 171324:
# 0 / 0 / 6 / 1 (was 43 / 39 / 81 / 112). Run 20261228_154204 (the earbuds case): seen from 34.96 s, near from
# 35.12 s (stop at 35.2), the crash was at ~35.75 s (before: first near at 35.40, only its shadow). Objects recording
# web_manual_20261228_144409: the red bottle, the white box, the cup and the earbuds case are all stopped for.
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class BoardObstacle:
    """One object on the road, in pixels of the frame given to BoardObstacleDetector.detect()."""

    x0: int
    x1: int
    y_base: int            # where it stands on the board (larger = nearer)
    near: bool             # close enough to stop for
    free_left: float       # how far the road goes on, left of it (0..1, 1 = to the horizon)
    free_right: float      # ... and right of it
    dist_cm: float = 0.0   # from the camera to its near side, on the board (ground_cm)
    left_cm: float = 0.0   # its left and right edges, sideways from the camera's axis (+ = right)
    right_cm: float = 0.0
    road_left_cm: float = -99.0   # how far the car's body may go left / right beside it (a solid line + half the
    road_right_cm: float = 99.0   # car, the board's end - a gap), sideways like left_cm; +-99 = not seen


class BoardObstacleDetector:
    W, H = 320, 180            # working size
    HORIZON = 88               # the flat board is never seen above this row (clean run: >= 93)
    EDGE = 45                  # colour-edge strength (Sobel on Lab) that stops the paint
    BROAD_TOL, BROAD_CHROMA = 32.0, 0.6     # the board's colour: hue within this, saturation >= this x the board's
    THIN_NEAR, THIN_FAR, THIN_SPLIT = 15, 7, 130   # a painted line is thinner than this (px); far = above THIN_SPLIT
    LINE_NEED, LINE_NEAR = 0.35, 5          # ... and has >= LINE_NEED board within LINE_NEAR px round it
    RUN = 4                    # rows: the road ends at the first run of >= RUN unpainted rows
    Y_MIN = 112                # objects further away than this row are not looked at
    FLAT_STEP, FLAT_RANGE = 3, 4            # a base: neighbours within FLAT_STEP rows, all within FLAT_RANGE
    MIN_W, MAX_W = 12, 120     # base width (px of 320)
    SIDE_GAP, SIDE_W = 2, 10   # the step is measured SIDE_GAP..SIDE_GAP+SIDE_W px beside the base
    STEP_BOTH, STEP_ONE, ONE_CENTRE = 10, 20, 0.16  # both sides >= STEP_BOTH, or one >= STEP_ONE near the middle
    RIM_H, RIM_MAX = 8, 0.3    # >= RIM_MAX of the RIM_H rows above the base look like the board = its far edge
    # The camera above the board (the car's calibration, simulator/app/sim/config/car_real_board.yaml: 3.2 cm high,
    # horizon at row 96 of 180, focal length 143 px at this size): a board point at row r is
    # CAM_H * FOCAL / (r - HORIZON_ROW) cm in front of the camera (row 126 = 15 cm, 150 = 8.5 cm).
    CAM_H, FOCAL, HORIZON_ROW = 3.2, 143.4, 96.0
    FRONT_ROWS, FRONT_COLS, FRONT_MAX = 22, (0.38, 0.62), 0.5   # front_blocked: the bottom middle not board
    NEAR_ROW = 124             # base at or below this row = near (stop), ~16.5 cm; earbuds case: 35.1 s, crash ~35.75
    # 28-12 18:47 (headphones case): in a right bend the case stood where the car was going, right of the straight
    # strip, and was never looked at. The strip now bends with the steering (wheel 0..100, 50 = straight): the
    # car's arc at full lock is R_RIGHT / R_LEFT cm (car_calibration), the strip covers both the straight way and
    # the arc (the lane follower may still straighten).
    R_RIGHT, R_LEFT = 12.5, 14.6
    # ... and, close up, the round case's base is a curve, not a flat stretch: no flat base, no stop. A second test
    # looks for a BITE out of the board: where the board's end comes nearer than round it (the end with bites
    # narrower than BITE_K px taken away, a grey opening), by >= BITE_ROWS rows over >= MIN_W px. Things standing
    # behind the board's far edge (people's feet on the floor) take no bite: the edge is still seen in front of them.
    BITE_K, BITE_ROWS = 121, 8
    BITE_RIM = False
    # the track's edges beside an object (going round stays inside them): solid painted lines are long (a
    # component of the line mask >= SOLID_H rows tall or >= SOLID_W px wide; the dashes are short), or the board ends
    SOLID_H, SOLID_W = 30, 90
    LINE_OVER_CM, BOARD_GAP_CM = 2.4, 1.0
    EXT_ROWS, EXT_MAX = 12, 90  # its width: the board ends >= EXT_ROWS nearer than its far end, <= EXT_MAX px more
    CAR_EDGE_CM = 2.9          # the car's half width (+ a little): the track's edge is never under the car
    BITE_BOARD = 0.5           # ... and less than this of the bite is the board (pale, bright: cut off by a line)
    # 30-12 09:44 (25.4 s and 47.1 s, the same place on both laps): the ceiling lamp's sheen on the board took the
    # board's colour away there (its hue, ~0.4 of its saturation, 30-70 brighter) and the car stopped for nothing.
    # Every real object of the 28-12 / 29-12 runs was darker than the board there (12-35). Not an object: >= GLARE_MAX
    # of the GLARE_ROWS rows above its base is the board's hue, >= GLARE_CHROMA of its saturation, >= GLARE_L brighter.
    GLARE_ROWS, GLARE_L, GLARE_CHROMA, GLARE_MAX = 12, 8.0, 0.2, 0.5   # 28-12 runs: no real object lost

    def __init__(self, near_row: int | None = None):
        self.ref_ang, self.ref_chroma = -20.0, 50.0     # the board's colour, learned in front of the car
        if near_row is not None:
            self.NEAR_ROW = int(near_row)
        self.free = np.full(self.W, self.H, np.int32)
        self.region = None
        self.front_blocked = False   # something right at the bumper, its base below the picture
        self.wheel = 50.0            # the steering now (set by the drive loop before detect): the strip bends
        self.motion = 0.0            # how much the picture changed since the last frame (mean grey difference)
        self.moving = False          # ... over MOVE_LEVEL two frames in a row = the car is moving (29-12)
        self._grey = None
        self._move_n = 0

    def ground_cm(self, x: float, row: float) -> tuple[float, float]:
        """(forward, sideways) cm on the board of a point at (x, row) of the working picture; + sideways = right."""
        fwd = self.CAM_H * self.FOCAL / max(1.0, row - self.HORIZON_ROW)
        return fwd, (x - self.W / 2) / self.FOCAL * fwd

    def _board(self, small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        W, H = self.W, self.H
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
        chroma = np.hypot(a, b)
        ang = np.degrees(np.arctan2(b, a))
        sl = (slice(int(0.85 * H), H), slice(int(0.2 * W), int(0.8 * W)))
        cand = (chroma[sl] >= 18) & (ang[sl] >= -60) & (ang[sl] <= 5)
        if cand.mean() > 0.3:
            self.ref_ang = 0.8 * self.ref_ang + 0.2 * float(np.median(ang[sl][cand]))
            self.ref_chroma = 0.8 * self.ref_chroma + 0.2 * float(np.median(chroma[sl][cand]))
        broad = (np.abs(ang - self.ref_ang) <= self.BROAD_TOL) & (chroma >= self.BROAD_CHROMA * self.ref_chroma)
        edge = sum(np.abs(cv2.Sobel(lab[..., k], cv2.CV_32F, 1, 0, ksize=3)) +
                   np.abs(cv2.Sobel(lab[..., k], cv2.CV_32F, 0, 1, ksize=3)) for k in range(3))
        ref_L = float(np.median(L[sl][broad[sl]])) if broad[sl].any() else 150.0
        darker = ((~broad & (L < ref_L - 30)) | (L < 0.55 * ref_L)).astype(np.uint8)
        thick = cv2.morphologyEx(darker, cv2.MORPH_OPEN, np.ones((self.THIN_NEAR,) * 2, np.uint8)).astype(bool)
        far = cv2.morphologyEx(darker, cv2.MORPH_OPEN, np.ones((self.THIN_FAR,) * 2, np.uint8)).astype(bool)
        thick[: self.THIN_SPLIT] |= far[: self.THIN_SPLIT]
        k = 2 * self.LINE_NEAR + 1
        around = cv2.boxFilter(broad.astype(np.float32), -1, (k, k))
        line = darker.astype(bool) & ~thick & (around >= self.LINE_NEED)      # painted lines: thin, on the board
        passable = (broad & (edge < self.EDGE)) | cv2.dilate(line.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        passable[: self.HORIZON] = False
        _, lbl = cv2.connectedComponents(passable.astype(np.uint8), connectivity=4)
        seeds = np.unique(lbl[H - 3:, int(0.2 * W):int(0.8 * W)])
        self._boardlike = broad & (L >= ref_L - 25)        # for the rim test
        # for the bite test: the board's hue, even washed out by glare far away, and as bright as the board
        self._pale = (np.abs(ang - self.ref_ang) <= self.BROAD_TOL) & (chroma >= 0.3 * self.ref_chroma) & \
            (L >= ref_L - 25)
        # for the glare test: the board's own colour, washed out and brighter than the board (the lamp's sheen)
        self._sheen = (np.abs(ang - self.ref_ang) <= self.BROAD_TOL) & (chroma >= self.GLARE_CHROMA * self.ref_chroma) & \
            (L >= ref_L + self.GLARE_L)
        return np.isin(lbl, seeds[seeds > 0]), line

    def _free(self, region: np.ndarray) -> np.ndarray:
        block = ~region
        b = cv2.erode(block.astype(np.uint8), np.ones((self.RUN, 1), np.uint8), anchor=(0, self.RUN - 1),
                      borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
        f = np.where(b, np.arange(self.H)[:, None], -1).max(axis=0)
        return cv2.medianBlur(np.clip(f, 0, 255).astype(np.uint8).reshape(1, -1), 9).ravel().astype(np.int32)

    def path_centre(self, y: float) -> float:
        """Where the car's arc (by the steering now) is at row y: x in the working picture."""
        u = (self.wheel - 50.0) / 50.0
        if abs(u) < 0.08:
            return self.W / 2
        k = u / (self.R_RIGHT if u > 0 else self.R_LEFT)               # 1/cm, + = right
        fwd, _ = self.ground_cm(self.W / 2, y)
        r = 1.0 / abs(k)
        side = r - math.sqrt(r * r - fwd * fwd) if fwd < r else r      # sideways on the arc at that distance
        return self.W / 2 + math.copysign(side, k) / fwd * self.FOCAL

    def in_path(self, x0: int, x1: int, y: int) -> bool:
        """The strip the car drives through: about a third of the picture at the bottom, narrower far away; in a
        turn it covers the straight way and the arc the steering is on."""
        half = self.W * (0.06 + 0.12 * max(0.0, y - self.HORIZON) / (self.H - self.HORIZON))
        c, a = self.W / 2, self.path_centre(y)
        return x1 > min(c, a) - half and x0 < max(c, a) + half

    def _bases(self, free: np.ndarray):
        """Flat stretches of the road's end, nearer than Y_MIN: (x0, x1) with x1 exclusive."""
        x, W = 0, self.W
        while x < W:
            if free[x] < self.Y_MIN:
                x += 1
                continue
            x0, lo, hi = x, int(free[x]), int(free[x])
            while x + 1 < W and free[x + 1] >= self.Y_MIN and abs(int(free[x + 1]) - int(free[x])) <= self.FLAT_STEP \
                    and max(hi, int(free[x + 1])) - min(lo, int(free[x + 1])) <= self.FLAT_RANGE:
                x += 1
                lo, hi = min(lo, int(free[x])), max(hi, int(free[x]))
            x += 1
            yield x0, x

    def _glare(self, x0: int, x1: int, free: np.ndarray) -> bool:
        """The 'object' at columns x0..x1 is only the board shining (see GLARE_MAX)."""
        m = np.zeros((self.H, self.W), bool)
        for x in range(max(0, x0), min(self.W, x1)):
            m[max(self.HORIZON, int(free[x]) - self.GLARE_ROWS):int(free[x]), x] = True
        m &= ~self.region
        return bool(m.sum() >= 20 and self._sheen[m].mean() >= self.GLARE_MAX)

    def _step(self, free: np.ndarray, a: int, b: int, y: int) -> float:
        side = free[max(0, a):max(0, min(self.W, b))]
        return y - float(np.median(side)) if len(side) >= 4 else -99.0

    MOVE_LEVEL = 1.5   # 29-12 runs: standing 0.0-0.8 (one frame of 2.0 now and then), driving / backing 1.5-12

    def _motion(self, frame_bgr: np.ndarray) -> None:
        """Is the car moving? (the speed controller starts backing up ~1 s after it is told to: runs 28-12 21:26,
        29-12 17:49; the avoider counts the way back from when the picture starts to move)."""
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame_bgr, (80, 45), interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if self._grey is not None:
            self.motion = float(np.mean(cv2.absdiff(self._grey, g)))
            self._move_n = self._move_n + 1 if self.motion >= self.MOVE_LEVEL else 0
            self.moving = self._move_n >= 2
        self._grey = g

    def detect(self, frame_bgr: np.ndarray) -> list[BoardObstacle]:
        """Objects in the car's path, nearest first, in the frame's own pixels."""
        W, H = self.W, self.H
        fh, fw = frame_bgr.shape[:2]
        self._motion(frame_bgr)
        small = cv2.GaussianBlur(cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA), (3, 3), 0)
        region, line = self._board(small)
        self._line = line
        self._solid = None                                   # made when an object needs it
        free = self._free(region)
        self.free, self.region = free, region
        fc = region[H - self.FRONT_ROWS:, int(self.FRONT_COLS[0] * W):int(self.FRONT_COLS[1] * W)]
        self.front_blocked = bool(1.0 - fc.mean() >= self.FRONT_MAX)
        out: list[BoardObstacle] = []
        g, w = self.SIDE_GAP, self.SIDE_W
        for x0, x1 in self._bases(free):
            if not self.MIN_W <= x1 - x0 <= self.MAX_W:
                continue
            y = int(np.median(free[x0:x1]))
            if not self.in_path(x0, x1, y):
                continue
            s_left = self._step(free, x0 - g - w, x0 - g, y)
            s_right = self._step(free, x1 + g, x1 + g + w, y)
            both = s_left >= self.STEP_BOTH and s_right >= self.STEP_BOTH
            lo, hi = sorted((W / 2, self.path_centre(y)))
            mid = (x0 + x1) / 2
            centre = max(0.0, lo - mid, mid - hi)                       # from the strip's middle (0 = on it)
            one = max(s_left, s_right) >= self.STEP_ONE and centre / W <= self.ONE_CENTRE
            if not (both or one):
                continue
            rim = self._boardlike[max(0, y - self.RIM_H):max(1, y - 1), x0:x1]
            if rim.size and rim.mean() >= self.RIM_MAX:
                continue                                               # the board's far edge, not an object
            if self._glare(x0, x1, free):
                continue                                               # the lamp shining on the board
            span = H - self.HORIZON
            fl = float(np.mean(H - free[:x0])) / span if x0 > 0 else 0.0
            fr = float(np.mean(H - free[x1:])) / span if x1 < W else 0.0
            sx, sy = fw / W, fh / H
            dist, lft = self.ground_cm(x0, y)
            _, rgt = self.ground_cm(x1, y)
            out.append(BoardObstacle(int(x0 * sx), int(x1 * sx), int(y * sy), y >= self.NEAR_ROW,
                                     round(min(1.0, fl), 3), round(min(1.0, fr), 3),
                                     round(dist, 1), round(lft, 1), round(rgt, 1)))
        for x0, x1, y in self._bites(free):
            if any(o.x0 < x1 * fw / W and o.x1 > x0 * fw / W for o in out):
                continue                                               # already found as a flat base
            if self._glare(x0, x1, free):
                continue                                               # the lamp shining on the board
            sx, sy = fw / W, fh / H
            span = H - self.HORIZON
            fl = float(np.mean(H - free[:x0])) / span if x0 > 0 else 0.0
            fr = float(np.mean(H - free[x1:])) / span if x1 < W else 0.0
            dist, lft = self.ground_cm(x0, y)
            _, rgt = self.ground_cm(x1, y)
            out.append(BoardObstacle(int(x0 * sx), int(x1 * sx), int(y * sy), y >= self.NEAR_ROW,
                                     round(min(1.0, fl), 3), round(min(1.0, fr), 3),
                                     round(dist, 1), round(lft, 1), round(rgt, 1)))
        far = float(np.percentile(free, 20))                    # the board's far end, most of the picture
        for o in out:
            # its whole width: the columns beside the piece seen where the board ends clearly nearer than its far
            # end (a round case close up: the camera finds a piece of its base, the rest of it hides the board too)
            y = int(o.y_base / (fh / H))
            lim = max(far + self.EXT_ROWS, self.Y_MIN)
            a0, a1 = int(o.x0 / (fw / W)), int(o.x1 / (fw / W))
            while a0 > 0 and a0 > int(o.x0 / (fw / W)) - self.EXT_MAX and free[a0 - 1] >= lim:
                a0 -= 1
            while a1 < W and a1 < int(o.x1 / (fw / W)) + self.EXT_MAX and free[a1] >= lim:
                a1 += 1
            o.left_cm = round(min(o.left_cm, self.ground_cm(a0, y)[1]), 1)
            o.right_cm = round(max(o.right_cm, self.ground_cm(a1, y)[1]), 1)
            rl, rr = self.road_edges(int(o.x0 / (fw / W)), int(o.x1 / (fw / W)), int(o.y_base / (fh / H)))
            # an edge inside the object or under the car itself is the object's own dark base, not the track's
            o.road_left_cm = rl if rl < min(o.left_cm, -self.CAR_EDGE_CM) else -99.0
            o.road_right_cm = rr if rr > max(o.right_cm, self.CAR_EDGE_CM) else 99.0
        out.sort(key=lambda o: -o.y_base)
        return out

    def _solid_mask(self) -> np.ndarray:
        if self._solid is None:
            m = cv2.dilate(self._line.astype(np.uint8), np.ones((3, 3), np.uint8))
            n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = (st[:, cv2.CC_STAT_HEIGHT] >= self.SOLID_H) | (st[:, cv2.CC_STAT_WIDTH] >= self.SOLID_W)
            keep[0] = False
            self._solid = keep[lbl]
            self._solid_lbl = np.where(self._solid, lbl, 0)
        return self._solid

    def road_edges(self, x0: int, x1: int, y: int) -> tuple[float, float]:
        """Sideways cm (+ = right) of the track's edge left and right of an object standing at row y: the first
        solid line beside it, or where the board ends, in the rows from its base to 8 rows nearer; the nearest
        counts."""
        solid, region, W = self._solid_mask(), self.region, self.W
        own = np.unique(self._solid_lbl[max(0, y - 6):min(self.H, y + 4), max(0, x0 - 4):min(W, x1 + 4)])
        if own.size > 1 or (own.size == 1 and own[0] != 0):
            solid = solid & ~np.isin(self._solid_lbl, own[own > 0])     # its own shadow / dark base: not a line
        bl, br, ll, lr = -99.0, 99.0, -99.0, 99.0
        for yy in range(min(self.H - 1, y), min(self.H, y + 9), 2):
            on = np.where(region[yy])[0]
            if on.size:                                               # the board's own end in that row
                if on[0] > 0:
                    bl = max(bl, self.ground_cm(on[0], yy)[1])
                if on[-1] < W - 1:
                    br = min(br, self.ground_cm(on[-1], yy)[1])
            ls = np.where(solid[yy, :max(0, x0 - 2)])[0]
            if ls.size:                                               # the first solid line left of it
                ll = max(ll, self.ground_cm(ls[-1], yy)[1])
            rs = np.where(solid[yy, min(W, x1 + 2):])[0]
            if rs.size:
                lr = min(lr, self.ground_cm(min(W, x1 + 2) + rs[0], yy)[1])
        # 28-12 20:48: the road is ~12 cm between its solid lines, the case covered half of it: inside the lines
        # there was no way round. The body may go LINE_OVER_CM over a solid line (the car's middle stays inside
        # the track), but never nearer than BOARD_GAP_CM to the board's end (18:47 it went onto the floor).
        left = max(bl + self.BOARD_GAP_CM if bl > -90 else -99.0, ll - self.LINE_OVER_CM if ll > -90 else -99.0)
        right = min(br - self.BOARD_GAP_CM if br < 90 else 99.0, lr + self.LINE_OVER_CM if lr < 90 else 99.0)
        return round(left, 1), round(right, 1)

    def _bites(self, free: np.ndarray):
        """(x0, x1, y) of bites out of the board's end, in the car's path, not touching the picture's sides."""
        f = free.astype(np.uint8).reshape(1, -1)
        k = np.ones((1, self.BITE_K), np.uint8)
        base = cv2.dilate(cv2.erode(f, k, borderType=cv2.BORDER_REPLICATE), k, borderType=cv2.BORDER_REPLICATE)
        bite = (f.astype(np.int32) - base.astype(np.int32)).ravel() >= self.BITE_ROWS
        run = np.diff(np.r_[0, bite.astype(np.int8), 0])
        for x0, x1 in zip(np.where(run == 1)[0], np.where(run == -1)[0]):
            if x1 - x0 < self.MIN_W or x0 == 0 or x1 == self.W:
                continue
            y = int(np.percentile(free[x0:x1], 75))
            if y < self.Y_MIN or not self.in_path(x0, x1, y):
                continue
            rim = self._boardlike[max(0, y - self.RIM_H):max(1, y - 1), x0:x1]
            if self.BITE_RIM and rim.size and rim.mean() >= self.RIM_MAX:
                continue                                               # a line at the board's far edge
            cols = [self._pale[int(base[0, x]):int(free[x]) + 1, x] for x in range(x0, x1)]
            inside = np.concatenate(cols) if cols else np.zeros(0, bool)
            if inside.size and inside.mean() >= self.BITE_BOARD:
                continue                    # the bite is board colour: board cut off by a thick line, not a thing
            yield int(x0), int(x1), y
