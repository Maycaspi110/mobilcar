r"""Visual odometry: ground truth from an overhead phone video (for checking only, never an input of the odometry).

The phone is held by hand, close to the board, so no frame shows the whole board. Each phone frame is mapped to
the board's plane in centimetres:
  1. frame -> reference frame: SIFT matches on the whole picture (the floor tiles and the board lie in one plane),
     RANSAC homography; a frame that does not match the reference is matched to the previous good frame.
  2. reference frame -> board (cm): the board's 4 straight edges, collected from all frames in the reference
     plane and fitted as lines; their crossings are the 4 corners of the 70 x 100 cm board (May's ruler).
  3. the car: difference to the empty board (median of the rectified frames), the biggest blob of car size;
     centre = blob centroid, heading = its long axis, the 180 deg ambiguity solved by the direction of motion.
  4. height: the blob is the top of the car, above the board. The phone's focal length and position come from
     the board homography (square pixels, centre of the picture as the principal point), and the point is moved
     down to the board along the phone's ray. CAR_TOP_CM is the height used (an estimate, see the report).
  5. the rear axle: REAR_AXLE_BEHIND_CENTRE_CM behind the blob's centre along the heading (the stickers are not
     visible in a WhatsApp-compressed video; with the wheelbase 4.4 cm centred in the 6.8 cm body: 2.2 cm).

usage: tools/odometry_gt.py PHONE.mp4 [--out outputs/odometry/gt] [--board-cm 70 100]
writes gt_<name>.csv (t, x_cm, y_cm, yaw_rad, ok, speed_cm_s) + gt_<name>.json (quality) + gt_<name>.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

PX_PER_CM = 4.0                 # the rectified board picture
CAR_TOP_CM = 2.5                # effective height of the car's blob above the board (body 3.9 cm high)
REAR_AXLE_BEHIND_CENTRE_CM = 2.2
CAR_AREA_CM2 = (8.0, 40.0)      # the car's footprint 6.8 x 3.2 = 22 cm2 (blur, shadow and LEDs change it)


def savgol_filter(y, window, order):
    """Savitzky-Golay smoothing (numpy only; edges: the fit of the first / last window)."""
    y = np.asarray(y, float)
    h = window // 2
    x = np.arange(-h, h + 1)
    A = np.vander(x, order + 1, increasing=True)
    c = np.linalg.pinv(A)[0]
    out = np.convolve(np.pad(y, h, mode="edge"), c[::-1], mode="valid")
    return out


def is_pink(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] > 150) | (hsv[..., 0] < 8)) & (hsv[..., 1] > 60) & (hsv[..., 2] > 110)


def pink_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] > 150) | (hsv[..., 0] < 8)) & (hsv[..., 1] > 60) & (hsv[..., 2] > 110)).astype(np.uint8)
    m = cv2.morphologyEx(m * 255, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return ((lab == big) * 255).astype(np.uint8)


class Register:
    """frame -> reference frame homographies."""

    def __init__(self, ref):
        self.sift = cv2.SIFT_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.ref_kp, self.ref_des = self.sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
        self.prev = None          # (kp, des, H_to_ref)

    def _fit(self, kp, des, kp2, des2):
        if des is None or des2 is None or len(kp) < 8 or len(kp2) < 8:
            return None, 0
        good = [m for m, n in (p for p in self.bf.knnMatch(des, des2, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 12:
            return None, len(good)
        a = np.float32([kp[m.queryIdx].pt for m in good])
        b = np.float32([kp2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        return (H, int(inl.sum())) if H is not None else (None, 0)

    def __call__(self, frame):
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        H, n = self._fit(kp, des, self.ref_kp, self.ref_des)
        if (H is None or n < 40) and self.prev is not None:
            Hp, n_p = self._fit(kp, des, self.prev[0], self.prev[1])
            if Hp is not None and n_p >= 40:
                H, n = self.prev[2] @ Hp, n_p
        if H is not None and n >= 40:
            self.prev = (kp, des, H)
            return H, n
        return None, n


def fit_board(edge_pts, board_cm):
    """4 lines through the board's edge points (reference plane) -> corners ordered with the board's axes."""
    pts = edge_pts.copy()
    lines = []
    rng = np.random.default_rng(0)
    for _ in range(4):
        best = None
        for _ in range(3000):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            if np.hypot(*d) < 80:
                continue
            nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
            inl = np.abs((pts - pts[i]) @ nrm) < 2.5
            if best is None or inl.sum() > best[0]:
                best = (inl.sum(), inl)
        inl = best[1]
        q = pts[inl]
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c)
        lines.append((c, vt[0]))
        pts = pts[~inl]
        if len(pts) < 50:
            break
    if len(lines) < 4:
        raise RuntimeError("could not find the board's 4 edges")
    # pair the lines into 2 directions; crossings of each line of one pair with each of the other
    ang = [math.atan2(v[1], v[0]) % math.pi for _, v in lines]
    order = sorted(range(4), key=lambda k: ang[k])
    gaps = [(ang[order[(k + 1) % 4]] - ang[order[k]]) % math.pi for k in range(4)]
    k = int(np.argmax(gaps))
    A = [order[(k + 1) % 4], order[(k + 2) % 4]]
    B = [order[(k + 3) % 4], order[k]]

    def cross(l1, l2):
        (c1, v1), (c2, v2) = l1, l2
        s = np.linalg.solve(np.column_stack([v1, -v2]), c2 - c1)
        return c1 + s[0] * v1

    corners = np.array([cross(lines[a], lines[b]) for a in A for b in B])
    c = corners.mean(0)
    corners = corners[np.argsort(np.arctan2(corners[:, 1] - c[1], corners[:, 0] - c[0]))]
    side = [np.hypot(*(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    if side[0] + side[2] > side[1] + side[3]:      # start on a short side: corner0 -> corner1 = width
        corners = np.roll(corners, -1, axis=0)
    w, h = board_cm
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return corners, cv2.getPerspectiveTransform(np.float32(corners), dst)


def phone_pose(H_cm_to_img, size):
    """focal length (px) and the phone's position (cm, board frame, height Z) from the plane homography."""
    w, h = size
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    G = T @ H_cm_to_img                     # principal point at the origin
    g1, g2 = G[:, 0], G[:, 1]
    # r1 . r2 = 0 and |r1| = |r2| with K = diag(f, f, 1)
    num = g1[0] * g2[0] + g1[1] * g2[1]
    den = g1[2] * g2[2]
    f2_a = -num / den if abs(den) > 1e-12 else np.nan
    num2 = (g1[0] ** 2 + g1[1] ** 2) - (g2[0] ** 2 + g2[1] ** 2)
    den2 = g2[2] ** 2 - g1[2] ** 2
    f2_b = num2 / den2 if abs(den2) > 1e-12 else np.nan
    f2 = np.nanmean([x for x in (f2_a, f2_b) if np.isfinite(x) and x > 0]) if any(
        np.isfinite(x) and x > 0 for x in (f2_a, f2_b)) else np.nan
    f = math.sqrt(f2)
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    M = Kinv @ G
    lam = 1 / np.linalg.norm(M[:, 0])
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    r3 = np.cross(r1, r2)
    R = np.column_stack([r1, r2, r3])
    C = -R.T @ t                              # camera centre in board coordinates (cm)
    if C[2] < 0:
        C = -R.T @ (-t)
    return f, C


def run(video, out, board_cm=(70, 100), step=1):
    out.mkdir(parents=True, exist_ok=True)
    name = Path(video).stem.replace(" ", "_")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    n = len(frames)
    size = (frames[0].shape[1], frames[0].shape[0])
    ref_i = n // 2
    reg = Register(frames[ref_i])
    Hs, inliers = [None] * n, [0] * n
    order = list(range(ref_i, n)) + list(range(ref_i - 1, -1, -1))
    for k, i in enumerate(order):
        if i == ref_i - 1:
            reg.prev = None
        Hs[i], inliers[i] = (np.eye(3), 9999) if i == ref_i else reg(frames[i])
    # board edges in the reference plane
    edge = []
    for i in range(0, n, 10):
        if Hs[i] is None:
            continue
        m = pink_mask(frames[i])
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float32)
        x, y = c[:, 0], c[:, 1]
        keep = (x > 4) & (y > 4) & (x < size[0] - 5) & (y < size[1] - 5)
        if keep.sum() < 20:
            continue
        edge.append(cv2.perspectiveTransform(c[keep][None], Hs[i])[0][::3])
    edge = np.vstack(edge)
    corners, H_ref_cm = fit_board(edge, board_cm)
    # rectified board pictures, background, car
    W, Hh = int(board_cm[0] * PX_PER_CM), int(board_cm[1] * PX_PER_CM)
    S = np.diag([PX_PER_CM, PX_PER_CM, 1.0])
    rect = []
    for i in range(n):
        if Hs[i] is None:
            rect.append(None)
            continue
        rect.append(cv2.warpPerspective(frames[i], S @ H_ref_cm @ Hs[i], (W, Hh), flags=cv2.INTER_LINEAR,
                                        borderValue=(0, 0, 0)))
    sample = [r for r in rect[::max(1, n // 60)] if r is not None]
    stack = np.stack(sample).astype(np.float32)
    valid = stack.sum(axis=3) > 0
    stack[~valid] = np.nan
    bg = np.nanmedian(stack, axis=0)
    bg = np.nan_to_num(bg).astype(np.uint8)
    t_axis = np.arange(n) / fps
    rows = []
    a_lo, a_hi = CAR_AREA_CM2[0] * PX_PER_CM ** 2, CAR_AREA_CM2[1] * PX_PER_CM ** 2
    bg_pink = is_pink(bg)
    edge_cm = 1.5                                   # registration slips show at the board's border
    inner = np.zeros(bg_pink.shape, bool)
    e = int(edge_cm * PX_PER_CM)
    inner[e:-e, e:-e] = True
    gate_px = 3.0 * PX_PER_CM                        # 60 fps, < 1 cm a frame: a jump of > 3 cm is another blob
    last = None
    for i in range(n):
        r = rect[i]
        if r is None:
            rows.append([t_axis[i], np.nan, np.nan, np.nan, 0, inliers[i]])
            continue
        m = (bg_pink & ~is_pink(r) & inner & (r.sum(axis=2) > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        k, lab, st, cen = cv2.connectedComponentsWithStats(m)
        cand = [j for j in range(1, k) if a_lo <= st[j, cv2.CC_STAT_AREA] <= a_hi]
        if last is not None and i - last[0] <= 15:
            cand = [j for j in cand if np.hypot(*(cen[j] - last[1])) <= gate_px * (1 + (i - last[0]) / 3)]
        if not cand:
            rows.append([t_axis[i], np.nan, np.nan, np.nan, 0, inliers[i]])
            continue
        j = (min(cand, key=lambda q: np.hypot(*(cen[q] - last[1]))) if last is not None and i - last[0] <= 15
             else max(cand, key=lambda q: st[q, cv2.CC_STAT_AREA]))
        ys, xs = np.nonzero(lab == j)
        p = np.column_stack([xs, ys]).astype(float)
        c = p.mean(0)
        _, sv, vt = np.linalg.svd(p - c, full_matrices=False)
        ax = vt[0]
        last = (i, c)
        rows.append([t_axis[i], c[0] / PX_PER_CM, c[1] / PX_PER_CM, math.atan2(ax[1], ax[0]), 1, inliers[i]])
    g = np.array(rows, float)
    # height correction: phone position from the reference homography
    H_cm_ref = np.linalg.inv(H_ref_cm)
    f_px, C = phone_pose(H_cm_ref, size)
    ok = g[:, 4] == 1
    if np.isfinite(f_px) and C[2] > CAR_TOP_CM:
        # the phone moves a little in the hand: use each frame's own position
        for i in np.nonzero(ok)[0]:
            Hi = np.linalg.inv(H_ref_cm @ Hs[i])
            try:
                _, Ci = phone_pose(Hi, size)
            except (ValueError, np.linalg.LinAlgError):
                Ci = C
            if not np.all(np.isfinite(Ci)) or Ci[2] <= CAR_TOP_CM:
                Ci = C
            p = g[i, 1:3]
            g[i, 1:3] = Ci[:2] + (p - Ci[:2]) * (Ci[2] - CAR_TOP_CM) / Ci[2]
    # outliers: a point more than 1.5 cm from the median of its +-5 neighbours is a wrong blob (glint, edge)
    ok = g[:, 4] == 1
    for _ in range(2):
        idx = np.nonzero(ok)[0]
        for q, i in enumerate(idx):
            nb = idx[max(0, q - 5):q + 6]
            med = np.median(g[nb, 1:3], axis=0)
            if np.hypot(*(g[i, 1:3] - med)) > 1.5:
                ok[i] = False
    g[~ok, 4] = 0
    # smoothing over 0.2 s (positions) and 0.3 s (heading), only across found frames
    idx = np.nonzero(ok)[0]
    wpos = max(5, int(0.2 * fps) | 1)
    wyaw = max(7, int(0.3 * fps) | 1)
    if len(idx) > wyaw:
        g[idx, 1] = savgol_filter(g[idx, 1], wpos, 2)
        g[idx, 2] = savgol_filter(g[idx, 2], wpos, 2)
    # heading = direction of motion of the blob's centre (forward driving), held while the car stands.
    # The blob's long axis is too noisy in a compressed video (and has a 180 deg ambiguity). The centre is
    # ~2.2 cm ahead of the rear axle, so in a turn of radius R its motion is atan(2.2 / R) off the heading
    # (<= 10 deg at the tightest R ~ 12 cm): a bounded offset, it does not add up over a lap.
    win = max(2, int(round(0.1 * fps)))
    yaw = np.full(n, np.nan)
    last = None
    for i in range(n):
        lo, hi = i - win, i + win
        if lo >= 0 and hi < n and ok[lo] and ok[hi] and ok[i]:
            mv = g[hi, 1:3] - g[lo, 1:3]
            if np.hypot(*mv) / (2 * win / fps) > 3.0:
                last = math.atan2(mv[1], mv[0])
        if ok[i] and last is not None:
            yaw[i] = last
    have = np.isfinite(yaw)
    yaw[have] = np.unwrap(yaw[have])
    if have.sum() > wyaw:
        yaw[have] = savgol_filter(yaw[have], wyaw, 2)
    g[:, 3] = yaw
    ok &= have
    g[~ok, 4] = 0
    # rear axle = behind the centre along the heading (the centre's motion direction: <= 10 deg off in the
    # tightest turn, a bounded offset; a joint rear-axle / heading solve was tried and made the track noisier)
    g[ok, 1] -= REAR_AXLE_BEHIND_CENTRE_CM * np.cos(g[ok, 3])
    g[ok, 2] -= REAR_AXLE_BEHIND_CENTRE_CM * np.sin(g[ok, 3])
    sp = np.full(n, np.nan)
    for i in range(win, n - win):
        if ok[i - win] and ok[i + win]:
            sp[i] = np.hypot(*(g[i + win, 1:3] - g[i - win, 1:3])) / (2 * win / fps)
    with (out / f"gt_{name}.csv").open("w") as fh:
        fh.write("t,x_cm,y_cm,yaw_rad,ok,inliers,speed_cm_s\n")
        for r, s in zip(g, sp):
            fh.write(",".join(f"{v:.4f}" for v in r[:4]) + f",{int(r[4])},{int(r[5])},{s:.3f}\n")
    rep = {"video": str(video), "frames": n, "fps": fps, "size": size, "registered": int(sum(h is not None for h in Hs)),
           "car_found": int(ok.sum()), "board_corners_ref_px": corners.round(1).tolist(),
           "phone_focal_px": round(float(f_px), 1) if np.isfinite(f_px) else None,
           "phone_height_cm": round(float(C[2]), 1) if np.all(np.isfinite(C)) else None,
           "car_top_cm": CAR_TOP_CM, "rear_axle_behind_centre_cm": REAR_AXLE_BEHIND_CENTRE_CM}
    vis = bg.copy()
    pts = (g[ok, 1:3] * PX_PER_CM).astype(np.int32)
    cv2.polylines(vis, [pts], False, (255, 0, 0), 1)
    cv2.imwrite(str(out / f"gt_{name}.png"), vis)
    cv2.imwrite(str(out / f"gt_{name}_board.png"), bg)
    (out / f"gt_{name}.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="outputs/odometry/gt")
    ap.add_argument("--board-cm", type=float, nargs=2, default=(70, 100))
    a = ap.parse_args()
    print(json.dumps(run(a.video, Path(a.out), tuple(a.board_cm)), indent=1))
