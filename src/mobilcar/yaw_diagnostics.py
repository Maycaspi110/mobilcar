"""Experimental yaw diagnostics, isolated from the live Mobilcar controller.

All rays are calibrated unit bearings in (right, down, forward) coordinates.
Positive yaw means LEFT. No commands, lap closure or board-size rescaling.
The rotation-only fit is a candidate, not a translation/parallax correction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def unit(rays):
    rays = np.asarray(rays, dtype=float)
    if rays.ndim != 2 or rays.shape[1] != 3 or not np.isfinite(rays).all():
        raise ValueError("expected finite Nx3 rays")
    n = np.linalg.norm(rays, axis=1)
    if np.any(n < 1e-12):
        raise ValueError("zero ray")
    return rays / n[:, None]


def azimuth_delta(a, b):
    return wrap(np.arctan2(b[:, 0], b[:, 2]) - np.arctan2(a[:, 0], a[:, 2]))


def current_median(a, b):
    """Same azimuth gate as RoomHeadingVO (including minimum inlier fraction)."""
    if len(a) < 10:
        return None
    turn = azimuth_delta(a, b)
    m = np.median(turn)
    good = np.abs(wrap(turn - m)) < max(0.0075, 0.3 * abs(m))
    if good.mean() < 0.5:
        return None
    return float(np.median(turn[good]))


def _rotation(a, b, w):
    # Solve b ~ R a with the proper SO(3) rotation (not a reflection).
    cross = (b * w[:, None]).T @ a
    u, singular, vt = np.linalg.svd(cross)
    fix = np.diag([1., 1., np.linalg.det(u @ vt)])
    return u @ fix @ vt, singular


@dataclass(frozen=True)
class RotationFit:
    yaw: float
    residual_deg: float
    inliers: int
    inlier_fraction: float
    spread_ratio: float
    rotation: np.ndarray


def robust_rotation(a, b, *, residual_floor_deg=0.20, minimum=10):
    """Robust full 3D rotation of static *distant* rays.

    IRLS with bounded Tukey weights; initializes with yaw-only to reduce
    the leverage of bad tracks. Rejects insufficient geometric support.
    Translation (especially near/asymmetric features) can bias this fit;
    the residual is a diagnostic, NOT a calibrated yaw uncertainty.
    """
    a, b = unit(a), unit(b)
    if len(a) != len(b) or len(a) < minimum:
        return None
    yaw = float(np.median(azimuth_delta(a, b)))
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

    def residual(R):
        # chord distances avoid arccos loss of precision for tiny rotations
        return 2 * np.arcsin(np.clip(np.linalg.norm(a @ R.T - b, axis=1) / 2, 0, 1))

    floor = math.radians(residual_floor_deg)
    for _ in range(12):
        e = residual(R)
        med = np.median(e)
        mad = 1.4826 * np.median(np.abs(e - med))
        cutoff = max(floor, 2.5 * med, med + 4 * mad)
        z = e / cutoff
        w = np.maximum(1 - z * z, 0) ** 2
        if np.count_nonzero(w > 0) < minimum:
            return None
        new, singular = _rotation(a, b, w)
        diff = np.linalg.norm(new - R)
        R = new
        if diff < 1e-9:
            break

    e = residual(R)
    med = np.median(e)
    mad = 1.4826 * np.median(np.abs(e - med))
    inliers = e <= max(floor, 2.5 * med, med + 4 * mad)
    if inliers.sum() < minimum or inliers.mean() < 0.5:
        return None
    # Angular support: narrow/collinear rays make parts of rotation poorly observable.
    eig = np.linalg.eigvalsh(a[inliers].T @ a[inliers])
    spread = float(eig[1] / max(eig[2], 1e-12))
    if spread < 1e-3:
        return None
    # R maps old-frame rays into the new frame. The new forward direction
    # expressed in the old frame is R.T @ ez. Its horizontal left bearing:
    yaw = math.atan2(-R[2, 0], R[2, 2])
    return RotationFit(yaw, math.degrees(float(np.median(e[inliers]))),
                       int(inliers.sum()), float(inliers.mean()), spread, R)


def sector_disagreement(a, b):
    """Difference between left and right image-sector yaw estimates (radians).
    Large disagreement can flag translation, pitch/roll or tracking errors.
    Never force this diagnostic to zero or use it as ground truth.
    """
    t = azimuth_delta(a, b)
    left, right = a[:, 0] < -0.15, a[:, 0] > 0.15
    if min(left.sum(), right.sum()) < 5:
        return None
    return float(wrap(np.median(t[right]) - np.median(t[left])))


def window_errors(rows, gt_t, gt_yaw, duration):
    """Score increments over common valid windows using fixed synchronization.

    rows keys: t0, t1, raw_yaw, fb_yaw, rotation_yaw (radians).
    All estimators must be available on every interval in a scored window.
    No re-alignment, gain fit, or angle closure; no interpolation across
    a phone tracking gap > 0.2 s.
    """
    fields = ("raw_yaw", "fb_yaw", "rotation_yaw")
    if not rows:
        return {"n_common_windows": 0}
    t0 = np.array([r["t0"] for r in rows])
    t1 = np.array([r["t1"] for r in rows])
    est = np.array([[np.nan if r[k] is None else r[k] for k in fields] for r in rows])
    gt_t, gt_yaw = np.asarray(gt_t), np.unwrap(gt_yaw)
    if len(gt_t) < 2 or not np.all(np.diff(gt_t) > 0):
        raise ValueError("ground truth timestamps must be strictly increasing")
    good = np.isfinite(est).all(axis=1) & (t1 > t0) & (t1 - t0 <= 0.2)
    errors = []
    for i in range(0, len(rows), 3):
        j = int(np.searchsorted(t1, t0[i] + duration))
        if j >= len(rows) or not good[i:j + 1].all():
            continue
        if not np.allclose(t0[i + 1:j + 1], t1[i:j], atol=1e-5, rtol=0):
            continue
        if t0[i] < gt_t[0] or t1[j] > gt_t[-1]:
            continue
        lo = max(0, np.searchsorted(gt_t, t0[i], side="right") - 1)
        hi = min(len(gt_t), np.searchsorted(gt_t, t1[j], side="left") + 1)
        if np.any(np.diff(gt_t[lo:hi]) > 0.2):
            continue
        truth = np.interp(t1[j], gt_t, gt_yaw) - np.interp(t0[i], gt_t, gt_yaw)
        errors.append(np.degrees(est[i:j + 1].sum(axis=0) - truth))
    a = np.asarray(errors)
    result = {"n_common_windows": len(a)}
    if len(a):
        for k, col in zip(fields, a.T):
            result[k] = {"bias_deg": float(np.mean(col)),
                         "mae_deg": float(np.mean(np.abs(col))),
                         "p90_abs_deg": float(np.percentile(np.abs(col), 90))}
    return result
