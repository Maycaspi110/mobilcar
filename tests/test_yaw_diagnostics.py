"""Deterministic synthetic tests for the experimental yaw audit (numpy only)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.yaw_diagnostics import current_median, robust_rotation, unit, window_errors


def Ry(q):
    c,s=math.cos(q),math.sin(q)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def Rx(q):
    c,s=math.cos(q),math.sin(q)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])


def scene(seed=8, side=False):
    rng=np.random.default_rng(seed)
    return unit(np.column_stack((rng.uniform(.25,.9,120) if side else rng.uniform(-.85,.85,120),
                                 rng.uniform(-.55,-.12,120), np.ones(120))))


class YawDiagnosticsTests(unittest.TestCase):
    def test_both_turn_directions_and_stationary(self):
        a=scene()
        for angle in (0., .04, -.07):
            b=a @ Ry(angle).T
            self.assertAlmostEqual(current_median(a,b),angle,places=10)
            self.assertAlmostEqual(robust_rotation(a,b).yaw,angle,places=10)

    def test_pitch_mimics_yaw_and_3d_rotation_separates_it(self):
        a=scene(side=True)
        # Old and new calibrated rays; yaw +3 deg, pitch +4 deg.
        yaw=math.radians(3)
        b=a @ (Rx(math.radians(4)) @ Ry(yaw)).T
        plain=current_median(a,b)
        fit=robust_rotation(a,b)
        self.assertGreater(abs(plain-yaw),math.radians(.15))
        self.assertLess(abs(fit.yaw-yaw),1e-7)

    def test_outliers(self):
        a=scene()
        yaw=math.radians(-5)
        b=a @ (Rx(math.radians(2)) @ Ry(yaw)).T
        b[:24]=scene(seed=19)[:24]  # 20% wrong tracks
        fit=robust_rotation(a,b)
        self.assertIsNotNone(fit)
        self.assertLess(abs(fit.yaw-yaw),math.radians(.1))
        self.assertGreaterEqual(fit.inliers,90)

    def test_translation_is_not_automatically_removed(self):
        a=scene(side=True)
        depths=np.random.default_rng(51).uniform(.4,2.5,len(a))
        b=unit(a*depths[:,None]-[0,0,.007])
        fit=robust_rotation(a,b)
        self.assertGreater(abs(fit.yaw),math.radians(.05))

    def test_degenerate_bearings_do_not_report_confident_fit(self):
        a=np.repeat([[0.,0.,1.]],25,axis=0)
        self.assertIsNone(robust_rotation(a,a))
        self.assertIsNone(robust_rotation(a[:4],a[:4]))

    def test_window_scoring_common_support_and_no_fill(self):
        rows=[dict(t0=i/20,t1=(i+1)/20,raw_yaw=.01,fb_yaw=.01,rotation_yaw=.01)
              for i in range(40)]
        t=np.arange(41)/20
        result=window_errors(rows,t,t*.2,.5)
        self.assertGreater(result["n_common_windows"],0)
        self.assertLess(result["rotation_yaw"]["mae_deg"],1e-9)
        rows[14]["fb_yaw"]=None
        self.assertLess(window_errors(rows,t,t*.2,.5)["n_common_windows"],result["n_common_windows"])
        self.assertEqual(window_errors([],t,t*.2,.5)["n_common_windows"],0)


if __name__=="__main__":
    unittest.main()
