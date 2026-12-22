"""simple_drive.py corner rule: full lock before a corner tighter than the car's lock radius."""
from types import SimpleNamespace

import numpy as np

from mobilcar.simple_drive import SimpleConfig, SimpleDrive


def _corner(dist: float, side: int = 1) -> np.ndarray:
    """Centre path: straight ahead to `dist`, then a sharp 90 deg turn to `side`."""
    a = np.column_stack([np.zeros(10), np.linspace(0.05, dist, 10)])
    b = np.column_stack([side * np.linspace(0.01, 0.10, 10), np.full(10, dist + 0.01)])
    return np.vstack([a, b])


def _cr(centre, source="center"):
    return SimpleNamespace(source=source, centre=centre, turn=0)


def test_corner_fires_only_near_and_after_two_frames():
    d = SimpleDrive(SimpleConfig(enabled=True, corner=True, corner_r=0.14))
    assert d.step(0.00, _cr(_corner(0.25)), 45.0, 20.0, True) == (45.0, 20.0)     # far: ASG4's wheel
    assert d.step(0.04, _cr(_corner(0.12)), 45.0, 20.0, True) == (45.0, 20.0)     # first near frame
    assert d.step(0.08, _cr(_corner(0.11)), 45.0, 20.0, True)[0] == 100.0         # second: full right
    assert d.step(0.12, _cr(np.empty((0, 2)), "none"), 45.0, 20.0, False)[0] == 100.0   # blind: kept


def test_corner_left_and_release_when_aligned():
    d = SimpleDrive(SimpleConfig(enabled=True, corner=True, corner_r=0.14, corner_min_s=0.2))
    d.step(0.00, _cr(_corner(0.12, -1)), 50.0, 20.0, True)
    assert d.step(0.04, _cr(_corner(0.11, -1)), 50.0, 20.0, True)[0] == 0.0
    straight = np.column_stack([np.zeros(10), np.linspace(0.05, 0.3, 10)])
    assert d.step(0.10, _cr(straight), 50.0, 20.0, True)[0] == 0.0               # before corner_min_s
    assert d.step(0.30, _cr(straight), 52.0, 20.0, True) == (52.0, 20.0)          # aligned: released


def test_corner_times_out():
    d = SimpleDrive(SimpleConfig(enabled=True, corner=True, corner_max_s=1.0))
    d.step(0.00, _cr(_corner(0.10)), 50.0, 20.0, True)
    d.step(0.04, _cr(_corner(0.10)), 50.0, 20.0, True)
    assert d.step(1.10, _cr(np.empty((0, 2)), "none"), 50.0, 20.0, False) == (50.0, 20.0)


def test_from_dict_reads_corner_keys():
    cfg = SimpleConfig.from_dict({"enabled": True, "corner": True, "corner_src": "center"})
    assert cfg.corner and cfg.corner_src == "center"
