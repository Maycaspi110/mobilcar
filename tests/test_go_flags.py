"""go.py: the object options the real car gets (31-12: the city goes round by default, as city-try does)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import go  # noqa: E402


def test_city_goes_round_by_default_like_city_try():
    assert go.obstacle_flags(NS(obstacles=True, city=True, go_around=False, no_go_around=False)) == \
        ["--obstacles", "--go-around"]
    src = (Path(go.__file__)).read_text(encoding="utf-8")
    assert src.count('"--obstacles", "--go-around", "--realtime"') == 2     # city-try and obstacles-try


def test_no_go_around_only_stops():
    assert go.obstacle_flags(NS(obstacles=True, city=True, go_around=False, no_go_around=True)) == ["--obstacles"]


def test_obstacles_mode_stops_only_unless_asked():
    assert go.obstacle_flags(NS(obstacles=True, city=False, go_around=False, no_go_around=False)) == ["--obstacles"]
    assert go.obstacle_flags(NS(obstacles=True, city=False, go_around=True, no_go_around=False)) == \
        ["--obstacles", "--go-around"]
    assert go.obstacle_flags(NS(obstacles=False, city=False, go_around=True, no_go_around=False)) == []
