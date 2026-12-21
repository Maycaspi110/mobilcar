"""tools/pink30/any_board.py: a light board of any colour with dark lines becomes white paper with dark ink."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.pink30.any_board import AnyBoardEnhancer  # noqa: E402


def board_frame(board_bgr, line_bgr, floor_bgr=(110, 112, 115)):
    """640x360: floor on top, the board below row 200 with a thick line down the middle."""
    f = np.full((360, 640, 3), floor_bgr, np.uint8)
    f[200:] = board_bgr
    cv2.line(f, (320, 359), (330, 200), line_bgr, 14)
    return f


@pytest.mark.parametrize("board, line", [
    ((235, 235, 235), (30, 30, 30)),      # white board, black line
    ((230, 232, 234), (200, 60, 20)),     # white board, BLUE line
    ((200, 150, 235), (30, 30, 30)),      # pink board, black line
    ((120, 230, 240), (140, 40, 20)),     # yellow board, dark blue line
])
def test_board_is_paper_and_line_is_ink(board, line):
    e = AnyBoardEnhancer()
    for _ in range(3):
        r = e.process(board_frame(board, line))
    out = r.det_frame
    paper = out[330, 100]
    ink = out[330, 321]
    assert r.board_frac > 0.8
    assert paper.min() > 200 and np.ptp(paper.astype(int)) < 6        # neutral white
    assert ink.max() < 90                                              # dark ink
    assert tuple(out[160, 100]) == AnyBoardEnhancer.NON_PAPER_BGR      # above the detector's rows


def test_relearns_when_started_off_the_board():
    e = AnyBoardEnhancer()
    floor = np.full((360, 640, 3), (60, 140, 90), np.uint8)            # a green floor: learned as "the board"
    e.process(floor)
    pink = board_frame((200, 150, 235), (30, 30, 30))
    fracs = [e.process(pink).board_frac for _ in range(AnyBoardEnhancer.RELEARN_FRAMES + 3)]
    assert fracs[0] < 0.1 and fracs[-1] > 0.8
