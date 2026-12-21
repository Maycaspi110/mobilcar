"""Any-colour board for Demo 30: a LIGHT board (pink, white, yellow, light blue ...) with DARK lines
(black, blue, dark green ...). Same contract as PinkBoardEnhancer: the detector gets neutral white paper
with crisp dark ink, and everything off the board is painted the warm "non-paper" colour its guards reject.

What changes against the pink one is only how the board is found:
1. At the start the board's colour is learned from the bottom of the picture (the car stands on it):
   the brightest 60 % of the bottom-centre pixels, their median hue, saturation and value.
2. A colourful board (saturation of the reference >= 40, e.g. pink) is found by its hue (+-20), like the
   pink enhancer but for any hue. A white / grey board (low saturation) is found as "bright and not
   colourful": V above 72 % of the board's own brightness and S at most the board's S + 25 (a light
   grey floor can still pass: start the car ON the board).
   The reference follows slow light changes (white balance, the hallway's lamps). If the board is
   (almost) not seen for RELEARN_FRAMES frames in a row (the run started off the board, or the colour
   was learned wrong), the colour is learned again from the bottom of the picture.
3. The ink channel is the board's brightest colour channel (pink -> red, as in the pink enhancer); on a
   white board it is the darkest channel of each pixel, so blue, red or green ink all come out dark.
The cleanup (morphological close, small blobs dropped) and the shadow-invariant normalisation are the
pink enhancer's.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from tools.pink30.enhancer import EnhanceResult


class AnyBoardEnhancer:
    """Light board, dark lines, any colour -> white paper with dark ink (same output as PinkBoardEnhancer)."""

    NON_PAPER_BGR = (60, 105, 155)
    COLOURFUL_S = 40.0                 # reference saturation from which the board is found by its hue
    RELEARN_FRAMES = 25                # about 1 s with almost no board: learn its colour again

    def __init__(self, *, y_top: int = 150, target_v: float = 235.0, black_frac: float = 0.15,
                 gamma_ink: float = 1.45, min_blob_area_sm: int = 180):
        self.y_top = int(y_top)
        self.target_v = float(target_v)
        self.black_frac = float(black_frac)
        self.gamma_ink = float(gamma_ink)
        self.min_blob_area_sm = int(min_blob_area_sm)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        self.reset()

    def reset(self) -> None:
        self.ref: np.ndarray | None = None      # H, S, V of the board
        self.ref_bgr = np.array([200.0, 200.0, 200.0])
        self.ref_r = 150.0                       # the board's ink-channel brightness (the HUD's R=)
        self.frames = 0
        self.off_frames = 0                      # frames in a row that saw almost no board

    # ------------------------------------------------------------------ the board's colour
    def _learn(self, roi: np.ndarray, hsv: np.ndarray, rh: int) -> None:
        w = roi.shape[1]
        bot = (slice(int(rh * 0.55), rh), slice(int(w * 0.2), int(w * 0.8)))   # under the car's nose
        v = hsv[bot][..., 2].reshape(-1)
        keep = v >= np.percentile(v, 40)                                       # the board, not its lines
        px_hsv = hsv[bot].reshape(-1, 3)[keep].astype(np.float32)
        px_bgr = roi[bot].reshape(-1, 3)[keep].astype(np.float32)
        ang = px_hsv[:, 0] * (np.pi / 90.0)
        h = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0)
        self.ref = np.array([h, float(np.median(px_hsv[:, 1])), float(np.median(px_hsv[:, 2]))])
        self.ref_bgr = np.median(px_bgr, axis=0)

    def _colourful(self) -> bool:
        return self.ref is not None and self.ref[1] >= self.COLOURFUL_S

    def _board_mask(self, hsv: np.ndarray) -> np.ndarray:
        H = hsv[..., 0].astype(np.int16)
        S = hsv[..., 1].astype(np.int16)
        V = hsv[..., 2].astype(np.int16)
        h0, s0, v0 = self.ref
        if self._colourful():
            dh = np.abs((H - int(round(h0)) + 90) % 180 - 90)
            return (dh <= 20) & (S >= max(0.45 * s0, 25.0)) & (V >= 38)
        return (V >= 0.72 * v0) & (S <= s0 + 25)

    def _ink(self, roi: np.ndarray) -> np.ndarray:
        if self._colourful():
            return roi[..., int(np.argmax(self.ref_bgr))].astype(np.float32)   # pink -> the red channel
        b, g, r = cv2.split(roi)
        return cv2.min(cv2.min(b, g), r).astype(np.float32)                   # any ink colour is dark here

    # ------------------------------------------------------------------ per frame
    def process(self, frame: np.ndarray) -> EnhanceResult:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        y0 = min(max(self.y_top, 0), h - 20)
        roi = frame[y0:]
        rh = roi.shape[0]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        if self.ref is None:
            self._learn(roi, hsv, rh)

        board = self._board_mask(hsv)
        bot_board = board[int(rh * 0.55):]
        board_frac = float(bot_board.mean())
        self.off_frames = self.off_frames + 1 if board_frac < 0.10 else 0
        if self.off_frames >= self.RELEARN_FRAMES:
            self.off_frames = 0
            self._learn(roi, hsv, rh)

        # follow slow light / white-balance changes while clearly on the board
        if board_frac >= 0.30 and self.frames % 5 == 0:
            sel = hsv[int(rh * 0.55):][bot_board][::4].astype(np.float32)
            if len(sel) >= 20:
                ang = sel[:, 0] * (np.pi / 90.0)
                h_now = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0)
                if self._colourful():
                    diff = ((h_now - self.ref[0] + 90.0) % 180.0) - 90.0
                    if abs(diff) <= 15.0:
                        self.ref[0] = (self.ref[0] + 0.05 * diff) % 180.0
                self.ref[1] += 0.05 * (float(np.median(sel[:, 1])) - self.ref[1])
                self.ref[2] += 0.05 * (float(np.median(sel[:, 2])) - self.ref[2])

        sw, sh = max(w // 2, 1), max(rh // 2, 1)
        p_sm = cv2.resize(board.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        p_open = cv2.morphologyEx(p_sm, cv2.MORPH_OPEN, self._k_open)
        p_closed = cv2.morphologyEx(p_open, cv2.MORPH_CLOSE, self._k_close)
        n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(p_closed, 8)
        big = np.zeros(n_cc, dtype=bool)
        big[1:] = cc_st[1:, cv2.CC_STAT_AREA] >= self.min_blob_area_sm
        clean_sm = (big[cc_lab] * 255).astype(np.uint8)
        board_region = cv2.resize(clean_sm, (w, rh), interpolation=cv2.INTER_NEAREST) > 127

        lum = self._ink(roi)
        lum_sm = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
        pk_sm = (p_open > 127).astype(np.float32)
        if pk_sm.sum() > 50.0:
            self.ref_r = 0.92 * self.ref_r + 0.08 * float(np.median(lum_sm[pk_sm > 0.5]))
        num = cv2.GaussianBlur(lum_sm * pk_sm, (45, 45), 0)
        den = cv2.GaussianBlur(pk_sm, (45, 45), 0)
        bg_sm = np.where(den > 0.05, num / np.maximum(den, 1e-4), self.ref_r)
        bg = cv2.resize(np.clip(bg_sm, 45.0, 255.0), (w, rh), interpolation=cv2.INTER_LINEAR)

        b0 = np.maximum(self.black_frac * bg, 12.0)
        ratio = np.clip((lum - b0) / np.maximum(bg - b0, 25.0), 0.0, 1.05)
        norm_v = np.clip((ratio ** self.gamma_ink) * self.target_v, 0.0, 255.0).astype(np.uint8)

        out = np.empty_like(frame)
        out[:y0] = self.NON_PAPER_BGR
        roi_out = out[y0:]
        for c, non in enumerate(self.NON_PAPER_BGR):
            roi_out[..., c] = np.where(board_region, norm_v, non)

        self.frames += 1
        ms = (time.perf_counter() - t0) * 1000.0
        return EnhanceResult(out, board_frac, self.ref_r, float(self.ref[0]), ms)
