"""Return to Home (RTH), 2027-01-01: the car remembers where it started and can find its way back there, with the
car's own camera only (no GPS, no outside camera). Built on the odometry that is already there: the raw visual
odometry, the lap learned on the first lap, its visual landmarks (~every 35 cm) and the SIFT + RANSAC matcher of
mobilcar.room_map.StartView.

SHADOW MODE: everything here is computed and shown, nothing is sent to the car. The speed it would command is in
`status()["rth_speed"]`; the lane detector keeps steering and the drive's own stops (lights, pedestrians, objects,
the emergency stop) are untouched and always come first.

1. Home. At the first frame (or Set Home, only while the car stands): X = 0, Y = 0, heading 0 in the raw odometry,
   and the map's pose at that moment in the map's frame (the map's frame is the frame of the first lap; a visual
   fix moves the car on the map, not the map, so home stays where it is). Reference views: the camera's SIFT
   features at 0, 3, 6 and 9 cm of travel from home. Home never moves by itself, not at a lap's end either.
2. Passing home (automatic: wherever the car was put, on a straight or in a turn; no marker, no map learned before,
   no fixed distance or time). A candidate needs ALL of: a reference view matches (>= 40 RANSAC inliers, the view
   turned <= 20 deg: the same place AND the same direction), the car drives forward, the raw heading has turned a
   whole number of times since home / the last pass (+-25 %; never 0 deg alone), and the car is near: raw position
   within max(20 cm, 25 % of the distance driven since the last pass: raw drift grows with it) or, once a lap is
   learned, <= 40 cm from home along it. Then the ROAD'S SHAPE is checked: the raw heading over the next 40 cm must
   match the heading over the 40 cm after home (RMS <= 35 deg, set on run 18:32 only). One pass = the view's inlier
   peak; candidates are checked side by side, the first confirmed counts and drops the others (never twice). Each
   pass keeps the RAW turn and the raw position against the reference view's, before any map correction, and the
   map's; home_at_m = the raw travel at home (the matched view's offset taken off).
3. Return Home (asked in the app). Where the car is on the learned lap, the distance left ALONG the lap in the
   driving direction (never across the board's middle), the speed it would command: the drive's speed, then
   slower in the last 40 cm, stop when the distance left is the stopping distance (speed x (delay + braking) +
   2 cm), or at the camera's home view. Home Reached with the estimated error in cm.
4. Relocalization. When the map is not trusted (no visual fix lately, off the lap or heading off): compare the
   camera with the lap's landmarks (5 a second); found = 3 matches in a row that agree (moving forward along the
   lap, the same heading). Returning: it would crawl on the lane for at most 50 cm, else stop; with no lane it
   stops at once. Not found in 4 s while stopped: Localization Lost, it stays stopped. Never blind, never in reverse.
"""
from __future__ import annotations

import csv
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STATES = ("LEARNING", "TRACKING", "HOME DETECTED", "RETURNING HOME", "RELOCALIZING", "HOME REACHED", "LOST")


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class HomeConfig:
    ref_at_m: tuple = (0.0, 0.03, 0.06, 0.09)   # reference views at this raw travel from home
    min_inliers: int = 40                       # StartView.MIN_INLIERS: a return to a view
    max_img_turn_deg: float = 20.0              # the view must face the way the reference does
    window_m: float = 0.40                      # look for home this close along the lap (ahead or just passed)
    raw_near_min_m: float = 0.20                # raw position near the last pass (or home): this close, and more
    raw_near_frac: float = 0.25                 # ... with the distance driven since (raw drift grows with it)
    turn_tol: float = 0.25                      # whole turns +- this share of a turn (no fixed distance or time)
    prof_m: float = 0.40                        # the road's shape after home: heading over this much travel
    approach_at_m: tuple = (0.40, 0.30, 0.20, 0.10)   # approach views: this far BEFORE home (from the first lap)
    approach_agree_m: float = 0.06              # two approach views must predict home this close together
    home_estimate: str = "centroid"             # home's place from the view's "peak" frame or the "centroid" of all
                                                # its matches (02-01: chosen on 18:32 only, 16 returns: median error
                                                # 2.0 cm centroid vs 2.5 cm peak; the test runs were not looked at)
    geo_tol_deg: float = 35.0                   # RMS heading difference allowed between the two shapes: set on run
                                                # 18:32 only (16 true returns from 8 artificial starts: 2.4-33.9 deg,
                                                # the car weaves in its lane); a look-alike place seen there: 50 deg
    shown_s: float = 2.0                        # "Home Detected" stays on the page this long
    # return
    latency_s: float = 0.30                     # command -> the car acts (base_pipe.latency_s() on the car)
    brake_s: float = 0.15                       # the roll after a stop command, as time at the speed
    margin_m: float = 0.02
    approach_m: float = 0.40
    crawl_speed: float = 10.0
    visual_stop_m: float = 0.15                 # the camera's home view may stop it this close
    confirm_m: float = 0.25                     # at home by the map, not yet by the camera: crawl at most this far
    # relocalization
    reloc_period_s: float = 0.2                 # while returning
    reloc_watch_period_s: float = 0.5           # otherwise (shown only): and only with the frame's SIFT already made
    reloc_min_inliers: int = 35                 # RoomMap.LANDMARK_RECOVER_INLIERS
    reloc_need: int = 3
    reloc_within_s: float = 2.0
    reloc_span_m: float = 0.60
    reloc_heading_deg: float = 35.0
    reloc_crawl_m: float = 0.50
    lost_after_s: float = 4.0


class HomeTracker:
    def __init__(self, cfg: HomeConfig | None = None, auto_return: bool = False):
        self.cfg = cfg or HomeConfig()
        self.auto_return = auto_return          # replays only: ask Return Home again after each arrival
        self.home_raw = None                    # (x, y, yaw) raw odometry at home
        self.home_map = None                    # the map's pose at home (map frame)
        self.d_home = 0.0
        self.refs: list[dict] = []
        self.passes: list[dict] = []
        self.returns: list[dict] = []
        self.reloc_eps: list[dict] = []
        self.requests = 0
        self.refused = ""
        self.mode = None                        # None / RETURNING HOME / RELOCALIZING / HOME REACHED / LOST
        self.reason = ""
        self.rth_speed = None
        self.message = ""
        self._msg_until = -1.0
        self._peak = None
        self._checks: list[dict] = []           # home views seen: the road's shape after each is being checked
        self.rejected: list[dict] = []          # home views whose road shape did not match (not counted)
        self.home_prof: list[tuple] = []        # (raw travel from home, raw heading from home's)
        self._last = None                       # (t, raw_dist, raw yaw) at home or the last pass
        self._last_xy = None                    # raw position at home or the last pass
        self._n = 0
        self._geo_id = None
        self._geo = None
        self.home_idx = None
        self.home_off_m = None
        self.s_car = None
        self.d_rem = None
        self.live_conf = 0.0
        self.inl_now = 0
        self._ep = None
        self._hist: deque = deque(maxlen=8)
        self._reloc_t = -1e9
        self._ret = None
        self._inputs = None
        self._track: deque = deque()            # (raw travel, t, raw x, y, yaw, map x, y, yaw): the last 1.5 m
        self._frames: deque = deque()           # (raw travel, frame) every 2 cm: the last 1.0 m (approach views)
        self._win: list = []                    # home-view matches in the window: (raw travel, inliers per view)
        self.approach = None                    # [{"a": m before home, "feats"}] once a pass is confirmed
        self.appr_prof = None                   # (travel - home's, raw heading - home's) over the 40 cm before home
        self._appr_todo: list = []              # approach frames still to get their SIFT (one a frame)
        self._appr_pk: dict = {}                # approach view -> its peak (inliers, raw travel) this pass
        self._preds: list = []                  # predictions of home's raw travel from the approach views
        self._early = None                      # home ahead, confirmed before reaching it
        self._fix = None                        # relocalized: (s on the lap, raw travel then)
        self._trusted = None                    # 02-01: the last place on the lap while the map was trusted
        self.reloc_log: list[dict] = []         # 02-01: each relocalization check's landmark matches

    # ------------------------------------------------------------------------------------------------ home
    def set_home(self, t, learner, raw, raw_dist, standing: bool = True) -> str:
        """Home here: only while the car stands (the reference views are taken from here on)."""
        if not standing:
            return "Set Home only while the car stands"
        self.home_raw = np.array(raw, float)
        self.home_map = np.array(learner.pose, float)
        self.d_home = float(raw_dist)
        self.refs = []
        self._peak = None
        self._checks = []
        self.home_prof = [(0.0, 0.0)]
        self._last = (t, float(raw_dist), float(raw[2]))
        self._last_xy = np.array(raw[:2], float)
        self.home_idx = None
        self._geo_id = None
        self._say("Home set", t)
        return ""

    def _collect_refs(self, t, frame, learner, raw, raw_dist, feats_of) -> None:
        dd = raw_dist - self.d_home                   # the road's shape after home: heading vs travel
        if dd <= self.cfg.prof_m + 0.12 and dd > self.home_prof[-1][0] + 0.005:
            self.home_prof.append((float(dd), float(raw[2] - self.home_raw[2])))
        at = self.cfg.ref_at_m
        k = len(self.refs)
        if k >= len(at) or raw_dist - self.d_home > at[-1] + 0.05:
            return
        if raw_dist - self.d_home >= at[k] - 1e-9:
            f = feats_of(frame, t)
            if f is not None:
                self.refs.append({"feats": f, "raw": np.array(raw, float), "map": np.array(learner.pose, float),
                                  "d": float(raw_dist), "t": t})

    # ------------------------------------------------------------------------------------------------ the lap
    def _lap_geo(self, lap):
        if lap is None or len(lap) < 10:
            return None
        if self._geo_id is not id(lap):
            self._geo_id = id(lap)
            pts = np.asarray(lap, float)
            seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
            s = np.r_[0.0, np.cumsum(seg)[:-1]]
            self._geo = (pts, s, float(seg.sum()))
            if self.home_map is not None:
                d = np.linalg.norm(pts - self.home_map[:2], axis=1)
                self.home_idx = int(np.argmin(d))
                self.home_off_m = float(d[self.home_idx])
        return self._geo

    def along(self, xy) -> tuple[float, float, float] | None:
        """(s of the point on the lap, distance left to home along the lap forwards, distance off the lap)."""
        if self._geo is None or self.home_idx is None:
            return None
        pts, s, L = self._geo
        d = np.linalg.norm(pts - np.asarray(xy, float)[:2], axis=1)
        i = int(np.argmin(d))
        return float(s[i]), float((s[self.home_idx] - s[i]) % L), float(d[i])

    # ------------------------------------------------------------------------------------------------ each frame
    def step(self, t, frame, learner, lap, raw, raw_dist, v, lane_ok: bool, cmd_speed: float, map_ok: bool,
             feats_of) -> None:
        self._n += 1
        self._inputs = (t, learner, raw, raw_dist, v)
        if self.home_raw is None:
            self.set_home(t, learner, raw, raw_dist)
        self._collect_refs(t, frame, learner, raw, raw_dist, feats_of)
        self._remember(t, frame, learner, raw, raw_dist)
        geo = self._lap_geo(lap)
        a = self.along(learner.pose) if geo is not None else None
        self.s_car, self.d_rem = (a[0], a[1]) if a is not None else (None, None)
        self._road_shape(t, raw, raw_dist)
        self._passing(t, frame, learner, raw, raw_dist, v, feats_of, a)
        self._approach_end(t, raw_dist)
        self._relocalize(t, frame, learner, raw_dist, map_ok and geo is not None, feats_of)
        if self.auto_return and geo is not None and self.mode in (None, "HOME REACHED"):
            since = raw_dist - max(self._last[1] if self._last else 0.0, getattr(self, "_ret_end_d", 0.0))
            if since > 0.5:                                  # replays: ask again half a metre after home
                self.request(t)
        self._return(t, learner, raw_dist, v, lane_ok, cmd_speed, map_ok and geo is not None, a)

    def _remember(self, t, frame, learner, raw, raw_dist) -> None:
        tr = self._track
        if not tr or raw_dist - tr[-1][0] >= 0.005:
            mp = learner.pose
            tr.append((float(raw_dist), t, float(raw[0]), float(raw[1]), float(raw[2]),
                       float(mp[0]), float(mp[1]), float(mp[2])))
            while raw_dist - tr[0][0] > 1.5:
                tr.popleft()
        fr = self._frames
        if frame is not None and (not fr or raw_dist - fr[-1][0] >= 0.02):
            fr.append((float(raw_dist), frame))
            while raw_dist - fr[0][0] > 1.0:
                fr.popleft()
        if self._appr_todo:                       # one approach view's SIFT a frame (no burst)
            a, f = self._appr_todo.pop(0)
            try:
                feats = learner.start_view._detect(f)
            except Exception:
                feats = None
            if feats is not None:
                self.approach = (self.approach or []) + [{"a": a, "feats": feats}]

    def _at(self, d):
        """The remembered pose at raw travel d: (t, raw x, y, yaw, map x, y, yaw), or None."""
        tr = self._track
        if not tr or d < tr[0][0] - 0.01 or d > tr[-1][0] + 0.01:
            return None
        arr = np.array(tr)
        return tuple(float(np.interp(d, arr[:, 0], arr[:, k])) for k in range(1, 8))

    def _heading_rel(self, d0, d1, step=0.02):
        """Raw heading over [d0, d1] of travel (from the remembered track), minus the heading at d0."""
        arr = np.array(self._track)
        g = np.arange(d0, d1 + 1e-9, step)
        y = np.interp(g, arr[:, 0], arr[:, 4])
        return g - d0, y - y[0]

    def _feats(self, frame, t, feats_of, learner, every: int = 3):
        """The frame's SIFT: the one the map computed this frame if any (free), else every `every` frames."""
        cached = getattr(learner, "_last_sift", None)
        if cached is not None and cached[0] == t:
            return cached[1], True
        if self._n % every:
            return None, False
        return feats_of(frame, t), True

    def _match_refs(self, feats, sv, refs=None):
        """(best (inliers, view turn, index) or None, inliers of every view)."""
        best, all_ = None, []
        for i, r in enumerate(self.refs if refs is None else refs):
            m = sv.match_features(feats, r["feats"])
            all_.append((int(m[0]), float(m[1])) if m is not None else (0, 0.0))
            if m is not None and (best is None or m[0] > best[0]):
                best = (int(m[0]), float(m[1]), i)
        return best, all_

    def _passing(self, t, frame, learner, raw, raw_dist, v, feats_of, a) -> None:
        c = self.cfg
        if not self.refs or self._last is None:
            return
        t0, d0, yaw0 = self._last
        # a lap: the raw heading has turned a whole number of times since home / the last pass (not 0 deg alone:
        # the view and the road's shape must agree too), and the car is near where it was then: raw position within
        # a drift bound that grows with the distance driven, or on the learned lap near home. No fixed distance.
        turns = abs(raw[2] - yaw0) / (2 * math.pi)
        k = round(turns)
        raw_near = float(np.hypot(*(np.asarray(raw[:2]) - self._last_xy))) <= max(
            c.raw_near_min_m, c.raw_near_frac * (raw_dist - d0))
        map_near = a is not None and (a[1] <= c.window_m or (self._geo[2] - a[1]) <= c.window_m)
        ok = (v is None or v > -0.01) and k >= 1 and abs(turns - k) <= c.turn_tol and (raw_near or map_near)
        if not ok:
            self.live_conf = 0.0
            self.inl_now = 0                                # no stale match: only this frame's counts
            if self._peak is not None:
                self._candidate(self._peak)
            self._win, self._appr_pk, self._preds = [], {}, []
            return
        feats, looked = self._feats(frame, t, feats_of, learner)
        if not looked:
            return
        m, all_ = self._match_refs(feats, learner.start_view) if feats is not None else (None, [])
        inl, turn, ri = m if m is not None else (0, 0.0, 0)
        self._win.append((float(raw_dist), [x[0] if abs(math.degrees(x[1])) <= c.max_img_turn_deg else 0
                                            for x in all_]))
        if self.approach and self._early is None and feats is not None:
            self._approach(t, feats, learner.start_view, raw_dist)
        self.inl_now = inl
        self.live_conf = min(1.0, inl / (2.0 * c.min_inliers)) * max(0.0, 1 - abs(math.degrees(turn)) / c.max_img_turn_deg)
        if inl >= c.min_inliers and abs(math.degrees(turn)) <= c.max_img_turn_deg:
            if self._peak is None or inl > self._peak["inl"]:
                self._peak = {"inl": inl, "turn": turn, "ref": ri, "t": t, "raw": np.array(raw, float),
                              "map": np.array(learner.pose, float), "d": float(raw_dist), "k": k,
                              "conf": self.live_conf, "win_from": len(self._win) - 1}
        elif self._peak is not None and inl < 0.6 * self._peak["inl"]:
            self._candidate(self._peak)

    def _centroid(self):
        """Home's raw travel from ALL the home-view matches of this pass: each view's matches, less the view's offset
        from home, weighted by inliers (those >= 70 % of the best)."""
        if not self._win:
            return None
        top = max(max(x[1]) if x[1] else 0 for x in self._win)
        if top < self.cfg.min_inliers:
            return None
        num = den = 0.0
        for d, inls in self._win:
            for i, n in enumerate(inls):
                if n >= 0.7 * top and i < len(self.refs):
                    off = self.refs[i]["d"] - self.d_home
                    num += n * (d - off)
                    den += n
        return num / den if den else None

    def _candidate(self, p) -> None:
        """The home view's peak (the moment of DETECTION). Confirmed at once when home was already confirmed ahead
        (the approach), else by the road's shape after it (checked on)."""
        self._peak = None
        off = self.refs[p["ref"]]["d"] - self.d_home
        p["home_peak"] = p["d"] - off
        p["home_cent"] = self._centroid()
        p["home"] = p["home_cent"] if (self.cfg.home_estimate == "centroid" and p["home_cent"] is not None) \
            else p["home_peak"]
        self._win = []
        e = self._early
        if e is not None and abs(p["home"] - e["h"]) <= 0.25:
            self._early = None
            self._confirm(p, e["rms"], method="approach", t_conf=e["t_confirm"], d_conf=e["d_confirm"])
            return
        self._checks.append({"p": p, "prof": [(0.0, 0.0)]})

    # ---- early: the approach (the 40 cm before home, learned on the first lap)
    def _build_approach(self, home_at) -> None:
        if self.approach is not None or self._appr_todo:
            return
        tr = np.array(self._track) if self._track else None
        if tr is None or tr[0, 0] > home_at - max(self.cfg.approach_at_m) - 0.01:
            return                                                # the memory does not reach back far enough
        g = np.arange(-max(self.cfg.approach_at_m), 0.0 + 1e-9, 0.01)
        y = np.interp(home_at + g, tr[:, 0], tr[:, 4])
        self.appr_prof = (g, y - y[-1])
        for a in self.cfg.approach_at_m:
            near = [x for x in self._frames if abs(x[0] - (home_at - a)) <= 0.015]
            if near:
                self._appr_todo.append((a, min(near, key=lambda x: abs(x[0] - (home_at - a)))[1]))

    def _approach(self, t, feats, sv, raw_dist) -> None:
        c = self.cfg
        _, all_ = self._match_refs(feats, sv, self.approach)
        for j, (inl, turn) in enumerate(all_):
            a = self.approach[j]["a"]
            ok = inl >= c.min_inliers and abs(math.degrees(turn)) <= c.max_img_turn_deg
            pk = self._appr_pk.get(a)
            if ok and (pk is None or inl > pk[0]):
                self._appr_pk[a] = (inl, float(raw_dist), False)
            elif pk is not None and not pk[2] and inl < 0.6 * pk[0]:
                self._appr_pk[a] = (pk[0], pk[1], True)           # its peak passed: home predicted a metres on
                self._preds.append(pk[1] + a)
        if len(self._preds) >= 2:
            pr = sorted(self._preds)
            for i in range(len(pr) - 1):
                if pr[i + 1] - pr[i] <= c.approach_agree_m:
                    self._early_check(t, float(np.median(pr)), raw_dist)
                    return

    def _early_check(self, t, h, raw_dist) -> None:
        """Home predicted at raw travel h: the road's shape driven so far must match the 40 cm before home."""
        g0, y0 = self.appr_prof
        lo = h + g0[0]
        if self._track[0][0] > lo or raw_dist - lo < 0.15:
            return
        hi = min(raw_dist, h)
        gg, yy = self._heading_rel(lo, hi, 0.01)
        ref = np.interp(gg + g0[0], g0, y0)
        ref = ref - ref[0]
        rms = float(np.degrees(np.sqrt(np.mean((yy - ref) ** 2))))
        self._preds = []
        if rms <= self.cfg.geo_tol_deg:
            self._early = {"h": h, "t_confirm": t, "d_confirm": float(raw_dist), "rms": rms}
            self._say("Home ahead", t)
        else:
            self.rejected.append({"t": round(t, 3), "inliers": 0, "road_shape_rms_deg": round(rms, 1),
                                  "raw_dist_m": round(raw_dist, 3), "kind": "approach"})

    def _approach_end(self, t, raw_dist) -> None:
        """Home confirmed ahead but its view never peaked: the pass at the predicted place (approach only)."""
        e = self._early
        if e is None or raw_dist < e["h"] + 0.40:
            return
        self._early = None
        at = self._at(e["h"])
        if at is None:
            return
        tt, x, y, yaw, mx, my, myaw = at
        p = {"inl": 0, "turn": 0.0, "ref": 0, "t": tt, "raw": np.array([x, y, yaw]), "map": np.array([mx, my, myaw]),
             "d": e["h"], "k": 1, "conf": 0.0, "home_peak": e["h"], "home_cent": None, "home": e["h"]}
        self._confirm(p, e["rms"], method="approach only", t_conf=e["t_confirm"], d_conf=e["d_confirm"])

    def _road_shape(self, t, raw, raw_dist) -> None:
        for ck in list(self._checks):
            if ck in self._checks:                # a pass confirmed this frame drops the others
                self._check_one(ck, t, raw, raw_dist)

    def _check_one(self, ck, t, raw, raw_dist) -> None:
        p = ck["p"]
        dd = raw_dist - p["d"]
        if dd > ck["prof"][-1][0] + 0.005:
            ck["prof"].append((float(dd), float(raw[2] - p["raw"][2])))
        off = self.refs[p["ref"]]["d"] - self.d_home             # the view matched was taken this far after home
        span = min(self.cfg.prof_m, self.home_prof[-1][0] - off)
        if dd < span or span < 0.1:
            if span < 0.1:                                        # too little of home's shape known: view alone
                self._checks.remove(ck)
                self._confirm(p, None, t_conf=t, d_conf=raw_dist)
            return
        hd, hy = np.array(self.home_prof).T
        cd, cy = np.array(ck["prof"]).T
        g = np.arange(0.02, span + 1e-9, 0.02)
        home = np.interp(off + g, hd, hy) - np.interp(off, hd, hy)
        now = np.interp(g, cd, cy)
        rms = float(np.degrees(np.sqrt(np.mean((now - home) ** 2))))
        self._checks.remove(ck)
        if rms <= self.cfg.geo_tol_deg:
            self._confirm(p, rms, t_conf=t, d_conf=raw_dist)
        else:
            self.rejected.append({"t": round(p["t"], 3), "inliers": p["inl"], "road_shape_rms_deg": round(rms, 1),
                                  "raw_dist_m": round(p["d"], 3)})

    def _confirm(self, p, rms=None, method="after", t_conf=None, d_conf=None) -> None:
        """A pass of home, at its inlier peak. Measured against the reference view that matched: raw turn since
        home vs whole turns + the view's rotation, raw and map position vs where that view was taken."""
        self._peak = None
        r = self.refs[p["ref"]]
        raw_turn = math.degrees(p["raw"][2] - r["raw"][2])
        laps = max(1, round(abs(raw_turn) / 360.0))
        true = math.copysign(360.0 * laps, raw_turn) + math.degrees(p["turn"])
        t0, d0, yaw0 = self._last
        lap_turn = math.degrees(p["raw"][2] - yaw0)
        row = {"pass": len(self.passes) + 1, "t": round(p["t"], 3), "time_s": round(p["t"] - t0, 2),
               "lap_length_cm": round((p["d"] - d0) * 100, 1), "inliers": p["inl"], "ref_cm": round((r["d"] - self.d_home) * 100, 1),
               "view_turn_deg": round(math.degrees(p["turn"]), 2),
               "raw_turn_since_home_deg": round(raw_turn, 2), "true_turn_deg": round(true, 2),
               "raw_heading_err_deg": round(raw_turn - true, 2),
               "raw_lap_turn_deg": round(lap_turn, 2),
               "raw_closure_cm": round(float(np.hypot(*(p["raw"][:2] - r["raw"][:2]))) * 100, 1),
               "map_pos_err_cm": round(float(np.hypot(*(p["map"][:2] - r["map"][:2]))) * 100, 1),
               "map_heading_err_deg": round(math.degrees(_wrap(p["map"][2] - (r["map"][2] + p["turn"]))), 2),
               "conf": round(p["conf"], 2), "raw_dist_m": round(p["d"], 3),
               "home_at_m": round(p.get("home", p["d"] - (r["d"] - self.d_home)), 3),   # raw travel at home
               "home_at_peak_m": None if p.get("home_peak") is None else round(p["home_peak"], 3),
               "home_at_centroid_m": None if p.get("home_cent") is None else round(p["home_cent"], 3),
               "road_shape_rms_deg": None if rms is None else round(rms, 1),
               # DETECTION = the home view's peak (or the predicted place); CONFIRMATION = when it was accepted
               "method": method, "t_detect": round(p["t"], 3),
               "t_confirm": None if t_conf is None else round(t_conf, 3),
               "confirm_gap_cm": None if d_conf is None else round((d_conf - p.get("home", p["d"])) * 100, 1)}
        self.passes.append(row)
        self._last = (p["t"], p["d"], float(p["raw"][2]))
        self._last_xy = np.array(p["raw"][:2], float)
        self._checks = []                         # the other views of this pass: the same pass, not counted again
        self._peak = None
        self._win, self._appr_pk, self._preds = [], {}, []
        self._say("Home Detected", p["t"] if t_conf is None else max(p["t"], t_conf))
        self._build_approach(row["home_at_m"])
        rt = self.returns[-1] if self.returns else None
        if rt is not None and rt.get("visual_err_cm") is None and rt.get("stop_at_m") is not None \
                and abs(p["d"] - rt["stop_at_m"]) < 1.5:
            # replays: the car drove on; where it would have stopped vs where the camera saw home
            rt["visual_err_cm"] = round((rt["stop_at_m"] - row["home_at_m"]) * 100, 1)

    # ------------------------------------------------------------------------------------------------ return
    def command(self, cmd: str) -> str:
        """The app's buttons: set / return / cancel. Returns "" or why not."""
        if cmd == "set":
            if self._inputs is None:
                return "no frame yet"
            t, learner, raw, raw_dist, v = self._inputs
            standing = v is not None and abs(v) < 0.01
            self.refused = self.set_home(t, learner, raw, raw_dist, standing)
            if not self.refused:
                self.mode = None
            return self.refused
        if cmd == "return":
            return self.request(self._inputs[0] if self._inputs else 0.0)
        if cmd == "cancel":
            self.mode, self.reason, self.rth_speed, self._ret = None, "", None, None
            return ""
        return f"unknown command {cmd}"

    def request(self, t: float) -> str:
        if self.home_raw is None:
            self.refused = "no home yet"
        elif self._geo is None or self.home_idx is None:
            self.refused = "no learned lap yet: the way home is the learned lap (drive one lap first)"
        elif self.home_off_m is not None and self.home_off_m > 0.15:
            self.refused = f"home is {self.home_off_m * 100:.0f} cm off the learned lap"
        else:
            self.refused = ""
        if self.refused:
            return self.refused
        self.requests += 1
        self.mode = "RETURNING HOME"
        d = self._inputs[3] if self._inputs else 0.0
        self._ret = {"n": self.requests, "t_start": round(t, 3), "d_start": d, "dist_left_cm": None if self.d_rem is None
                     else round(self.d_rem * 100, 1), "relocs": 0}
        self._lost_t = None
        return ""

    def _return(self, t, learner, raw_dist, v, lane_ok, cmd_speed, loc_ok, a) -> None:
        c = self.cfg
        if self.mode is None:
            self.rth_speed, self.reason = None, ""
            return
        if self.mode == "HOME REACHED":
            self.rth_speed = 0.0
            return
        if self.mode == "RETURNING HOME" and not loc_ok:
            self.mode, self._lost_t, self._lost_d = "RELOCALIZING", t, raw_dist
            self._ret["relocs"] += 1
            self._ret.pop("confirm_d0", None)               # where it was is no longer known: start again
        if self.mode in ("RELOCALIZING", "LOST"):
            # found: 3 landmark matches that agree, or the map itself trusted again (a visual fix it accepted)
            found = self._ep is None or self._ep.get("success")
            if found and lane_ok and loc_ok:
                self.mode = "RETURNING HOME"
            else:
                crawl = lane_ok and raw_dist - self._lost_d < c.reloc_crawl_m and self.mode == "RELOCALIZING"
                self.rth_speed = min(c.crawl_speed, cmd_speed) if crawl else 0.0
                if not crawl and t - self._lost_t > c.lost_after_s:
                    self.mode = "LOST"
                self.reason = ("Localization Lost: stopped (" + ("no lane" if not lane_ok else "no place recognised")
                               + ")") if self.mode == "LOST" else ("relocalizing: crawling on the lane" if crawl
                                                                   else "relocalizing: stopped, comparing with the lap's views")
                return
        # RETURNING HOME, localized
        vv = max(0.0, v or 0.0)
        stop_d = vv * (c.latency_s + c.brake_s) + c.margin_m
        d_rem = a[1] if a is not None else None
        last = self._ret.get("d_last") if self._ret else None
        if d_rem is not None and last is not None and last < c.window_m and d_rem > self._geo[2] - c.window_m:
            d_rem = 0.0                                   # it was closing in and is now just past home: it is here
        if self._ret is not None and d_rem is not None:
            self._ret["d_last"] = d_rem
        # 02-01: home confirmed AHEAD by the camera (the approach views + the road's shape before home): the distance
        # left is the camera's, not the map's: slow down and stop before home, without passing it
        e = self._early
        dt = min(0.2, max(0.0, t - self._ret.get("t_prev", t))) if self._ret else 0.0
        if self._ret is not None:
            self._ret["t_prev"] = t
        if e is not None and -0.02 <= e["h"] - raw_dist <= c.approach_m + 0.10:
            d_ahead = max(0.0, e["h"] - raw_dist)
            if d_ahead <= stop_d + vv * dt:                  # the next frame would already be too late
                self._ret.pop("t_prev", None)
                self._reach(t, raw_dist, d_ahead, stop_d, a, True, by="camera ahead")
                return
            frac = min(1.0, max(0.0, (d_ahead - stop_d) / c.approach_m))
            base = max(0.0, cmd_speed)
            self.rth_speed = max(min(c.crawl_speed, base), base * math.sqrt(frac)) if base > 0 else 0.0
            self.reason = f"returning home: home seen ahead, {d_ahead * 100:.0f} cm (slowing)"
            return
        pk = self._peak
        # the camera: home's view seen (a peak) and already passing (fewer inliers than at the peak): it is here
        seen = pk is not None and d_rem is not None and d_rem < c.visual_stop_m and self.inl_now < 0.9 * pk["inl"]
        if d_rem is None:
            self.rth_speed, self.reason = 0.0, "no place on the lap"
            return
        if seen:
            self._reach(t, raw_dist, d_rem, stop_d, a, True)
            return
        near_home = d_rem <= c.window_m
        if d_rem <= stop_d or (self._ret.get("confirm_d0") is not None and near_home):
            # at home by the map. The camera sees the home view (>= 40 inliers) or its peak just passed: stop. Else crawl, at
            # most confirm_m, for the camera to see it (runs 18:34 / 15:56: the map stopped 10-20 cm short)
            if self.inl_now >= c.min_inliers or (pk is not None and self.inl_now < 0.9 * pk["inl"]):
                # the camera sees the home view now (the map and the camera agree), or its peak has just passed
                self._reach(t, raw_dist, d_rem, stop_d, a, True)
                return
            d0 = self._ret.setdefault("confirm_d0", raw_dist)
            if raw_dist - d0 >= c.confirm_m:
                self._reach(t, raw_dist, d_rem, stop_d, a, False)
                return
            self.rth_speed = min(c.crawl_speed, max(0.0, cmd_speed))
            self.reason = "at home by the map: crawling until the camera sees home"
            return
        frac = min(1.0, max(0.0, (d_rem - stop_d) / c.approach_m))
        base = max(0.0, cmd_speed)
        self.rth_speed = max(min(c.crawl_speed, base), base * math.sqrt(frac)) if base > 0 else 0.0
        self.reason = f"returning home: {d_rem * 100:.0f} cm along the lap" + (" (slowing)" if frac < 1 else "")

    def _reach(self, t, raw_dist, d_rem, stop_d, a, seen, by=None) -> None:
        along = d_rem - stop_d                       # + it would stop short of home, - past it
        off = self.home_off_m or 0.0
        rt = self._ret or {"n": self.requests, "t_start": t, "d_start": raw_dist, "relocs": 0}
        rt["stopped_by"] = by or ("camera" if seen else "map, not confirmed")
        rt.update({"t_reach": round(t, 3), "time_s": round(t - rt["t_start"], 2),
                   "distance_cm": round((raw_dist - rt["d_start"]) * 100, 1),
                   "stop_dist_cm": round(stop_d * 100, 1), "est_err_cm": round(math.hypot(along, off) * 100, 1),
                   "est_along_cm": round(along * 100, 1), "confirmed_by_camera": bool(seen),
                   "home_view_inliers": int(self._peak["inl"]) if self._peak is not None else int(self.inl_now),
                   "stop_at_m": round(raw_dist + stop_d, 3), "visual_err_cm": None})
        rt.pop("d_start", None)
        rt.pop("d_last", None)
        conf_d0 = rt.pop("confirm_d0", None)
        rt["crawled_cm"] = 0.0 if conf_d0 is None else round((raw_dist - conf_d0) * 100, 1)
        self.returns.append(rt)
        self._ret, self._ret_end_d = None, raw_dist
        self.mode, self.rth_speed = "HOME REACHED", 0.0
        self.reason = (f"Home Reached (estimated error {rt['est_err_cm']:.0f} cm)" if seen else
                       "stopped: home not confirmed by the camera")
        self._say("Home Reached" if seen else "Home not confirmed", t)

    # ------------------------------------------------------------------------------------------------ relocalize
    def _relocalize(self, t, frame, learner, raw_dist, map_ok, feats_of) -> None:
        c = self.cfg
        lms = getattr(learner, "_landmarks", None)
        if self._geo is None or not lms:
            return
        if map_ok:
            if self._ep is not None:
                self._ep["t_end"] = round(t, 3)
                self._ep["recovered_by_map"] = True
                self._ep = None
            self._hist.clear()
            a = self.along(learner.pose)
            if a is not None:
                self._trusted = (a[0], float(raw_dist))     # 02-01: the last trusted place on the lap
            return
        if self._ep is None:
            tr = getattr(self, "_trusted", None)
            self._ep = {"n": len(self.reloc_eps) + 1, "t_start": round(t, 3), "success": False, "t_success": None,
                        "checks": 0, "returning": self.mode is not None,
                        # 02-01: dead reckoning along the lap from the last trusted place (for the match log)
                        "s0_cm": None if tr is None else round(tr[0] * 100, 1),
                        "d0_m": None if tr is None else round(tr[1], 3)}
            self.reloc_eps.append(self._ep)
            self.reloc_log.append({"n": self._ep["n"], "t_start": t, "s0": None if tr is None else tr[0],
                                   "d0": None if tr is None else tr[1], "L": self._geo[2], "checks": []})
        returning = self.mode is not None
        period = c.reloc_period_s if returning else c.reloc_watch_period_s
        if t - self._reloc_t < period or self._ep["success"]:
            return
        cached = getattr(learner, "_last_sift", None)
        have = cached is not None and cached[0] == t
        if not returning and not have:
            return                                          # only shown: never a SIFT of its own
        self._reloc_t = t
        feats = cached[1] if have else feats_of(frame, t)
        self._ep["checks"] += 1
        if feats is None:
            return
        sv = learner.start_view
        best = None
        seen = []                                           # 02-01: every landmark that matched (the match log)
        for lm in lms:
            m = sv.match_features(feats, lm["ref"])
            if m is not None and m[0] >= c.reloc_min_inliers:
                al = self.along(lm["pose"][:2])
                seen.append((round(al[0], 3) if al else None, round(float(lm["pose"][0]), 3),
                             round(float(lm["pose"][1]), 3), round(float(lm["pose"][2] + m[1]), 4), int(m[0])))
                if best is None or m[0] > best[0]:
                    best = (int(m[0]), lm, float(m[1]))
        if self.reloc_log and self.reloc_log[-1]["n"] == self._ep["n"]:
            self.reloc_log[-1]["checks"].append((round(t, 3), round(float(raw_dist), 3), seen))
        if best is None:
            return
        inl, lm, turn = best
        a = self.along(lm["pose"][:2])
        self._hist.append((t, a[0] if a else 0.0, float(lm["pose"][2] + turn), inl))
        h = [x for x in self._hist if t - x[0] <= c.reloc_within_s][-c.reloc_need:]
        if len(h) < c.reloc_need:
            return
        L = self._geo[2]
        steps = [((h[i + 1][1] - h[i][1] + L / 2) % L) - L / 2 for i in range(len(h) - 1)]
        fwd = all(-0.05 <= s_ <= c.reloc_span_m for s_ in steps)
        head = all(abs(math.degrees(_wrap(h[i + 1][2] - h[i][2]))) <= c.reloc_heading_deg for i in range(len(h) - 1))
        if fwd and head:
            self._ep.update({"success": True, "t_success": round(t, 3), "s_cm": round(h[-1][1] * 100, 1),
                             "heading_deg": round(math.degrees(_wrap(h[-1][2])), 1), "inliers": h[-1][3]})

    # ------------------------------------------------------------------------------------------------ out
    def _say(self, text, t) -> None:
        self.message, self._msg_until = text, t + self.cfg.shown_s

    def state(self) -> str:
        t = self._inputs[0] if self._inputs else 0.0
        if self.mode is not None:
            return self.mode
        if self.message == "Home Detected" and t < self._msg_until:
            return "HOME DETECTED"
        if self._geo is None:
            return "LEARNING"
        if self._ep is not None:
            lost = not self._ep["success"] and t - self._ep["t_start"] > self.cfg.lost_after_s
            return "LOST" if lost else "RELOCALIZING"
        return "TRACKING"

    def status(self) -> dict:
        t = self._inputs[0] if self._inputs else 0.0
        last = self.passes[-1] if self.passes else None
        ok = [e for e in self.reloc_eps if e["success"]]
        return {"state": self.state(), "reason": self.reason, "message": self.message if t < self._msg_until else "",
                "shadow": True, "home_xy": None if self.home_map is None else [float(self.home_map[0]), float(self.home_map[1])],
                "refs": len(self.refs), "dist_cm": None if self.d_rem is None else round(self.d_rem * 100, 1),
                "passes": len(self.passes), "rejected": len(self.rejected), "checking": bool(self._checks),
                "conf": round(max(self.live_conf, 0.0), 2),
                "last_conf": None if last is None else last["conf"], "last": last,
                "rth_speed": self.rth_speed, "refused": self.refused,
                "returns": len(self.returns), "last_return": self.returns[-1] if self.returns else None,
                "reloc_attempts": len(self.reloc_eps), "reloc_ok": len(ok),
                "home_off_cm": None if self.home_off_m is None else round(self.home_off_m * 100, 1)}

    def save(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, rows in (("home_passes.csv", self.passes), ("home_rejected.csv", self.rejected),
                           ("home_returns.csv", self.returns),
                           ("home_reloc.csv", self.reloc_eps)):
            keys = []
            for r in rows:
                keys += [k for k in r if k not in keys]
            with (folder / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys or ["none"])
                w.writeheader()
                w.writerows(rows)
        s = self.status()
        s.pop("last", None)
        s.update({"home_raw": None if self.home_raw is None else [float(v) for v in self.home_raw],
                  "home_map": None if self.home_map is None else [float(v) for v in self.home_map],
                  "requests": self.requests, "auto_return": self.auto_return})
        (folder / "home_summary.json").write_text(json.dumps(s, indent=1, default=str))
        if self.reloc_log:
            (folder / "home_reloc_log.json").write_text(json.dumps(self.reloc_log, default=str))
