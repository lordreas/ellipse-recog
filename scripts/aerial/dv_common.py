"""Development flights of the drone-image-to-satellite-map task (agent "devrun", docs/aerial_dev.md): shared parts.

The frozen AMtown01 pipeline (``pc_run.py`` engine run, ``pc_eval`` / ``pc_order`` lists, ``g2_check`` / ``g2_eval``
second geometric check, ``ni_decide`` decision without images, ``lr_*`` learned baseline) reads the AMtown01 bag
(``aerial.data.Frames``) and the AMtown01 caches. This module gives the same inputs for another flight, so that the
stored scripts run unchanged (their file paths and their query and truth readers are replaced at run time, nothing
else):

- ``UavSeq``: a MARS-LVIG flight of the UAVScenes release (``aerial.uavscenes.SeqFrames``): query frames = every 5th
  cruise frame (2.5 s); front-end caches of ``dv_frontend.py`` under ``demos/aerial_dev/cache/<seq>/``; truth = the
  UAVScenes pose moved by the per-flight georeference offset of the evaluation (``dv_offset.py``, ORACLE).
- ``BagSeq``: the AMtown01 TUNE part through the same interface (identity check of this module against the stored
  tune files; the held-out part of AMtown01 is closed and refused here).

Only the development flights of the approved split can be opened (``DEV_FLIGHTS``). Ground truth: ``truth`` (labels,
the oracle columns of the engine run, the removal of the control tiles of the baseline) and the evaluation offset.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ellipse_recog.aerial import queries as Q  # noqa: E402

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
AER = f'{WORK}/demos/aerial'
DEV = f'{WORK}/demos/aerial_dev'
RES = f'{DEV}/results'
HEIGHT = 80.0                                          # assumed height of the query caches (metres at 80 m)
DETS = ('harris05_d5k_ow4', 'harris05_d12k_ow4')       # triple corners with directions; dense count corners
DEV_FLIGHTS = ('AMtown02', 'AMvalley01')               # this round (inside the 2,460 km2 map)
LATER_DEV = ('HKisland01', 'HKisland_GNSS01')          # round 2 (the HKisland map)
VPAIR = 'VPAIR-even'                                   # round 2: the even segments of VPAIR (the odd ones are locked)
# map of each flight: area of aerial/mapdef.py, half width of the square box (None: the fixed box), control radius
# around the cameras (m): AMtown rule (flight box +- 150 m), VPAIR per query (camera +- 400 m: 150 m + half the
# diagonal of a footprint of up to 330 x 250 m at 400 m above ground)
MAPS = {'AM': ('amtown', 24800.0), 'HKisland': ('hkisland', 11000.0), 'VPAIR': ('vpair', None)}
MARGIN = 400.0                                         # landmarks kept around a piece core (pc_run --margin)
FLIGHT_PAD = 150.0                                     # flight box = camera positions +- 150 m (pc_eval.flight_pieces)


def sat_shift() -> np.ndarray:
    """Georeference shift of the AMtown01 map (satellite minus AMtown01 bag truth), subtracted from every map
    landmark when the map was built (``aerial/satmap.py``)."""
    return np.asarray(json.load(open(f'{AER}/sat/sat_shift.json'))['shift_en'], float)


def offset_path(name: str) -> str:
    return f'{DEV}/oracle/{name}_offset.json'


def eval_shift(name: str) -> np.ndarray:
    """ORACLE (evaluation only): the shift added to the UAVScenes camera position to express the truth in the map
    frame: (satellite minus drone offset of this flight, ``dv_offset.py``) minus the map's ``sat_shift``."""
    p = offset_path(name)
    if not os.path.exists(p):
        raise SystemExit(f'no evaluation offset for {name} ({p}): run dv_offset.py first')
    return np.asarray(json.load(open(p))['shift_eval'], float)


class UavSeq:
    """A development flight of the UAVScenes release (see module doc)."""

    kind = 'uavscenes'
    per_query_control = False

    def __init__(self, name: str, offset: bool = True):
        if name not in DEV_FLIGHTS + LATER_DEV:
            raise SystemExit(f'{name} is not a development flight of the approved split (locked or unknown)')
        from ellipse_recog.aerial.uavscenes import SeqFrames
        self.name = name
        self.F = SeqFrames(name)
        self.frames = np.asarray(self.F.queries(), int)
        self.cached = self.frames                      # processed frames = the queries (one per 2.5 s)
        self.cache = f'{DEV}/cache/{name}'
        self.shift_eval = eval_shift(name) if offset else np.zeros(2)
        self._mot = None
        from ellipse_recog.aerial.uavscenes import area as _area
        self.area, self.half = MAPS['AM' if _area(name) == 'AM' else _area(name)]

    # ---- measurements (no truth) ----------------------------------------------------------------------------
    def agl(self, f) -> float:
        return float(self.F.agl[int(f)])

    def enu(self, f) -> np.ndarray:
        return self.F.enu[int(f)]

    def det_file(self, det: str, f) -> str:
        return f'{self.cache}/det/drone/{det}/{int(f):06d}.npz'

    def points(self, f, var: dict):
        """(points (N, 2) in metres at the assumed 80 m, score, kind): ``queries.frame_points`` of a 'det' variant."""
        assert var['type'] == 'det', var
        z = np.load(self.det_file(var['det'], f))
        k = Q.det_select(z, var)
        return z['q'][k], z['score'][k], z['kind'][k]

    def dirs(self, f, var: dict) -> np.ndarray:
        assert var['type'] == 'det', var
        z = np.load(self.det_file(var['det'], f))
        return z['dir1'][Q.det_select(z, var)]

    def motion_table(self) -> dict:
        if self._mot is None:
            z = np.load(f'{self.cache}/motion.npz')
            self._mot = {(int(i), int(j)): (A, int(n)) for i, j, A, n in zip(z['i'], z['j'], z['A'], z['n'])}
        return self._mot

    def meta(self, f) -> dict:
        """Nadir pixel, gsd and shape of the levelled image of the image motion (0.25 m at the assumed 80 m)."""
        z = np.load(f'{self.cache}/mot/{int(f):06d}.npz')
        return dict(nadir=np.asarray(z['nadir'], np.float64), gsd=float(z['gsd']), shape=tuple(int(x) for x in z['shape']))

    def img_dir(self) -> str:
        return f'{self.cache}/img025'

    def flight_xy(self) -> np.ndarray:
        return self.F.enu[self.cached, :2]

    # ---- truth (evaluation only) ------------------------------------------------------------------------------
    def truth(self, f, height: float = HEIGHT):
        """ORACLE: (R 2x2, t 2, s) with p_map = s R q + t; t = camera centre + evaluation shift (map frame)."""
        R, t, s = self.F.true_similarity(int(f), None, height)
        return R, np.asarray(t, np.float64) + self.shift_eval, s


class BagSeq:
    """The AMtown01 TUNE part through the interface of ``UavSeq`` (identity checks only)."""

    kind = 'bag'

    def __init__(self, part: str = 'tune'):
        if part != 'tune':
            raise SystemExit('the held-out part of AMtown01 is closed')
        from run import part_frames
        from ellipse_recog.aerial.data import Frames, Mount
        self.name = 'AMtown01-tune'
        self.F, self.M = Frames(), Mount.load()
        self.cached = np.asarray(Q.cached_frames(), int)
        self.frames = np.asarray(part_frames(self.F, part, self.cached), int)
        self.cache = None

    def agl(self, f) -> float:
        return float(self.F.agl[int(f)])

    def enu(self, f) -> np.ndarray:
        return self.F.enu[int(f)]

    def points(self, f, var):
        return Q.frame_points(int(f), var)

    def dirs(self, f, var):
        return Q.frame_dirs(int(f), var)

    def motion_table(self):
        return Q.motion_table()

    def meta(self, f):
        d = Q._load(int(f))
        return dict(nadir=np.asarray(d['nadir'], np.float64), gsd=float(d['gsd']), shape=tuple(int(x) for x in d['shape']))

    def img_dir(self):
        return f'{AER}/cache/img025/drone'

    def flight_xy(self):
        return self.F.enu[self.cached, :2]

    def truth(self, f, height: float = HEIGHT):
        return self.F.true_similarity(int(f), self.M, height)


class VpairSeq(UavSeq):
    """The even segments of VPAIR (``aerial.vpair.VpairFrames``): queries = the prepared query frames (every 9th
    image, about 350 m apart) of the even segments; processed frames = EVERY frame of the even segments (the image
    motion chain between two queries runs over the 8 frames between them); one flight block per segment. Truth =
    the VPAIR pose; the map was built with the stored georeference shift subtracted (``vpair_map_shift.json``, even
    segments), so the evaluation shift is zero. No frame of an odd segment is read."""

    kind = 'vpair'
    per_query_control = True
    CONTROL_R = 400.0

    def __init__(self, name: str = VPAIR, offset: bool = True):
        from ellipse_recog.aerial.vpair import VpairFrames
        self.name = VPAIR
        self.F = VpairFrames()
        seg = self.F.z['segment']
        q = np.asarray(self.F.queries(), int)
        self.frames = q[seg[q] % 2 == 0]
        self.cached = np.flatnonzero(self.F.ok & (seg % 2 == 0))
        self.segment = seg
        self.cache = f'{DEV}/cache/{VPAIR}'
        self.shift_eval = np.zeros(2)
        self._mot = None
        self.area, self.half = MAPS['VPAIR']

    def blocks(self, frames):
        """Flight blocks: the queries of each even segment (time order)."""
        f = np.asarray(frames, int)
        return [f[self.segment[f] == s] for s in sorted(set(self.segment[f].tolist()))]


def make_seq(name: str, offset: bool = True):
    if name == 'AMtown01-tune':
        return BagSeq('tune')
    if name == VPAIR:
        return VpairSeq(name, offset)
    return UavSeq(name, offset)


# ------------------------------------------------------------------------------------------- control pieces
def flight_pieces(seq, meta: dict) -> set:
    """Pieces that hold a landmark of the flight area: the piece's landmark box (core + ``MARGIN``) meets the flight
    box (camera positions of the processed frames +- 150 m). For AMtown this is the rule of ``pc_eval.flight_pieces``
    (pieces 44, 45, 54, 55: no other piece reaches the flight area); for a flight near a piece border it also drops
    the neighbour piece whose margin and overlap hold the flight area."""
    from ellipse_recog.aerial.pieces import PieceGrid
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])

    def meeting(lo, hi):
        out = set()
        for p in range(len(g)):
            c0, c1 = g.box(p)
            c0, c1 = c0 - MARGIN, c1 + MARGIN
            if c0[0] < hi[0] and c1[0] > lo[0] and c0[1] < hi[1] and c1[1] > lo[1]:
                out.add(p)
        return out
    if getattr(seq, 'per_query_control', False):       # a long flight: per query (dict query index -> pieces)
        xy = seq.F.enu[seq.frames, :2]
        return {k: meeting(x - seq.CONTROL_R, x + seq.CONTROL_R) for k, x in enumerate(xy)}
    fl = seq.flight_xy()
    return meeting(fl.min(0) - FLIGHT_PAD, fl.max(0) + FLIGHT_PAD)


# ------------------------------------------------------------------------------------------- query readers
def engine_queries(seq):
    """``pc_run.queries`` for ``seq`` (single images only; same rows and the same scaling as the stored function)."""
    def queries(part, strips, var, height, height_source, every=1, limit=0, with_dir=False, cvar=None):
        assert list(strips) == [0], 'single images only'
        frames = seq.frames[::every]
        if limit:
            frames = frames[:limit]
        rows = []
        for i in frames:
            q, _, _ = seq.points(int(i), var)
            qdir = seq.dirs(int(i), var) if with_dir else None
            cq = cqd = None
            if cvar is not None:
                cq, _, _ = seq.points(int(i), cvar)
                cqd = seq.dirs(int(i), cvar)
                cq = np.asarray(cq, np.float64).reshape(-1, 2)
            R_true, t_true, s_true = seq.truth(int(i), height)
            if height_source == 'rangefinder':
                f = seq.agl(int(i)) / height
                q = q * f
                s_true = s_true / f
                if cq is not None:
                    cq = cq * f
            e = seq.enu(int(i))
            rows.append(dict(frame=int(i), q=np.asarray(q, np.float64).reshape(-1, 2), frames=1, R=np.asarray(R_true),
                             qdir=None if qdir is None else np.asarray(qdir, np.float64), cq=cq,
                             cqd=None if cqd is None else np.asarray(cqd, np.float64),
                             t=np.asarray(t_true, np.float64), s=float(s_true), e=float(e[0]), n_=float(e[1])))
        return {0: rows}
    return queries


CVAR = {'type': 'det', 'det': 'harris05_d12k_ow4', 'zoom': 19}       # g2_check.CVAR


def check_queries(seq):
    """``g2_check.load_queries`` for ``seq``: count corners scaled by the measured height, directions, strength."""
    def load_queries(frames, strip):
        assert strip == 0, 'single images only'
        out = []
        for fr in frames:
            p, s, _ = seq.points(int(fr), CVAR)
            d = seq.dirs(int(fr), CVAR)
            f = seq.agl(int(fr)) / HEIGHT
            out.append((np.asarray(p, np.float64).reshape(-1, 2) * f, np.asarray(d, np.float64),
                        np.asarray(s, np.float64)))
        return out
    return load_queries


# ------------------------------------------------------------------------------------------- decision inputs
def flight(seq, strip: int = 0):
    """``ni_decide.Flight`` for ``seq``: processed frames, footprints and the image motion chain (no truth)."""
    import sq_eval as SE

    class Units(SE.Units):
        def __init__(self, cached, strip_, nad, scl, gsd, shapes):
            from ellipse_recog.aerial import seqcheck as SC
            self.cached = [int(x) for x in cached]
            self.pos = {f: k for k, f in enumerate(self.cached)}
            self.strip = strip_
            self.fp = {f: SC.footprint_local(shapes[f], nad[f], gsd, scl[f]) for f in self.cached}
            self.memo = {}

    class Motions(SE.Motions):
        def __init__(self, cached, tab, nad, scl, gsd):
            self.kind, self.cached = 'image', [int(x) for x in cached]
            self.pos = {f: k for k, f in enumerate(self.cached)}
            self.truth_of, self.nad, self.scl, self.gsd = None, nad, scl, gsd
            self.tab = tab
            self.noise = (0.0, 0.0)
            self.query_units = True
            self.memo = {}

    class Flight:
        def __init__(self, strip_=strip):
            self.cached = np.asarray(seq.cached, int)
            nad, scl, shapes, gsd = {}, {}, {}, None
            for f in self.cached:
                m = seq.meta(int(f))
                nad[int(f)] = m['nadir']
                scl[int(f)] = seq.agl(int(f)) / HEIGHT
                shapes[int(f)] = m['shape']
                assert gsd is None or gsd == m['gsd']
                gsd = m['gsd']
            self.units = Units(self.cached, strip_, nad, scl, gsd, shapes)
            self.motion = Motions(self.cached, seq.motion_table(), nad, scl, gsd)
    return Flight


def labeller(seq):
    """``ni_decide.label`` with the truth of ``seq`` (evaluation only)."""
    import ni_decide as ND
    import sq_eval as SE

    def label(frames, L, source, control, N=ND.N_CHECK):
        src = np.load(source if os.path.isabs(source) else f'{RES}/{source}')
        assert np.array_equal(src['frame'].astype(int), frames)
        te, re, tin = np.full(len(frames), np.nan), np.full(len(frames), np.nan), np.zeros(len(frames), bool)
        for q, f in enumerate(frames):
            tp = seq.truth(int(f), HEIGHT)
            a, b = SE.labels(L['head'][q, :1], L['t'][q, :1], tp)
            te[q], re[q] = a[0], b[0]
            sa, sb = SE.labels(src['head'][q, :N].astype(np.float64), src['t'][q, :N, :2].astype(np.float64), tp)
            tin[q] = bool(((sa <= ND.FOUND_M) & (sb <= ND.FOUND_DEG)).any())
        if control:
            assert not tin.any(), 'the control holds a true hypothesis'
        return te, re, tin
    return label


def heading(R) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def frozen_threshold() -> float:
    """The frozen threshold of the rule of one view, single images (2026-11-25, results/ni-thresholds.json)."""
    j = json.load(open(f'{AER}/results/ni-thresholds.json'))
    return float(j['tk2460-t12-s0-rts']['thr'])
