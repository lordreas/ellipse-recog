"""Development flights for the descriptor variant (agent "desc", docs/sat_desc.md section "New flights").

Readers of a development flight for the scripts of the descriptor study. Adapted from ``scripts/aerial/dv_common.py``
of the agent "devrun" (branch ``worktree-agent-ab6de6a86aeedabc6``, commit 5694297; same rules, copied here so that
the two branches stay apart). The front-end caches, the image motion chain and the evaluation offsets of that agent
are READ, never written: ``data/work/demos/aerial_dev/cache/<seq>/`` (levelled images ``img025``, Harris corners
``det/drone/<det>``, image motion ``motion.npz`` and ``mot/``) and ``data/work/demos/aerial_dev/oracle/<seq>_offset.json``.

Only the development flights of the approved split open (``DEV_FLIGHTS``); ``AMtown01-tune`` reads the AMtown01 tune
part (identity checks). Ground truth: ``truth`` and the labels only (evaluation, control pieces, ORACLE checks).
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
DEV = f'{WORK}/demos/aerial_dev'                        # the devrun agent's caches (read only)
DSDEV = f'{AER}/desc/dev'                                # this study's files for the new flights
HEIGHT = 80.0
DEV_FLIGHTS = ('AMtown02', 'AMvalley01')
MARGIN = 400.0
FLIGHT_PAD = 150.0


class UavSeq:
    """A development flight (UAVScenes release; ``aerial.uavscenes.SeqFrames``)."""

    def __init__(self, name: str):
        if name not in DEV_FLIGHTS:
            raise SystemExit(f'{name} is not a development flight of this round (locked or unknown)')
        from ellipse_recog.aerial.uavscenes import SeqFrames
        self.name = name
        self.F = SeqFrames(name)
        self.frames = np.asarray(self.F.queries(), int)
        self.cached = self.frames
        self.cache = f'{DEV}/cache/{name}'
        self.img = f'{self.cache}/img025'
        self._shift = None
        self._mot = None

    def agl(self, f) -> float:
        return float(self.F.agl[int(f)])

    def enu(self, f):
        return self.F.enu[int(f)]

    def det_file(self, det, f):
        return f'{self.cache}/det/drone/{det}/{int(f):06d}.npz'

    def points(self, f, det):
        """(q (n, 2) metres at the assumed 80 m, o4 direction (n,)) of a frame."""
        z = np.load(own_det(self.name, det, f) or self.det_file(det, f))
        return z['q'], z['dir1']

    def motion_table(self):
        if self._mot is None:
            z = np.load(f'{self.cache}/motion.npz')
            self._mot = {(int(i), int(j)): (A, int(n)) for i, j, A, n in zip(z['i'], z['j'], z['A'], z['n'])}
        return self._mot

    def meta(self, f):
        z = np.load(f'{self.cache}/mot/{int(f):06d}.npz')
        return dict(nadir=np.asarray(z['nadir'], np.float64), gsd=float(z['gsd']), shape=tuple(int(x) for x in z['shape']))

    def flight_xy(self):
        return self.F.enu[self.cached, :2]

    # ---- truth (evaluation only) --------------------------------------------------------------------------------
    def truth(self, f, height: float = HEIGHT):
        """ORACLE: (R, t, s) with p_map = s R q + t, t = camera centre + the evaluation shift of the devrun agent."""
        if self._shift is None:
            self._shift = np.asarray(json.load(open(f'{DEV}/oracle/{self.name}_offset.json'))['shift_eval'], float)
        R, t, s = self.F.true_similarity(int(f), None, height)
        return R, np.asarray(t, np.float64) + self._shift, s


class BagSeq:
    """The AMtown01 TUNE part through the same interface (identity checks)."""

    def __init__(self):
        from run import part_frames
        from ellipse_recog.aerial.data import Frames, Mount
        self.name = 'AMtown01-tune'
        self.F, self.M = Frames(), Mount.load()
        self.cached = np.asarray(Q.cached_frames(), int)
        self.frames = np.asarray(part_frames(self.F, 'tune', self.cached), int)
        self.img = f'{AER}/cache/img025/drone'

    def agl(self, f):
        return float(self.F.agl[int(f)])

    def enu(self, f):
        return self.F.enu[int(f)]

    def points(self, f, det):
        z = np.load(own_det('AMtown01-tune', det, f) or f'{AER}/cache/det/drone/{det}/{int(f):06d}.npz')
        return z['q'], z['dir1']

    def motion_table(self):
        return Q.motion_table()

    def flight_xy(self):
        return self.F.enu[self.cached, :2]

    def truth(self, f, height: float = HEIGHT):
        return self.F.true_similarity(int(f), self.M, height)


def own_det(seq_name, det, f):
    """Point sets of round 3 (``ds_r3_density.py``) in this study's own directory; None for the frozen sets."""
    p = f'{DSDEV}/{seq_name}/det/{det}/{int(f):06d}.npz'
    return p if det not in ('harris05_d12k_ow4', 'harris05_d5k_ow4', 'harris05_d5k') and os.path.exists(p) else None


FROZEN_TEST = ('HKisland01', 'HKisland_GNSS01', 'VPAIR-even')      # round 4, part A (frozen test only)


class DvSeq:
    """A flight of the frozen test of round 4 through the devrun agent's reader (``dv_common.make_seq``: front-end
    caches, evaluation offsets, VPAIR even segments and blocks), with the interface of ``UavSeq``."""

    def __init__(self, name: str):
        if name not in FROZEN_TEST:
            raise SystemExit(f'{name} is not a flight of the frozen test (locked or unknown)')
        import dv_common as DC
        self.s = DC.make_seq(name)
        self.name = name
        self.frames, self.cached = self.s.frames, self.s.cached
        self.img = self.s.img_dir()
        self.area, self.half = self.s.area, self.s.half
        self.per_query_control = getattr(self.s, 'per_query_control', False)
        if hasattr(self.s, 'blocks'):
            self.blocks = self.s.blocks

    def agl(self, f):
        return self.s.agl(f)

    def enu(self, f):
        return self.s.enu(f)

    def points(self, f, det):
        z = np.load(own_det(self.name, det, f) or self.s.det_file(det, f))
        return z['q'], z['dir1']

    def motion_table(self):
        return self.s.motion_table()

    def meta(self, f):
        return self.s.meta(f)

    def flight_xy(self):
        return self.s.flight_xy()

    def truth(self, f, height: float = HEIGHT):
        return self.s.truth(f, height)


def make_seq(name):
    seq = DvSeq(name) if name in FROZEN_TEST else BagSeq() if name == 'AMtown01-tune' else UavSeq(name)
    if os.environ.get('DS_EVERY'):                     # rounds 6-8: every n-th query (the same subset in every tool)
        seq.frames = np.asarray(seq.frames)[::int(os.environ['DS_EVERY'])]
    return seq


def flight_pieces(seq, meta) -> set:
    """Pieces whose landmark box (core + 400 m) meets the flight box (cameras +- 150 m): the control leaves them out
    (``dv_common.flight_pieces``)."""
    if isinstance(seq, DvSeq):                          # round 4: the devrun rule (VPAIR: a dict per query)
        import dv_common as DC
        return DC.flight_pieces(seq.s, meta)
    from ellipse_recog.aerial.pieces import PieceGrid
    fl = seq.flight_xy()
    lo, hi = fl.min(0) - FLIGHT_PAD, fl.max(0) + FLIGHT_PAD
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    out = set()
    for p in range(len(g)):
        c0, c1 = g.box(p)
        c0, c1 = c0 - MARGIN, c1 + MARGIN
        if c0[0] < hi[0] and c1[0] > lo[0] and c0[1] < hi[1] and c1[1] > lo[1]:
            out.add(p)
    return out


def engine_queries(seq, det_vote: str, det_count: str = 'harris05_d12k_ow4'):
    """``pc_run.queries`` for ``seq`` (single images): the vote corners ``det_vote`` and the count corners
    ``det_count`` of the flight, scaled by the measured height (``height_source = 'rangefinder'``)."""
    def queries(part, strips, var, height, height_source, every=1, limit=0, with_dir=False, cvar=None):
        assert list(strips) == [0], 'single images only'
        frames = seq.frames[::every]
        if limit:
            frames = frames[:limit]
        rows = []
        for i in frames:
            q, qdir = seq.points(int(i), det_vote)
            cq, cqd = seq.points(int(i), det_count)
            R_true, t_true, s_true = seq.truth(int(i), height)
            f = seq.agl(int(i)) / height
            assert height_source == 'rangefinder'
            q, cq, s_true = q * f, cq * f, s_true / f
            e = seq.enu(int(i))
            rows.append(dict(frame=int(i), q=np.asarray(q, np.float64).reshape(-1, 2), frames=1, R=np.asarray(R_true),
                             qdir=np.asarray(qdir, np.float64) if with_dir else None,
                             cq=np.asarray(cq, np.float64).reshape(-1, 2) if cvar is not None else None,
                             cqd=np.asarray(cqd, np.float64) if cvar is not None else None,
                             t=np.asarray(t_true, np.float64), s=float(s_true), e=float(e[0]), n_=float(e[1])))
        return {0: rows}
    return queries


def flight(seq, strip: int = 0):
    """``ni_decide.Flight`` for ``seq``: footprints and the image motion chain (``dv_common.flight``; no truth)."""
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
    """``ni_decide.label`` with the truth of ``seq`` (evaluation only; ``dv_common.labeller``)."""
    import ni_decide as ND
    import sq_eval as SE

    def label(frames, L, source, control, N=ND.N_CHECK):
        src = np.load(source if os.path.isabs(source) else f'{ND.RES}/{source}')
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
