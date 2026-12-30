"""Decision rules from the landmark map (option ``lmrule`` of ``ours_gpu``, off by default; docs/runtime_cuda.md).

The rules of rounds 10-12 of the TLS bench (docs/spires_tls_bench.md sections 19-21; offline code
scripts/spires/tls_lmrules.py, tls_llr.py, tls_lookalike.py), applied to the engine's hypothesis list:

- the candidates are the first ``top`` groups in decision order (highest count, ties by votes);
- at every candidate pose (and, for ``test2``, at 8 moved copies of it) every query landmark is assigned to the
  nearest map landmark of the same type within :func:`reach` (3-D; also 2-D for the 2-D form), each map landmark once
  (the closest query landmark keeps it), with the local density (map landmarks of the type within ``density_radius``).
  :func:`reach` is the largest offset the rule reads (test2: ``radius``; llr, lookalike: 3 sigma). A larger search
  gives the same results: a query landmark that counts is within the reach of its map landmark, and so is every query
  landmark that could take that map landmark from it (it is closer). There is no assignment gate of its own (the
  value 1.5 m of before 2026-12-30 changed no result, docs/boreas_log.md).
  The GPU computes these (``gpu/lmrule_kernels.py``); the formulas below are those of the offline scripts.

Rules (every value from the configuration; the defaults are the frozen values of variant C):

- ``test2`` (round 10, rows 2-4 of section 20.5): excess = (assigned offsets <= ``radius``) - their mean over the
  moved copies; rule b (the largest excess of the top 5) or a; accept if excess >= ``theta`` and excess - best excess
  at another place (more than ``other_m`` from the candidate) >= ``margin``.
- ``llr`` (round 11, rows 5-7): l_i = log((1 - p_d) + p_d f(d_i) / lambda_i) inside 3 sigma, else log(1 - p_d);
  S = sum (or the sum of the mean l per structure cell of ``cells`` m); accept if S_c - logsumexp(S at other places,
  log H) >= log((1 - eps) / eps), H = the number of tests of the engine's bound (fits, map views).
- ``lookalike`` (round 12, rows 8-10): l_i = log of the same term over its look-alike twin with (p_L, sigma_L) per type
  (map-only statistics stored with the map, ``lookalike.json`` in the map folder); 3-D only.

No ground truth is read; the statistics are fixed values of the configuration or of the map.
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np

# 8 moved copies of round 10: shifts (dx, dy) of 6 m and (4.2, 4.2) m, turns of 90, 180, 270 deg about the pose
PERTURB = ((6.0, 0.0, 0.0), (-6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, -6.0, 0.0), (4.2, 4.2, 0.0), (0.0, 0.0, 90.0),
           (0.0, 0.0, 180.0), (0.0, 0.0, 270.0))

DEFAULTS = dict(
    rule='test2',            # 'test2' | 'llr' | 'lookalike'
    pick='b',                # 'a': the first group of the vote; 'b': the best score of the top groups
    top=5,                   # candidate groups (decision order)
    other_m=5.0,             # other place: farther than this from the candidate (horizontal)
    density_radius=3.0,      # local density of the map landmarks of the type (m)
    types=['objects', 'corners'],   # landmark type of query / map tag 0, 1, ... (stats and look-alikes by type)
    # test2
    radius=0.3, theta=18.8, margin=5.0,
    # llr, lookalike
    eps=1e-4, cells=0.0,
    stats={'objects': dict(sigma=0.295, p_d=0.46, two_d=False), 'corners': dict(sigma=0.208, p_d=0.34, two_d=True)},
    lookalike_file='lookalike.json',
    # option of 2026-12-11 (LaMAria, docs/lamaria_loop_closure.md; off by default = PERTURB): the moved copies of
    # test2 as a list of (dx, dy, turn in deg), e.g. small moves that keep a near-range query on the same surfaces
    perturb=None,
)


def parse(opts: dict) -> dict:
    unknown = set(opts) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'unknown lmrule parameters {sorted(unknown)}')
    o = {**DEFAULTS, **opts}
    if o['rule'] not in ('test2', 'llr', 'lookalike'):
        raise ValueError("lmrule.rule must be 'test2', 'llr' or 'lookalike'")
    if o['pick'] not in ('a', 'b'):
        raise ValueError("lmrule.pick must be 'a' or 'b'")
    o['types'] = [str(t) for t in o['types']]
    o['stats'] = {str(k): dict(sigma=float(v['sigma']), p_d=float(v['p_d']), two_d=bool(v.get('two_d', False)))
                  for k, v in o['stats'].items()}
    for k in ('other_m', 'density_radius', 'radius', 'theta', 'margin', 'eps', 'cells'):
        o[k] = float(o[k])
    o['top'] = int(o['top'])
    if o['perturb'] is not None:
        o['perturb'] = tuple(tuple(float(v) for v in p) for p in o['perturb'])
        if not o['perturb'] or any(len(p) != 3 for p in o['perturb']):
            raise ValueError('lmrule.perturb: a list of (dx, dy, turn_deg)')
    if o['rule'] == 'lookalike' and any(s['two_d'] for s in o['stats'].values()):
        raise ValueError('lmrule lookalike: 3-D statistics only')
    return o


def reach(o: dict, look: dict | None = None) -> float:
    """The largest offset (m) of a query landmark to its map landmark that the rule ``o`` reads: test2 counts offsets
    within ``radius``; llr and lookalike read an offset only within 3 sigma of the type (also the look-alike sigma)."""
    if o['rule'] == 'test2':
        return float(o['radius'])
    sig = [s['sigma'] for k, s in o['stats'].items() if k in o['types']]
    sig += [s['sigma'] for k, s in (look or {}).items() if k in o['types']]
    return 3.0 * max(sig) if sig else float(o['radius'])


def load_lookalike(workdir: Path, name: str) -> dict:
    """Map-only look-alike statistics per landmark type: {type: dict(sigma, p_d)}."""
    z = json.loads((Path(workdir) / name).read_text())
    return {str(k): dict(sigma=float(v['sigma']), p_d=float(v['p_d'])) for k, v in z['types'].items()}


def needs_2d(o: dict) -> bool:
    return o['rule'] == 'llr' and any(s['two_d'] for s in o['stats'].values())


def poses(R: np.ndarray, t: np.ndarray, moved: bool, perturb=None):
    """Pose matrices (P, 3, 4) of the candidates and, with ``moved``, their 8 moved copies (candidate k: rows
    9 k + 1 ... 9 k + 8 after the candidate itself at row 9 k). ``perturb`` (option, default PERTURB): other moved
    copies (dx, dy, turn_deg); candidate k then has len(perturb) copies after it."""
    pert = (PERTURB if perturb is None else perturb) if moved else ()
    turns = _turns(tuple(tuple(float(v) for v in p) for p in pert))
    per = 1 + len(pert)
    out = np.empty((len(R) * per, 3, 4))
    for k, (Rk, tk) in enumerate(zip(R, t)):
        out[per * k, :, :3], out[per * k, :, 3] = Rk, tk
        for j, (Rz, d) in enumerate(turns):
            out[per * k + 1 + j, :, :3] = Rz @ Rk
            out[per * k + 1 + j, :, 3] = tk + d
    return out


@functools.lru_cache(None)
def _turns(pert: tuple) -> list:
    """(rotation about z, shift) of every moved copy (dx, dy, turn_deg) of :func:`poses` (cached; the same numbers)."""
    out = []
    for dx, dy, da in pert:
        cz, sz = np.cos(np.radians(da)), np.sin(np.radians(da))
        out.append((np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]), np.array([dx, dy, 0.0])))
    return out


def log_h(count0: int, n: int, p0: float, H: int) -> float:
    """ln H of the engine's bound as the offline rules recover it from the stored bound."""
    from .decision import log10_nfa
    return (log10_nfa(int(count0), int(n), float(p0), int(H)) - log10_nfa(int(count0), int(n), float(p0), 1)) * \
        math.log(10)


def _vol(rho, two):
    return np.pi * rho ** 2 if two else 4 / 3 * np.pi * rho ** 3


def _term(d, n, st, rho, two):
    """(1 - p) + p f(d) / lambda inside 3 sigma, else 1 - p (d: float32 offsets as the offline caches)."""
    d = d.astype(np.float32).astype(float)
    lam = np.maximum(n.astype(float), 1.0) / _vol(rho, two)
    s, p = st['sigma'], st['p_d']
    f = np.exp(-d ** 2 / (2 * s ** 2)) / ((2 * np.pi * s ** 2) ** (1.0 if two else 1.5))
    return d, np.where(d <= 3 * s, (1 - p) + p * f / lam, 1 - p), p


def cell_keys(x: np.ndarray, cell: float) -> np.ndarray:
    """Structure cell of every query landmark (levelled query frame; the key of the offline scripts)."""
    c = np.floor(x / cell).astype(np.int64)
    return (c[:, 0] * 100003 + c[:, 1]) * 100003 + c[:, 2]


def _cells_sum(li, cells):
    _, inv = np.unique(cells, return_inverse=True)
    return float(np.sum(np.bincount(inv, li) / np.bincount(inv)))


def score_llr(dat: dict, ty: np.ndarray, o: dict, cells=None) -> float:
    """S of round 11 at one pose (dat: d3, d2, n3, n2 per query landmark)."""
    li = np.zeros(len(ty))
    known = np.zeros(len(ty), bool)
    S = 0.0
    for name, st in o['stats'].items():
        if name not in o['types']:
            continue
        m = ty == o['types'].index(name)
        if not m.any():
            continue
        two = st['two_d']
        d, g, p = _term(dat['d2' if two else 'd3'][m], dat['n2' if two else 'n3'][m], st, o['density_radius'], two)
        lv = np.where(d <= 3 * st['sigma'], np.log(g), np.log(1 - p))
        li[m] = lv
        known |= m
        S += float(np.sum(lv))
    if cells is not None:
        return _cells_sum(li[known], cells[known]) if known.any() else 0.0
    return S


def score_lookalike(dat: dict, ty: np.ndarray, o: dict, look: dict, cells=None) -> float:
    """S of round 12 at one pose (look-alike statistics ``look`` per type)."""
    li = np.zeros(len(ty))
    known = np.zeros(len(ty), bool)
    for name, sd in o['stats'].items():
        sl = look.get(name)
        if name not in o['types'] or sl is None:
            continue
        m = ty == o['types'].index(name)
        if not m.any():
            continue
        known |= m
        _, gd, _ = _term(dat['d3'][m], dat['n3'][m], sd, o['density_radius'], False)
        _, gl, _ = _term(dat['d3'][m], dat['n3'][m], sl, o['density_radius'], False)
        li[m] = np.log(gd) - np.log(gl)
    if cells is not None:
        return _cells_sum(li[known], cells[known]) if known.any() else 0.0
    return float(li[known].sum())


def object_excess(data, ty: np.ndarray, k: int, radius: float) -> np.ndarray:
    """Test 2 restricted to the query objects (type 0) per candidate: the number of query objects with an assigned map
    landmark within ``radius`` at the candidate pose minus the mean of that number over its moved copies (``data`` as
    in :func:`decide`, test 2). The object count o of the third test F (docs/map_null.md section 17); it reads the
    same one-to-one assignment as the total count, so no extra GPU call."""
    if isinstance(data, dict):
        c = np.asarray(data['c3_obj'], float).reshape(k, -1)
    else:
        obj = np.asarray(ty) == 0
        c = np.array([float(np.count_nonzero((dt['d3'] <= radius) & obj)) for dt in data]).reshape(k, -1)
    return c[:, 0] - c[:, 1:].mean(1)


def decide(o: dict, t: np.ndarray, data: list, ty: np.ndarray, logH: float, look: dict | None = None, cells=None):
    """(index into the candidates or None, margin, details). ``t`` (k, 3) candidate positions; ``data``: per pose
    (candidates, with test2 also the moved copies in the order of :func:`poses`) dict(d3, d2, n3, n2)."""
    k = len(t)
    if o['rule'] == 'test2':
        if isinstance(data, dict):          # the counts within the radius per pose, counted on the GPU (LmGrid.assign)
            c = np.asarray(data['c3'], float).reshape(k, -1)
        else:
            c = np.array([float(np.count_nonzero(dt['d3'] <= o['radius'])) for dt in data]).reshape(k, -1)
        s = c[:, 0] - c[:, 1:].mean(1)
        i = 0 if o['pick'] == 'a' else int(np.argmax(s))
        far = np.hypot(*(t[:, :2] - t[i, :2]).T) > o['other_m']
        far[i] = False
        gap = s[i] - (s[far].max() if far.any() else 0.0)
        ok = s[i] >= o['theta'] and gap >= o['margin']
        return (i if ok else None), float(gap), dict(score=s.tolist(), pick=i)
    if o['rule'] == 'llr':
        Sv = np.array([score_llr(dt, ty, o, cells) for dt in data])
    else:
        Sv = np.array([score_lookalike(dt, ty, o, look, cells) for dt in data])
    i = 0 if o['pick'] == 'a' else int(np.argmax(Sv))
    dist = np.hypot(*(t[:k, :2] - t[i, :2]).T)
    oth = [Sv[j] for j in range(k) if j != i and dist[j] > o['other_m']]
    M = float(Sv[i] - np.logaddexp.reduce(np.array(oth + [logH])))
    ok = M >= math.log((1 - o['eps']) / o['eps'])
    return (i if ok else None), M, dict(score=Sv.tolist(), pick=i)
