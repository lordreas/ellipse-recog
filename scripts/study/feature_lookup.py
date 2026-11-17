"""Scale plan S5: the lookup and candidate fits of the PyTorch engine, with the object indices of every row.

A copy of the first stages of ``Engine._localize`` (``core/engine.py``) for the radius gate (frozen
``ours_engine_tri`` and ``ours_engine``): query tuples, descriptors, ``HashGrid`` lookup in chunks of
``lookup_chunk`` probes with the cap ``max_candidates``, candidate fits. It returns what the engine keeps
internally: per lookup row the query objects ``qv`` and map objects ``mv`` (ordered pairs), the fit pose and
its residual. With ``examined`` (a function) every chunk's examined map tuples (all tuples of the probed grid
cells, before the radius test) are passed to it, so that a study can count them under a class rule. Ground
truth is not used here; the study scripts compare the poses with it afterwards.
Also: loading the frozen engines from their caches, the map and query objects.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

W = work_root()
OBJ_CACHE = W / 'landmarks' / 'objects-ec9a8b6d43'
MAP_DIR = 'ours-681279b46ff1'


def engine_config(method: str = 'ours_engine_tri', config: str = 'configs/boreas/engine.toml'):
    from ellipse_recog.core.engine import config_from_dict
    c = tomllib.loads((REPO / config).read_text())['methods'][method]
    return config_from_dict(c.get('engine', {}))


def load_engine(split: str, method: str = 'ours_engine_tri', gpu_gb: float = 26.0, cfg=None, chunk: int | None = None):
    """The frozen engine of ``split`` ('outbound' or 'freeway') from its cache (the runner's file name).

    ``chunk``: probes per lookup chunk (engine option ``lookup_chunk``, default 512). A smaller chunk lowers the
    working memory and gives the same rows: rows are in probe order and the cap cuts the same first rows; only
    the count of rows looked up after the cap (``n_look``) and of examined triples can be smaller."""
    from ellipse_recog.core.engine import Engine, limit_gpu_memory, map_key
    cfg = cfg or engine_config(method)
    key = hashlib.sha1(json.dumps(map_key(cfg), sort_keys=True).encode()).hexdigest()[:8]
    stem = MAP_DIR if split == 'outbound' else f'{split}-{MAP_DIR}'
    path = W / 'demos' / 'boreas' / 'engine' / f'{stem}-{key}.npz'
    limit_gpu_memory(gpu_gb)
    eng = Engine.load(path, cfg)
    if chunk:
        eng.opt['lookup_chunk'] = int(chunk)
    return eng


def map_landmarks(split: str):
    from ellipse_recog.landmarks.map import LandmarkMap
    return LandmarkMap.load(W / 'maps' / split / MAP_DIR / 'landmarks.npz')


def query_objects(uid: str):
    from ellipse_recog.landmarks.base import Landmarks
    return Landmarks.load(OBJ_CACHE / uid[:2] / f'{uid}.npz')


def lookup(eng, x: np.ndarray, examined=None) -> dict | None:
    """Lookup rows of one query as the engine forms them (cap included), with fits."""
    import torch
    from ellipse_recog.core.fits import tuple_fit
    from ellipse_recog.core.tuples import query_descriptors, query_pool
    from ellipse_recog.gpu.torch_ops import DEV, expand
    cfg, opt = eng.cfg, eng.opt
    if len(x) < max(int(opt['min_landmarks']), 4):
        return None
    pool = query_pool(x, cfg)
    if not len(pool):
        return None
    xq = torch.as_tensor(x, dtype=torch.float64, device=DEV)
    pl = torch.as_tensor(pool, device=DEV)
    h, _, ti, oi = query_descriptors(xq[pl], cfg)
    if not len(h):
        return None
    if eng.coord_scale is not None:
        h = h * torch.as_tensor(eng.coord_scale, device=DEV)
    hf = h.float()
    G = eng.grid
    qrows, mrows, n, n_exam = [], [], 0, 0
    step = int(opt['lookup_chunk'])
    for a in range(0, len(h), step):
        q = hf[a:a + step]
        # HashGrid.query, with the examined entries kept
        base = torch.floor((q - G.r - G.lo) / G.c).long()
        cells = base[:, None, :] + G.offsets[None]
        ok = ((cells >= 0) & (cells < (1 << G.bits))).all(-1)
        key = G._pack(cells.clamp(0, (1 << G.bits) - 1))
        pos = torch.searchsorted(G.ukeys, key).clamp_max(len(G.ukeys) - 1)
        ok &= G.ukeys[pos] == key
        qrow = torch.arange(len(q), device=DEV)[:, None].expand_as(key)[ok]
        entry, rep = expand(G.start[pos[ok]], G.count[pos[ok]])
        qrow = qrow[rep]
        n_exam += len(entry)
        if examined is not None:
            examined(pl[ti[qrow + a]].gather(1, eng.ord[oi[qrow + a]]), eng.tuples[G.rows[entry]])
        keep = ((G.h[entry] - q[qrow]) ** 2).sum(-1) <= G.r * G.r
        qr, mr = qrow[keep] + a, G.rows[entry[keep]]
        del base, cells, key, pos, qrow, entry, rep, keep
        qrows.append(qr)
        mrows.append(mr)
        n += len(qr)
        if n >= opt['max_candidates']:
            break
    n_look = n
    qrow, mrow = torch.cat(qrows), torch.cat(mrows)
    if n > opt['max_candidates']:
        qrow, mrow = qrow[:opt['max_candidates']], mrow[:opt['max_candidates']]
    out = dict(n_look=n_look, n_exam=n_exam, probes=len(h), tuples=len(pool))
    Rs, ts, rmss, qvs, mvs = [], [], [], [], []
    fstep = int(opt['fit_chunk'])
    for a in range(0, len(qrow), fstep):
        qr, mr = qrow[a:a + fstep], mrow[a:a + fstep]
        qv = pl[ti[qr]].gather(1, eng.ord[oi[qr]])
        mv = eng.tuples[mr]
        R, tr, _, rms = tuple_fit(xq[qv], eng.x[mv], eng.similar, eng.gravity_fit or (eng.triple and not eng.std))
        Rs.append(R)
        ts.append(tr)
        rmss.append(rms)
        qvs.append(qv)
        mvs.append(mv)
    out.update(R=torch.cat(Rs), t=torch.cat(ts), rms=torch.cat(rmss), qv=torch.cat(qvs), mv=torch.cat(mvs),
               qtuple=ti[qrow], mrow=mrow)
    out['fit'] = out['rms'] <= cfg.fit_radius
    return out


def at_true_pose(R, t, gt: np.ndarray, dist: float = 2.0, deg: float = 5.0):
    """Candidates whose pose lies within ``dist`` m and ``deg`` heading of the truth (evaluator side)."""
    import math
    import torch
    g = torch.as_tensor(gt, dtype=R.dtype, device=R.device)
    dyaw = torch.remainder(torch.atan2(R[:, 1, 0], R[:, 0, 0]) - math.atan2(gt[1, 0], gt[0, 0]) + math.pi,
                           2 * math.pi) - math.pi
    return ((t - g[:3, 3]).norm(dim=1) <= dist) & (dyaw.abs() <= math.radians(deg))
