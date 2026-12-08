"""Selection of the query triples by a score (option ``extra['query_select']`` of the triple back-end; off by
default; docs/selector.md).

The present rule (``kernels_tri.pool``) keeps the first ``query_cap`` triples of the ranked pool (each landmark with
every 2 of its ``take`` nearest, span limits, largest span first). With the option, the whole ranked pool is formed
(the same triples), every triple gets a score, and the ``query_cap`` triples with the highest scores are kept, in the
order of the score (ties: the present order). Rules:

- ``span``: score = minus the position in the present order (the present rule; same triples, same order);
- ``rare``: fewest map entries read first (the map table's entries in the lookup cells of the triple's probes, with the
  cell cap of the lookup); a triple that reads nothing comes last (it can find nothing);
- ``model``: a small linear model or MLP over geometric per-triple features (``features``), weights in an npz file;
  optional ``cost`` beta: score - beta * log(1 + map entries read) (fewer reads for the same score).

The features are geometric and do not depend on the sensor or the data set: side lengths, shape, height differences,
heights against the median landmark height of the scan, landmark types, range and bearing from the sensor, local
landmark density, how often each landmark is used in the pool, number of orderings, the position in the present
order, three numbers of the scan as context, and (optional) the map entries read, relative to the median of the scan's
pool (so the scale of the map drops out). No ground truth; the model file holds only weights.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import torch

GEOM = ('s1', 's2', 's3', 'shape', 'dz_range', 'dz_mid', 'zrel_mean', 'zrel_min', 'c0', 'c1', 'c2', 'c3', 'r_min',
        'r_mean', 'r_max', 'cos_b', 'sin_b', 'dens3_mean', 'dens3_min', 'dens10_mean', 'deg_min', 'deg_mean', 'deg_max',
        'probes', 'rank_frac', 'rank_log', 'ctx_n', 'ctx_corners', 'ctx_T')
READS = ('lreads_rel', 'lreads_probe_rel')
ALL = GEOM + READS


def full_pool(x: torch.Tensor, cfg, take: int):
    """The whole ranked pool of ``kernels_tri.pool`` (the present order). Returns (P (T, 3) int32, T)."""
    from . import kernels_tri as KT
    n = len(x)
    cap = max(28 * n, 1)
    P, nv = KT.pool(x, cfg, cap, take)
    T = min(int(nv.item()), cap)
    return P[:T], T


def reads_of(grid, h, good, T: int, ccap: int = 0, radius=None, cskip: int = 0) -> torch.Tensor:
    """Map entries the lookup reads per triple (T,) int64 (``InplaceGrid.occupancy`` summed over the 6 orderings)."""
    if T == 0:
        return torch.zeros(0, dtype=torch.int64, device=h.device)
    occ = grid.occupancy(h, good, int(ccap or 0), radius, int(cskip or 0))
    return occ.sum(1, dtype=torch.int64).view(T, 6).sum(1)


def features(x: torch.Tensor, tag: torch.Tensor | None, P: torch.Tensor, good: torch.Tensor,
             reads: torch.Tensor | None = None) -> torch.Tensor:
    """Per-triple features (T, len(GEOM) [+ len(READS)]) float32 of the pool ``P`` (T, 3) (present order).
    x (N, 3) float64 query landmarks (sensor frame, z up); tag (N,) landmark types (0 object, > 0 corner) or None;
    good (6 T,) uint8 good orderings of ``kernels_tri.descriptors``; reads (T,) map entries read, or None."""
    T, N = len(P), len(x)
    dev = x.device
    P = P.long()
    xy, z = x[:, :2], x[:, 2]
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    S = torch.stack([(xy[a] - xy[b]).norm(dim=1), (xy[a] - xy[c]).norm(dim=1), (xy[b] - xy[c]).norm(dim=1)], 1)
    S = S.sort(1, descending=True).values
    u, v = xy[b] - xy[a], xy[c] - xy[a]
    area2 = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).abs()
    shape = area2 / S[:, 0].clamp_min(1e-6) ** 2
    zt = z[P]
    zs = zt.sort(1).values
    dzr = zs[:, 2] - zs[:, 0]
    dzm = torch.maximum(zs[:, 2] - zs[:, 1], zs[:, 1] - zs[:, 0])
    zrel = zt - z.median()
    if tag is None:
        nc = torch.zeros(T, dtype=torch.int64, device=dev)
        cshare = torch.zeros((), dtype=torch.float64, device=dev)
    else:
        tg = tag.to(dev).long() > 0
        nc = tg[P].sum(1)
        cshare = tg.double().mean()
    oh = torch.nn.functional.one_hot(nc, 4).double()
    r = xy.norm(dim=1)[P]
    cen = xy[P].mean(1)
    cn = cen.norm(dim=1).clamp_min(1e-6)
    D = torch.cdist(xy.float(), xy.float())
    d3 = torch.log1p(((D < 3.0).sum(1) - 1).double())
    d10 = torch.log1p(((D < 10.0).sum(1) - 1).double())
    del D
    deg = torch.log1p(torch.bincount(P.reshape(-1), minlength=N).double())
    dg = deg[P]
    probes = good.view(T, 6).double().sum(1)
    rank = torch.arange(T, device=dev, dtype=torch.float64)
    one = torch.ones(T, dtype=torch.float64, device=dev)
    cols = [S[:, 0], S[:, 1], S[:, 2], shape, dzr, dzm, zrel.mean(1), zrel.min(1).values, oh[:, 0], oh[:, 1], oh[:, 2],
            oh[:, 3], r.min(1).values, r.mean(1), r.max(1).values, cen[:, 0] / cn, cen[:, 1] / cn, d3[P].mean(1),
            d3[P].min(1).values, d10[P].mean(1), dg.min(1).values, dg.mean(1), dg.max(1).values, probes,
            rank / max(T, 1), torch.log1p(rank), one * float(np.log(max(N, 1))), one * cshare,
            one * float(np.log(max(T, 1)))]
    if reads is not None:
        lr = torch.log1p(reads.double())
        lp = torch.log1p(reads.double() / probes.clamp_min(1.0))
        cols += [lr - lr.median(), lp - lp.median()]
    return torch.stack(cols, 1).float()


@functools.lru_cache(maxsize=8)
def load_model(path: str, device: str = 'cuda') -> dict:
    """Weights of a model file (npz): ``kind`` 'linear' or 'mlp', ``feats`` (names), ``mean``, ``std``, and ``w``,
    ``b`` (linear) or ``W0``, ``b0``, ``W1``, ``b1``, ... (MLP, ReLU between the layers)."""
    z = np.load(path, allow_pickle=False)
    feats = json.loads(str(z['feats']))
    idx = torch.as_tensor([ALL.index(f) for f in feats], device=device)
    m = dict(kind=str(z['kind']), feats=feats, idx=idx, reads=any(f in READS for f in feats),
             mean=torch.as_tensor(z['mean'], dtype=torch.float32, device=device),
             std=torch.as_tensor(z['std'], dtype=torch.float32, device=device))
    layers = []
    k = 0
    while f'W{k}' in z.files:
        layers.append((torch.as_tensor(z[f'W{k}'], dtype=torch.float32, device=device),
                       torch.as_tensor(z[f'b{k}'], dtype=torch.float32, device=device)))
        k += 1
    if 'w' in z.files:
        layers = [(torch.as_tensor(z['w'], dtype=torch.float32, device=device).reshape(-1, 1),
                   torch.as_tensor(np.atleast_1d(z['b']), dtype=torch.float32, device=device))]
    m['layers'] = layers
    return m


def model_score(m: dict, F: torch.Tensor) -> torch.Tensor:
    """Scores (T,) of features F (T, len(ALL) or len(GEOM)) under the model ``m`` (``load_model``)."""
    h = (F[:, m['idx']] - m['mean']) / m['std']
    for k, (W, b) in enumerate(m['layers']):
        h = h @ W + b
        if k + 1 < len(m['layers']):
            h = torch.relu(h)
    return h.reshape(-1)


def select(backend, x: torch.Tensor, spec: dict):
    """Query triples of the option ``query_select`` for the back-end ``backend`` (``TripleBackend``): (pool (cap, 3)
    int32, number of triples (1,) int32), as ``kernels_tri.pool`` returns them."""
    from . import kernels_tri as KT
    cfg, cap = backend.cfg, int(backend.cap)
    rule = spec.get('rule', 'span')
    dev = x.device
    out = torch.zeros((cap, 3), dtype=torch.int32, device=dev)
    if len(x) < 3:
        return out, torch.zeros(1, dtype=torch.int32, device=dev)
    P, T = full_pool(x, cfg, int(cfg.take))
    if T <= cap or rule == 'span':                    # every triple fits, or the present rule: the present order
        k = min(T, cap)
        out[:k] = P[:k]
        return out, torch.tensor([k], dtype=torch.int32, device=dev)
    ntup = torch.tensor([T], dtype=torch.int32, device=dev)
    h, good = KT.descriptors(x, P, ntup, float(cfg.order_slack))
    m = load_model(str(spec['model']), str(dev)) if rule == 'model' else None
    reads = None
    beta = float(spec.get('cost', 0.0) or 0.0)      # cost term: score - beta * log(1 + map entries read)
    if rule == 'rare' or (m is not None and m['reads']) or beta:
        opt = backend.opt
        reads = reads_of(backend.grid, h, good, T, int(opt['cell_cap'] or 0), opt['test_radius'],
                         int(opt['cell_skip'] or 0))
    if rule == 'rare':
        score = torch.where(reads > 0, -torch.log1p(reads.double()), torch.full_like(reads, -1e30, dtype=torch.float64))
    elif rule == 'model':
        F = features(x, backend.lm_tag, P, good, reads)
        score = model_score(m, F).double()
        if beta:
            score = score - beta * torch.log1p(reads.double())
    else:
        raise ValueError(f'unknown query_select rule {rule!r}')
    idx = torch.sort(-score, stable=True).indices[:cap]
    out[:cap] = P[idx]
    return out, torch.tensor([cap], dtype=torch.int32, device=dev)
