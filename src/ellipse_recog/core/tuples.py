"""Tuples and descriptors of the engine (both tuple variants, one code path).

- ``dim = 3``: the ``frame`` descriptor of ``tuplehash`` (6 numbers; 5 when normalised by |AB|);
- ``dim = 2``: the ``astrometry`` quad of ``tuplehash`` (metric variant: |AB| and the 4 quad coordinates;
  normalised: the 4 quad coordinates).

Map tuples: every landmark with every 3 of its ``take`` nearest landmarks inside one view (the map-side rule
of ``tuplehash.index.tuple_pool`` when ``take = 5``, ``methods/ours.wide_pool`` otherwise), the union over
all views, canonical order and descriptor from ``Descriptor.canonical``. This is the loop of
``methods/ours.keyframe_index`` over a list of index arrays instead of observation records, without the
record cap and without the processor k-d trees.

Query tuples: the map rule on the query (``methods/ours._map_rule_pool``), largest span first, capped at
``query_cap``. Query descriptors: all valid orderings of every tuple on the GPU (``gpu/torch_ops.variants``
in 3D, :func:`quad_variants` in 2D, both the rule of ``Descriptor.variants``).
"""
from __future__ import annotations

import numpy as np

from ..tuplehash.descriptors import Descriptor
from ..tuplehash.index import SpatialConfig, tuple_pool

BIG = 1e12


def similarity(cfg) -> bool:
    """Scale is estimated (similarity fits) when the descriptor is normalised, the scale has a covariance
    term or the scale is a vote dimension."""
    return cfg.scale != 'none' or bool(cfg.vote_scale)


def triple(cfg) -> bool:
    """Triples with a known vertical (``extra['tuple'] = 'triple_gravity'``, :mod:`core.triples`)."""
    return cfg.extra.get('tuple', 'quad') in ('triple_gravity', 'triple_std')


def triple_std(cfg) -> bool:
    """Ablation: triples with the descriptor of STD (three sorted side lengths, no vertical, 6-DoF fits)."""
    return cfg.extra.get('tuple', 'quad') == 'triple_std'


def descriptor(cfg) -> Descriptor:
    """The ``tuplehash`` descriptor of quads. For triples only ``points`` (3) is used, by the tuple rules."""
    if triple(cfg):
        return Descriptor('frame', 3, 3)
    kind = 'frame' if cfg.dim == 3 else 'astrometry'
    return Descriptor(kind, cfg.dim, 4, scale_invariant=cfg.scale == 'normalised')


def width(cfg) -> int:
    """Number of descriptor values."""
    from .triples import WIDTH, WIDTH_STD
    return (WIDTH_STD if triple_std(cfg) else WIDTH) if triple(cfg) else descriptor(cfg).width


def spatial_config(cfg) -> SpatialConfig:
    """The ``tuplehash`` configuration for the tuple rules (only spans, neighbourhood and noise are read)."""
    return SpatialConfig(noise=cfg.order_slack / 6.0, hash_radius=cfg.hash_radius, fit_radius=cfg.fit_radius,
                         verification_radius=cfg.count_radius,
                         neighborhood_radius=cfg.neighborhood_radius if cfg.neighborhood_radius else BIG,
                         min_span=cfg.min_span if cfg.min_span else 1e-9,
                         max_span=cfg.max_span if cfg.max_span else BIG, max_samples=max(int(cfg.query_cap), 1))


def _take(cfg) -> int | None:
    if triple(cfg):                                     # every 2 of the take nearest (wide_pool)
        return int(cfg.take)
    return None if cfg.take == 5 else int(cfg.take)     # None: the ported rule of tuple_pool (4 points + 1)


def _pool(x, desc, scfg, take):
    from ..methods.ours import wide_pool
    if take is None:
        return tuple_pool(x, np.zeros((len(x), 1)), desc, scfg, 'geometry')
    return wide_pool(x, desc, scfg, take)


def map_tuples(x: np.ndarray, views: list[np.ndarray] | None, cfg, chunk: int = 4096):
    """Tuples (T, 4) in canonical order and descriptors (T, w) of the map; tuples are formed inside each
    view (``views is None``: one view with all landmarks)."""
    desc, scfg, take = descriptor(cfg), spatial_config(cfg), _take(cfg)
    x = np.asarray(x, np.float64)
    views = [np.arange(len(x))] if views is None else views
    pools = []
    for ids in views:
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) < desc.points:
            continue
        local = _pool(x[ids], desc, scfg, take)
        if len(local):
            pools.append(ids[local])
    if not pools:
        return np.empty((0, desc.points), np.int64), np.empty((0, width(cfg)))
    pool = np.unique(np.sort(np.concatenate(pools), axis=1), axis=0)
    if triple(cfg):
        from .triples import canonical, canonical_std
        if triple_std(cfg):
            canonical = canonical_std
    else:
        canonical = desc.canonical
    hs, ts = [], []
    for s in range(0, len(pool), chunk):
        tt = pool[s:s + chunk]
        h, order, valid = canonical(x[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
    return np.concatenate(ts), np.concatenate(hs)


def query_pool(x: np.ndarray, cfg) -> np.ndarray:
    """Query tuples by the map rule, largest span first, at most ``query_cap``."""
    from ..methods.ours import _map_rule_pool
    return _map_rule_pool(int(cfg.query_cap), _take(cfg))(np.asarray(x, np.float64), None, descriptor(cfg),
                                                          spatial_config(cfg), 'geometry')


# ---- query descriptors on the GPU ------------------------------------------------------------------------
def quad_variants(P, noise: float):
    """P (T, 4, 2). All orderings of ``quad_query_variants`` (every near-longest pair as AB, both directions,
    both orders of C and D), as indices into ``torch_ops.ORD``; returns the 4 quad coordinates (V, 4), tuple
    and ordering index. Same rule and numbers as ``Descriptor('astrometry').variants``."""
    import torch
    from ..gpu.torch_ops import ORD
    pp = P[:, ORD]                                                     # (T, 24, 4, 2)
    dist = (pp[..., :, None, :] - pp[..., None, :, :]).norm(dim=-1)
    ab = dist[..., 0, 1]
    good = ab >= torch.clamp(dist.amax((-1, -2)) - 6 * noise, min=1e-6)
    a = pp[..., 0, :]
    diag = pp[..., 1, :] - a
    l2 = (diag ** 2).sum(-1).clamp_min(1e-30)
    perp = torch.stack([-diag[..., 1], diag[..., 0]], -1)
    rel = pp[..., 2:, :] - a[..., None, :]                             # (T, 24, 2, 2)
    along = (rel * diag[..., None, :]).sum(-1) / l2[..., None]
    across = (rel * perp[..., None, :]).sum(-1) / l2[..., None]
    h = torch.stack([along + across, along - across], -1).reshape(*along.shape[:-1], 4)
    good &= torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], ab[ti, oi], ti, oi


def query_descriptors(P, cfg):
    """Descriptors of all valid orderings of the query tuples P (T, 4, d) float64 on the GPU.

    Returns h (V, w), the |AB| length of every variant (V,), tuple index (V,) and ordering index (V,) into
    ``torch_ops.ORD``; ``w`` and the layout equal ``descriptor(cfg).width`` and ``Descriptor.canonical``."""
    import torch
    noise = cfg.order_slack / 6.0
    if triple(cfg):
        from .triples import variants as triple_variants, variants_std
        return (variants_std if triple_std(cfg) else triple_variants)(P, cfg.order_slack)
    if cfg.dim == 3:
        from ..gpu.torch_ops import variants
        h, ti, oi = variants(P, noise)
        length = h[:, 0]
        if cfg.scale == 'normalised':
            h = h[:, 1:] / length.clamp_min(1e-30)[:, None]
        return h, length, ti, oi
    h, length, ti, oi = quad_variants(P, noise)
    if cfg.scale != 'normalised':
        h = torch.cat([length[:, None], h], 1)
    return h, length, ti, oi


def coordinate_scale(cfg, width: int):
    """Optional factor per descriptor dimension (``extra['quad_unit']``, 2D metric only): the 4 quad
    coordinates are multiplied by this length so that one metric radius applies to all 5 numbers. None =
    the descriptor of ``tuplehash`` unchanged."""
    unit = cfg.extra.get('quad_unit')
    if unit is None or cfg.dim != 2 or cfg.scale == 'normalised':
        return None
    return np.array([1.0] + [float(unit)] * (width - 1))


def normalise(h, dim: int):
    """Scale-free part of a metric descriptor (``scale = 'term'`` looks up with it): 3D frame ``h[1:] / L``,
    2D quad the 4 coordinates. Same numbers as ``descriptor(normalised)``. Works on numpy and torch."""
    return h[:, 1:] / h[:, :1] if dim == 3 else h[:, 1:]
