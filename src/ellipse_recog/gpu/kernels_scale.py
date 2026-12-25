"""Wrappers of the kernels of the scale work (``cuda/scale.cu``; items S1 and S2 of ``docs/scale_plan.md``)."""
from __future__ import annotations

import functools

import numpy as np
import torch

from . import kernels as K
from .kernels import _blocks, f64, i32
from .kernels_tri import PERM3

SRC = K.SRC.with_name('scale.cu')
# read at import: a running process compiles the source it started with; item_math.cuh: the per-item maths shared
# with the CPU engine
_CODE = SRC.with_name('item_math.cuh').read_text() + SRC.with_name('tup.cuh').read_text() + SRC.read_text()


@functools.lru_cache(None)
def _module():
    import cupy as cp
    code = K._table('PERM3', PERM3) + _CODE
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'))


@functools.lru_cache(None)
def kernel(name: str):
    return _module().get_function(name)


def launch(name: str, grid: int, block: int, *args, shared: int = 0):
    K.run_on_torch_stream(lambda: kernel(name)((max(int(grid), 1),), (int(block),), tuple(K._arg(a) for a in args),
                                               shared_mem=int(shared)))


def tri_fit_c(cand, pool_, xq, tup, xm, fit_radius: float):
    """4-DoF fit of every candidate key (slot << 32 | layout row). ``tup``: the map triples as the kernels read
    them (``InplaceGrid.tup``). Returns (tq (n, 4), ok (n,) int32)."""
    n, dev = len(cand), xq.device
    tq = torch.empty((n, 4), dtype=torch.float64, device=dev)
    ok = torch.empty(n, dtype=torch.int32, device=dev)
    launch('tri_fit_c', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, f64(fit_radius), tq, ok)
    return tq, ok


def dir_filter(cand, pool_, xq, tup, xm, qdir, mdir, period: float, tol: float):
    """Option of 2026-11-23 (off by default): the candidate keys whose three direction pairs agree under the heading
    of the triple fit (``s2_dir``), in their order; twin bits of failing orderings cleared. qdir (Nq,), mdir (M,)
    float32 radians modulo ``period``, NaN = no direction."""
    n = len(cand)
    if not n:
        return cand
    keep = torch.empty(n, dtype=torch.uint8, device=cand.device)
    launch('s2_dir', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, qdir, mdir, f64(period), f64(tol), keep)
    return cand[keep.bool()]


# ---- item S2: compact candidates, sparse vote table --------------------------------------------------------------
def scal(ntup, cap: int, good):
    """[number of query triples (at most cap), number of good probes] (2,) int64 on the GPU."""
    out = torch.empty(2, dtype=torch.int64, device=good.device)
    launch('s2_scal', 1, 256, ntup, i32(cap), good, i32(len(good)), out)
    return out


def grid_votes(cand, ok, nfits, g: int, clear: bool, pool_, xq, tup, xm, fit_radius: float, inv_cell: float,
               inv_ang: float, nang: int):
    """Unique bins of grid ``g`` in sorted order and their distinct-pair votes (the tensors ``bin_votes`` gives
    for that grid). Sort and prefix sum in torch (library glue); one wait for the number of bins.
    Returns (ub (u,) int64, votes (u,) int64)."""
    n, dev = len(cand), cand.device
    keys = torch.empty(n, dtype=torch.int64, device=dev)
    launch('s2_bins', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, f64(fit_radius), f64(inv_cell),
           f64(inv_ang), i32(nang), i32(g), i32(int(clear)), keys, ok, nfits)
    return key_votes(keys)


def grid_votes2(cand, ok, nfits, pool_, xq, tup, xm, fit_radius: float, inv_cell: float, inv_ang: float, nang: int,
                raw=None):
    """``grid_votes`` of both grids (g = 0, then g = 1 with the twin masks cleared) from one fit per candidate
    (``s2_bins2``; option fit_once, docs/runtime_cuda.md section 10): the same two results. ``raw`` (int64, 2 n):
    filled with the two bin keys of every candidate that passes the gate, before the twin test (for ``members``)."""
    n, dev = len(cand), cand.device
    k0 = torch.empty(n, dtype=torch.int64, device=dev)
    k1 = torch.empty(n, dtype=torch.int64, device=dev)
    launch('s2_bins2', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, f64(fit_radius), f64(inv_cell),
           f64(inv_ang), i32(nang), k0, k1, ok, nfits, raw if raw is not None else np.uint64(0))
    return [key_votes(k0), key_votes(k1)]


def key_votes(keys):
    """The second half of ``grid_votes``: unique bins of the keys in sorted order and their distinct-pair votes (one
    wait for the number of bins)."""
    n, dev = len(keys), keys.device
    s = torch.sort(keys).values
    del keys
    flags = torch.empty(n, dtype=torch.int32, device=dev)
    info = torch.zeros(2, dtype=torch.int64, device=dev)
    launch('s2_runs', _blocks(n, 256), 256, s, i32(n), flags, info)
    cum = torch.cumsum(flags, 0)
    launch('s2_info', 1, 32, cum, i32(n), info)
    nvalid, u = (int(v) for v in info.cpu().numpy())
    ub = torch.empty(u, dtype=torch.int64, device=dev)
    first = torch.empty(u, dtype=torch.int64, device=dev)
    launch('s2_scatter', _blocks(n, 256), 256, s, i32(n), flags, cum, ub, first)
    del s, flags, cum
    votes = torch.empty(u, dtype=torch.int64, device=dev)
    launch('s2_votes', _blocks(u, 256), 256, first, np.int64(u), np.int64(nvalid), votes)
    return ub, votes


def choose(top0, top1, ub0, ub1, groups: int, cell: float, ang: float):
    assert groups <= 64 and len(top0.values) <= 256 and len(top1.values) <= 256     # S2_CHOOSE_MAX of s2_choose
    dev = ub0.device
    gkey = torch.full((groups,), -1, dtype=torch.int64, device=dev)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('s2_choose', 1, 32, top0.values.contiguous(), top0.indices.contiguous(), i32(len(top0.values)),
           top1.values.contiguous(), top1.indices.contiguous(), i32(len(top1.values)), ub0, ub1, i32(groups), f64(cell),
           f64(ang), gkey, gvotes, ng)
    return gkey, gvotes, ng


def members(cand, ok, pool_, xq, tup, xm, inv_cell: float, inv_ang: float, nang: int, gkey, ng, capacity: int,
            raw=None):
    """Pooled pairs of the members of the chosen bins (``kernels_tri.members`` with the group found from the
    recomputed bin keys). Returns (hash table, number of inserts wanted (1,))."""
    from .kernels_tri import HashTable
    n, dev = len(cand), cand.device
    t = HashTable(3 * capacity, dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    if raw is not None:                     # the keys of the one fit of grid_votes2 (docs/runtime_engine.md, E4)
        launch('s2_members_r', _blocks(n, 128), 128, cand, ok, i32(n), pool_, *tup, raw, gkey, ng, t.keys, t.count,
               i32(t.bits), cnt, np.uint32(3 * capacity))
        return t, cnt
    launch('s2_members', _blocks(n, 128), 128, cand, ok, i32(n), pool_, xq, *tup, xm, f64(inv_cell), f64(inv_ang),
           i32(nang), gkey, ng, t.keys, t.count, i32(t.bits), cnt, np.uint32(3 * capacity))
    return t, cnt


def regroup(cand, ok, pool_, xq, tup, xm, gpose, ng, radius: float, n_map_tuples: int, groups: int, capacity: int,
            f32_bound: tuple | None = None):
    """``kernels_tri.regroup`` with the map triples read through ``tup``. ``f32_bound`` = (largest |coordinate| of the
    query, of the map) turns on the float32 test first (``s2_regroup_pf``; the same outputs)."""
    from .kernels_tri import HashTable
    n, dev = len(cand), cand.device
    t = HashTable(3 * capacity, dev)
    d = HashTable(capacity, dev, counts=False)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    args = (cand, ok, i32(n), pool_, xq, *tup, xm, gpose, ng, f64(radius), np.int64(n_map_tuples), t.keys, t.count,
            i32(t.bits), d.keys, i32(d.bits), gvotes, cnt, np.uint32(capacity))
    if f32_bound is None:
        launch('s2_regroup', _blocks(n, 128), 128, *args)
    else:
        launch('s2_regroup_pf', _blocks(n, 128), 128, *args, np.float32(regroup_reach2(radius, *f32_bound)))
    return t, gvotes, cnt


def regroup_reach2(radius: float, mq: float, mm: float) -> float:
    """Squared float32 reach of ``s2_regroup_pf``: a point farther than this in float32 is beyond ``radius`` in
    float64. Per component the float32 value of R p + t - q differs from the float64 one by at most about 10 units in
    the last place of the sum of the magnitudes (|R| <= 1 per entry, |p| <= mq, |q| <= mm, |t| <= mm + sqrt(3) mq for
    the pose of a fit); delta takes 3 times that, the reach adds 2 delta and a relative margin."""
    delta = 3.0 * 10.0 * 2.0 ** -24 * (5.0 * mq + 2.0 * mm) + 1e-6
    reach = (radius + 2.0 * delta) * (1.0 + 1e-5)
    return reach * reach * (1.0 + 1e-5)


def key_runs(keys):
    """Unique values of int64 keys in sorted order (the sentinel excluded) and their run lengths: the second half of
    ``grid_votes`` for keys computed elsewhere (the compact quads, ``Backend.run_vote_compact``). Sort and prefix sum
    in torch; one wait for the number of bins. Returns (ub (u,) int64, votes (u,) int64)."""
    n, dev = len(keys), keys.device
    s = torch.sort(keys).values
    flags = torch.empty(n, dtype=torch.int32, device=dev)
    info = torch.zeros(2, dtype=torch.int64, device=dev)
    launch('s2_runs', _blocks(n, 256), 256, s, i32(n), flags, info)
    cum = torch.cumsum(flags, 0)
    launch('s2_info', 1, 32, cum, i32(n), info)
    nvalid, u = (int(v) for v in info.cpu().numpy())
    ub = torch.empty(u, dtype=torch.int64, device=dev)
    first = torch.empty(u, dtype=torch.int64, device=dev)
    launch('s2_scatter', _blocks(n, 256), 256, s, i32(n), flags, cum, ub, first)
    del s, flags, cum
    votes = torch.empty(u, dtype=torch.int64, device=dev)
    launch('s2_votes', _blocks(u, 256), 256, first, np.int64(u), np.int64(nvalid), votes)
    return ub, votes
