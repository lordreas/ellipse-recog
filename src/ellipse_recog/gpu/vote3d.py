"""Upright-free vote bins for the compact quad pipeline (docs/scale_vote3d.md).

``run_vote_v3`` is ``Backend.run_vote_compact`` with exchangeable vote bins and an optional rotation gate of the
members. It is used only by a method that has the table ``vote3d`` (``methods/ours_gpu.py``); every option is off by
default, and with ``bins = 'xyyaw'`` and no gate it gives the answers of ``run_vote_compact`` (same keys, same choice,
same members; unit test ``tests/test_vote3d.py``).

Options (``V3Options``):

- ``bins``: ``'xyyaw'`` today's bins (x, y, yaw = atan2(R10, R00); 3 m, 3 m, 10 deg); ``'quat'`` x, y, [z] and the
  rotation as a unit quaternion on the cube of the 4D space (face = index of the largest |component|, made positive;
  the three other components divided by it; tangent warp ``s = 4 / pi atan(u)``; ``n = round(180 / rot_step_deg)``
  cells per face axis, so the centre cell of a face is ``rot_step_deg`` wide); ``'perm'`` the permutohedral lattice
  (Adams, Baek, Davis 2010) of x, y, [z] and the quaternion (both lifts q and -q).
- ``border`` (``quat``): ``'shift2'`` two grids shifted by half a bin in every field (today's rule), or ``'nbsum'`` one
  grid and, for the ``nb_top`` largest bins, the sum of the votes of the 3^d neighbour bins (key lookup); the group
  members are then the candidates in the neighbourhood.
- ``vote_z``: z bin size in metres (0: z not binned, as today).
- ``rot_gate_deg`` (step A, any bins): after the pooled fit, keep only the members whose rotation lies within this
  geodesic angle of the group's pooled rotation; pool, fit and count again.
- ``rot_frame``: ``'map'`` bins of R; ``'query'`` bins of R F, F the frame of the first query tuple (largest span,
  objects in index order). F turns with the query, so R F, and with it every bin, does not change when the query
  objects are turned: the voting is then exactly invariant to the orientation of the sensor (up to rounding).
- ``rotate_seed`` (evaluation only, read by the method): the rotation test (each query's objects turned by a random
  rotation, uniform in SO(3), the answer turned back). ``rotate_tilt_deg``: the same with one fixed rotation about the
  sensor's y axis (a pitched sensor; at 90 deg the sensor's x axis points along the vertical of a level vehicle, the
  singular orientation of today's yaw bins).
- ``decision6`` (read by the method): the 6-DoF form of the chance table and of the local term of the decision.

The translation binned is t of the pose (map = R x + t): the position of the query frame's origin (the sensor) in the
map frame, as today.

Glue in libraries: allocation, ``torch.sort`` (bin keys, vertex keys, member keys), ``torch.cumsum`` (run starts),
``torch.topk`` (as today), small index gathers of the top lists, ``torch.cat`` and one copy to the host.
"""
from __future__ import annotations

import functools
import math
import warnings
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

from . import kernels as K
from .kernels import _blocks, f64, i32

SRC = K.SRC.with_name('vote3d.cu')
# read at import: a running process compiles the source it started with
_CODE = K.SRC.with_name('item_math.cuh').read_text() + K.SRC.read_text() + SRC.read_text()
PL_SCALE = float(1 << 20)                          # fixed point of the lattice weights
NB_TOP = 1024                                      # top bins whose neighbour sums are read ('nbsum'), default


@dataclass(frozen=True)
class V3Options:
    bins: str = 'xyyaw'
    border: str = 'shift2'
    vote_z: float = 0.0
    rot_step_deg: float = 10.0
    rot_gate_deg: float = 0.0
    rot_frame: str = 'map'
    nb_top: int = 0
    margin_m: float = 1000.0
    rotate_seed: int | None = None
    rotate_tilt_deg: float | None = None
    decision6: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def parse_options(d: dict) -> V3Options:
    known = {f.name for f in fields(V3Options)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f'unknown vote3d parameters {sorted(unknown)}')
    o = V3Options(**d)
    if o.bins not in ('xyyaw', 'quat', 'perm'):
        raise ValueError("vote3d.bins must be 'xyyaw', 'quat' or 'perm'")
    if o.border not in ('shift2', 'nbsum'):
        raise ValueError("vote3d.border must be 'shift2' or 'nbsum'")
    if o.border == 'nbsum' and o.bins != 'quat':
        raise ValueError("vote3d.border = 'nbsum' is for bins = 'quat'")
    if o.rot_frame not in ('map', 'query'):
        raise ValueError("vote3d.rot_frame must be 'map' or 'query'")
    if o.vote_z and o.bins == 'xyyaw':
        raise ValueError('vote3d.vote_z needs bins quat or perm')
    if not 0 < o.rot_step_deg <= 90:
        raise ValueError('vote3d.rot_step_deg must lie in (0, 90]')
    return o


@functools.lru_cache(None)
def _module():
    import cupy as cp
    code = K._table('PERM', K.PERM) + K._table('COMBO', K.COMBO) + _CODE
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=true'))   # the flags of q2_* in kernels.py


@functools.lru_cache(None)
def kernel(name: str):
    return _module().get_function(name)


def launch(name: str, grid: int, block: int, *args, shared: int = 0):
    import cupy as cp
    call = lambda: kernel(name)((max(int(grid), 1),), (int(block),), tuple(K._arg(a) for a in args),  # noqa: E731
                                shared_mem=int(shared))
    stream = torch.cuda.current_stream()
    if stream.cuda_stream == 0 and cp.cuda.get_current_stream().ptr == 0:
        call()
    else:
        with cp.cuda.Stream.from_external(stream):
            call()


# ---- layout of the bin keys ----------------------------------------------------------------------------------------
def rot_cells(rot_step_deg: float) -> int:
    """Cells per face axis of the quaternion cube: the centre cell of a face is rot_step_deg wide."""
    return max(1, int(round(180.0 / float(rot_step_deg))))


def lattice_dim(opt: V3Options) -> int:
    return 2 + (1 if opt.vote_z > 0 else 0) + 4


def lattice_alpha(d: int) -> float:
    """Scale of the elevation (orthonormal basis of the hyperplane times alpha) so that the lattice has one vertex per
    unit volume of the input space (bin units): the scaled A*_d lattice ((d+1) A*_d, determinant (d+1)^(d - 1/2))."""
    return float((d + 1) ** ((d - 0.5) / d))


@dataclass
class Layout:
    lay: torch.Tensor          # (32,) float64 on the GPU, see vote3d.cu
    bits: dict
    origin: np.ndarray
    wraps: bool


def make_layout(xm: np.ndarray, vote: dict, opt: V3Options, device='cuda') -> Layout:
    """Fields of the bin keys for a map: translation fields over the map box plus ``margin_m`` in x, y and 200 m in z
    (a candidate's t lies within the query range, 100 m, of a map object), rotation fields of the cube. 62 bits (bit 62
    is the grid, bit 63 the sign). Beyond 62 bits the x and y fields are cut and wrap (places one period apart share
    bins; see the doc)."""
    xm = np.asarray(xm, np.float64)
    margin = np.array([opt.margin_m, opt.margin_m, min(opt.margin_m, 200.0)])
    lo, hi = xm.min(0) - margin, xm.max(0) + margin
    cell = float(vote['cell'])
    bx = int(math.ceil((hi[0] - lo[0]) / cell) + 2).bit_length()
    by = int(math.ceil((hi[1] - lo[1]) / cell) + 2).bit_length()
    bz = int(math.ceil((hi[2] - lo[2]) / opt.vote_z) + 2).bit_length() if opt.vote_z > 0 else 0
    n = rot_cells(opt.rot_step_deg)
    rb = int(n).bit_length()                                   # n + 1 values (the shifted grid)
    wraps = False
    while bx + by + bz + 2 + 3 * rb > 62:
        wraps = True
        if bx >= by:
            bx -= 1
        else:
            by -= 1
    if wraps and opt.bins == 'quat':
        warnings.warn(f'vote3d: the bin key fields wrap (x {bx} bits, y {by} bits at {cell} m)')
    ny = int(round(2 * math.pi / math.radians(vote['yaw_step_deg'])))
    lay = np.zeros(32, np.float64)
    lay[0:3] = lo
    lay[3], lay[4] = cell, opt.vote_z
    lay[5:9] = bx, by, bz, rb
    lay[9] = n
    lay[10] = math.radians(opt.rot_step_deg)
    lay[11] = {'xyyaw': 0, 'quat': 1, 'perm': 2}[opt.bins]
    lay[12], lay[13] = 2 * math.pi / ny, ny
    d = lattice_dim(opt)
    lay[14] = lattice_alpha(d)
    lay[15] = 2.0 * math.sin(math.radians(opt.rot_step_deg) / 4.0)   # chord of the quaternions of rot_step
    lay[16:25] = np.eye(3).ravel()
    lay[25] = d
    return Layout(torch.as_tensor(lay, device=device), dict(bx=bx, by=by, bz=bz, rb=rb, n=n, total=bx + by + bz + 2 + 3 * rb),
                  lo, wraps)


def _layout(be, vote: dict, opt: V3Options) -> Layout:
    # one buffer per option set: rot_frame = 'query' writes the frame of each query into it (the map frame keeps I)
    key = (opt.bins, opt.vote_z, opt.rot_step_deg, opt.margin_m, opt.rot_frame, float(vote['cell']),
           float(vote['yaw_step_deg']))
    cache = getattr(be, '_v3_layouts', None)
    if cache is None:
        cache = be._v3_layouts = {}
    if key not in cache:
        cache[key] = make_layout(np.asarray(be.index.xy), vote, opt, device=be.device)
    return cache[key]


# ---- the pipeline --------------------------------------------------------------------------------------------------
def _members(be, sel, cand, pool, x, fr, lay, gkey, ng, nbk, gidx, Rp, cgate, capacity, gid=None):
    n, dev = len(cand), cand.device
    mkey = torch.full((capacity,), 0x7fffffffffffffff, dtype=torch.int64, device=dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('v3_members', _blocks(n, 128), 128, cand, i32(n), pool, x, *be.tup, be.xm, f64(fr), lay, i32(sel), gkey, ng,
           nbk, gidx, Rp, f64(cgate), mkey, cnt, np.uint32(capacity), gid)
    return mkey, cnt


def _solve(be, mkey, ng, G, N, x, vote, radii):
    """Pooled pairs of the member keys, pooled fit with the fixed passes, count and final fit (q2_pool_runs,
    q2_group_solve of the compact pipeline)."""
    skey = torch.sort(mkey).values
    packed, bestq, hk, hv, tbits = K.q2_pool_runs(skey, G, N)
    return K.q2_group_solve(skey, packed, bestq, hk, hv, tbits, ng, G, x, be.xm, be._vote_grid, radii,
                            float(vote['final_radius'] or 0.0))


def run_vote_v3(be, x_np: np.ndarray, vote: dict, opt: V3Options, timed: bool = False, member_cap: int | None = None,
                diag: bool = False) -> dict:
    """Groups of one query with the bins of ``opt`` (keys of ``Backend.run_vote_compact``; with ``rot_gate_deg`` also
    'members_gated'; with ``diag`` the arrays of every candidate in 'diag': R, t, gate, query and map objects, group of
    the first and of the gated member pass, pooled rotations of the first pass)."""
    from . import kernels_scale as KS
    from .backend import _Clock
    if not hasattr(be.lookup, 'candidates'):
        raise ValueError('vote3d needs the compact pipeline (in-place lookup)')
    be._ensure_vote_grid()
    L = _layout(be, vote, opt)
    lay = L.lay
    G = int(vote['groups'])
    assert 0 < G <= 64
    clock = _Clock(timed)
    N = len(x_np)
    res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
    x = be.upload(x_np)
    pool, ntup = be.pool(x)
    clock.mark('pool_s')
    h, good = be.descriptors(x, pool, ntup)
    clock.mark('desc_s')
    cap = vote['max_candidates']
    cap = None if cap is None or int(cap) <= 0 else int(cap)
    cand, n_all, twin = be.lookup.candidates(h, good, cap, nper=24, aux=True)
    del h
    n = len(cand)
    clock.mark('lookup_s')
    scal = torch.stack([torch.clamp(ntup[0].long(), max=len(pool)), good.long().sum()]).double()
    res['candidates'] = int(n_all)
    dev = x.device
    if opt.rot_frame == 'query':
        launch('v3_frame', 1, 32, x, pool, ntup, lay)
    fr = float(be.cfg.fit_radius)
    nfits = torch.zeros(1, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    dummy = torch.zeros(1, dtype=torch.int64, device=dev)
    nbk = gidx = dummy
    gkey = dummy

    def empty():
        s_ = scal.cpu().numpy()
        res.update(tuples=int(s_[0]), probes=int(s_[1]), fits=0, timing=clock.times())
        return res

    if opt.bins == 'xyyaw' or (opt.bins == 'quat' and opt.border == 'shift2'):
        sel = 0
        grids = []
        for g in (0, 1):                                   # waits twice for the number of bins
            keys = torch.empty(n, dtype=torch.int64, device=dev)
            launch('v3_bins', _blocks(n, 128), 128, cand, twin, i32(n), pool, x, *be.tup, be.xm, f64(fr), lay, i32(g),
                   keys, nfits)
            grids.append(KS.key_runs(keys))
            del keys
        clock.mark('fit_vote_s')
        (ub0, v0), (ub1, v1) = grids
        if not len(ub0):
            return empty()
        top0 = torch.topk(v0, min(4 * G, len(v0)))
        top1 = torch.topk(v1, min(4 * G, len(v1)))
        gkey = torch.full((G,), -1, dtype=torch.int64, device=dev)
        gvotes = torch.zeros(G, dtype=torch.int64, device=dev)
        launch('v3_choose2', 1, 32, top0.values.contiguous(), top0.indices.contiguous(), i32(len(top0.values)),
               top1.values.contiguous(), top1.indices.contiguous(), i32(len(top1.values)), ub0, ub1, i32(G), lay,
               gkey, gvotes, ng)
        res['bins'] = len(ub0) + len(ub1)
        del grids, ub0, ub1, v0, v1, top0, top1
        vote_scale = 1.0
    elif opt.bins == 'quat':                               # one grid, neighbour sums of the top bins
        sel = 1
        keys = torch.empty(n, dtype=torch.int64, device=dev)
        launch('v3_bins', _blocks(n, 128), 128, cand, twin, i32(n), pool, x, *be.tup, be.xm, f64(fr), lay, i32(0),
               keys, nfits)
        ub, v = KS.key_runs(keys)
        del keys
        clock.mark('fit_vote_s')
        if not len(ub):
            return empty()
        ntop = min(opt.nb_top or NB_TOP, len(v))
        top = torch.topk(v, ntop)
        tidx = top.indices.contiguous()
        S = 1024 if opt.vote_z > 0 else 256                # rows of 3^6 or 3^5 neighbour keys
        nbk = torch.empty((ntop, S), dtype=torch.int64, device=dev)
        nbn = torch.empty(ntop, dtype=torch.int32, device=dev)
        nbv = torch.empty(ntop, dtype=torch.int64, device=dev)
        launch('v3_nbsum', ntop, 256, tidx, i32(ntop), ub, v, i32(len(ub)), lay, i32(S), nbk, nbn, nbv)
        order = torch.sort(nbv, descending=True, stable=True).indices.contiguous()
        gidx = torch.zeros(G, dtype=torch.int64, device=dev)
        gvotes = torch.zeros(G, dtype=torch.int64, device=dev)
        launch('v3_nbchoose', 1, 32, ub, tidx, nbv, order, i32(ntop), nbk, i32(S), i32(G), gidx, gvotes, ng)
        res['bins'] = len(ub)
        del ub, v, top, nbn, nbv, order
        vote_scale = 1.0
    else:                                                  # permutohedral lattice
        sel = 2
        d = lattice_dim(opt)
        E = 2 * (d + 1)
        keys = torch.empty(n * E, dtype=torch.int64, device=dev)
        wts = torch.empty(n * E, dtype=torch.int64, device=dev)
        launch('pl_splat', _blocks(n, 128), 128, cand, twin, i32(n), pool, x, *be.tup, be.xm, f64(fr), lay, i32(E),
               keys, wts, nfits)
        s, order = torch.sort(keys)
        del keys
        m = len(s)
        flags = torch.empty(m, dtype=torch.int32, device=dev)
        launch('pl_flags', _blocks(m, 256), 256, s, i32(m), flags)
        cum = torch.cumsum(flags, 0)
        u = int(cum[-1].item()) if m else 0                 # one wait for the number of vertices
        clock.mark('fit_vote_s')
        if not u:
            return empty()
        ub = torch.empty(u, dtype=torch.int64, device=dev)
        votes = torch.zeros(u, dtype=torch.int64, device=dev)
        launch('pl_sum', _blocks(m, 256), 256, s, order, wts, flags, cum, i32(m), ub, votes)
        del s, order, wts, flags, cum
        ntop = min(opt.nb_top or 16 * G, u)
        top = torch.topk(votes, ntop)
        tkeys = ub[top.indices]
        tsort, tpos = torch.sort(tkeys)
        vpos = torch.full((ntop, 8), float('nan'), dtype=torch.float64, device=dev)
        launch('pl_locate', _blocks(n, 128), 128, cand, i32(n), pool, x, *be.tup, be.xm, f64(fr), lay, tsort.contiguous(),
               tpos.contiguous(), i32(ntop), vpos)
        gkey = torch.full((G,), -1, dtype=torch.int64, device=dev)
        gvotes = torch.zeros(G, dtype=torch.int64, device=dev)
        launch('pl_choose', 1, 32, top.values.contiguous(), top.indices.contiguous(), i32(ntop), ub, vpos, i32(G), lay,
               gkey, gvotes, ng)
        res['bins'] = u
        del ub, votes, top, tkeys, tsort, tpos, vpos
        vote_scale = 1.0 / PL_SCALE
    clock.mark('vote_s')
    mcap = member_cap or be.member_cap
    gid1 = torch.empty(n, dtype=torch.int32, device=dev) if diag else None
    mkey, cnt = _members(be, sel, cand, pool, x, fr, lay, gkey, ng, nbk, gidx, None, 0.0, 4 * mcap, gid1)
    radii = torch.as_tensor(np.asarray(vote['pool_radii'], dtype=np.float64), device=dev)
    gout, matches = _solve(be, mkey, ng, G, N, x, vote, radii)
    del mkey
    clock.mark('group_s')
    cnt2 = torch.zeros(1, dtype=torch.int32, device=dev)
    gid2 = None
    Rp1 = None
    if opt.rot_gate_deg > 0:                               # step A: members within the gate of the pooled rotation
        Rp1 = gout[:, 3:12].contiguous()
        cgate = 1.0 + 2.0 * math.cos(math.radians(opt.rot_gate_deg))
        gid2 = torch.empty(n, dtype=torch.int32, device=dev) if diag else None
        mkey, cnt2 = _members(be, sel, cand, pool, x, fr, lay, gkey, ng, nbk, gidx, Rp1, cgate, 4 * mcap, gid2)
        gout, matches = _solve(be, mkey, ng, G, N, x, vote, radii)
        del mkey
        clock.mark('gate_s')
    tr = torch.cat([cnt.double(), cnt2.double(), scal, nfits.double(), ng.double(), gvotes.double(), gout.reshape(-1),
                    matches.double().reshape(-1)]).cpu().numpy()
    clock.mark('transfer_s', sync=False)
    if tr[0] > 4 * mcap:                                   # member keys did not fit: once more with room for all
        be.repeats += 1
        out = run_vote_v3(be, x_np, vote, opt, timed, member_cap=int(tr[0]) // 4 + 1, diag=diag)
        out['repeated'] = 1
        return out
    res.update(tuples=int(tr[2]), probes=int(tr[3]), fits=int(tr[4]), members=int(tr[0]) // 4)
    if opt.rot_gate_deg > 0:
        res['members_gated'] = int(tr[1]) // 4
    tr = tr[5:]
    g_n = int(tr[0])
    gv = tr[1:1 + G] * vote_scale
    go = tr[1 + G:1 + G + 27 * G].reshape(G, 27)
    mt = tr[1 + G + 27 * G:].reshape(G, N, 2).astype(np.int64)
    nmatch = go[:, 2].astype(np.int64)
    pose = np.concatenate([np.full(nmatch[g], g) for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
    mq = np.concatenate([mt[g, :nmatch[g], 0] for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
    mm = np.concatenate([mt[g, :nmatch[g], 1] for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
    votes_out = gv[:g_n] if vote_scale != 1.0 else gv[:g_n].astype(np.int64)
    res.update(groups=g_n, votes=votes_out, pairs=go[:g_n, 0].astype(np.int64), count=go[:g_n, 1].astype(np.int64),
               R_pool=go[:g_n, 3:12].reshape(-1, 3, 3), t_pool=go[:g_n, 12:15].copy(),
               R=go[:g_n, 15:24].reshape(-1, 3, 3), t=go[:g_n, 24:27].copy(),
               match_pose=pose, match_q=mq, match_m=mm, timing=clock.times())
    if diag:
        Rt = torch.empty((n, 12), dtype=torch.float64, device=dev)
        ok = torch.empty(n, dtype=torch.int32, device=dev)
        qv = torch.empty((n, 4), dtype=torch.int32, device=dev)
        mv = torch.empty((n, 4), dtype=torch.int32, device=dev)
        launch('v3_diag', _blocks(n, 128), 128, cand, i32(n), pool, x, *be.tup, be.xm, f64(fr), Rt, ok, qv, mv)
        res['diag'] = dict(Rt=Rt.cpu().numpy(), ok=ok.cpu().numpy().astype(bool), qv=qv.cpu().numpy(),
                           mv=mv.cpu().numpy(), gid1=gid1.cpu().numpy(),
                           gid2=gid2.cpu().numpy() if gid2 is not None else None,
                           R_pool1=Rp1.cpu().numpy().reshape(-1, 3, 3)[:g_n] if Rp1 is not None else None,
                           frame=lay[16:25].cpu().numpy().reshape(3, 3).copy())
    return res


# ---- rotation test and 6-DoF decision helpers ------------------------------------------------------------------------
def query_rotation(seed: int, uid: str) -> np.ndarray:
    """The rotation of the rotation test for one query: uniform in SO(3), from the seed and the frame id (the same
    rotation for a query in every run, independent of the order of the queries)."""
    import hashlib
    from scipy.spatial.transform import Rotation
    k = int.from_bytes(hashlib.sha1(str(uid).encode()).digest()[:8], 'little')
    return Rotation.random(random_state=np.random.default_rng([int(seed), k])).as_matrix()


def shift_counts3(R, t, shifts, xq, grid) -> np.ndarray:
    """``kernels_tri.shift_counts`` with shifts in 3D (S, 3): the counts of the query objects ``xq`` at (R, t + shift)."""
    dev = xq.device
    rt = torch.as_tensor(np.r_[np.asarray(R, np.float64).ravel(), np.asarray(t, np.float64)], device=dev)
    sh = torch.as_tensor(np.ascontiguousarray(shifts, np.float64), device=dev)
    nq = len(xq)
    out = torch.zeros(len(sh), dtype=torch.int32, device=dev)
    shared = nq * 4 + 4 + nq * 8 + 16
    if shared > 44 * 1024:
        raise ValueError(f'{nq} query objects exceed the shared memory of v3_shift_counts')
    launch('v3_shift_counts', len(sh), 256, rt, sh, i32(len(sh)), xq, i32(nq), grid.ox, grid.ids, grid.start, grid.count,
           grid.okeys, i32(grid.nkeys), *grid.scalars, out, shared=shared)
    return out.cpu().numpy()


def cube_cell_volumes(n: int, warp: bool = True, order: int = 6) -> np.ndarray:
    """Share of SO(3) (Haar measure) in each cell of one face of the quaternion cube with n cells per axis, (n, n, n),
    by Gauss-Legendre quadrature (the four faces are congruent). The density of the gnomonic chart u (the three other
    components divided by the largest) is (1 + |u|^2)^-2; with the tangent warp u = tan(pi s / 4) it is multiplied by
    prod (pi / 4)(1 + u_k^2). Largest / smallest share: 2.11 with the warp at n = 18, 13.2 without."""
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.linspace(-1.0, 1.0, n + 1)
    a, b = e[:-1], e[1:]
    s = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * x[None, :]          # (n, order) nodes per axis
    wt = (b - a)[:, None] / 2 * w[None, :]
    u, du = (np.tan(np.pi * s / 4), np.pi / 4 * (1 + np.tan(np.pi * s / 4) ** 2)) if warp else (s, np.ones_like(s))
    u2 = u ** 2
    U = u2[:, None, None, :, None, None] + u2[None, :, None, None, :, None] + u2[None, None, :, None, None, :]
    J = du[:, None, None, :, None, None] * du[None, :, None, None, :, None] * du[None, None, :, None, None, :]
    W = wt[:, None, None, :, None, None] * wt[None, :, None, None, :, None] * wt[None, None, :, None, None, :]
    v = (J / (1 + U) ** 2 * W).sum(axis=(3, 4, 5))
    return v / (4 * v.sum())
