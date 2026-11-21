"""CPU engine of the query path of the combined variants (docs/scale_cpu.md): map arrays built with numpy, the query
in C++ (``cpp/engine.cpp``, loaded with ctypes). No torch, no CuPy, no GPU.

The map side repeats the structures the GPU methods build at map load:

- ``reference_grid``: the lookup grid of ``torch_ops.HashGrid`` (cells of 2 x radius over the float32 descriptors, the
  float32 cell arithmetic of torch: a division by a Python number is a multiplication by its float32 reciprocal; stable
  order of the cell keys) and the map tuples in its layout order (``lookup_inplace.InplaceGrid`` with ``sub=0``);
- ``object_grid``: the count grid of ``core.lookup.object_grid`` (dense ``torch_ops.ObjectGrid`` or
  ``SparseObjectGrid``), as ``kernels.ObjectGridT`` passes it to the kernels;
- optionally (``store``) the float32 descriptors in layout order, (D, M) (step A.5 b: more memory, no recomputation).

``CpuEngine.run(x)`` returns the dictionary of ``TripleBackend.run_compact`` (triples) or ``Backend.run_vote_compact``
(quads); ``shift_counts`` is the count of the local term (``kernels_tri.shift_counts``).
"""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

from .build import library

i64p = C.c_void_p


class CMap(C.Structure):
    _fields_ = [('xm', C.c_void_p), ('nm', C.c_int64), ('mtup', C.c_void_p), ('ntup', C.c_int64),
                ('width', C.c_int), ('D', C.c_int), ('store', C.c_void_p), ('ukeys', C.c_void_p),
                ('cstart', C.c_void_p), ('ncells', C.c_int), ('top_step', C.c_int), ('bits', C.c_int),
                ('pad0', C.c_int), ('lo', C.c_void_p), ('r', C.c_float), ('cinv', C.c_float), ('r2', C.c_float),
                ('pad1', C.c_float), ('cell', C.c_double), ('half', C.c_double), ('reach2', C.c_double),
                ('ox', C.c_void_p), ('oid', C.c_void_p), ('ostart', C.c_void_p), ('ocount', C.c_void_p),
                ('okeys', C.c_void_p), ('nkeys', C.c_int), ('onx', C.c_int), ('ony', C.c_int), ('pad2', C.c_int),
                ('olox', C.c_float), ('oloy', C.c_float), ('oc_inv', C.c_float), ('orad', C.c_float),
                ('orad2', C.c_float), ('oinv_r2', C.c_float), ('ocx', C.c_double), ('ocy', C.c_double),
                ('ocz', C.c_double), ('pk', C.c_void_p), ('n2o', C.c_void_p), ('exrow', C.c_void_p),
                ('ext', C.c_void_p), ('nexc', C.c_int64), ('olocal', C.c_int), ('pad3', C.c_int),
                ('llox', C.c_double), ('lloy', C.c_double), ('lc', C.c_double), ('lr', C.c_double)]


class CParams(C.Structure):
    _fields_ = [('kind', C.c_int), ('query_cap', C.c_int), ('take', C.c_int), ('nang', C.c_int), ('groups', C.c_int),
                ('nradii', C.c_int), ('min_landmarks', C.c_int), ('lookup_mode', C.c_int), ('use_store', C.c_int),
                ('simd', C.c_int), ('chunk', C.c_int), ('prefetch', C.c_int), ('par_min', C.c_int), ('pad1', C.c_int),
                ('max_candidates', C.c_int64),
                ('rnb', C.c_double), ('min_span', C.c_double), ('max_span', C.c_double), ('slack', C.c_double),
                ('fit_radius', C.c_double), ('cell', C.c_double), ('inv_cell', C.c_double), ('ang_step', C.c_double),
                ('inv_ang', C.c_double), ('regroup', C.c_double), ('final_radius', C.c_double),
                ('radii', C.c_double * 8), ('v3', C.c_int), ('v3_query', C.c_int), ('v3_ntop', C.c_int),
                ('v3_pad', C.c_int), ('lay', C.c_double * 32)]


class COut(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ('tuples', 'probes', 'candidates', 'kept', 'fits', 'groups', 'members', 'bins',
                                         'tested')] + \
               [(k, C.c_double) for k in ('t_pool', 't_lookup', 't_fit', 't_vote', 't_members', 't_pooled', 't_regroup',
                                          't_group', 't_total', 'work_bytes')] + \
               [('gvotes', C.c_int64 * 64), ('gout', C.c_double * (64 * 27))] + \
               [(k, C.c_double) for k in ('t_vgroup', 't_vtop', 't_vnb')]


# t_vgroup, t_vtop, t_vnb (vote3d): parts of t_vote (votes per bin, the largest bins, neighbour sums and the choice)
STAGES = ('t_pool', 't_lookup', 't_fit', 't_vote', 't_members', 't_pooled', 't_regroup', 't_group', 't_vgroup', 't_vtop',
          't_vnb')

_LIBS: dict = {}


def load(arch: str = 'native', simd: str = 'none') -> C.CDLL:
    key = (arch, simd)
    if key not in _LIBS:
        lib = C.CDLL(str(library(arch, simd)))
        lib.cpu_ctx_new.restype = C.c_void_p
        lib.cpu_ctx_free.argtypes = [C.c_void_p]
        lib.cpu_set_threads.argtypes = [C.c_int]
        lib.cpu_run.argtypes = [C.POINTER(CMap), C.POINTER(CParams), C.c_void_p, C.c_int, C.POINTER(COut), C.c_void_p,
                                C.c_void_p]
        lib.cpu_run.restype = C.c_int
        lib.cpu_shift_counts.argtypes = [C.POINTER(CMap), C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int,
                                         C.c_void_p]
        lib.cpu_debug_tuples.argtypes = [C.POINTER(CParams), C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.cpu_debug_tuples.restype = C.c_int
        lib.cpu_debug_lookup.argtypes = [C.POINTER(CMap), C.POINTER(CParams), C.c_void_p, C.c_int, C.c_void_p,
                                         C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.cpu_debug_lookup.restype = C.c_int64
        lib.cpu_debug_tri_fit.argtypes = [C.POINTER(CMap), C.POINTER(CParams), C.c_void_p, C.c_int, C.c_void_p,
                                          C.c_int64, C.c_void_p, C.c_void_p]
        lib.cpu_debug_quad_fit.argtypes = lib.cpu_debug_tri_fit.argtypes
        lib.cpu_topk32.argtypes = [C.c_void_p, C.c_int64, C.c_int, C.c_void_p, C.c_void_p]
        lib.cpu_topk32.restype = C.c_int
        lib.cpu_topk_v3.argtypes = [C.c_void_p, C.c_int64, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.cpu_topk_v3.restype = C.c_int
        lib.cpu_debug_quad_rows.argtypes = [C.POINTER(CMap), C.c_void_p, C.c_int64, C.c_void_p]
        lib.cpu_debug_v3_rows.argtypes = [C.POINTER(CParams), C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int]
        lib.cpu_debug_v3_keys.argtypes = [C.POINTER(CMap), C.POINTER(CParams), C.c_void_p, C.c_int, C.c_void_p,
                                          C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.cpu_has_ispc.restype = C.c_int
        lib.cpu_max_threads.restype = C.c_int
        _LIBS[key] = lib
    return _LIBS[key]


def _ptr(a: np.ndarray | None):
    return None if a is None else a.ctypes.data


# ---- map side (numpy) ------------------------------------------------------------------------------------------------
def reference_grid(hashes: np.ndarray, radius: float) -> dict:
    """``torch_ops.HashGrid(hashes, radius)`` as ``lookup_inplace.InplaceGrid`` (cells of 2 x radius) uses it: layout
    order (the stable order of the cell keys), sorted cell keys, entry starts, origin and the scalars of the float32
    test. Same numbers as torch's float32 arithmetic: ``(h - lo) / c`` on a float32 tensor is ``(h - lo) * (1 / c)``
    with the reciprocal in float32."""
    h = np.asarray(hashes, np.float64).astype(np.float32)
    c = 2 * float(radius)
    lo = (h.min(0) - np.float32(c)).astype(np.float32)
    inv = np.float32(1.0) / np.float32(c)
    idx = np.floor(((h - lo).astype(np.float32) * inv).astype(np.float32)).astype(np.int64)
    bits = int(idx.max() + 2).bit_length()
    D = h.shape[1]
    assert bits * D <= 62
    key = np.zeros(len(h), np.int64)
    for d in range(D):
        key = (key << bits) | idx[:, d]
    order = np.argsort(key, kind='stable')
    ukeys, count = np.unique(key[order], return_counts=True)
    cstart = np.zeros(len(ukeys) + 1, np.int64)
    cstart[1:] = np.cumsum(count)
    half = float(radius)
    return dict(layout=order, ukeys=np.ascontiguousarray(ukeys, np.int64), cstart=cstart.astype(np.int32),
                lo=np.ascontiguousarray(lo, np.float32), bits=bits, D=D, ncells=len(ukeys),
                top_step=1 << (len(ukeys).bit_length() - 1), r=np.float32(radius), cinv=inv,
                r2=np.float32(radius * radius), cell=2 * half, half=half, reach2=(half + 1e-3) ** 2)


def object_grid(xyz: np.ndarray, radius: float, max_cells: int = 50_000_000, center=None) -> dict:
    """``core.lookup.object_grid(xyz, radius)`` (dense cells, or occupied cells only for wide maps) with the kernel
    scalars of ``kernels.ObjectGridT``. ``center``: the origin of the float32 positions instead of the mean (a precision
    test, docs/scale_limits.md)."""
    xyz = np.asarray(xyz, np.float64)
    ext = np.ptp(xyz[:, :2], axis=0) / (2 * radius) + 4
    sparse = float(ext[0]) * float(ext[1]) > max_cells
    center = xyz.mean(0) if center is None else np.asarray(center, np.float64)
    x = (xyz - center).astype(np.float32)
    c = 2 * float(radius)
    lo = (x[:, :2].min(0) - np.float32(c)).astype(np.float32)
    inv = np.float32(1.0) / np.float32(c)
    ij = np.floor(((x[:, :2] - lo).astype(np.float32) * inv).astype(np.float32)).astype(np.int64)
    nx, ny = (int(v) + 2 for v in ij.max(0))
    cell = ij[:, 0] * ny + ij[:, 1]
    order = np.argsort(cell, kind='stable')
    out = dict(ox=np.ascontiguousarray(x[order], np.float32), oid=order.astype(np.int64), nx=nx, ny=ny, sparse=sparse,
               lo=lo, oc_inv=inv, orad=np.float32(radius), orad2=np.float32(radius * radius),
               oinv_r2=np.float32(1.0) / np.float32(radius * radius), center=center)
    if sparse:
        keys, count = np.unique(cell[order], return_counts=True)
        out.update(okeys=keys.astype(np.int64), ocount=count.astype(np.int64),
                   ostart=(np.cumsum(count) - count).astype(np.int64))
    else:
        count = np.bincount(cell, minlength=nx * ny)
        out.update(okeys=None, ocount=count.astype(np.int64), ostart=(np.cumsum(count) - count).astype(np.int64))
    return out


def pack_quads(t: np.ndarray, objorder: np.ndarray, limit: int = 4095) -> dict:
    """Map quads (layout order, (T, 4)) in 8 bytes: ``InplaceGrid.pack4`` of gpu/lookup_inplace.py in numpy (the same
    words): the anchor (25 bits) in the object order ``objorder`` and three signed 13-bit offsets; quads whose offsets
    exceed ``limit`` have the first offset -4096 and their four indices in the side table (rows sorted)."""
    assert 0 < limit <= 4095
    t = np.asarray(t, np.int64)
    objorder = np.asarray(objorder, np.int64)
    n = len(objorder)
    assert n < 1 << 25 and np.array_equal(np.sort(objorder), np.arange(n)), 'objorder must permute the objects'
    new = np.empty(n, np.int64)
    new[objorder] = np.arange(n)
    nt = new[t]
    off = nt[:, 1:] - nt[:, :1]
    ok = (np.abs(off) <= limit).all(1)
    f = np.where(ok[:, None], off, 0) & 0x1fff
    f[~ok, 0] = 0x1000                                            # -4096: the side table
    w = (np.where(ok, nt[:, 0], 0).astype(np.uint64) | (f[:, 0].astype(np.uint64) << np.uint64(25))
         | (f[:, 1].astype(np.uint64) << np.uint64(38)) | (f[:, 2].astype(np.uint64) << np.uint64(51)))
    exrow = np.flatnonzero(~ok).astype(np.int64)
    return dict(pk=np.ascontiguousarray(w), n2o=np.ascontiguousarray(objorder, np.int32),
                exrow=exrow if len(exrow) else np.zeros(1, np.int64),
                ext=np.ascontiguousarray(t[~ok], np.int32) if len(exrow) else np.zeros(4, np.int32), nexc=len(exrow))


class CpuMap:
    """Map arrays of the CPU engine (numpy, kept alive here) and their ``CMap`` view.

    xm (M, 3) map objects, tuples (T, 3 or 4) and hashes (T, 5 or 6) of the engine cache (the same arrays the GPU method
    reads), ``radius`` the lookup radius, ``count_radius`` the radius of the count grid; ``store``: also keep the
    float32 descriptors (D, T) in layout order; ``objorder`` (quads): keep the map quads in 8 bytes (``pack_quads``,
    the form of the GPU option ``idx=16``) instead of four int32."""

    def __init__(self, xm: np.ndarray, tuples: np.ndarray, hashes: np.ndarray, radius: float, count_radius: float,
                 store: bool = False, objorder: np.ndarray | None = None, pack_limit: int = 4095,
                 count_local: bool = False, count_center=None):
        from ..gpu.limits import check_key_limits
        self.xm = np.ascontiguousarray(xm, np.float64)
        check_key_limits(n_map=len(self.xm))
        g = reference_grid(hashes, radius)
        self.grid = g
        self.mtup = np.ascontiguousarray(np.asarray(tuples)[g['layout']], np.int32)
        self.store = (np.ascontiguousarray(np.asarray(hashes, np.float64)[g['layout']].astype(np.float32).T)
                      if store else None)
        del g['layout']
        self.packed = None
        width = self.mtup.shape[1]
        from ..gpu.limits import quad8_fits
        if objorder is not None and not quad8_fits(len(objorder)):
            objorder = None           # more objects than the 25-bit anchor holds: the 16-byte form (same answers)
        if objorder is not None:
            if width != 4:
                raise ValueError('8-byte map tuples on the CPU: quads only')
            self.packed = pack_quads(self.mtup, objorder, pack_limit)   # pack_limit < 4095: tests of the side table
            self.ntup = len(self.mtup)
            self.mtup = None
        else:
            self.ntup = len(self.mtup)
        # count grid: the reference, or the option count_local (gpu/count_grid.py; no float32 positions) or the test
        # count_center (docs/scale_limits.md)
        if count_local:
            from ..gpu.count_grid import local_grid
            if count_center is not None:
                raise ValueError('count_center is a test of the reference count (count_local off)')
            og = local_grid(self.xm, count_radius)
            og.update(ox=None, lo=np.zeros(2, np.float32), oc_inv=np.float32(0.0), orad=np.float32(count_radius),
                      center=np.zeros(3), llo=og['lo'])
        else:
            og = object_grid(self.xm, count_radius, center=count_center)
        self.og = og
        m = CMap()
        m.xm, m.nm = _ptr(self.xm), len(self.xm)
        m.mtup, m.ntup, m.width, m.D = _ptr(self.mtup), self.ntup, width, g['D']
        if self.packed is not None:
            pk = self.packed
            m.pk, m.n2o, m.exrow, m.ext, m.nexc = _ptr(pk['pk']), _ptr(pk['n2o']), _ptr(pk['exrow']), _ptr(pk['ext']), \
                pk['nexc']
        m.store = _ptr(self.store)
        m.ukeys, m.cstart, m.ncells, m.top_step, m.bits = _ptr(g['ukeys']), _ptr(g['cstart']), g['ncells'], \
            g['top_step'], g['bits']
        m.lo, m.r, m.cinv, m.r2 = _ptr(g['lo']), g['r'], g['cinv'], g['r2']
        m.cell, m.half, m.reach2 = g['cell'], g['half'], g['reach2']
        m.ox, m.oid, m.ostart, m.ocount, m.okeys = (_ptr(og[k]) for k in ('ox', 'oid', 'ostart', 'ocount', 'okeys'))
        m.nkeys = 0 if og['okeys'] is None else len(og['okeys'])
        m.onx, m.ony = og['nx'], og['ny']
        m.olox, m.oloy = float(og['lo'][0]), float(og['lo'][1])
        m.oc_inv, m.orad, m.orad2, m.oinv_r2 = og['oc_inv'], og['orad'], og['orad2'], og['oinv_r2']
        m.ocx, m.ocy, m.ocz = (float(v) for v in og['center'])
        if count_local:
            m.olocal, m.llox, m.lloy, m.lc, m.lr = 1, float(og['llo'][0]), float(og['llo'][1]), float(og['c']), \
                float(og['r'])
        self.c = m

    def nbytes(self) -> dict:
        """RAM of the map arrays the query reads, by part."""
        g, og = self.grid, self.og
        tb = self.mtup.nbytes if self.packed is None else sum(self.packed[k].nbytes for k in ('pk', 'n2o', 'exrow', 'ext'))
        return dict(objects=self.xm.nbytes, tuples=tb,
                    descriptors=0 if self.store is None else self.store.nbytes,
                    cells=g['ukeys'].nbytes + g['cstart'].nbytes + g['lo'].nbytes,
                    count_grid=sum(og[k].nbytes for k in ('ox', 'oid', 'ostart', 'ocount') if og[k] is not None)
                    + (0 if og['okeys'] is None else og['okeys'].nbytes))


# prefetch: entries ahead whose map objects the lookup prefetches when it recomputes the descriptors (a memory hint, no
# effect on any number); None = 8 for the plain C++ loop, 16 for ISPC (one block of AVX-512 lanes, two of AVX2), 0 = off
# par_min: the members and regroup stages run in parallel from this many candidates on (fewer: one thread)
CPU_DEFAULTS = dict(threads=8, lookup_mode='onepass', store=False, simd='none', arch='native', chunk=4, prefetch=None,
                    par_min=16384)


def check_v3(opt) -> None:
    """The upright-free bins of the CPU engine: ``vote3d`` with bins = 'quat', border = 'nbsum' (the quad reference
    ``v3_quat_nb_q``), any frame, z bins, rotation step and number of top bins; the rotation test and the pitch test
    (``rotate_seed``, ``rotate_tilt_deg``) run in the method. Not ported: two shifted grids, the lattice, the rotation
    gate, the 6-DoF decision."""
    bad = []
    if opt.bins != 'quat' or opt.border != 'nbsum':
        bad.append(f'bins {opt.bins!r} with border {opt.border!r}')
    if opt.rot_gate_deg:
        bad.append('rot_gate_deg')
    if opt.decision6:
        bad.append('decision6')
    if bad:
        raise NotImplementedError(f'the CPU engine has the vote3d bins quat + nbsum only, not {", ".join(bad)}')


class CpuEngine:
    """The query path of one variant on the CPU. ``kind`` 3 (triples, values of an ``EngineConfig``) or 4 (quads,
    ``SpatialConfig`` of ``ours`` and the ``vote`` values of ``ours_vote``). ``opt``: ``CPU_DEFAULTS``. ``v3`` (quads):
    the upright-free bins (``gpu.vote3d_config.V3Options``, see ``check_v3``) with the ``vote`` table ``vote`` (its
    cell and yaw step enter the key layout)."""

    def __init__(self, cmap: CpuMap, kind: int, values: dict, opt: dict | None = None, v3=None,
                 vote: dict | None = None):
        self.map = cmap
        self.kind = kind
        self.values = dict(values)
        self.opt = {**CPU_DEFAULTS, **(opt or {})}
        unknown = set(opt or {}) - set(CPU_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown cpu options {sorted(unknown)}')
        if self.opt['lookup_mode'] not in ('onepass', 'countwrite'):
            raise ValueError("cpu.lookup_mode must be 'onepass' or 'countwrite'")
        if self.opt['store'] and cmap.store is None:
            raise ValueError('cpu.store needs the map built with store=True')
        self.lib = load(self.opt['arch'], self.opt['simd'])
        self.ctx = C.c_void_p(self.lib.cpu_ctx_new())
        p = CParams()
        v = values
        p.kind = kind
        p.query_cap, p.groups = int(v['query_cap']), int(v['groups'])
        p.take = int(v.get('take', 0))
        p.nang = int(v['nang'])
        radii = [float(r) for r in v['pool_radii']]
        assert len(radii) <= 8
        p.nradii = len(radii)
        for k, r in enumerate(radii):
            p.radii[k] = r
        p.min_landmarks = int(v.get('min_landmarks', 0))
        p.lookup_mode = 0 if self.opt['lookup_mode'] == 'onepass' else 1
        p.use_store = int(bool(self.opt['store']))
        p.simd = int(self.opt['simd'] == 'ispc')
        p.chunk = int(self.opt['chunk'])
        p.par_min = int(self.opt['par_min'])
        pf = self.opt['prefetch']
        p.prefetch = (8 if self.opt['simd'] == 'none' else 16) if pf is None else int(pf)
        mc = v.get('max_candidates')
        p.max_candidates = 0 if mc is None or int(mc) <= 0 else int(mc)
        p.rnb, p.min_span, p.max_span, p.slack = (float(v[k]) for k in ('rnb', 'min_span', 'max_span', 'slack'))
        p.fit_radius, p.cell, p.inv_cell = float(v['fit_radius']), float(v['cell']), float(v['inv_cell'])
        p.ang_step, p.inv_ang = float(v['ang_step']), float(v['inv_ang'])
        p.regroup = float(v.get('regroup') or 0.0)
        p.final_radius = float(v['final_radius'] or 0.0)
        self.v3 = v3
        if v3 is not None:
            from ..gpu.vote3d_config import NB_TOP, layout_array
            if kind != 4:
                raise ValueError('vote3d is for the quads')
            check_v3(v3)
            lay, self.v3_bits, _, self.v3_wraps = layout_array(cmap.xm, vote, v3)
            p.v3, p.v3_query, p.v3_ntop = 1, int(v3.rot_frame == 'query'), int(v3.nb_top or NB_TOP)
            for k in range(32):
                p.lay[k] = float(lay[k])
        self.p = p
        self.G = p.groups
        self.repeats = 0
        self.set_threads(int(self.opt['threads']))

    def __del__(self):
        try:
            self.lib.cpu_ctx_free(self.ctx)
        except Exception:  # noqa: BLE001
            pass

    def set_threads(self, t: int) -> None:
        self.threads = int(t)
        self.lib.cpu_set_threads(self.threads)

    # ---- one query ---------------------------------------------------------------------------------------------------
    def run(self, x_np: np.ndarray, timed: bool = False) -> dict:
        from ..gpu.limits import check_key_limits
        x = np.ascontiguousarray(x_np, np.float64)
        N, G = len(x), self.G
        check_key_limits(n_query=N)
        out = COut()
        matches = np.zeros((G, max(N, 1), 2), np.int32)
        rc = self.lib.cpu_run(C.byref(self.map.c), C.byref(self.p), _ptr(x), N, C.byref(out), _ptr(matches), self.ctx)
        if rc:
            raise RuntimeError(f'cpu_run failed ({rc})')
        timing = {k[2:] + '_s': getattr(out, k) for k in STAGES}
        timing['engine_s'] = out.t_total
        res = dict(n=N, tuples=int(out.tuples), probes=int(out.probes), candidates=int(out.candidates), fits=int(out.fits),
                   groups=0, count=np.zeros(0, int), timing=timing, tested=int(out.tested), kept=int(out.kept),
                   work_mb=out.work_bytes / 2 ** 20)
        g_n = int(out.groups)
        if out.bins:
            res['bins'] = int(out.bins)
        if not g_n:
            return res
        go = np.ctypeslib.as_array(out.gout).reshape(64, 27)[:G].copy()
        gv = np.ctypeslib.as_array(out.gvotes)[:G].astype(np.int64)
        nmatch = go[:, 2].astype(np.int64)
        pose = np.concatenate([np.full(nmatch[g], g) for g in range(g_n)])
        mq = np.concatenate([matches[g, :nmatch[g], 0] for g in range(g_n)]).astype(np.int64)
        mm = np.concatenate([matches[g, :nmatch[g], 1] for g in range(g_n)]).astype(np.int64)
        res.update(groups=g_n, members=int(out.members), votes=gv[:g_n], pairs=go[:g_n, 0].astype(np.int64),
                   count=go[:g_n, 1].astype(np.int64), R_pool=go[:g_n, 3:12].reshape(-1, 3, 3), t_pool=go[:g_n, 12:15].copy(),
                   R=go[:g_n, 15:24].reshape(-1, 3, 3), t=go[:g_n, 24:27].copy(), match_pose=pose, match_q=mq, match_m=mm)
        return res

    def shift_counts(self, R, t, shifts, x_np) -> np.ndarray:
        """Counts of the query at the pose (R, t + shift) for every horizontal shift (S, 2) (``kernels_tri.shift_counts``)."""
        rt = np.ascontiguousarray(np.r_[np.asarray(R, np.float64).ravel(), np.asarray(t, np.float64)])
        sh = np.ascontiguousarray(shifts, np.float64)
        x = np.ascontiguousarray(x_np, np.float64)
        out = np.zeros(len(sh), np.int32)
        self.lib.cpu_shift_counts(C.byref(self.map.c), _ptr(rt), _ptr(sh), len(sh), _ptr(x), len(x), _ptr(out))
        return out

    # ---- checks ------------------------------------------------------------------------------------------------------
    def tuples(self, x_np):
        """(pool, number of tuples before the cap, h, good) of the query objects (the stages before the lookup)."""
        x = np.ascontiguousarray(x_np, np.float64)
        w, nper, D = (3, 6, 5) if self.kind == 3 else (4, 24, 6)
        cap = self.p.query_cap
        pool = np.zeros((cap, w), np.int32)
        h = np.zeros((nper * cap, D))
        good = np.zeros(nper * cap, np.uint8)
        nvalid = self.lib.cpu_debug_tuples(C.byref(self.p), _ptr(x), len(x), _ptr(pool), _ptr(h), _ptr(good))
        return pool, nvalid, h, good

    def candidates(self, x_np, capacity: int = 1 << 24):
        """(candidate keys, twin masks, number of all pairs, map tuples tested) of one query."""
        x = np.ascontiguousarray(x_np, np.float64)
        keys = np.zeros(capacity, np.int64)
        tw = np.zeros(capacity, np.uint32)
        kept, tested = C.c_int64(0), C.c_int64(0)
        n_all = self.lib.cpu_debug_lookup(C.byref(self.map.c), C.byref(self.p), _ptr(x), len(x), _ptr(keys), _ptr(tw),
                                          capacity, C.byref(kept), C.byref(tested), self.ctx)
        m = min(kept.value, capacity)
        return keys[:m], tw[:m], int(n_all), int(tested.value)

    def fits(self, x_np, cand: np.ndarray):
        """Triples: (tq (n, 4), ok (n,)); quads: (Rt (n, 12), ok (n,)) of candidate keys."""
        x = np.ascontiguousarray(x_np, np.float64)
        cand = np.ascontiguousarray(cand, np.int64)
        w = 4 if self.kind == 3 else 12
        out = np.zeros((len(cand), w))
        ok = np.zeros(len(cand), np.int32)
        fn = self.lib.cpu_debug_tri_fit if self.kind == 3 else self.lib.cpu_debug_quad_fit
        fn(C.byref(self.map.c), C.byref(self.p), _ptr(x), len(x), _ptr(cand), len(cand), _ptr(out), _ptr(ok))
        return out, ok

    def v3_keys(self, x_np, cand: np.ndarray, twin: np.ndarray):
        """vote3d: (fit keys (n,), vote keys (n,), frame F (3, 3)) of candidate keys with their twin masks (the keys of
        v3_bins before and after the twin rule; the sentinel when the fit fails the gate)."""
        if self.v3 is None:
            raise ValueError('no vote3d bins in this engine')
        x = np.ascontiguousarray(x_np, np.float64)
        cand = np.ascontiguousarray(cand, np.int64)
        twin = np.ascontiguousarray(twin, np.uint32)
        raw, vk, F = np.zeros(len(cand), np.int64), np.zeros(len(cand), np.int64), np.zeros(9)
        self.lib.cpu_debug_v3_keys(C.byref(self.map.c), C.byref(self.p), _ptr(x), len(x), _ptr(cand), _ptr(twin),
                                   len(cand), _ptr(raw), _ptr(vk), _ptr(F))
        return raw, vk, F.reshape(3, 3)

    def v3_rows(self, keys: np.ndarray, table: bool = True):
        """vote3d: (rows (n, 3^d) whose first rown[j] entries are the sorted unique neighbour keys of bin j, rown);
        ``table``: the engine's path (rotation table), else every key by v3_nbkey and a sort."""
        keys = np.ascontiguousarray(keys, np.int64)
        NB = 729 if self.p.lay[7] > 0 else 243
        rows, n = np.zeros((len(keys), NB), np.int64), np.zeros(len(keys), np.int32)
        self.lib.cpu_debug_v3_rows(C.byref(self.p), _ptr(keys), len(keys), _ptr(rows), _ptr(n), int(table))
        return rows, n


def topk32(v: np.ndarray, k: int):
    """torch.topk(v, k) of CUDA for k <= 32 (values, indices), the engine's emulation."""
    lib = load()
    v = np.ascontiguousarray(v, np.int64)
    tv, ti = np.zeros(32, np.int64), np.zeros(32, np.int64)
    m = lib.cpu_topk32(_ptr(v), len(v), int(k), _ptr(tv), _ptr(ti))
    return tv[:m], ti[:m]


def topk_v3(v: np.ndarray, k: int):
    """The top bins of the vote3d path (values, indices) for a vote vector whose index is the bin key, through the
    engine's own selection (partitions of the group-by, heaps per thread): torch.topk's order of CUDA."""
    lib = load()
    v = np.ascontiguousarray(v, np.int64)
    tv, ti = np.zeros(max(k, 1), np.int64), np.zeros(max(k, 1), np.int64)
    ctx = C.c_void_p(lib.cpu_ctx_new())
    try:
        m = lib.cpu_topk_v3(_ptr(v), len(v), int(k), _ptr(tv), _ptr(ti), ctx)
    finally:
        lib.cpu_ctx_free(ctx)
    return tv[:m], ti[:m]


def v3_all_rotation_keys(lay: np.ndarray, tr=(0, 0, 0)) -> np.ndarray:
    """Every bin key of grid 0 with the translation fields ``tr`` (x, y[, z]) and any rotation cell of the cube (4
    faces x n^3 cells): the key layout of vote3d.cu (v3_key, mode 1)."""
    by, bz, rb, n = int(lay[6]), int(lay[7]), int(lay[8]), int(lay[9])
    t = np.int64(tr[0])
    t = (t << by) | np.int64(tr[1])
    if bz:
        t = (t << bz) | np.int64(tr[2] if len(tr) > 2 else 0)
    f, a, b, c = (v.ravel().astype(np.int64) for v in np.meshgrid(np.arange(4), np.arange(n), np.arange(n),
                                                                     np.arange(n), indexing='ij'))
    rot = (((f << rb | a) << rb | b) << rb) | c
    return (t << (2 + 3 * rb)) | rot


def quad_rows(cmap: CpuMap, rows: np.ndarray) -> np.ndarray:
    """The four objects of map quads (layout rows) as the engine reads them (plain or 8-byte form)."""
    lib = load()
    rows = np.ascontiguousarray(rows, np.int64)
    out = np.zeros((len(rows), 4), np.int32)
    lib.cpu_debug_quad_rows(C.byref(cmap.c), _ptr(rows), len(rows), _ptr(out))
    return out


def values_triples(ecfg) -> dict:
    """Engine values of the triples (``EngineConfig``) in the form of ``CpuEngine`` (the scalars the kernels get)."""
    n_ang = int(round(2 * math.pi / math.radians(ecfg.vote_angle_deg)))
    ang_step = 2 * math.pi / n_ang
    opt = {**ecfg.extra}
    rnb = float(ecfg.neighborhood_radius) if ecfg.neighborhood_radius else 1e12
    return dict(query_cap=int(ecfg.query_cap), take=int(ecfg.take), groups=int(ecfg.groups), nang=n_ang,
                pool_radii=list(ecfg.pool_radii), min_landmarks=int(opt.get('min_landmarks', 8)),
                max_candidates=opt.get('max_candidates', 400_000), rnb=rnb ** 2,
                min_span=float(ecfg.min_span) if ecfg.min_span else 1e-9,
                max_span=float(ecfg.max_span) if ecfg.max_span else 1e12, slack=float(ecfg.order_slack),
                fit_radius=float(ecfg.fit_radius), cell=float(ecfg.vote_cell), inv_cell=1.0 / float(ecfg.vote_cell),
                ang_step=ang_step, inv_ang=1.0 / ang_step, regroup=opt.get('regroup'),
                final_radius=float(ecfg.final_radius or 0.0))


def values_quads(cfg, vote: dict, query_cap: int) -> dict:
    """Values of the quads (``SpatialConfig`` of ``ours``, ``vote`` of ``ours_vote``) in the form of ``CpuEngine``."""
    ny = int(round(2 * math.pi / math.radians(vote['yaw_step_deg'])))
    ystep = 2 * math.pi / ny
    return dict(query_cap=int(query_cap), take=0, groups=int(vote['groups']), nang=ny, pool_radii=list(vote['pool_radii']),
                min_landmarks=0, max_candidates=vote['max_candidates'], rnb=float(cfg.neighborhood_radius),
                min_span=float(cfg.min_span), max_span=float(cfg.max_span), slack=float(cfg.noise),
                fit_radius=float(cfg.fit_radius), cell=float(vote['cell']), inv_cell=1.0 / float(vote['cell']),
                ang_step=ystep, inv_ang=1.0 / ystep, regroup=None, final_radius=float(vote['final_radius'] or 0.0))
