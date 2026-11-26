"""L1: exhaustive pose scan without tuples (agent "litideas", docs/sat_litideas.md; tune part only).

Score of a pose (x, y, heading) = the number of query corners that land on a map corner with an agreeing edge
direction (directions modulo 90 deg). The brute-force form of the correspondence-free consensus of the
branch-and-bound registration papers and of OrienterNet. No tuple, no hash, no truth.

Rasters (cell ``--cell`` m, default 1 m): for each direction bin b (``--bins`` bins over 90 deg, centre c_b), the
coverage plane M_b(cell) = 1 if a map corner whose direction is within ``--tol`` deg of c_b lies within ``--radius``
m of the cell centre. A query corner at heading theta goes to the cell of its rotated position (nearest cell,
relative to the nadir point) and to the bin of (its direction + theta). The score of the nadir cell T at heading
theta is sum_i M_{b_i}(T + u_i): the correlation of the query rasters with the coverage planes, summed over the
bins. Two implementations with the same integer result: a direct correlation kernel on the GPU (bit-sliced
counters, 32 cells per thread; used for the runs) and the fast Fourier transform (cupy.fft; reference, checked equal
on crops, ``--check-fft``). Per nadir cell the best heading is kept (``--dhead`` deg steps over 360 deg); local
maxima: a cell is a maximum if its score (ties broken by a fixed hash of the cell position) is the largest within
+-``--nms`` m (square window). Map in the 5 km pieces of the 2,460 km2 grid (``li_common.piece_box``); a maximum
belongs to the piece whose core holds its nadir point, so pieces never count a place twice.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/aerial/li_scan.py --tag c1h15 --pieces 44 45 54 55 [--queries 0:204]

Output per piece: cache/litideas/scan/<tag>/piece_<p>.npz: for every query the best ``--keep`` local maxima (score,
nadir point x y, heading), the histogram of the scores of all local maxima, and the kernel time.
``--oracle`` (evaluation only, reads the truth): the local maxima within 15 m of the true pose and the scan score at
the true pose, from a crop around it (same rasters, same rule): results/li-scan-oracle-<tag>.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

import li_common as LC
import li_qcache as QC

PERIOD = math.pi / 2
SCAN = f'{LC.CACHE}/scan'

_SRC = r'''
extern "C" __global__
void cover(const float* __restrict__ xy, const float* __restrict__ dd, int n, float cell, float r,
           int Hc, int Wc, int B, float tol, unsigned int* __restrict__ cov)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float P = 1.5707963267948966f;
    float px = xy[2 * i] / cell, py = xy[2 * i + 1] / cell, rr = r / cell;
    int x0 = (int)floorf(px - 0.5f - rr), x1 = (int)ceilf(px - 0.5f + rr);
    int y0 = (int)floorf(py - 0.5f - rr), y1 = (int)ceilf(py - 0.5f + rr);
    float d = dd[i];
    for (int b = 0; b < B; ++b) {
        float cb = (b + 0.5f) * P / B;
        if (!isnan(d)) {
            float df = d - cb;
            df -= P * rintf(df / P);
            if (fabsf(df) > tol) continue;
        }
        for (int cy = y0; cy <= y1; ++cy) {
            if (cy < 0 || cy >= Hc) continue;
            for (int cx = x0; cx <= x1; ++cx) {
                if (cx < 0 || cx >= 32 * (Wc - 1)) continue;
                float ex = cx + 0.5f - px, ey = cy + 0.5f - py;
                if (ex * ex + ey * ey > rr * rr) continue;
                atomicOr(&cov[((size_t)b * Hc + cy) * Wc + (cx >> 5)], 1u << (cx & 31));
            }
        }
    }
}

#define ADD(m) { unsigned t_; t_ = c0 & m; c0 ^= m; m = t_; t_ = c1 & m; c1 ^= m; m = t_; \
    t_ = c2 & m; c2 ^= m; m = t_; t_ = c3 & m; c3 ^= m; m = t_; t_ = c4 & m; c4 ^= m; m = t_; \
    t_ = c5 & m; c5 ^= m; m = t_; t_ = c6 & m; c6 ^= m; m = t_; c7 ^= m; }
#define CMP(c, b) { gt |= eq & c & ~b; eq &= ~(c ^ b); }
#define UPD(c, b, a, j) { b = (b & ~gt) | (c & gt); a = (a & ~gt) | ((((h >> j) & 1) ? 0xffffffffu : 0u) & gt); }

extern "C" __global__
void scan(const unsigned int* __restrict__ cov, int Hc, int Wc,
          const int* __restrict__ pts, const int* __restrict__ off, int nh,
          int row0, int word0, int nrows, int nwords,
          unsigned char* __restrict__ best, unsigned char* __restrict__ arg)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (w >= nwords || r >= nrows) return;
    int R = row0 + r, Wd = word0 + w;
    unsigned b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int h = 0; h < nh; ++h) {
        unsigned c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
        int k1 = __ldg(off + h + 1);
        for (int k = __ldg(off + h); k < k1; ++k) {
            int p = __ldg(pts + k);
            int ux = (p & 1023) - 512, uy = ((p >> 10) & 1023) - 512, b = p >> 20;
            int X0 = Wd * 32 + ux;
            const unsigned int* rowp = cov + ((size_t)b * Hc + (R + uy)) * Wc + (X0 >> 5);
            unsigned m = __funnelshift_r(__ldg(rowp), __ldg(rowp + 1), X0 & 31);
            ADD(m);
        }
        unsigned gt = 0, eq = 0xffffffffu;
        CMP(c7, b7) CMP(c6, b6) CMP(c5, b5) CMP(c4, b4) CMP(c3, b3) CMP(c2, b2) CMP(c1, b1) CMP(c0, b0)
        UPD(c0, b0, a0, 0) UPD(c1, b1, a1, 1) UPD(c2, b2, a2, 2) UPD(c3, b3, a3, 3)
        UPD(c4, b4, a4, 4) UPD(c5, b5, a5, 5) UPD(c6, b6, a6, 6) UPD(c7, b7, a7, 7)
    }
    size_t o = (size_t)r * nwords * 32 + (size_t)w * 32;
    for (int k = 0; k < 32; ++k) {
        unsigned v = ((b0 >> k) & 1) | (((b1 >> k) & 1) << 1) | (((b2 >> k) & 1) << 2) | (((b3 >> k) & 1) << 3) |
                     (((b4 >> k) & 1) << 4) | (((b5 >> k) & 1) << 5) | (((b6 >> k) & 1) << 6) | (((b7 >> k) & 1) << 7);
        unsigned u = ((a0 >> k) & 1) | (((a1 >> k) & 1) << 1) | (((a2 >> k) & 1) << 2) | (((a3 >> k) & 1) << 3) |
                     (((a4 >> k) & 1) << 4) | (((a5 >> k) & 1) << 5) | (((a6 >> k) & 1) << 6) | (((a7 >> k) & 1) << 7);
        best[o + k] = (unsigned char)v;
        arg[o + k] = (unsigned char)u;
    }
}
'''


def _mod():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=('-std=c++14',))


class Params:
    def __init__(self, cell=1.0, radius=2.0, tol=10.0, bins=30, dhead=1.5, nms=10.0, pad_cells=160):
        self.cell, self.radius, self.tol, self.bins, self.dhead, self.nms = cell, radius, tol, bins, dhead, nms
        self.nh = int(round(360.0 / dhead))
        assert self.nh <= 256 and abs(self.nh * dhead - 360.0) < 1e-6
        self.k = int(round(nms / cell))             # NMS half window (cells)
        self.pad = pad_cells                         # raster margin around the output region (cells, multiple of 32)
        assert self.pad % 32 == 0

    def as_dict(self):
        return dict(cell=self.cell, radius=self.radius, tol=self.tol, bins=self.bins, dhead=self.dhead, nms=self.nms,
                    nh=self.nh, pad=self.pad)


def query_points(q, qd, P: Params, heads=None):
    """Packed (ux, uy, bin) of the query corners for each heading (rotation about the nadir point, nearest cell),
    and the offsets of each heading's block. No truth."""
    heads = np.arange(P.nh) * math.radians(P.dhead) if heads is None else np.asarray(heads, np.float64)
    out, off = [], [0]
    for th in heads:
        c, s = math.cos(th), math.sin(th)
        r = q @ np.array([[c, -s], [s, c]]).T
        u = np.floor(r / P.cell + 0.5).astype(np.int64)
        b = np.floor(np.mod(qd + th, PERIOD) / (PERIOD / P.bins)).astype(np.int64)
        b = np.clip(b, 0, P.bins - 1)
        assert np.abs(u).max() < P.pad - P.k - 1, 'query wider than the raster margin'
        out.append(((u[:, 0] + 512) | ((u[:, 1] + 512) << 10) | (b << 20)).astype(np.int32))
        off.append(off[-1] + len(u))
    return np.concatenate(out), np.asarray(off, np.int32)


class Raster:
    """Coverage planes of one map region: output cells [0, nx) x [0, ny) with origin ``lo`` (cell (0, 0) has its
    corner at lo), padded by P.pad cells on every side."""

    def __init__(self, mod, mx, md, lo, nx: int, ny: int, P: Params):
        import cupy as cp
        self.P, self.lo, self.nx, self.ny = P, np.asarray(lo, np.float64), nx, ny
        self.nwords = (nx + 31) // 32
        self.Hc = ny + 2 * P.pad
        self.Wc = self.nwords + 2 * P.pad // 32 + 2
        self.origin = self.lo - P.pad * P.cell        # corner of raster cell (0, 0)
        ext = self.origin, self.origin + np.array([32 * (self.Wc - 1), self.Hc]) * P.cell
        keep = np.all((mx >= ext[0] - 5) & (mx < ext[1] + 5), axis=1)
        xy = (mx[keep] - self.origin).astype(np.float32)
        dd = np.asarray(md[keep], np.float32)
        self.n_map = int(keep.sum())
        self.cov = cp.zeros((P.bins, self.Hc, self.Wc), cp.uint32)
        f = mod.get_function('cover')
        n = len(xy)
        if n:
            f(((n + 255) // 256,), (256,), (cp.asarray(xy), cp.asarray(dd), np.int32(n), np.float32(P.cell),
                                           np.float32(P.radius), np.int32(self.Hc), np.int32(self.Wc),
                                           np.int32(P.bins), np.float32(math.radians(P.tol)), self.cov))

    def plane(self, b: int):
        """Unpacked coverage plane (Hc, 32 Wc) as float32 (for the FFT reference)."""
        import cupy as cp
        w = self.cov[b]
        bits = (w[:, :, None] >> cp.arange(32, dtype=cp.uint32)[None, None, :]) & 1
        return bits.reshape(self.Hc, -1).astype(cp.float32)


def run_scan(mod, R: Raster, pts, off, nh, row0=None, nrows=None):
    """Best score and best heading index per output cell (nrows, nwords * 32), uint8."""
    import cupy as cp
    P = R.P
    row0 = P.pad if row0 is None else row0
    nrows = R.ny if nrows is None else nrows
    best = cp.zeros((nrows, R.nwords * 32), cp.uint8)
    arg = cp.zeros_like(best)
    f = mod.get_function('scan')
    blk = (32, 8)
    grid = ((R.nwords + blk[0] - 1) // blk[0], (nrows + blk[1] - 1) // blk[1])
    f(grid, blk, (R.cov, np.int32(R.Hc), np.int32(R.Wc), cp.asarray(pts), cp.asarray(off), np.int32(nh),
                  np.int32(row0), np.int32(P.pad // 32), np.int32(nrows), np.int32(R.nwords), best, arg))
    return best, arg


def fft_scan_one(R: Raster, pts_h):
    """FFT reference for one heading: score of every output cell (ny, 32 nwords), float rounded to int."""
    import cupy as cp
    P = R.P
    ux = (pts_h & 1023) - 512
    uy = ((pts_h >> 10) & 1023) - 512
    b = pts_h >> 20
    Hc, Wt = R.Hc, 32 * R.Wc
    S = None
    for bb in np.unique(b):
        sel = b == bb
        from cupyx import scatter_add
        Qr = cp.zeros((Hc, Wt), cp.float32)
        # point at offset u: score(T) += M(T + u); a convolution with the point placed at (-u) mod size
        scatter_add(Qr, (cp.asarray((-uy[sel]) % Hc), cp.asarray((-ux[sel]) % Wt)), 1.0)
        M = R.plane(int(bb))
        s = cp.fft.irfft2(cp.fft.rfft2(M) * cp.fft.rfft2(Qr), s=(Hc, Wt))
        S = s if S is None else S + s
    S = cp.rint(S).astype(cp.int32)
    # output cell (row r, col x) = raster (P.pad + r, P.pad + x): convolution with the flipped query
    return S[P.pad:P.pad + R.ny, P.pad:P.pad + 32 * R.nwords]


GRID0 = LC.CENTRE - LC.HALF_BIG                     # global cell grid: every raster starts on it


def grid_index(lo, cell: float) -> np.ndarray:
    """Global integer cell index of a raster corner ``lo`` (must lie on the global grid)."""
    g = (np.asarray(lo, np.float64) - GRID0) / cell
    assert np.allclose(g, np.round(g), atol=1e-6), 'raster not on the global grid'
    return np.round(g).astype(np.int64)


def local_maxima(best, arg, P: Params, ncore_x: int, ncore_y: int, keep: int, e: int, g0=(0, 0)):
    """Local maxima of the best-score raster (output region = core plus e cells on each side). Returns the top
    ``keep`` maxima inside the core (score, col, row, heading index) and the histogram of all maxima scores. Ties
    are broken by a hash of the global cell index (``g0``: global index of output cell (0, 0)), so that every
    raster on the global grid gives the same maxima."""
    import cupy as cp
    from cupyx.scipy.ndimage import maximum_filter
    ny, nxw = best.shape
    rr = cp.arange(ny, dtype=cp.int64)[:, None] + int(g0[1])
    cc = cp.arange(nxw, dtype=cp.int64)[None, :] + int(g0[0])
    hsh = ((rr * 73856093) ^ (cc * 19349663) ^ ((rr * cc) * 83492791)) & 0xFFFF
    key = (best.astype(cp.int64) << 16) | hsh
    key = key.astype(cp.int64)
    mf = maximum_filter(key, size=2 * P.k + 1, mode='constant', cval=-1)
    core = cp.zeros_like(best, dtype=bool)
    core[e:e + ncore_y, e:e + ncore_x] = True
    ism = (key == mf) & core & (best > 0)
    hist = cp.bincount(best[ism].astype(cp.int64), minlength=256)[:256]
    idx = cp.flatnonzero(ism)
    kv = key.ravel()[idx]
    if len(idx) > keep:
        part = cp.argpartition(-kv, keep)[:keep]
        idx, kv = idx[part], kv[part]
    o = cp.argsort(-kv)
    idx = idx[o]
    r, c = idx // nxw, idx % nxw
    return (best.ravel()[idx].get().astype(np.int32), (c - e).get(), (r - e).get(), arg.ravel()[idx].get().astype(np.int32),
            hist.get())


def scan_piece(mod, mx, md, p: int, Qs, qsel, P: Params, keep: int, log=print, box=None):
    """All queries ``qsel`` on piece ``p`` (or on the box (lo, hi))."""
    import cupy as cp
    c0, c1 = LC.piece_box(p) if box is None else box
    e = P.k                                            # output region = core + NMS half window
    ncx = int(math.ceil((c1[0] - c0[0]) / P.cell - 1e-9))
    ncy = int(math.ceil((c1[1] - c0[1]) / P.cell - 1e-9))
    lo = c0 - e * P.cell
    t0 = time.perf_counter()
    R = Raster(mod, mx, md, lo, ncx + 2 * e, ncy + 2 * e, P)
    cp.cuda.Device().synchronize()
    t_cov = time.perf_counter() - t0
    nq = len(qsel)
    S = np.full((nq, keep), -1, np.int32)
    TX = np.full((nq, keep), np.nan)
    TY = np.full((nq, keep), np.nan)
    H = np.full((nq, keep), np.nan)
    HIST = np.zeros((nq, 256), np.int64)
    ms = np.zeros(nq)
    ms_all = np.zeros(nq)
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    for j, qi in enumerate(qsel):
        q, qd, _ = Qs[qi]
        ta = time.perf_counter()
        pts, off = query_points(q, qd, P)
        ev0.record()
        best, arg = run_scan(mod, R, pts, off, P.nh)
        ev1.record()
        ev1.synchronize()
        ms[j] = cp.cuda.get_elapsed_time(ev0, ev1)
        sc, cx, cy, ah, hist = local_maxima(best, arg, P, ncx, ncy, keep, e, grid_index(lo, P.cell))
        n = len(sc)
        S[j, :n] = sc
        TX[j, :n] = c0[0] + (cx + 0.5) * P.cell
        TY[j, :n] = c0[1] + (cy + 0.5) * P.cell
        H[j, :n] = ah * math.radians(P.dhead)
        HIST[j] = hist
        ms_all[j] = 1e3 * (time.perf_counter() - ta)
        del best, arg
    gpu_mb = cp.get_default_memory_pool().total_bytes() / 1e6
    out = dict(score=S, tx=TX, ty=TY, head=H, hist=HIST, ms_kernel=ms, ms_query=ms_all, n_map=R.n_map,
               t_cover=t_cov, core_lo=c0, core_hi=c1, gpu_mb=gpu_mb)
    del R
    cp.get_default_memory_pool().free_all_blocks()
    return out


def oracle_crops(mod, mx, md, Qs, qsel, P: Params, half_m: float = 40.0):
    """ORACLE (evaluation only): on a crop of +-half_m around the true nadir point, the local maxima (same rule;
    maxima are exact for cells at least the NMS window inside the crop) and the score at the true pose (nearest
    cell, nearest heading step)."""
    import cupy as cp
    tt, th = LC.truth(0)
    rows = []
    for qi in qsel:
        q, qd, _ = Qs[qi]
        e = P.k
        n = int(round(2 * half_m / P.cell))
        c0 = GRID0 + np.floor((tt[qi] - half_m - GRID0) / P.cell) * P.cell     # on the global grid
        R = Raster(mod, mx, md, c0 - e * P.cell, n + 2 * e, n + 2 * e, P)
        pts, off = query_points(q, qd, P)
        best, arg = run_scan(mod, R, pts, off, P.nh)
        sc, cx, cy, ah, _ = local_maxima(best, arg, P, n, n, 200, e, grid_index(c0 - e * P.cell, P.cell))
        x = c0[0] + (cx + 0.5) * P.cell
        y = c0[1] + (cy + 0.5) * P.cell
        h = ah * math.radians(P.dhead)
        te = np.hypot(x - tt[qi][0], y - tt[qi][1])
        re = LC.ang_deg(h, th[qi])
        ok = (te <= LC.FOUND_M) & (re <= LC.FOUND_DEG)
        j = int(np.flatnonzero(ok)[0]) if ok.any() else -1    # sorted by score: the best true maximum
        # the score at the true pose: nearest cell to the truth, nearest heading step
        k_h = int(round((th[qi] % (2 * math.pi)) / math.radians(P.dhead))) % P.nh
        pts1, off1 = query_points(q, qd, P, heads=[k_h * math.radians(P.dhead)])
        b1, _ = run_scan(mod, R, pts1, off1, 1)
        ix = int(math.floor((tt[qi][0] - c0[0]) / P.cell)) + e
        iy = int(math.floor((tt[qi][1] - c0[1]) / P.cell)) + e
        s_true = int(b1[iy, ix])
        s_true_nb = int(best[iy - 1:iy + 2, ix - 1:ix + 2].max())   # best over 3 x 3 cells, all headings
        rows.append(dict(q=qi, s_truepose=s_true, s_truepose_nb=s_true_nb,
                         s_truemax=int(sc[j]) if j >= 0 else -1, te_truemax=float(te[j]) if j >= 0 else np.nan,
                         re_truemax=float(re[j]) if j >= 0 else np.nan,
                         x_truemax=float(x[j]) if j >= 0 else np.nan, y_truemax=float(y[j]) if j >= 0 else np.nan,
                         head_truemax=float(h[j]) if j >= 0 else np.nan))
        del R, best, arg, b1
    return rows


def check_fft(mod, mx, md, Qs, P: Params, qsel, log=print):
    """The direct kernel against the FFT reference (one heading at a time) and against a host count on a crop."""
    import cupy as cp
    from scipy.spatial import cKDTree
    res = []
    rng = np.random.default_rng(0)
    for qi in qsel:
        q, qd, _ = Qs[qi]
        c0 = np.array([100.0, 100.0]) + rng.uniform(-2000, 2000, 2)   # random crops near the flight area
        R = Raster(mod, mx, md, c0, 256, 200, P)
        for hk in rng.choice(P.nh, 3, replace=False):
            th = hk * math.radians(P.dhead)
            pts, off = query_points(q, qd, P, heads=[th])
            best, _ = run_scan(mod, R, pts, off, 1)
            ref = fft_scan_one(R, pts)
            eq = bool(cp.array_equal(best.astype(cp.int32)[:, :ref.shape[1]], ref))
            # host count at 20 random output cells (exact geometry of the rule)
            sel = np.all((mx > R.origin - 10) & (mx < R.origin + np.array([32 * R.Wc, R.Hc]) * P.cell + 10), axis=1)
            tree = cKDTree(mx[sel])
            mdd = md[sel].astype(np.float64)
            ux = (pts & 1023) - 512
            uy = ((pts >> 10) & 1023) - 512
            b = pts >> 20
            cb = (b + 0.5) * PERIOD / P.bins
            bh = best.get()
            nbad = 0
            for _ in range(20):
                r, c = rng.integers(0, R.ny), rng.integers(0, R.nx)
                cen = R.lo + (np.c_[c + ux, r + uy] + 0.5) * P.cell
                nb = tree.query_ball_point(cen, P.radius * (1 + 1e-6))
                k = sum(1 for i, js in enumerate(nb) if js and (np.abs(
                    (mdd[js] - cb[i] + PERIOD / 2) % PERIOD - PERIOD / 2) <= math.radians(P.tol)).any())
                nbad += int(k != bh[r, c])
            res.append((int(qi), int(hk), eq, int(nbad)))
            log(f'check q {qi} heading {hk}: kernel = FFT {eq}; host count differs in {nbad} of 20 cells', flush=True)
        del R
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pieces', nargs='*', type=int, default=[])
    ap.add_argument('--queries', default='0:204', help='a:b range of query indices')
    ap.add_argument('--cell', type=float, default=1.0)
    ap.add_argument('--radius', type=float, default=2.0)
    ap.add_argument('--tol', type=float, default=10.0)
    ap.add_argument('--bins', type=int, default=30)
    ap.add_argument('--dhead', type=float, default=1.5)
    ap.add_argument('--nms', type=float, default=10.0)
    ap.add_argument('--keep', type=int, default=400)
    ap.add_argument('--oracle', action='store_true', help='evaluation only: crops around the truth')
    ap.add_argument('--check-fft', action='store_true')
    ap.add_argument('--skip-done', action='store_true')
    a = ap.parse_args()
    P = Params(a.cell, a.radius, a.tol, a.bins, a.dhead, a.nms)
    a0, a1 = (int(v) for v in a.queries.split(':'))
    fr, Qs = QC.load(0)
    qsel = np.arange(a0, min(a1, len(fr)))
    t0 = time.time()
    mx, md, _ = LC.load_map()
    print(f'map {len(mx)} corners, {time.time() - t0:.1f} s; params {P.as_dict()}', flush=True)
    mod = _mod()
    out_dir = f'{SCAN}/{a.tag}'
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(P.as_dict(), keep=a.keep), open(f'{out_dir}/params.json', 'w'))
    if a.check_fft:
        res = check_fft(mod, mx, md, Qs, P, qsel)
        json.dump(res, open(f'{LC.RES}/li-scan-checkfft-{a.tag}.json', 'w'))
        return
    if a.oracle:
        import pandas as pd
        rows = oracle_crops(mod, mx, md, Qs, qsel, P)
        df = pd.DataFrame(rows)
        df.insert(1, 'frame', fr[df.q.to_numpy()])
        path = f'{LC.RES}/li-scan-oracle-{a.tag}.csv'
        df.to_csv(path, index=False)
        print('wrote', path, flush=True)
        return
    for p in a.pieces:
        path = f'{out_dir}/piece_{p}.npz'
        if a.skip_done and os.path.exists(path):
            z = np.load(path)
            if np.array_equal(z['qsel'], qsel):
                continue
        t1 = time.time()
        r = scan_piece(mod, mx, md, p, Qs, qsel, P, a.keep)
        np.savez(path + '.tmp.npz', qsel=qsel, frame=fr[qsel], piece=p, params=json.dumps(P.as_dict()), **r)
        os.replace(path + '.tmp.npz', path)
        print(f'piece {p}: {r["n_map"]} map corners, cover {r["t_cover"]:.2f} s, kernel {np.median(r["ms_kernel"]):.1f} '
              f'ms per query (median), all {np.median(r["ms_query"]):.1f} ms, GPU pool {r["gpu_mb"]:.0f} MB, '
              f'{time.time() - t1:.0f} s', flush=True)


if __name__ == '__main__':
    main()
