"""L1, variant with the count normalised by its local chance (agent "litideas", docs/sat_litideas.md; tune part
only).

The plain scan (``li_scan.py``) ranks poses by the count. Dense map areas give high counts by chance, so the count
of the true place is often below the best chance count of a large map (the hash lists use the binomial tail with the
local density for the same reason, ``pc_order.py``). Here every pose gets the expected chance count mu(T, theta) =
sum_b n_b(theta) C_b(T): n_b(theta) = query corners in direction bin b at heading theta, C_b(T) = share of covered cells
of coverage plane b in the 160 m box around T (blocks of 32 x 32 cells; the box = 5 x 5 blocks). The score of a pose is
the Poisson log-likelihood ratio of its count k against mu (the scan statistic of Kulldorff; a Chernoff form of the
tail): G = k ln(k / mu) - (k - mu) for k > mu, else 0. Per cell the heading with the largest G is kept; local maxima
of G as in ``li_scan.py`` (+-10 m window, ties by the hash of the global cell index). Same rasters, same corners, same
direction bins; no truth.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/aerial/li_scan_norm.py --tag n1h15 --pieces 44 45 54 55

Output per piece: cache/litideas/scan/<tag>/piece_<p>.npz with the keys of ``li_scan.py`` (``score`` = G, float) plus
``count`` (k at the kept maxima) and ``hist`` = histogram of the G of all maxima (bins of ``HBIN``).
``--oracle`` (evaluation only): results/li-scan-oracle-<tag>.csv as ``li_scan.py``; the crop lies on the block
lattice of the piece of the truth, so mu and the maxima equal those of the piece.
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
import li_scan as LS

HBIN, HN = 0.05, 4000                                  # histogram of G: bins of 0.05 from 0 to 200
BOX = 2                                                # chance box: (2 BOX + 1) blocks of 32 cells

_SRC = LS._SRC.split('#define ADD')[0] + r'''
#define ADD(m) { unsigned t_; t_ = c0 & m; c0 ^= m; m = t_; t_ = c1 & m; c1 ^= m; m = t_; \
    t_ = c2 & m; c2 ^= m; m = t_; t_ = c3 & m; c3 ^= m; m = t_; t_ = c4 & m; c4 ^= m; m = t_; \
    t_ = c5 & m; c5 ^= m; m = t_; t_ = c6 & m; c6 ^= m; m = t_; c7 ^= m; }

extern "C" __global__
void popblk(const unsigned int* __restrict__ cov, int Hc, int Wc, int nby, float* __restrict__ S)
{
    int bx = blockIdx.x * blockDim.x + threadIdx.x;   // raster word
    int by = blockIdx.y * blockDim.y + threadIdx.y;   // raster block row (32 rows)
    int b = blockIdx.z;
    if (bx >= Wc || by >= nby) return;
    int s = 0;
    for (int i = 0; i < 32; ++i) s += __popc(cov[((size_t)b * Hc + 32 * by + i) * Wc + bx]);
    S[((size_t)b * nby + by) * Wc + bx] = (float)s;
}

extern "C" __global__
void scan_norm(const unsigned int* __restrict__ cov, int Hc, int Wc,
               const int* __restrict__ pts, const int* __restrict__ off, int nh,
               int row0, int word0, int nrows, int nwords,
               const float* __restrict__ mu, int nbo,
               float* __restrict__ bestg, unsigned char* __restrict__ bestc, unsigned char* __restrict__ arg)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (w >= nwords || r >= nrows) return;
    int R = row0 + r, Wd = word0 + w;
    float bg[32];
    unsigned char bc[32], ba[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) { bg[k] = 0.f; bc[k] = 0; ba[k] = 0; }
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
        float mm = fmaxf(__ldg(mu + ((size_t)h * nbo + (r >> 5)) * nwords + w), 0.05f);
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            unsigned v = ((c0 >> k) & 1) | (((c1 >> k) & 1) << 1) | (((c2 >> k) & 1) << 2) | (((c3 >> k) & 1) << 3) |
                         (((c4 >> k) & 1) << 4) | (((c5 >> k) & 1) << 5) | (((c6 >> k) & 1) << 6) | (((c7 >> k) & 1) << 7);
            float c = (float)v;
            float g = (c > mm) ? c * __logf(c / mm) - (c - mm) : 0.f;
            if (g > bg[k]) { bg[k] = g; bc[k] = (unsigned char)v; ba[k] = (unsigned char)h; }
        }
    }
    size_t o = (size_t)r * nwords * 32 + (size_t)w * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) { bestg[o + k] = bg[k]; bestc[o + k] = bc[k]; arg[o + k] = ba[k]; }
}
'''


def _mod():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=('-std=c++14',))


def chance_mu(mod, R: LS.Raster, pts, off, nh):
    """Expected chance count per heading and output block (32 rows x 1 word): (nh, nbo, nwords) float32."""
    import cupy as cp
    from cupyx.scipy.ndimage import uniform_filter
    P = R.P
    nby = R.Hc // 32
    S = cp.zeros((P.bins, nby, R.Wc), cp.float32)
    f = mod.get_function('popblk')
    f(((R.Wc + 31) // 32, (nby + 7) // 8, P.bins), (32, 8, 1), (R.cov, np.int32(R.Hc), np.int32(R.Wc), np.int32(nby), S))
    C = uniform_filter(S, size=(1, 2 * BOX + 1, 2 * BOX + 1), mode='constant') / 1024.0   # share of covered cells
    pb = P.pad // 32
    nbo = (R.ny + 31) // 32
    Cb = C[:, pb:pb + nbo, pb:pb + R.nwords]                                            # (bins, nbo, nwords)
    b = pts >> 20
    hh = np.repeat(np.arange(nh), np.diff(off))
    n = np.zeros((nh, P.bins), np.float32)
    np.add.at(n, (hh, b), 1.0)
    mu = cp.asarray(n) @ Cb.reshape(P.bins, -1)
    return mu.reshape(nh, nbo, R.nwords).astype(cp.float32), nbo


def run_norm(mod, R: LS.Raster, pts, off, nh):
    import cupy as cp
    P = R.P
    mu, nbo = chance_mu(mod, R, pts, off, nh)
    nrows = R.ny
    bg = cp.zeros((nrows, R.nwords * 32), cp.float32)
    bc = cp.zeros((nrows, R.nwords * 32), cp.uint8)
    ba = cp.zeros_like(bc)
    f = mod.get_function('scan_norm')
    blk = (32, 8)
    grid = ((R.nwords + blk[0] - 1) // blk[0], (nrows + blk[1] - 1) // blk[1])
    f(grid, blk, (R.cov, np.int32(R.Hc), np.int32(R.Wc), cp.asarray(pts), cp.asarray(off), np.int32(nh),
                  np.int32(P.pad), np.int32(P.pad // 32), np.int32(nrows), np.int32(R.nwords), mu, np.int32(nbo),
                  bg, bc, ba))
    return bg, bc, ba


def maxima_norm(bg, bc, ba, P, ncx, ncy, keep, e, g0):
    """Local maxima of G (as ``li_scan.local_maxima``)."""
    import cupy as cp
    from cupyx.scipy.ndimage import maximum_filter
    ny, nxw = bg.shape
    rr = cp.arange(ny, dtype=cp.int64)[:, None] + int(g0[1])
    cc = cp.arange(nxw, dtype=cp.int64)[None, :] + int(g0[0])
    hsh = ((rr * 73856093) ^ (cc * 19349663) ^ ((rr * cc) * 83492791)) & 0xFFFF
    key = (cp.rint(bg.astype(cp.float64) * 1e4).astype(cp.int64) << 16) | hsh
    mf = maximum_filter(key, size=2 * P.k + 1, mode='constant', cval=-1)
    core = cp.zeros(bg.shape, bool)
    core[e:e + ncy, e:e + ncx] = True
    ism = (key == mf) & core & (bg > 0)
    hb = cp.minimum((bg[ism] / HBIN).astype(cp.int64), HN - 1)
    hist = cp.bincount(hb, minlength=HN)[:HN]
    idx = cp.flatnonzero(ism)
    kv = key.ravel()[idx]
    if len(idx) > keep:
        part = cp.argpartition(-kv, keep)[:keep]
        idx, kv = idx[part], kv[part]
    idx = idx[cp.argsort(-kv)]
    r, c = idx // nxw, idx % nxw
    return (bg.ravel()[idx].get(), bc.ravel()[idx].get().astype(np.int32), (c - e).get(), (r - e).get(),
            ba.ravel()[idx].get().astype(np.int32), hist.get().astype(np.int32))


def scan_piece(mod, mx, md, p, Qs, qsel, P, keep):
    import cupy as cp
    c0, c1 = LC.piece_box(p)
    e = P.k
    ncx = int(math.ceil((c1[0] - c0[0]) / P.cell - 1e-9))
    ncy = int(math.ceil((c1[1] - c0[1]) / P.cell - 1e-9))
    lo = c0 - e * P.cell
    t0 = time.perf_counter()
    R = LS.Raster(mod, mx, md, lo, ncx + 2 * e, ncy + 2 * e, P)
    cp.cuda.Device().synchronize()
    t_cov = time.perf_counter() - t0
    nq = len(qsel)
    S = np.full((nq, keep), -1.0, np.float32)
    K = np.full((nq, keep), -1, np.int32)
    TX, TY, H = (np.full((nq, keep), np.nan) for _ in range(3))
    HIST = np.zeros((nq, HN), np.int32)
    ms, ms_all = np.zeros(nq), np.zeros(nq)
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    g0 = LS.grid_index(lo, P.cell)
    for j, qi in enumerate(qsel):
        q, qd, _ = Qs[qi]
        ta = time.perf_counter()
        pts, off = LS.query_points(q, qd, P)
        ev0.record()
        bg, bc, ba = run_norm(mod, R, pts, off, P.nh)
        ev1.record()
        ev1.synchronize()
        ms[j] = cp.cuda.get_elapsed_time(ev0, ev1)
        g, k, cx, cy, ah, hist = maxima_norm(bg, bc, ba, P, ncx, ncy, keep, e, g0)
        n = len(g)
        S[j, :n], K[j, :n] = g, k
        TX[j, :n] = c0[0] + (cx + 0.5) * P.cell
        TY[j, :n] = c0[1] + (cy + 0.5) * P.cell
        H[j, :n] = ah * math.radians(P.dhead)
        HIST[j] = hist
        ms_all[j] = 1e3 * (time.perf_counter() - ta)
        del bg, bc, ba
    out = dict(score=S, count=K, tx=TX, ty=TY, head=H, hist=HIST, hbin=HBIN, ms_kernel=ms, ms_query=ms_all,
               n_map=R.n_map, t_cover=t_cov, core_lo=c0, core_hi=c1,
               gpu_mb=cp.get_default_memory_pool().total_bytes() / 1e6)
    del R
    cp.get_default_memory_pool().free_all_blocks()
    return out


def piece_of(x):
    lo = LC.CENTRE - LC.HALF_BIG
    n = int(math.sqrt(LC.n_pieces()))
    i, j = np.clip(np.floor((np.asarray(x) - lo) / LC.PIECE).astype(int), 0, n - 1)
    return int(i * n + j)


def oracle_crops(mod, mx, md, Qs, qsel, P, half_m=40.0):
    """ORACLE (evaluation only): as ``li_scan.oracle_crops``, on a crop that lies on the block lattice of the piece
    of the truth (same mu, same maxima as the piece)."""
    tt, th = LC.truth(0)
    rows = []
    e = P.k
    for qi in qsel:
        q, qd, _ = Qs[qi]
        p = piece_of(tt[qi])
        plo = LC.piece_box(p)[0] - e * P.cell                     # output lo of the piece raster
        n = 32 * int(math.ceil((2 * half_m + 2 * e) / 32)) + 64
        olo = plo + 32 * np.floor((tt[qi] - half_m - e - 32 - plo) / 32) * P.cell   # output lo of the crop
        R = LS.Raster(mod, mx, md, olo, n, n, P)
        pts, off = LS.query_points(q, qd, P)
        bg, bc, ba = run_norm(mod, R, pts, off, P.nh)
        # maxima of the inner part (at least e cells inside the crop): core = [e, n - e)
        g, k, cx, cy, ah, _ = maxima_norm(bg, bc, ba, P, n - 2 * e, n - 2 * e, 300, e,
                                          LS.grid_index(olo, P.cell))
        x = olo[0] + (cx + e + 0.5) * P.cell
        y = olo[1] + (cy + e + 0.5) * P.cell
        h = ah * math.radians(P.dhead)
        te = np.hypot(x - tt[qi][0], y - tt[qi][1])
        re = LC.ang_deg(h, th[qi])
        ok = (te <= LC.FOUND_M) & (re <= LC.FOUND_DEG)
        j = int(np.flatnonzero(ok)[0]) if ok.any() else -1
        ix = int(math.floor((tt[qi][0] - olo[0]) / P.cell))
        iy = int(math.floor((tt[qi][1] - olo[1]) / P.cell))
        rows.append(dict(q=qi, s_truepose=float(-1), s_truepose_nb=float(bg[iy - 1:iy + 2, ix - 1:ix + 2].max()),
                         k_truepose_nb=int(bc[iy - 1:iy + 2, ix - 1:ix + 2].max()),
                         s_truemax=float(g[j]) if j >= 0 else -1.0, k_truemax=int(k[j]) if j >= 0 else -1,
                         te_truemax=float(te[j]) if j >= 0 else np.nan, re_truemax=float(re[j]) if j >= 0 else np.nan,
                         x_truemax=float(x[j]) if j >= 0 else np.nan, y_truemax=float(y[j]) if j >= 0 else np.nan,
                         head_truemax=float(h[j]) if j >= 0 else np.nan, piece=p))
        del R, bg, bc, ba
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pieces', nargs='*', type=int, default=[])
    ap.add_argument('--queries', default='0:204')
    ap.add_argument('--keep', type=int, default=400)
    ap.add_argument('--oracle', action='store_true')
    ap.add_argument('--skip-done', action='store_true')
    a = ap.parse_args()
    P = LS.Params()                                   # the parameters of the plain scan (1 m, 1.5 deg, 2 m, 30 bins)
    q0, q1 = (int(v) for v in a.queries.split(':'))
    fr, Qs = QC.load(0)
    qsel = np.arange(q0, min(q1, len(fr)))
    mx, md, _ = LC.load_map()
    mod = _mod()
    out_dir = f'{LS.SCAN}/{a.tag}'
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(P.as_dict(), keep=a.keep, score='G', hbin=HBIN, box=BOX), open(f'{out_dir}/params.json', 'w'))
    if a.oracle:
        import pandas as pd
        df = pd.DataFrame(oracle_crops(mod, mx, md, Qs, qsel, P))
        df.insert(1, 'frame', fr[df.q.to_numpy()])
        path = f'{LC.RES}/li-scan-oracle-{a.tag}.csv'
        df.to_csv(path, index=False)
        print('wrote', path, flush=True)
        return
    for p in a.pieces:
        path = f'{out_dir}/piece_{p}.npz'
        if a.skip_done and os.path.exists(path) and np.array_equal(np.load(path)['qsel'], qsel):
            continue
        t1 = time.time()
        r = scan_piece(mod, mx, md, p, Qs, qsel, P, a.keep)
        np.savez(path + '.tmp.npz', qsel=qsel, frame=fr[qsel], piece=p, params=json.dumps(P.as_dict()), **r)
        os.replace(path + '.tmp.npz', path)
        print(f'piece {p}: {r["n_map"]} map corners, kernel {np.median(r["ms_kernel"]):.1f} ms per query (median), '
              f'all {np.median(r["ms_query"]):.1f} ms, GPU pool {r["gpu_mb"]:.0f} MB, {time.time() - t1:.0f} s',
              flush=True)


if __name__ == '__main__':
    main()
