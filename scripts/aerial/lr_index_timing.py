"""Learned-retrieval baseline: time per query of the retrieval with a search index against the map area, on the
processor, compared with the exhaustive search (GPU numbers of lr_timing.py, processor numbers measured here).

Three steps (the cache lives in baselines/lr/index_timing/, outside git):

    # 1. descriptors of the 24 rotated crops of the 21 queries (every 10th tune query; GPU, shared lock)
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 \
        env -u PYTHONPATH uv run python scripts/aerial/lr_index_timing.py qdesc
    # 2. one pass over the map tiles: exact scores on the full descriptor (best rotation per tile), PCA fitted on
    #    a sample of 500 tiles per piece, tiles reduced to 256 dimensions (processor)
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lr_index_timing.py prep
    # 3. timings on a quiet processor (faiss-cpu only for this run, not a project dependency)
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run --with faiss-cpu --with threadpoolctl \
        python scripts/aerial/lr_index_timing.py time

The tiles are in the prefix order of lr_timing.py (piece 44 first), so each nested map is a prefix. Per query the 24
rotated descriptors are searched, the best rotation per tile is kept and the best 300 tiles are returned. With k = 300
per rotation this equals the exhaustive best 300 in the same descriptor space. Methods:
- exhaustive search on the processor (one thread, all threads): full descriptor (float32) where it fits in 10 GB,
  and the 256-dimension PCA descriptor at all sizes;
- KD tree (scipy cKDTree, exact k nearest) on the PCA descriptor, 32 and 128 dimensions, L2-normalised;
- HNSW graph (faiss IndexHNSWFlat, inner product, M = 32, efConstruction = 200, efSearch = 512) on the 256-dimension
  PCA descriptor, L2-normalised.
Query times are single-thread (except the all-thread exhaustive trace): per query the minimum of 3 runs, then the
median over 20 queries after one warm-up query (as the S1 times of our method).
Recall: share of the exact best 100 / 300 tiles (full descriptor) among the best 100 / 300 that the method returns.
Output: results/lr-index-timing.json. No truth is read.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402

SIZES = [1, 4, 9, 16, 25, 49, 100]
CACHE = f'{L.LR}/index_timing'
NROT, EVERY, K = 24, 10, 300
DPCA = 256
REPS = 3                 # minimum of 3 runs per query (as the S1 times of our method)
FULL_MAX_P = 16          # full float32 descriptor resident up to 400 km2 (5.4 GB); 625 km2 would need 8.4 GB


def order_and_ends():
    order = []
    for P in SIZES:
        for p in L.nested(P):
            if p not in order:
                order.append(p)
    n = [len(np.load(f'{L.LR}/db/{p:03d}.npz')['centres']) for p in order]
    cum = np.cumsum(n)
    ends = {}
    for P in SIZES:
        assert set(order[:len(L.nested(P))]) == set(L.nested(P))
        ends[P] = int(cum[len(L.nested(P)) - 1])
    return order, n, ends


def qdesc():
    import torch
    M = L.Models(('megaloc',))
    frames = L.tune_frames()[::EVERY]
    th = np.arange(NROT) * 2 * math.pi / NROT
    out = []
    with torch.no_grad():
        for f in frames:
            img, valid, nad = L.load_drone(int(f))
            crops = np.stack([L.query_crop(img, valid, nad, t)[0] for t in th])
            out.append(M(crops)['megaloc'].float().cpu().numpy())
    os.makedirs(CACHE, exist_ok=True)
    np.savez(f'{CACHE}/qdesc.npz', frames=frames, d=np.stack(out))
    print('query descriptors', np.stack(out).shape)


def prep():
    order, n, ends = order_and_ends()
    Q = np.load(f'{CACHE}/qdesc.npz')['d']                       # (nq, nrot, D) float32
    nq, nr, D = Q.shape
    rng = np.random.default_rng(0)
    t0 = time.time()
    samp = []
    for p, m in zip(order, n):
        X = np.load(f'{L.LR}/db/megaloc/{p:03d}.npy', mmap_mode='r')
        samp.append(np.asarray(X[np.sort(rng.choice(m, 500, replace=False))], np.float32))
    S = np.concatenate(samp)
    del samp
    mu = S.mean(0)
    S -= mu
    C = (S.T.astype(np.float64) @ S) / len(S)
    del S
    w, V = np.linalg.eigh(C)
    V = V[:, ::-1][:, :DPCA].astype(np.float32).copy()
    w = w[::-1]
    t_pca = time.time() - t0
    print(f'PCA on {500 * len(order)} tiles: {t_pca:.0f} s; variance share 32/128/256: '
          f'{w[:32].sum() / w.sum():.3f} {w[:128].sum() / w.sum():.3f} {w[:256].sum() / w.sum():.3f}')
    N = int(sum(n))
    R = np.empty((N, DPCA), np.float32)
    E = np.empty((nq, N), np.float32)
    Qf = Q.reshape(nq * nr, D)
    s = 0
    for p, m in zip(order, n):
        X = np.load(f'{L.LR}/db/megaloc/{p:03d}.npy').astype(np.float32)
        E[:, s:s + m] = (X @ Qf.T).reshape(m, nq, nr).max(2).T
        R[s:s + m] = (X - mu) @ V
        s += m
    np.save(f'{CACHE}/exact_scores.npy', E)
    np.save(f'{CACHE}/pca256.npy', R)
    np.savez(f'{CACHE}/pca.npz', mu=mu, V=V, w=w, fit_tiles=500 * len(order), fit_s=t_pca)
    print(f'prep done in {time.time() - t0:.0f} s, {N} tiles')


def topk_merge(idx, sc, k=K):
    """idx, sc (nrot, k): best rotation per tile, then the best k tiles (descending)."""
    idx, sc = idx.ravel(), sc.ravel()
    o = np.lexsort((-sc, idx))
    idx, sc = idx[o], sc[o]
    first = np.r_[True, idx[1:] != idx[:-1]]
    idx, sc = idx[first], sc[first]
    o = np.argsort(-sc, kind='stable')[:k]
    return idx[o]


def exhaustive(db, q, k=K):
    s = (q @ db.T).max(0)
    ix = np.argpartition(-s, k)[:k]
    return ix[np.argsort(-s[ix])]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def run_timing():
    import faiss
    from scipy.spatial import cKDTree
    from threadpoolctl import threadpool_limits
    order, n, ends = order_and_ends()
    qz = np.load(f'{CACHE}/qdesc.npz')
    Q = qz['d']
    nq = len(Q)
    pz = np.load(f'{CACHE}/pca.npz')
    mu, V = pz['mu'], pz['V']
    E = np.load(f'{CACHE}/exact_scores.npy', mmap_mode='r')
    R = np.load(f'{CACHE}/pca256.npy')
    Rn = {d: np.ascontiguousarray(unit(R[:, :d])) for d in (32, 128, 256)}
    del R
    full = np.empty((ends[FULL_MAX_P], Q.shape[2]), np.float32)
    s = 0
    for p, m in zip(order, n):
        if s >= ends[FULL_MAX_P]:
            break
        full[s:s + m] = np.load(f'{L.LR}/db/megaloc/{p:03d}.npy')
        s += m
    nthr = os.cpu_count()

    def qred(q, d):                                     # PCA projection of the 24 rotated descriptors
        return np.ascontiguousarray(unit((q - mu) @ V[:, :d]))

    out = dict(nrot=NROT, queries=nq - 1, k=K, threads_all=nthr, pca_fit_tiles=int(pz['fit_tiles']),
               pca_variance_share={d: float(pz['w'][:d].sum() / pz['w'].sum()) for d in (32, 128, 256)},
               full_resident_max_km2=L.KM2[FULL_MAX_P], hnsw=dict(M=32, efConstruction=200, efSearch=512),
               loadavg_start=list(os.getloadavg()), sizes={})
    for P in SIZES:
        N = ends[P]
        exact = [np.argsort(-E[i, :N])[:K] for i in range(nq)]
        res = dict(tiles=N, km2=L.KM2[P])
        T, got = {}, {}

        def timeit(name, fn):
            T[name], got[name] = [], []
            for i in range(nq):
                ts = []
                for _ in range(REPS):
                    t0 = time.perf_counter()
                    r = fn(Q[i])
                    ts.append(time.perf_counter() - t0)
                if i:
                    T[name].append(min(ts) * 1e3)
                    got[name].append(r)
        # exhaustive
        if P <= FULL_MAX_P:
            db = full[:N]
            with threadpool_limits(1):
                timeit('exh_full_cpu1', lambda q: exhaustive(db, q))
            with threadpool_limits(nthr):
                timeit('exh_full_cpuall', lambda q: exhaustive(db, q))
            if P == FULL_MAX_P:
                del db, full
        db = Rn[256][:N]
        with threadpool_limits(1):
            timeit('exh_pca256_cpu1', lambda q: exhaustive(db, qred(q, 256)))
        with threadpool_limits(nthr):
            timeit('exh_pca256_cpuall', lambda q: exhaustive(db, qred(q, 256)))
        # KD trees
        build = {}
        for d in (32, 128):
            t0 = time.perf_counter()
            tree = cKDTree(Rn[d][:N])
            build[f'kd{d}'] = time.perf_counter() - t0
            res[f'kd{d}_bytes'] = int(tree.data.nbytes + tree.indices.nbytes + 128 * tree.n)  # data + order + nodes (approx.)

            def kdq(q, tree=tree, d=d):
                dist, ix = tree.query(qred(q, d), k=K, workers=1)
                return topk_merge(ix, 1 - dist ** 2 / 2)
            with threadpool_limits(1):
                timeit(f'kd{d}', kdq)
            print(f'  P={P} kd{d} {np.median(T[f"kd{d}"]):.1f} ms', flush=True)
            del tree
        # HNSW
        faiss.omp_set_num_threads(nthr)
        t0 = time.perf_counter()
        ix = faiss.IndexHNSWFlat(256, 32, faiss.METRIC_INNER_PRODUCT)
        ix.hnsw.efConstruction = 200
        ix.add(Rn[256][:N])
        build['hnsw256'] = time.perf_counter() - t0
        res['hnsw256_bytes'] = int(faiss.serialize_index(ix).nbytes)
        ix.hnsw.efSearch = 512
        faiss.omp_set_num_threads(1)

        def hq(q):
            sc, i = ix.search(qred(q, 256), K)
            return topk_merge(i, sc)
        timeit('hnsw256', hq)
        del ix
        res['build_s'] = build
        res['ms_median'] = {k: float(np.median(v)) for k, v in T.items()}
        res['ms_p90'] = {k: float(np.percentile(v, 90)) for k, v in T.items()}
        rec = {}
        for k, rr in got.items():
            ex = exact[1:]
            rec[k] = {str(kk): float(np.mean([len(np.intersect1d(r[:kk], e[:kk])) / kk for r, e in zip(rr, ex)]))
                      for kk in (100, 300)}
        res['recall'] = rec
        out['sizes'][L.KM2[P]] = res
        print(P, json.dumps({k: round(v, 2) for k, v in res['ms_median'].items()}), json.dumps(rec), build, flush=True)
    out['loadavg_end'] = list(os.getloadavg())
    json.dump(out, open(f'{L.RES}/lr-index-timing.json', 'w'), indent=1)
    fit()


def fit():
    """time = c * A^p over the map sizes (log-log least squares; c in ms at 1 km2) for every trace, the GPU
    exhaustive search of lr_timing.py and the total of our method (results/sc-s1-queries.csv, as sc_analyze s1)."""
    import pandas as pd
    out = json.load(open(f'{L.RES}/lr-index-timing.json'))
    g = json.load(open(f'{L.RES}/lr-timing-megaloc.json'))
    A = np.array([L.KM2[P] for P in SIZES], float)
    traces = {'exh_gpu': [g['ms_median'][f'ret_{P}'] for P in SIZES]}
    keys = sorted({k for v in out['sizes'].values() for k in v['ms_median']})
    for k in keys:
        traces[k] = [out['sizes'][str(L.KM2[P])]['ms_median'].get(k, np.nan) for P in SIZES]
    traces['baseline_total_k100'] = [g['ms_median']['crop'] + g['ms_median']['desc'] + 100 * 38.0 + v
                                     for v in traces['exh_gpu']]
    D = pd.read_csv(f'{L.RES}/sc-s1-queries.csv')
    S = D[D.timing_subset == 1].groupby('P').median(numeric_only=True)
    traces['ours_total'] = S['tmin_total_ms'].values.tolist()
    Ao = {'ours_total': S['area_km2'].values}
    fits = {}
    for k, y in traces.items():
        y = np.array(y, float)
        a = np.asarray(Ao.get(k, A), float)
        ok = np.isfinite(y)
        p, lc = np.polyfit(np.log(a[ok]), np.log(y[ok]), 1)
        fits[k] = dict(c_ms=float(math.exp(lc)), p=float(p), km2=a[ok].tolist(), ms=y[ok].tolist())
    out['fits'] = fits
    json.dump(out, open(f'{L.RES}/lr-index-timing.json', 'w'), indent=1)
    for k, f in fits.items():
        print(f"{k:20s} c {f['c_ms']:.4g} ms  p {f['p']:.3f}  first {f['ms'][0]:.3g}  last {f['ms'][-1]:.4g} ms")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['qdesc', 'prep', 'time', 'fit'])
    a = ap.parse_args()
    {'qdesc': qdesc, 'prep': prep, 'time': run_timing, 'fit': fit}[a.step]()
