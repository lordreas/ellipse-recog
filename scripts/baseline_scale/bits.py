"""Effective bits of the baseline global descriptors (docs/baseline_scale.md section "Descriptor bits"). Processor only,
the stored part files read as memory maps; no descriptor is computed.

Chance distribution: ~2,000 probes = random entries of the query data set's own map (the own-map block of the
full-scale layout); their retrieval similarity to every entry of the other data sets' parts of the joint map (entries
of the query's own data set are left out: they could be the same place). BEVPlace++: dot product of the 8,192-d global
descriptors (float32, as the re-rank); EgoNN: minus the L2 distance of the 256-d global descriptors. Histogram with fine
bins, the mean and variance, and the largest 0.1% values (tail fit).

Bits of a stored answer: -log2 of the share of chance pairs at or above its similarity (own-map step, the stored
`sim` of the first candidate). Beyond the largest chance value: exponential tail fitted on the top 0.1% (labelled
extrapolated).

  bits.py run --qset Q --method M        writes runs/bits_<Q>_<M>.json
  bits.py table                          prints the table
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullscale as F  # noqa: E402

N_PROBE, SEED, TOP_SHARE = 2000, 20261207, 1e-3
RANGE = {'bevplace': (-1.0, 1.5), 'egonn': (-20.0, 0.5)}
NBINS = 250_000


def load_global(method, d):
    return np.load(d / 'G.npy', mmap_mode='r')


def sims(method, A, P):
    """Similarity of rows A (n, d) to the probes P (p, d): (n, p) float32."""
    if method == 'bevplace':
        return A @ P.T
    d2 = (A * A).sum(1)[:, None] + (P * P).sum(1)[None, :] - 2.0 * (A @ P.T)
    return -np.sqrt(np.maximum(d2, 0.0))


def cmd_run(a):
    out = F.OUT / 'runs' / f'bits_{a.qset}_{a.method}.json'
    blocks, n_own, steps, _ = F.layout(a.qset, 'all')
    data = F.QSETS[a.qset][0]
    root = F.MS.OUT / 'parts' / a.method
    own = np.asarray(load_global(a.method, root / blocks[0]['name']), np.float32)
    rng = np.random.default_rng(SEED)
    P = own[np.sort(rng.choice(len(own), min(N_PROBE, len(own)), replace=False))]
    lo, hi = RANGE[a.method]
    edges = np.linspace(lo, hi, NBINS + 1)
    hist = np.zeros(NBINS, np.int64)
    s1 = s2 = 0.0
    n = 0
    top = np.zeros(0, np.float32)
    n_tot = len(P) * sum(len(load_global(a.method, root / b['name'])) for b in blocks[1:]
                         if b['data'] != data and (root / b['name'] / '.done').exists())
    K = int(1.5 * TOP_SHARE * n_tot) + 1000
    t0 = time.perf_counter()
    used, skipped = [], []
    for b in blocks[1:]:
        if b['data'] == data:
            skipped.append(b['name'])
            continue
        d = root / b['name']
        if not (d / '.done').exists():
            skipped.append(b['name'] + ' (missing)')
            continue
        G = load_global(a.method, d)
        used.append(b['name'])
        for c0 in range(0, len(G), 4096):
            S = sims(a.method, np.asarray(G[c0:c0 + 4096], np.float32), P).ravel()
            S64 = S.astype(np.float64)
            s1 += S64.sum()
            s2 += (S64 * S64).sum()
            n += len(S)
            hist += np.histogram(np.clip(S, lo, hi - 1e-9), edges)[0]
            top = np.concatenate([top, S[S > (top.min() if len(top) >= K else -np.inf)]])
            if len(top) > 2 * K:
                top = np.partition(top, len(top) - K)[-K:]
    top = np.sort(top)[::-1]
    mean = s1 / n
    var = s2 / n - mean * mean
    out.write_text(json.dumps(dict(qset=a.qset, method=a.method, pairs=n, probes=len(P), parts=len(used),
                                   entries_other=int(sum(len(load_global(a.method, root / x)) for x in used)),
                                   skipped=skipped, mean=mean, var=var, hist=hist.tolist(), lo=lo, hi=hi,
                                   top=top[:max(int(TOP_SHARE * n) + 1, 1000)].tolist(), s=time.perf_counter() - t0)))
    print(f'{a.qset} {a.method}: {n:.3e} pairs from {len(used)} parts, mean {mean:.4f}, var {var:.3e}, '
          f'max {top[0]:.4f}, {time.perf_counter() - t0:.0f} s', flush=True)


class Chance:
    def __init__(self, z):
        self.n = z['pairs']
        h = np.asarray(z['hist'], np.int64)
        self.edges = np.linspace(z['lo'], z['hi'], len(h) + 1)
        self.ge = np.r_[np.cumsum(h[::-1])[::-1], 0]          # pairs in bins >= i
        self.top = np.asarray(z['top'])                       # largest values, descending
        k = max(int(TOP_SHARE * self.n), 10)
        t = self.top[:k]
        self.u = float(t[-1])
        self.sigma = float(np.mean(t - self.u))
        self.pu = k / self.n

    def share(self, x):
        """(share of chance pairs >= x, extrapolated?): empirical up to the tail start u (the top 0.1%), the fitted
        exponential tail above u (one monotone curve); extrapolated = beyond the largest chance value."""
        if x > self.u:
            return self.pu * np.exp(-(x - self.u) / self.sigma), bool(x > self.top[0])
        c = int(np.sum(self.top >= x))
        if c < len(self.top):
            return c / self.n, False
        i = int(np.searchsorted(self.edges, x, 'right') - 1)
        return self.ge[max(min(i, len(self.ge) - 1), 0)] / self.n, False

    def bits(self, x):
        p, ext = self.share(x)
        return -np.log2(p), ext

    def entries_for_one(self, x):
        p, _ = self.share(x)
        return 1.0 / p


def answers(q, m):
    """Own-map step: (sim, right, refused) of every stored query, labels as the evaluation (report.py)."""
    import report as R
    thr = R.MS.thresholds()[F.THR_KEY[q]].get(m, {}).get('threshold')
    rows, meta = R.load(q, 'all', m)
    data, qseq, mseq = F.QSETS[q][:3]
    D = F.Pa.source(data)
    Pq = D.poses(qseq)
    out = []
    for r in rows:
        s = r['steps']['own']
        ans = s['score'] is not None and s['est'] is not None and (thr is None or s['score'] > thr)
        lab = 'refused'
        if ans:
            T = np.asarray(s['est']).reshape(4, 4)
            G = Pq[r['frame']]
            te = np.linalg.norm(T[:3, 3] - G[:3, 3])
            re = R.rot_err(T, G)
            lab = 'found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
        out.append((s['sim'], lab))
    return out


def cmd_table(a):
    L = ['| Method | Query set | Chance pairs | Effective dimension 1/var | Answers | Bits median / 10% / 1% | '
         'Extrapolated | Entries (km) for 1 chance entry above the median / 10% value |', '|' + '---|' * 8]
    for m in ('bevplace', 'egonn'):
        for q in ('kitti00', 'dcc02', 'nclt0204'):
            f = F.OUT / 'runs' / f'bits_{q}_{m}.json'
            if not f.exists():
                continue
            z = json.loads(f.read_text())
            C = Chance(z)
            ans = answers(q, m)
            for lab in ('found', 'near', 'wrong', 'refused'):
                v = np.array([x for x, l in ans if l == lab])
                if not len(v):
                    continue
                b = [C.bits(x) for x in v]
                bits = np.array([x for x, _ in b])
                ext = sum(e for _, e in b)
                # median, 10% and 1% value of the similarity (low side = the weak answers)
                qs = np.quantile(v, [0.5, 0.1, 0.01])
                bq = [C.bits(x)[0] for x in qs]
                e50, e10 = C.entries_for_one(qs[0]), C.entries_for_one(qs[1])
                L.append(f"| {m} | {q} | {z['pairs']:.2e} ({z['probes']} probes x {z['entries_other']} entries) | "
                         f"{1 / z['var']:.0f} | {lab} {len(v)} | {bq[0]:.1f} / {bq[1]:.1f} / {bq[2]:.1f} | "
                         f"{ext} of {len(v)} | {e50:.2e} ({e50 / 349:.2e}) / {e10:.2e} ({e10 / 349:.2e}) |")
            L.append(f"|  |  | max chance {C.top[0]:.4f}, tail u {C.u:.4f}, sigma {C.sigma:.4f}, mean {z['mean']:.4f} | "
                     '|  |  |  |  |')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('--qset', default='kitti00')
    ap.add_argument('--method', default='bevplace')
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
