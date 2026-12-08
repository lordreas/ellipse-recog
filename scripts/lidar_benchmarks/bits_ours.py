"""Effective bits of our method, single scan and accumulation (docs/map_null.md section 12). Processor only; reads the
stored development rows (map_null/frames.pkl, frames_acc.pkl, the benchmark runs) and the map-size runs of the branch
scale-lookup. Same definition as the baseline measurement (scripts/baseline_scale/bits.py on the branch baseline-scale).

Similarity of an answer: the count of the count check (lm_score of the picked pose), or the vote count of that pose.
Chance values: the same number of the queries whose answer is a wrong place (label wrong, beyond 15 m) and of the
control queries (place not in the map). One chance query against a map of L km counts as 349 L chance pairs (349 map
entries per km, the density of the BEVPlace++ maps), with at most one pair at or above a value (the best of the map).
Bits of a right answer = -log2 (share of chance pairs at or above its value); above the start of the tail (top 1-5% of
the chance queries) an exponential fit; beyond the largest chance value the bits are extrapolated.

  bits_ours.py table     count check and vote count, single scan (ours_u) and accumulation (ours_ua)
  bits_ours.py pairs     the same queries in both modes (KITTI, MulRan loop closure)
  bits_ours.py size      chance count and chance vote count against the map size (runs of scale_lookup)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires'))
import data as Dm  # noqa: E402

O = Dm.OUT / 'map_null'
BG = Dm.OUT / 'place_bg' / 'bg'
SL = Dm.OUT.parent / 'scale_lookup'
EPK = 349.0               # map entries per km of the baseline maps
TAILS = (0.01, 0.02, 0.05)
_L = {}


def map_len(data, key):
    """Path length (km) of the keyframes of a map (from its map-only file)."""
    if (data, key) not in _L:
        p = next((r / data / f'{key}.npz' for r in (BG, O / 'src', O / 'src_acc') if (r / data / f'{key}.npz').exists()),
                 None)
        if p is None:
            _L[(data, key)] = np.nan
        else:
            kf = np.load(p)['kf']
            d = np.linalg.norm(np.diff(kf[:, :2], axis=0), axis=1)
            _L[(data, key)] = float(d[d < 30].sum()) / 1000.0
    return _L[(data, key)]


class Chance:
    def __init__(self, v, km, tail_share):
        self.s, self.km = np.sort(v)[::-1], km
        self.k = max(int(round(tail_share * len(v))), 20)
        t = self.s[:self.k]
        self.u, self.sigma = float(t[-1]), float(np.mean(t - t[-1]))

    def rate(self, x):
        """Chance places per km of map at or above x."""
        if x > self.u:
            return self.k / self.km * np.exp(-(x - self.u) / self.sigma)
        return max(np.sum(self.s >= x), 1) / self.km

    def bits(self, x):
        return float(np.log2(EPK / self.rate(x)))


def vote_rows():
    """Development rows of both modes with the vote count of the answer and of the best pose elsewhere (cached).
    NCLT single scan: the stored rows hold no vote count."""
    p = O / 'bits_vote_rows.pkl'
    if p.exists():
        return pickle.load(open(p, 'rb'))
    import lc as L
    import lc_eval as LE
    import u_eval as U
    import xs as X
    import xs_eval as XE

    def rows(d, cls, kind, R=5.0):
        f = U._frame_rows(d, cls, kind, R)
        for c in ('count', 'count_far'):
            f[c] = pd.to_numeric(d[c], errors='coerce').to_numpy() if c in d else np.nan
        return f
    out = {}
    for method in ('ours_u', 'ours_ua'):
        for name in ('kitti', 'mulran'):
            D = Dm.dataset(name)
            root = L.out_root(name)
            parts = []
            for s in LE.dev_seqs(D):
                d = LE.score_rows(D, LE.load(root, method, s, 'lc', 'main'))
                parts.append(rows(d, LE.classes(d), 'lc', float(d['R'].iloc[0])))
                c = LE.score_rows(D, LE.control_run(D, root, method, s), 'main')
                parts.append(rows(c, LE.classes(c), 'control'))
            out[(method, name)] = pd.concat(parts, ignore_index=True)
    D = Dm.dataset('nclt')
    parts = []
    for s in D.DEV:
        for kind in ('own', 'control'):
            d = XE.score_rows(D, XE.load(X.out_root('nclt'), 'ours_ua', s, kind))
            parts.append(rows(d, XE.classes(d, None), 'xs' if kind == 'own' else 'control'))
    out[('ours_ua', 'nclt')] = pd.concat(parts, ignore_index=True)
    pickle.dump(out, open(p, 'wb'))
    return out


def sets():
    """{(method, data): rows with s, count, count_far, lab, mkey, km}; MulRan = loop closure with its control."""
    fr = pickle.load(open(O / 'frames.pkl', 'rb'))
    fa = pickle.load(open(O / 'frames_acc.pkl', 'rb'))
    V = vote_rows()
    f = fr['nclt'].copy()
    f['count'] = f['count_far'] = np.nan
    V[('ours_u', 'nclt')] = f
    out = {}
    for (m, name), f in V.items():
        F = (fr if m == 'ours_u' else fa)[name]
        F = F[F['part'] != 'xs'] if name == 'mulran' else F
        assert len(F) == len(f), (m, name)
        f = f.copy()
        f['mkey'] = F['mkey'].to_numpy()
        f['km'] = [map_len(name, k) if isinstance(k, str) else np.nan for k in f['mkey']]
        out[(m, name)] = f
    return out


def cmd_table(a):
    S = sets()
    res = {}
    for stat in ('count check', 'vote count'):
        for (m, name), f in sorted(S.items(), key=lambda x: (x[0][1], x[0][0])):
            f = f[np.isfinite(f['s']) & np.isfinite(f['km'])]
            c, t = f[f['lab'].isin(['wrong', 'control'])], f[f['lab'] == 'true']
            if stat == 'count check':
                cv, tv = c['s'].to_numpy(), t['s'].to_numpy()
            else:
                cv, tv = np.fmax(c['count'].to_numpy(), c['count_far'].to_numpy()), t['count'].to_numpy()
            ok = np.isfinite(cv)
            cv, km, tv = cv[ok], c['km'].to_numpy()[ok].sum(), tv[np.isfinite(tv)]
            if not len(cv):
                continue
            q = np.quantile(tv, [0.5, 0.1, 0.01])
            bits = {ts: [round(Chance(cv, km, ts).bits(x), 1) for x in q] for ts in TAILS}
            C = Chance(cv, km, 0.02)
            r = dict(right=len(tv), chance_queries=len(cv), chance_pairs=float(km * EPK),
                     direct_bits=round(float(np.log2(km * EPK)), 1), map_km_median=round(float(c['km'].median()), 2),
                     right_q50_q10_q01=[round(float(x), 1) for x in q],
                     chance_q50_q99_max=[round(float(x), 1) for x in (*np.quantile(cv, [0.5, 0.99]), cv.max())],
                     above_all_chance=int((tv > cv.max()).sum()), bits_by_tail=bits,
                     right_with_18p4_bits=int(sum(C.bits(x) >= 18.4 for x in tv)))
            res[f'{stat}/{m}/{name}'] = r
            print(stat, m, name, json.dumps(r), flush=True)
    (O / 'bits_ours.json').write_text(json.dumps(res, indent=1))


def cmd_pairs(a):
    S = sets()
    for name in ('kitti', 'mulran'):
        x, y = S[('ours_u', name)], S[('ours_ua', name)]
        tx, ty = (x['lab'] == 'true').to_numpy(), (y['lab'] == 'true').to_numpy()
        sx, sy = x['s'].to_numpy(), y['s'].to_numpy()
        both, new = tx & ty, ~tx & ty & np.isfinite(sx)
        print(name, f'right single {tx.sum()}, accumulation {ty.sum()}, both {both.sum()}, single only '
              f'{(tx & ~ty).sum()}, accumulation only {(~tx & ty).sum()} | both: count ratio median '
              f'{np.median(sy[both] / sx[both]):.2f}, landmark ratio {np.median(y["n"].to_numpy()[both] / x["n"].to_numpy()[both]):.2f}'
              f' | accumulation only: count single median {np.median(sx[new]):.1f}, accumulated {np.median(sy[new]):.1f}')


def cmd_size(a):
    """Chance values against the map size (single scan; query sets k13 and n0526 of the branch scale-lookup): the best
    count of a wrong pose among the candidates of the count check, the largest and the 5th vote count of a wrong pose
    among the first 10 poses, and the number of queries with the right pose among the candidates."""
    for q in ('k13', 'n0526'):
        z = np.load(SL / 'queries' / f'{q}_eval.npz')
        T = {int(i): z['T'][k] for k, i in enumerate(np.load(SL / 'queries' / f'{q}_frames.npy'))}
        for var in ('member=65536', 'member=65536+ccap=4096', 'member=65536+ccap=256_subf'):
            for step in ('own', '10', '30', '100', 'm300', 'x100'):
                p = SL / 'runs' / q / step / f'{var}.jsonl'
                if not p.exists():
                    continue
                bw, rt, v1, v5 = [], [], [], []
                for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip()):
                    if not isinstance(r.get('lm_score'), list) or r.get('lm_pick') is None:
                        continue
                    sc, g, c, k = np.array(r['lm_score'], float), np.array(r['g_t']), np.array(r['g_count'], float), int(r['lm_pick'])
                    d = np.linalg.norm(g[:, :2] - T[r['frame']][:2, 3], axis=1)
                    if step.startswith('x'):
                        d[:] = 1e9
                    idx = list(range(1, k + 1)) + [0] + list(range(k + 1, len(g)))    # stored: the picked pose first
                    dd = d[idx][:len(sc)]
                    bw.append(sc[dd > 15].max() if (dd > 15).any() else np.nan)
                    rt.append(sc[dd <= 2].max() if (dd <= 2).any() else np.nan)
                    w = np.sort(c[d > 15])[::-1]
                    v1.append(w[0] if len(w) else np.nan), v5.append(w[4] if len(w) > 4 else np.nan)
                qs = lambda v, pp: ' / '.join(f'{np.nanquantile(v, x):.1f}' for x in pp)   # noqa: E731
                print(f'{q} {var} {step:5s} wrong count 50/99/max {qs(bw, (.5, .99, 1))} | wrong vote count: largest '
                      f'50/99 {qs(v1, (.5, .99))}, 5th 50/99 {qs(v5, (.5, .99))} | right pose among the candidates '
                      f'{int(np.isfinite(rt).sum())}' + ('' if step.startswith('x') else f', count 50/10/1% {qs(rt, (.5, .1, .01))}'),
                      flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['table', 'pairs', 'size'])
    a = ap.parse_args()
    {'table': cmd_table, 'pairs': cmd_pairs, 'size': cmd_size}[a.cmd](a)


if __name__ == '__main__':
    main()
