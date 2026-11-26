"""F2b: decision of the second geometric check (agent "fwopp", docs/lidar_fw_opposite.md).

Per scan the N checked hypotheses (``fo_check.py``); the answer is the hypothesis with the highest score2 at its refined
pose; it is accepted if score2 passes the threshold of the tail rule (the satellite work's ``g2_eval.tail_threshold``:
exponential tail of the scores of false hypotheses fitted above their 99th percentile, 1e-3 false acceptances per scan
with N false hypotheses). False hypotheses for the threshold: every hypothesis of the not-in-map control (the tuning
scans against the map without the objects within 300 m of the truth) and the in-map hypotheses farther than 15 m from
the truth; the threshold is the larger of the two. Reported with the threshold from all tuning scans (the frozen form)
and with half-split thresholds (each half of the scans, even / odd index, gets the threshold of the other half).
Union: the reference's answer where it answers, else the check's.

    env -u PYTHONPATH uv run python scripts/limits/fo_check_eval.py --tag c1 --lists l512 --N 64 --order tail
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402


def load_check(tag: str, name: str, N: int, order: str, from_N: int = 0):
    """The checked hypotheses of a list; ``from_N``: read the file of a larger N and keep the first N of each scan
    (the same hypotheses: the order of the list does not depend on N)."""
    import glob
    import pandas as pd
    files = sorted(glob.glob(str(L.OUT / 'check' / f'{tag}-{name}-n{from_N or N}-{order}.part*of*.npz')))
    if not files:
        raise FileNotFoundError(f'{tag}-{name}-n{from_N or N}-{order}')
    dfs = []
    for f in files:
        z = np.load(f)
        dfs.append(pd.DataFrame({k: z[k] for k in z.files if k != 'prm'}))
    h = pd.concat(dfs, ignore_index=True)
    return h[h['rank'] < N].reset_index(drop=True)


def tail_threshold(v, N: int, p_query: float = 1e-3, q_u: float = 0.99) -> float:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    u = float(np.quantile(v, q_u))
    beta = float((v[v > u] - u).mean())
    return u + beta * math.log(N * (1 - q_u) / p_query)


def labelled(h, d, Q, in_map: bool):
    """Per hypothesis: distance of the refined pose to the truth (ORACLE) and the class."""
    te = np.full(len(h), np.inf)
    re = np.full(len(h), np.inf)
    for i, g in h.groupby('i'):
        T = Q[str(d.uid[i])]['T']
        t = g[['tx', 'ty', 'tz']].to_numpy()
        te[g.index] = np.linalg.norm(t - T[:3, 3], axis=1)
        if in_map:
            from ellipse_recog.geometry import rotation_angle_deg
            Rs = g[[f'R{j}' for j in range(9)]].to_numpy().reshape(-1, 3, 3)
            re[g.index] = [rotation_angle_deg(R.T @ T[:3, :3]) for R in Rs]
    h = h.assign(te=te, re=re)
    if in_map:
        h['cls'] = np.where((h.te <= L.FOUND_M) & (h.re <= L.FOUND_DEG), 'found',
                            np.where(h.te > L.WRONG_M, 'wrong', 'near'))
    else:
        h['cls'] = 'wrong'
    return h


def with_ref(d, kind: str, ref: str = 'l512'):
    """The reference's class per scan (from the pass with the reference, ``<ref>-<kind>.csv``) for list variants
    that were run without it."""
    import pandas as pd
    if 'ref_cls' in d.columns:
        return d
    r = pd.read_csv(L.OUT / 'runs' / f'{ref}-{kind}.csv')[['uid', 'ref_cls']]
    out = d.merge(r, on='uid', how='left')
    assert len(out) == len(d) and (out.uid.values == d.uid.values).all()
    return out


def cnt_of(s) -> str:
    v = s.value_counts()
    return f"{v.get('found', 0)} / {v.get('near', 0)} / {v.get('wrong', 0)} / {v.get('none', 0)}"


def choose(h, score: str):
    """The answer of each scan: the hypothesis with the highest score."""
    idx = h.groupby('i')[score].idxmax()
    return h.loc[idx.values].set_index('i')


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='c1')
    ap.add_argument('--lists', default='l512')
    ap.add_argument('--N', type=int, default=64)
    ap.add_argument('--order', default='tail')
    ap.add_argument('--score', default='score2')
    ap.add_argument('--guards', nargs='*', default=[])
    ap.add_argument('--from-N', type=int, default=0, help='read the check files of this N (keep the first N)')
    a = ap.parse_args()
    d = with_ref(pd.read_csv(L.OUT / 'runs' / f'{a.lists}-tune.csv'), 'tune')
    Q = {q['uid']: q for q in L.queries('tune')}
    h = labelled(load_check(a.tag, f'{a.lists}-tune', a.N, a.order, a.from_N), d, Q, True)
    hc = labelled(load_check(a.tag, f'{a.lists}-tune-ctl', a.N, a.order, a.from_N), d, Q, False)
    sc = a.score
    # thresholds: control (all false) and in-map false hypotheses (beyond 15 m), the larger of the two
    thr_all = max(tail_threshold(hc[sc], a.N), tail_threshold(h[sc][h.te > L.WRONG_M], a.N))
    half = lambda frame, k: frame[(frame.i % 2) == k]                                    # noqa: E731
    thr_half = {k: max(tail_threshold(half(hc, 1 - k)[sc], a.N),
                       tail_threshold(half(h, 1 - k)[sc][half(h, 1 - k).te > L.WRONG_M], a.N)) for k in (0, 1)}
    ans = choose(h, sc)
    ctl = choose(hc, sc)
    rows = []
    for i, r in enumerate(d.itertuples()):
        row = dict(uid=r.uid, s=r.s, near_map_m=r.near_map_m, ref_cls=r.ref_cls)
        if i in ans.index:
            x = ans.loc[i]
            row.update(chk_score=float(x[sc]), chk_cls_first=x.cls, chk_te=float(x.te), chk_re=float(x.re),
                       chk_rank=int(x['rank']), chk_c08=int(x.c08),
                       chk_x=float(x.tx), chk_y=float(x.ty), chk_yaw=float(math.atan2(x.R3, x.R0)))
            row['true_in_N'] = int((h[h.i == i].cls == 'found').any())
        else:
            row.update(chk_score=-np.inf, chk_cls_first='none', true_in_N=0)
        if i in ctl.index:
            y = ctl.loc[i]
            row.update(ctl_score=float(y[sc]), ctl_x=float(y.tx), ctl_y=float(y.ty),
                       ctl_yaw=float(math.atan2(y.R3, y.R0)))
        else:
            row['ctl_score'] = -np.inf
        for lab, thr in (('all', thr_all), ('half', thr_half[i % 2])):
            acc = row['chk_score'] > thr
            row[f'chk_{lab}'] = row['chk_cls_first'] if acc else 'none'
            row[f'ctl_{lab}'] = 'wrong' if row['ctl_score'] > thr else 'none'
            row[f'union_{lab}'] = r.ref_cls if r.ref_cls != 'none' else row[f'chk_{lab}']
        rows.append(row)
    df = pd.DataFrame(rows)
    out = L.TABLES / f'fo-f2b-{a.tag}-{a.lists}-n{a.N}-{a.order}-{sc}.csv'
    df.to_csv(out, index=False)

    def cnt(col):
        v = df[col].value_counts()
        return f"{v.get('found', 0)} / {v.get('near', 0)} / {v.get('wrong', 0)} / {v.get('none', 0)}"
    lines = [f'## Check {a.tag}, lists {a.lists}, N {a.N}, order {a.order}, score {sc} (tuning part, {len(df)} scans)', '',
             f'Thresholds (tail rule 1e-3): all tuning scans {thr_all:.2f}; halves {thr_half[0]:.2f} (even, from odd) / '
             f'{thr_half[1]:.2f} (odd, from even). Largest control score: {hc[sc].max():.2f}; largest in-map false '
             f'(beyond 15 m): {h[sc][h.te > L.WRONG_M].max():.2f}.', '',
             f'ORACLE: true place among the N: {int(df.true_in_N.sum())}; first after the check: '
             f"{int((df.chk_cls_first == 'found').sum())}.", '',
             '| Rule | found / near / wrong place / refused | control acceptances |', '|---|---|---|',
             f'| reference with object check | {cnt("ref_cls")} | |',
             f"| check, threshold of all scans | {cnt('chk_all')} | {int((df.ctl_all == 'wrong').sum())} |",
             f"| check, half-split thresholds | {cnt('chk_half')} | {int((df.ctl_half == 'wrong').sum())} |",
             f"| union (reference, else check), all | {cnt('union_all')} | {int((df.ctl_all == 'wrong').sum())} |",
             f"| union, half-split | {cnt('union_half')} | {int((df.ctl_half == 'wrong').sum())} |", '']
    for kind in a.guards:                              # guard sets with the threshold of all tuning scans
        dg = with_ref(pd.read_csv(L.OUT / 'runs' / f'{a.lists}-{kind}.csv'), kind)
        Qg = {q['uid']: q for q in L.queries(kind)}
        in_map = kind != 'gse'
        hg = labelled(load_check(a.tag, f'{a.lists}-{kind}', a.N, a.order, a.from_N), dg, Qg, in_map)
        ag = choose(hg, sc)
        rows_g = []
        for i, r in enumerate(dg.itertuples()):
            acc = i in ag.index and float(ag.loc[i][sc]) > thr_all
            chk = ag.loc[i].cls if acc else 'none'
            rg = dict(uid=r.uid, ref_cls=r.ref_cls, chk=chk, union=r.ref_cls if r.ref_cls != 'none' else chk,
                      chk_score=float(ag.loc[i][sc]) if i in ag.index else -np.inf)
            if i in ag.index:
                y = ag.loc[i]
                rg.update(chk_x=float(y.tx), chk_y=float(y.ty), chk_yaw=float(math.atan2(y.R3, y.R0)),
                          chk_cls_first=y.cls)
            rows_g.append(rg)
        g = pd.DataFrame(rows_g)
        g.to_csv(L.TABLES / f'fo-f2b-{a.tag}-{a.lists}-n{a.N}-{a.order}-{sc}-{kind}.csv', index=False)
        lines += [f'Guard {kind} ({len(g)} scans), threshold of all tuning scans: reference {cnt_of(g.ref_cls)}; check '
                  f'{cnt_of(g.chk)}; union {cnt_of(g.union)} (found / near / wrong place / refused); largest score '
                  f'{g.chk_score.max():.2f}.', '']
    (L.OUT / f'fo-f2b-{a.tag}-{a.lists}-n{a.N}-{a.order}-{sc}.md').write_text('\n'.join(lines) + '\n')
    (L.OUT / f'fo-f2b-{a.tag}-{a.lists}-n{a.N}-{a.order}-{sc}.json').write_text(
        json.dumps(dict(thr_all=thr_all, thr_half=thr_half, N=a.N, order=a.order, score=sc), indent=1))
    print('\n'.join(lines))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
