"""Tables and figures of the development flights (agent "devrun", docs/aerial_dev.md). Reads only the per-query result
files; recounts every number.

    env -u PYTHONPATH uv run python scripts/aerial/dv_table.py AMtown02 AMvalley01 [--fig]

Writes data/work/demos/aerial_dev/results/dv-<seq>-perquery.csv (one row per query: ours and the baseline, with the
labels), dv-summary.csv (one row per flight, method, rule), dv-bands.csv, and prints the tables of the report in
Markdown. ``--fig``: data/work/demos/aerial_dev/fig/dv_<seq>_map.png (where each method finds its queries).
Outcome of an accepted answer: found = the answer is the true place (10 m, 5 deg); wrong = more than 50 m from the
truth; near = the rest; control = any answer on the not-in-map control.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tomllib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

AR = f'{DC.AER}/results'
KS = (20, 50, 100, 300)
RULES = (('one', 'one_view', 'past'), ('causal', 'causal', 'past'), ('later', 'later', 'both'))
BANDS = [0, 60, 90, 120, 150, 1e9]


def outcome(df, acc):
    a = df[acc].astype(bool)
    return dict(found=int((a & df.true_first).sum()), near=int((a & ~df.true_first & (df.te <= 50)).sum()),
                wrong=int((a & ~df.true_first & (df.te > 50)).sum()), none=int((~a).sum()))


def ours_perquery(seq, run):
    p, b = (pd.read_csv(f'{DC.RES}/ni-{run}-s0-{d}.csv') for d in ('past', 'both'))
    pc, bc = (pd.read_csv(f'{DC.RES}/ni-{run}-s0-{d}-nim.csv') for d in ('past', 'both'))
    assert (p.frame.values == b.frame.values).all() and (p.frame.values == pc.frame.values).all()
    L = np.load(f'{DC.RES}/pc-hyp1000-{run}-g512-s0-ordnfa.npz')
    G = np.load(f'{DC.RES}/pc-hyp1000-g2-{run}-s0-rts.npz')
    eng = pd.read_csv(f'{DC.RES}/{run}-g512-s0.csv').set_index('frame')
    rows = []
    for k, f in enumerate(p.frame.values):
        R, t, s = seq.truth(int(f), DC.HEIGHT)                       # ORACLE
        h = DC.heading(R)
        d0 = float(np.hypot(*(L['t'][k, 0, :2] - t)))
        a0 = abs((math.degrees(L['head'][k, 0] - h) + 180) % 360 - 180)
        e = seq.enu(int(f))
        rows.append(dict(frame=int(f), east=float(e[0]), north=float(e[1]), agl=seq.agl(int(f)),
                         first_count=bool(d0 <= 10 and a0 <= 5), dx=float(G['t'][k, 0, 0] - t[0]),
                         dy=float(G['t'][k, 0, 1] - t[1]), engine_s=float(eng.loc[f, 'engine_ms']) / 1e3))
    df = pd.DataFrame(rows)
    df['true_in_300'] = p.true_in_300.values
    df['true_first'] = p.true_first.values
    df['te'], df['re'], df['score2'] = p.te.values, p.re.values, p.score2.values
    df['one_view'] = p.one_view.values
    df['causal'] = p.accepted.values
    df['later'] = b.accepted.values
    df['partner_past'], df['gap_past'] = p.partner.values, p.partner_gap.values
    df['partner_both'], df['gap_both'] = b.partner.values, b.partner_gap.values
    df['ctrl_one_view'], df['ctrl_causal'], df['ctrl_later'] = pc.one_view.values, pc.accepted.values, bc.accepted.values
    df['ctrl_score2'] = pc.score2.values
    return df


def lr_perquery(seq):
    p = f'{DC.RES}/lr-{seq.name}-megaloc_black_r24-lg.csv'
    if not os.path.exists(p):
        return None, None
    d = pd.read_csv(p)
    rc = pd.read_csv(f'{DC.RES}/lr-recall-{seq.name}.csv')
    rc = rc[(rc.variant == 'megaloc_black_r24') & (rc.km2 == rc.km2.max())].set_index('frame')   # the whole map
    out = pd.DataFrame({'frame': rc.index.values})
    for k in (1, 5, 20, 100, 300):
        out[f'lr_r@{k}'] = rc[f'r@{k}'].values
    for K in KS:
        x = d[d.K == K].set_index('frame').loc[out.frame]
        for c in ('accepted', 'found', 'near', 'wrong_place', 'true_in_K', 'ctrl_accepted', 'score_best', 'ms_matching'):
            out[f'lr{K}_{c}'] = x[c].values
    return out, d


def side_of_split(e, n):
    sp = tomllib.load(open(f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}'
                           '/configs/aerial/split.toml', 'rb'))['split']
    u = e * sp['ax'] + n * sp['ay']
    return np.where(u < sp['line'] - sp['margin'], 'tune side', np.where(u > sp['line'] + sp['margin'],
                                                                       'held-out side', 'margin'))


def summary_rows(name, df, lr):
    S = []
    n = len(df)
    base = dict(flight=name, queries=n)
    S.append(dict(base, method='ours', rule='lists', true_in_300=int(df.true_in_300.sum()),
                  first_count=int(df.first_count.sum()), first_check=int(df.true_first.sum())))
    for r, col, _ in RULES:
        o = outcome(df, col)
        S.append(dict(base, method='ours', rule=r, **o, control=int(df[f'ctrl_{"one_view" if r == "one" else r}'].sum())))
    if lr is not None:
        S.append(dict(base, method='baseline', rule='recall', **{f'r@{k}': int(lr[f'lr_r@{k}'].sum())
                                                                 for k in (1, 5, 20, 100, 300)}))
        for K in KS:
            a = lr[f'lr{K}_accepted'].astype(bool)
            S.append(dict(base, method='baseline', rule=f'K={K}', found=int(lr[f'lr{K}_found'].sum()),
                          near=int(lr[f'lr{K}_near'].sum()), wrong=int(lr[f'lr{K}_wrong_place'].sum()),
                          none=int((~a).sum()), control=int(lr[f'lr{K}_ctrl_accepted'].sum()),
                          true_in_K=int(lr[f'lr{K}_true_in_K'].sum()),
                          ms_median=float(lr[f'lr{K}_ms_matching'].median())))
    return S


def fmt(o):
    return f"{o['found']} / {o['near']} / {o['wrong']} / {o['none']}"


def amtown01_refs():
    """Our stored AMtown01 numbers: tune with the frozen threshold (in-sample) and held-out; the baseline held-out."""
    out = {}
    for part, tag in (('tune', 'tune-frozen'), ('held-out', 'report')):
        p, b = (pd.read_csv(f'{AR}/ni-{tag}-s0-{d}.csv') for d in ('past', 'both'))
        pc, bc = (pd.read_csv(f'{AR}/ni-{tag}-s0-{d}-nim.csv') for d in ('past', 'both'))
        df = pd.DataFrame(dict(true_first=p.true_first, te=p.te, one_view=p.one_view, causal=p.accepted,
                               later=b.accepted))
        out[part] = dict(queries=len(p), true_in_300=int(p.true_in_300.sum()), first_check=int(p.true_first.sum()),
                         one=outcome(df, 'one_view'), causal=outcome(df, 'causal'), later=outcome(df, 'later'),
                         ctrl=(int(pc.one_view.sum()), int(pc.accepted.sum()), int(bc.accepted.sum())))
    lr = pd.read_csv(f'{AR}/lr-report-megaloc_black_r24-lg.csv')
    rc = pd.read_csv(f'{AR}/lr-recall-report.csv')
    rc = rc[(rc.variant == 'megaloc_black_r24') & (rc.km2 == 2460)]
    out['lr_held-out'] = dict(recall=[int(rc[f'r@{k}'].sum()) for k in (1, 5, 20, 100, 300)],
                              K={K: dict(found=int(x.found.sum()), near=int(x.near.sum()), wrong=int(x.wrong_place.sum()),
                                         none=int((~x.accepted).sum()), control=int(x.ctrl_accepted.sum()))
                                 for K, x in lr.groupby('K')})
    return out


def figure(name, df, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    have_lr = 'lr100_found' in df
    cat = np.full(len(df), 'neither', object)
    o, b = df.causal.astype(bool) & df.true_first.astype(bool), (df.lr100_found.astype(bool) if have_lr
                                                                 else np.zeros(len(df), bool))
    cat[o & b], cat[o & ~b], cat[~o & b] = 'both', 'ours only', 'baseline only'
    style = {'both': ('#2a78d6', 'o'), 'ours only': ('#eb6834', 's'), 'baseline only': ('#1baf7a', '^'),
             'neither': ('#b5b4ae', 'x')}
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    ax.plot(df.east, df.north, '-', color='#d9d8d3', lw=1, zorder=0)
    for c in ('neither', 'baseline only', 'ours only', 'both'):
        m = cat == c
        col, mk = style[c]
        ax.scatter(df.east[m], df.north[m], s=22, c=col, marker=mk, lw=1 if mk == 'x' else 0.6,
                   edgecolors='white' if mk != 'x' else None, label=f'{c} ({int(m.sum())})', zorder=2)
    ax.set_aspect('equal')
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    ax.set_title(f'{name}: queries found by ours (causal) and the baseline (K = 100)')
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc='best', fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--fig', action='store_true')
    a = ap.parse_args()
    allS, bands = [], []
    for name in a.seqs:
        seq = DC.make_seq(name)
        run = f'dv-{name}-t12'
        df = ours_perquery(seq, run)
        lr, _ = lr_perquery(seq)
        if lr is not None:
            df = df.merge(lr, on='frame', how='left')
        df['side_amtown01_split'] = side_of_split(df.east.values, df.north.values) if name.startswith('AMtown') else ''
        df['agl_band'] = pd.cut(df.agl, BANDS, right=False, labels=['<60', '60-90', '90-120', '120-150', '>=150'])
        if name.startswith('VPAIR'):
            df['segment'] = seq.segment[df.frame.values]
        cp = f'{DC.RES}/dv-{name}-corners.csv'
        if os.path.exists(cp):
            df = df.merge(pd.read_csv(cp).drop(columns=['agl']), on='frame', how='left')
        df.to_csv(f'{DC.RES}/dv-{name}-perquery.csv', index=False)
        S = summary_rows(name, df, lr if lr is not None else None)
        allS += S
        # ---- print the tables of this flight
        print(f'\n### {name} ({len(df)} queries)\n')
        r0 = S[0]
        print(f"Ours: true place in the best 300 {r0['true_in_300']}, first after vote and count {r0['first_count']}, "
              f"first after the second check {r0['first_check']}")
        for s in S[1:4]:
            print(f"  {s['rule']}: found / near / wrong / no answer {fmt(s)}, control answers {s['control']}")
        print(f"  answerable by two views: earlier {int((df.partner_past >= 0).sum())}, later allowed "
              f"{int((df.partner_both >= 0).sum())}; partner gap median earlier {df.gap_past[df.partner_past >= 0].median()}"
              f", later allowed {df.gap_both[df.partner_both >= 0].abs().median()}")
        g = json.load(open(f'{DC.RES}/ni-{run}-s0.json'))
        st = np.load(f'{DC.RES}/g2-stats-{run}-s0-rts.npz')
        print(f"  time per query: engine median {df.engine_s.median():.2f} s (90% {df.engine_s.quantile(0.9):.2f} s), "
              f"second check {np.mean(st['ms']) * 300 / 1e3:.2f} s (300 x {np.mean(st['ms']):.2f} ms mean, one thread), "
              f"decision {g['decision_seconds'] / len(df) * 1e3:.1f} ms")
        f = df.causal.astype(bool) & df.true_first.astype(bool)
        if f.any():
            print(f"  found answers (causal): position error median {df.te[f].median():.2f} m, heading "
                  f"{df.re[f].median():.2f} deg; error vector (answer - truth) median east {df.dx[f].median():+.2f} m, "
                  f"north {df.dy[f].median():+.2f} m")
        if lr is not None:
            rr = S[4]
            print(f"Baseline: tile recall @1/5/20/100/300 {rr['r@1']} / {rr['r@5']} / {rr['r@20']} / {rr['r@100']} / "
                  f"{rr['r@300']}")
            for s in S[5:]:
                print(f"  {s['rule']}: found / near / wrong / no answer {fmt(s)}, control {s['control']}, true in K "
                      f"{s['true_in_K']}, matching median {s['ms_median'] / 1e3:.2f} s")
            o, b = f, df.lr100_found.astype(bool)
            print(f"Overlap K = 100 against ours causal: both {int((o & b).sum())}, baseline only {int((~o & b).sum())}, "
                  f"ours only {int((o & ~b).sum())}, neither {int((~o & ~b).sum())}, union {int((o | b).sum())}")
        # diagnosis: misses of the causal rule
        miss = ~f
        print(f"Diagnosis of the {int(miss.sum())} misses (causal): true place not in the best 300 "
              f"{int((miss & ~df.true_in_300).sum())}; in the best 300 but not first after the check "
              f"{int((miss & df.true_in_300 & ~df.true_first).sum())}; first after the check but refused "
              f"{int((miss & df.true_first).sum())}")
        if 'share_d5k' in df:
            print(f"Corners found again at the true pose (3 m): d5k {df.share_d5k.mean():.3f} (chance "
                  f"{df.chance_d5k.mean():.3f}), d12k {df.share_d12k.mean():.3f} (chance {df.chance_d12k.mean():.3f})")
        if 'land_share' in df:
            df['land_band'] = pd.cut(df.land_share, [0, 0.25, 0.5, 0.75, 1.01], right=False,
                                     labels=['<0.25', '0.25-0.5', '0.5-0.75', '>=0.75'])
        key = ('agl_band' if name.startswith('AMvalley') else 'segment' if name.startswith('VPAIR') else
               'land_band' if name.startswith('HK') else 'side_amtown01_split')
        for v, x in df.groupby(key, observed=True):
            fo = x.causal.astype(bool) & x.true_first.astype(bool)
            row = dict(flight=name, by=key, value=str(v), queries=len(x), agl_median=float(x.agl.median()),
                       true_in_300=int(x.true_in_300.sum()), first_check=int(x.true_first.sum()),
                       one_view_found=int((x.one_view.astype(bool) & x.true_first.astype(bool)).sum()),
                       causal_found=int(fo.sum()), later_found=int((x.later.astype(bool) & x.true_first.astype(bool)).sum()),
                       wrong=int(((x.later.astype(bool) | x.causal.astype(bool)) & (x.te > 50)).sum()))
            if lr is not None:
                row.update(lr100_found=int(x.lr100_found.sum()), lr300_found=int(x.lr300_found.sum()),
                           lr_r100=int(x['lr_r@100'].sum()))
            if 'share_d5k' in x:
                row.update(share_d5k=float(x.share_d5k.mean()), chance_d5k=float(x.chance_d5k.mean()))
            bands.append(row)
        if a.fig:
            os.makedirs(f'{DC.DEV}/fig', exist_ok=True)
            figure(name, df, f'{DC.DEV}/fig/dv_{name}_map.png')
    pd.DataFrame(allS).to_csv(f'{DC.RES}/dv-summary.csv', index=False)
    bd = pd.DataFrame(bands)
    bd.to_csv(f'{DC.RES}/dv-bands.csv', index=False)
    print('\n' + bd.to_string(index=False))
    ref = amtown01_refs()
    print('\nAMtown01 (stored files):')
    for part in ('tune', 'held-out'):
        r = ref[part]
        print(f"  ours {part}: {r['queries']} queries, true in 300 {r['true_in_300']}, first after check "
              f"{r['first_check']}; one {fmt(r['one'])}, causal {fmt(r['causal'])}, later {fmt(r['later'])}; control "
              f"{r['ctrl']}")
    r = ref['lr_held-out']
    print(f"  baseline held-out: recall {r['recall']}; " + '; '.join(f"K={K} {fmt(v)} ctrl {v['control']}"
                                                                    for K, v in r['K'].items()))


if __name__ == '__main__':
    main()
