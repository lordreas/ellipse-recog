"""Tables of docs/paper_tables.md from the rows of rows.py (data/work/demos/paper_tables/rows/).

Classes of an answer (acc): found = te <= 2 m and re <= 5 deg; wrong = te > 15 m; near = every other answer of an own
query; control answer = any answer to a control query. Counts: all own queries; overlap = queries whose scan overlap
with the map is at least 20% (docs/eval_overlap.md); revisit = queries with a map entry within 5 m (true positions).
Output: data/work/demos/paper_tables/tables.md and tables.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

OUT = Path(__file__).resolve().parents[2] / 'data' / 'work' / 'demos' / 'paper_tables'
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
SNAME = {'kgl': 'KITTI global loc.', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
OURS = ('ours_uf', 'ours_ufa')
BASES = ('bevplace', 'egonn', 'imlpr', 'unilgl', 'unilgl_j10', 'sc', 'std', 'btc', 'segmap_native', 'segmap_same',
         'segmap_j10')
MNAME = {'ours_uf': 'Ours, single scan', 'ours_ufa': 'Ours, accumulation', 'bevplace': 'BEVPlace++',
         'egonn': 'EgoNN', 'imlpr': 'ImLPR', 'unilgl': 'UniLGL', 'unilgl_j10': 'UniLGL, 10 scans',
         'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC', 'segmap_native': 'SegMap native',
         'segmap_same': 'SegMap, same data', 'segmap_j10': 'SegMap, 10 scans'}
COUNTS = ('all', 'ov', 'rev')
PREC = (1.0, 0.999, 0.99)


def load(s, m):
    f = OUT / 'rows' / f'{s}_{m}.parquet'
    return pd.read_parquet(f) if f.exists() else None


def classes(d, acc=None):
    acc = d['acc'].to_numpy(bool) if acc is None else acc
    own = d['own'].to_numpy(bool)
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    found = acc & own & (te <= 2.0) & (re <= 5.0)
    wrong = acc & own & (te > 15.0)
    near = acc & own & ~found & ~wrong
    return own, found, near, wrong, acc & ~own


def mask(d, c):
    own = d['own'].to_numpy(bool)
    if c == 'all':
        return own
    if c == 'ov':
        return own & (d['ov'].fillna(0).to_numpy() >= 0.2)
    return own & (d['dmin'].fillna(np.inf).to_numpy() <= 5.0)


def cp_upper(k, n, conf=0.95):
    """Exact one-sided upper bound (Clopper-Pearson) of a rate with k events in n trials."""
    if n == 0:
        return float('nan')
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def counts(d, acc=None):
    own, found, near, wrong, ctl = classes(d, acc)
    r = dict(queries=int(own.sum()), control_queries=int((~own).sum()), control=int(ctl.sum()))
    for c in COUNTS:
        k = mask(d, c)
        r[c] = dict(n=int(k.sum()), found=int((found & k).sum()), near=int((near & k).sum()),
                    wrong=int((wrong & k).sum()), recall=100.0 * (found & k).sum() / max(k.sum(), 1))
    return r


def r_at_precision(d, near_false=False):
    """Recall over all own queries at precision >= p, score swept over every row with a finite score (ties are one
    step). right = te <= 2 m and re <= 5 deg (own); false = own beyond 15 m or any control row; near (2-15 m or a
    turned answer within 15 m) is neither right nor false, or false with near_false."""
    own = d['own'].to_numpy(bool)
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    sc = d['sc'].to_numpy(float)
    right = own & (te <= 2.0) & (re <= 5.0)
    false = (own & (te > 15.0)) | ~own
    if near_false:
        false = false | (own & ~right)
    ok = np.isfinite(sc)
    sc, right, false = sc[ok], right[ok], false[ok]
    o = np.argsort(-sc, kind='stable')
    sc, right, false = sc[o], right[o], false[o]
    if not len(sc):
        return {p: 0.0 for p in PREC}
    last = np.r_[sc[1:] != sc[:-1], True]               # end of a tie group
    tp, fp = np.cumsum(right)[last], np.cumsum(false)[last]
    prec = tp / np.maximum(tp + fp, 1)
    n = int(own.sum())
    out = {}
    for p in PREC:
        okp = (prec >= p - 1e-12) & ((tp + fp) > 0)
        # precision of the first steps: only the prefix counts for 100% (stop at the first false answer)
        if p == 1.0:
            first = np.flatnonzero(fp > 0)
            k = first[0] if len(first) else len(tp)
            out[p] = 100.0 * (tp[k - 1] if k > 0 else 0) / n
        else:
            out[p] = 100.0 * (tp[okp].max() if okp.any() else 0) / n
    return out


def pose_err(d):
    own, found, *_ = classes(d)
    te, re = d['te'].to_numpy(float)[found], d['re'].to_numpy(float)[found]
    if not len(te):
        return None
    return dict(n=int(len(te)), te50=float(np.median(te)), te90=float(np.percentile(te, 90)),
                re50=float(np.median(re)), re90=float(np.percentile(re, 90)))


def fmt(x, nd=1):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:,.{nd}f}'


def verdict(ours, base, c, near_false=False):
    """ours restricted to the base's own and control queries. Found: ahead / par / behind with |diff| <= 2% of the
    counted queries as on par. False answers (wrong among the counted + control answers; with near_false also near):
    strict (fewer / equal / more) and the 2% rule."""
    key = ['own', 'seq', 'frame']
    o = ours.merge(base[key], on=key, how='inner')
    ro, rb = counts(o), counts(base)
    n = rb[c]['n']
    df = ro[c]['found'] - rb[c]['found']
    fo = ro[c]['wrong'] + ro['control'] + (ro[c]['near'] if near_false else 0)
    fb = rb[c]['wrong'] + rb['control'] + (rb[c]['near'] if near_false else 0)
    tol = 0.02 * n
    vf = 'par' if abs(df) <= tol else ('ahead' if df > 0 else 'behind')
    vx = 'par' if fo == fb else ('ahead' if fo < fb else 'behind')
    vx2 = 'par' if abs(fo - fb) <= tol else ('ahead' if fo < fb else 'behind')
    return dict(n=n, found_ours=ro[c]['found'], found_base=rb[c]['found'], false_ours=fo, false_base=fb,
                v_found=vf, v_false=vx, v_false_2pct=vx2)


def main():
    R = {}
    L = []
    rows = {(s, m): load(s, m) for s in SETS for m in OURS + BASES}
    missing = [f'{MNAME[m]} on {SNAME[s]}' for (s, m), d in rows.items() if d is None]

    # 1 / 2 main table (near as false: the column False with near)
    L.append('\n### 1-2. Main table (near not false / near false)\n')
    L.append('Per row: found / near / wrong among all own queries; control answers of control queries; False = wrong '
             '+ control answers; False with near = near + wrong + control answers; recall % with found / counted for '
             'all queries, overlap >= 20%, map entry within 5 m. Near counted as false changes only the two False '
             'columns (found and recall stay).')
    for s in SETS:
        L.append(f'\n**{SNAME[s]}**\n')
        L.append('| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | '
                 'Recall overlap | Recall revisit |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for m in OURS + BASES:
            d = rows[(s, m)]
            if d is None:
                L.append(f'| {MNAME[m]} | not run | | | | | | | |')
                continue
            r = counts(d)
            R.setdefault('counts', {})[f'{s}/{m}'] = r
            a = r['all']
            fal = a['wrong'] + r['control']
            L.append(f"| {MNAME[m]} | {r['queries']:,} | {a['found']:,} / {a['near']:,} / {a['wrong']:,} | "
                     f"{r['control']} of {r['control_queries']:,} | {fal:,} | {fal + a['near']:,} | "
                     f"{a['recall']:.1f} ({a['found']:,} / {a['n']:,}) | "
                     f"{r['ov']['recall']:.1f} ({r['ov']['found']:,} / {r['ov']['n']:,}) | "
                     f"{r['rev']['recall']:.1f} ({r['rev']['found']:,} / {r['rev']['n']:,}) |")

    # 3 Clopper-Pearson
    L.append('\n### 3. Upper 95% bound of the false-answer rates (exact, one-sided, Clopper-Pearson)\n')
    L.append('Per cell: false answers k; bound of k / (queries + control queries) in per mille; bound of k / answers '
             '(1 - precision) in %. Left: false = wrong + control; right: near also false.')
    L.append('\n| Method | ' + ' | '.join(SNAME[s] for s in SETS) + ' |')
    L.append('|---|' + '---|' * len(SETS))
    for m in OURS + BASES:
        cells = []
        for s in SETS:
            d = rows[(s, m)]
            if d is None:
                cells.append('not run')
                continue
            own, found, near, wrong, ctl = classes(d)
            nq = len(d)
            ans = int((d['acc']).sum())
            k1 = int(wrong.sum() + ctl.sum())
            k2 = k1 + int(near.sum())
            u1q, u1a = cp_upper(k1, nq), cp_upper(k1, ans)
            u2q, u2a = cp_upper(k2, nq), cp_upper(k2, ans)
            R.setdefault('cp', {})[f'{s}/{m}'] = dict(k=k1, k_near=k2, n=nq, answers=ans, uq=u1q, ua=u1a, uq_near=u2q,
                                                      ua_near=u2a)
            cells.append(f'{k1}: {1e3 * u1q:.2f}‰, {fmt(100 * u1a, 2)}% · {k2:,}: {1e3 * u2q:.1f}‰, {fmt(100 * u2a)}%')
        L.append(f'| {MNAME[m]} | ' + ' | '.join(cells) + ' |')

    # 4 recall at precision
    for near_false in (False, True):
        L.append(f"\n### 4{'b' if near_false else 'a'}. Recall (all queries) at 100 / 99.9 / 99% precision"
                 f"{', near counted as false' if near_false else ''}\n")
        L.append('Precision = found / (found + false) over the answers above the swept threshold; false = wrong + '
                 'control answers' + (' + near.' if near_false else '; near answers count as neither.'))
        L.append('\n| Method | ' + ' | '.join(SNAME[s] for s in SETS) + ' |')
        L.append('|---|' + '---|' * len(SETS))
        for m in OURS + BASES:
            cells = []
            for s in SETS:
                d = rows[(s, m)]
                if d is None:
                    cells.append('not run')
                    continue
                r = r_at_precision(d, near_false)
                R.setdefault('rp_near' if near_false else 'rp', {})[f'{s}/{m}'] = r
                cells.append(' / '.join(f'{r[p]:.1f}' for p in PREC))
            L.append(f'| {MNAME[m]} | ' + ' | '.join(cells) + ' |')

    # 5 pose error
    L.append('\n### 5. Pose error of the found answers\n')
    L.append('Per cell: translation median / 90% value (m); rotation median / 90% value (deg, full 3-D angle).')
    L.append('\n| Method | ' + ' | '.join(SNAME[s] for s in SETS) + ' |')
    L.append('|---|' + '---|' * len(SETS))
    for m in OURS + BASES:
        cells = []
        for s in SETS:
            d = rows[(s, m)]
            e = None if d is None else pose_err(d)
            R.setdefault('pose', {})[f'{s}/{m}'] = e
            cells.append('not run' if d is None else ('no found answer' if e is None else
                         f"{e['te50']:.2f} / {e['te90']:.2f}; {e['re50']:.2f} / {e['re90']:.2f}"))
        L.append(f'| {MNAME[m]} | ' + ' | '.join(cells) + ' |')

    # 6 count alone, lead alone
    L.append('\n### 6. Count alone and lead alone as the decision (ours)\n')
    L.append('Per cell: found / near / wrong, c = control answers. Both = the frozen rule (S >= 3 and G >= 3); '
             'count alone = S >= 3; lead alone = G >= 3 (same map statistics, same minimum of views).')
    L.append('\n| Row | Decision | ' + ' | '.join(SNAME[s] for s in SETS) + ' |')
    L.append('|---|---|' + '---|' * len(SETS))
    for m in OURS:
        for lab, fn in (('both', lambda d: d['acc'].to_numpy(bool)),
                        ('count alone', lambda d: d['est'].notna().to_numpy() & (d['S'].to_numpy(float) >= 3)),
                        ('lead alone', lambda d: d['est'].notna().to_numpy() & (d['G'].to_numpy(float) >= 3))):
            cells = []
            for s in SETS:
                d = rows[(s, m)]
                r = counts(d, fn(d))
                R.setdefault('alone', {})[f'{s}/{m}/{lab}'] = r
                cells.append(f"{r['all']['found']:,} / {r['all']['near']:,} / {r['all']['wrong']:,}, c {r['control']}")
            L.append(f'| {MNAME[m]} | {lab} | ' + ' | '.join(cells) + ' |')

    # 7 verdicts
    sym = {'ahead': '+', 'par': '=', 'behind': '-'}
    behind = []
    for near_false in (False, True):
        for om in OURS:
            L.append(f"\n### 7{'b' if near_false else 'a'}{'1' if om == 'ours_uf' else '2'}. Verdict, {MNAME[om]} against each baseline"
                     f"{' (near counted as false)' if near_false else ''}\n")
            L.append('Per cell: found for the counts all / overlap / revisit, then false answers (strict) for the '
                     'same counts; + ours ahead, = on par, - ours behind.')
            L.append('\n| Baseline | ' + ' | '.join(SNAME[s] for s in SETS) + ' |')
            L.append('|---|' + '---|' * len(SETS))
            for b in BASES:
                cells = []
                for s in SETS:
                    if rows[(s, b)] is None:
                        cells.append('not run')
                        continue
                    vs = {c: verdict(rows[(s, om)], rows[(s, b)], c, near_false) for c in COUNTS}
                    R.setdefault('verdict' + ('_near' if near_false else ''), {})[f'{s}/{om}/{b}'] = vs
                    cells.append('F ' + ''.join(sym[vs[c]['v_found']] for c in COUNTS) + ' X '
                                 + ''.join(sym[vs[c]['v_false']] for c in COUNTS))
                    for c in COUNTS:
                        v = vs[c]
                        for kind in ('found', 'false'):
                            if v[f'v_{kind}'] == 'behind':
                                behind.append((near_false, om, b, s, c, kind, v))
                L.append(f'| {MNAME[b]} | ' + ' | '.join(cells) + ' |')
    R['behind'] = [dict(near_false=a, ours=b, base=c, set=d, count=e, kind=f, **v) for a, b, c, d, e, f, v in behind]
    R['missing'] = missing
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'tables.json').write_text(json.dumps(R, indent=1, default=float))
    print('\n'.join(L))
    print('\nBEHIND:')
    for a, b, c, d, e, f, v in behind:
        print(('near-false ' if a else '') + f'{b} vs {c} {d} {e} {f}: {v}')
    print('missing', missing)


if __name__ == '__main__':
    main()
