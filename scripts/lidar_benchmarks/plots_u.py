"""Precision-recall of the unified method U against the baselines, both rules of docs/unified_method.md; map-size
figures (docs/benchmark_plots.md, part 3). Stored results only; reads ground truth.

  plots_u.py pr [kgl klc mlc mxs nclt spires]   KITTI global localisation: set KITTI_POSES=semantic for the
                                                SemanticKITTI runs (kitti_baselines/sem); name suffix _sem
  plots_u.py mapsize

Rules (u_test_eval.py): (a) papers' rule, over the own queries with a positive (map frame within R; 5 m, MulRan loop
closure 3 m): right = answer within R, false = answer beyond R; recall = right / positives. (b) all queries: right =
pose within 2 m and 5 deg, false = an answer beyond 15 m or any answer to a control query; recall = right / own
queries. Precision = right / (right + false) (answers 2-15 m away in (b) count neither). Swept score: u_test_eval
`sc` (U: test2 score of the queries whose lead reaches delta; vote rule: count / max(count far, 1); baselines: their
score). Marker: the frozen operating point (`acc` of u_test_eval).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import u_test_eval as U  # noqa: E402

FIG = Dm.OUT / 'figures'
SEM = os.environ.get('KITTI_POSES') == 'semantic'
METHODS = ('bevplace', 'egonn', 'sc', 'std', 'btc', 'ours', 'ours_ua', 'ours_u')
STY = {'ours_u': dict(color='black', lw=2.6, ls='-', label='ours'),
       'ours_ua': dict(color='black', lw=1.8, ls='--', label='ours, accumulation'),
       'ours': dict(color='grey', lw=1.0, ls='-', label='ours, vote rule'),
       'bevplace': dict(color='tab:blue', lw=1.3, ls='-', label='BEVPlace++'),
       'egonn': dict(color='tab:orange', lw=1.3, ls='-', label='EgoNN'),
       'sc': dict(color='tab:green', lw=1.3, ls='-', label='Scan Context'),
       'std': dict(color='tab:red', lw=1.3, ls='-', label='STD'),
       'btc': dict(color='tab:purple', lw=1.3, ls='-', label='BTC')}
TITLE = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT across sessions', 'spires': 'Oxford Spires unseen site'}
R100 = []


def curve(sc, right, false, total):
    """Sweep (ties form one step): recall and precision after each score group; recall at 100% precision."""
    use = np.isfinite(sc) & (right | false)
    sc, right, false = sc[use], right[use], false[use]
    o = np.argsort(-sc, kind='stable')
    sc, right, false = sc[o], right[o], false[o]
    tp, fp = np.cumsum(right), np.cumsum(false)
    last = np.r_[sc[1:] != sc[:-1], True] if len(sc) else np.zeros(0, bool)
    tp, fp = tp[last], fp[last]
    rec, prec = tp / max(total, 1), tp / np.maximum(tp + fp, 1)
    r100 = float(rec[fp == 0].max()) if (fp == 0).any() else 0.0
    return rec, prec, r100


def draw(ax, m, rec, prec, opr, opp):
    st = dict(STY[m])
    z = 10 if m.startswith('ours') else 2
    if len(rec):
        ax.plot(np.r_[0, rec], np.r_[prec[0], prec], zorder=z, **st)
        st['label'] = None
    if np.isfinite(opp):
        ax.plot([opr], [opp], marker='o', ms=7 if m.startswith('ours') else 5, color=st['color'], ls='none',
                zorder=z + 1, label=st['label'])


def save(fig, ax, title, name):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.set_title(title)
    ax.legend(loc='lower left', fontsize=8)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', FIG / name, flush=True)


def both(bench, items, suffix=''):
    """items: (method, sc, acc, rightA, falseA, posA_total, rightB, falseB, own_total)."""
    fa, aa = plt.subplots(figsize=(5.5, 5))
    fb, ab = plt.subplots(figsize=(5.5, 5))
    for m, sc, acc, ra, fa_, na, rb, fb_, nb in items:
        for ax, r, f, n, form in ((aa, ra, fa_, na, 'a'), (ab, rb, fb_, nb, 'b')):
            rec, prec, r100 = curve(sc, r, f, n)
            tp, fp = int((acc & r).sum()), int((acc & f).sum())
            draw(ax, m, rec, prec, tp / max(n, 1), tp / (tp + fp) if tp + fp else np.nan)
            R100.append((bench + suffix, form, STY[m]['label'], n, tp, fp, round(100 * r100, 1)))
    t = TITLE[bench] + (' (SemanticKITTI poses)' if suffix == '_sem' else '')
    rad = 3 if bench == 'mlc' else 5
    save(fa, aa, f'{t}, place within {rad} m', f'u_pr_{bench}{suffix}_papers')
    save(fb, ab, f'{t}, all queries', f'u_pr_{bench}{suffix}_all')


def bench_items(bench):
    items = []
    for m in METHODS:
        fs = U.frames(bench, m)
        if not fs:
            print(bench, m, 'no run', flush=True)
            continue
        d = pd.concat(fs, ignore_index=True)
        own, acc = d['own'].to_numpy(bool), d['acc'].to_numpy(bool)
        pos = d['pos'].to_numpy(bool) & own
        te, re_, R = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
        sc = d['sc'].to_numpy(float)
        has = np.isfinite(te)                               # an answer pose exists
        pose = (te <= 2.0) & (re_ <= 5.0)
        ra, fa = pos & (te <= R), pos & has & (te > R)
        rb, fb = own & pose, (own & (te > 15.0)) | (~own & has)
        items.append((m, sc, acc, ra, fa, int(pos.sum()), rb, fb, int(own.sum())))
    return items


# ---- Oxford Spires unseen site (prep pickles of scripts/spires/tls_fair.py, rule "round 10 test 2") ---------------
def spires_items():
    sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
    import common as C
    import evaluate as E
    from ellipse_recog.geometry import pose_errors
    F = C.BENCH / 'fair'
    z = np.load(F / 'truth.npz', allow_pickle=True)
    T = dict(zip(z['uid'], z['T']))
    ROW = {'C': (18.8, 5.0, 'ours_u'), 'D': (35.9, 8.0, 'ours_ua')}          # tls_fair.ROW2_4, rows 3 and 4
    items = []
    thr = json.loads(E.THR.read_text())
    rows = lambda p: pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])  # noqa: E731
    for m in ('bevplace', 'egonn', 'sc', 'std@s3', 'btc@g03'):
        t = thr[f'{m}_sub']['threshold']
        own = E.score_rows(rows(C.RUNS / 'fair' / f'{m}_sub_own_vs_{C.FAIR_SITE}.jsonl'))
        ctl = [E.score_rows(rows(C.RUNS / 'fair' / f'{m}_sub_own_vs_{s}.jsonl'))
               for s in ('christ-church', 'keble-college', 'observatory-quarter')]
        rev = E.score_rows(rows(C.RUNS / 'tune' / f'{m}_sub_own_vs_{C.FAIR_SITE}.jsonl'))
        allc = ctl + [rev]
        n_c = sum(len(d) for d in allc)
        sc = np.r_[*[np.where(d['has'], d['score'], np.nan) for d in (own, *allc)]].astype(float)
        acc = np.r_[*[(d['has'] & (d['score'] > t)).to_numpy(bool) for d in (own, *allc)]]
        has = np.r_[*[d['has'].to_numpy(bool) for d in (own, *allc)]]
        te = np.r_[own['te'].to_numpy(float), np.full(n_c, np.inf)]
        re_ = np.r_[own['re'].to_numpy(float), np.full(n_c, np.inf)]
        isown = np.r_[np.ones(len(own), bool), np.zeros(n_c, bool)]
        ra, fa = isown & has & (te <= 5), isown & has & (te > 5)
        rb, fb = isown & (te <= 2) & (re_ <= 5), (isown & has & (te > 15)) | (~isown & has)
        items.append((m.split('@')[0], sc, acc, ra, fa, len(own), rb, fb, len(own)))
    for var, (th, de, m) in ROW.items():
        sc, acc, ra, fa, rb, fb, isown = [], [], [], [], [], [], []
        for r in pd.read_pickle(F / f'prep_{var}.pkl'):
            o = r['form'] == 'own'
            isown.append(o)
            if not r['k']:
                sc.append(np.nan); acc.append(False); ra.append(False); fa.append(False)  # noqa: E702
                rb.append(False); fb.append(False)  # noqa: E702
                continue
            s = r['c'][:, 0] - r['ch'][:, 0]
            i = int(np.argmax(s))
            far = np.hypot(*(r['t'][:, :2] - r['t'][i, :2]).T) > 5.0
            far[i] = False
            gap = s[i] - (s[far].max() if far.any() else 0.0)
            sc.append(float(s[i]) if gap >= de else np.nan)
            acc.append(bool(s[i] >= th and gap >= de))
            if o:
                P = np.eye(4)
                P[:3, :3], P[:3, 3] = np.asarray(r['R'][i]), np.asarray(r['t'][i])
                Lv = np.eye(4)
                Lv[:3, :3] = np.asarray(r['Rlev'])
                te, rr = pose_errors(P @ Lv, T[r['uid']])
            else:
                te, rr = np.inf, np.inf
            ra.append(o and te <= 5); fa.append(o and te > 5)  # noqa: E702
            rb.append(o and te <= 2 and rr <= 5); fb.append((o and te > 15) or not o)  # noqa: E702
        a = [np.asarray(x) for x in (sc, acc, ra, fa, rb, fb, isown)]
        n = int(a[6].sum())
        items.append((m, a[0].astype(float), a[1].astype(bool), a[2].astype(bool), a[3].astype(bool), n,
                      a[4].astype(bool), a[5].astype(bool), n))
    return items


# ---- map size ---------------------------------------------------------------------------------------------------------
def mapsize(new=False):
    """new: mapsize2 figures with the bounded table read of ours (scale_lookup/test_rerun.json, rules pair, ruleA)."""
    rerun = json.loads((Dm.MAIN / 'data' / 'work' / 'demos' / 'scale_lookup' / 'test_rerun.json').read_text()) \
        if new else []
    txt = (Dm.MAIN / 'data' / 'work' / 'demos' / 'mapsize' / 'report.md').read_text()
    for sec in re.split(r'^## ', txt, flags=re.M)[1:]:
        head = sec.splitlines()[0]
        if not head.endswith('row all'):
            continue
        qset = head.split(',')[0]
        rows = {}
        for line in sec.splitlines():
            c = [x.strip() for x in line.strip('|').split('|')]
            if len(c) < 12 or c[0] in ('method', '---') or c[1].startswith('x') or not c[2] or not c[3]:
                continue
            try:
                rows.setdefault(c[0], []).append((float(c[2]), float(c[3]), float(c[8])))
            except ValueError:
                continue
        for col, lab, name, logy in ((1, 'found answers', 'found', False), (2, 'time per query (ms)', 'time', True)):
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            for m, v in rows.items():
                v = np.asarray(sorted(v))
                st = dict(STY.get(m, dict(color='tab:brown', lw=1.3, ls='-', label='KISS-Matcher')))
                if new and m == 'ours_u':
                    st.update(color='grey', lw=1.3, label='ours, as it was')
                ax.plot(v[:, 0], v[:, col], marker='o', ms=4, **st)
            if new:
                traces = [('pair', 'ours, bounded table read', '-')]
                if name == 'found':
                    traces.append(('ruleA', 'ours, bounded table read, threshold from the map', '--'))
                for rule, tlab, ls in traces:
                    v = sorted((r['km'], r['found'], r['ms_median']) for r in rerun
                               if r['qset'] == qset and r['rule'] == rule and not str(r['step']).startswith('x'))
                    v = np.asarray(v, float)
                    ax.plot(v[:, 0], v[:, col], marker='o', ms=4, color='black', lw=2.6, ls=ls, label=tlab, zorder=10)
            ax.set_xscale('log')
            if logy:
                ax.set_yscale('log')
            ax.set_xlabel('map length (km)')
            ax.set_ylabel(lab)
            ax.set_title(f'Map size, {qset} queries')
            ax.legend(fontsize=8)
            for ext in ('png', 'pdf'):
                fig.savefig(FIG / f"{'mapsize2' if new else 'mapsize'}_{qset}_{name}.{ext}", dpi=200, bbox_inches='tight')
            plt.close(fig)
            print('wrote', qset, name, flush=True)


# ---- pr2: the map-null rule (docs/map_null.md section 7; S, G as map_null.cmd_test) ------------------------------
def mapnull_item(bench):
    import map_null as MN
    d = pd.concat(U.frames(bench, 'ours_u'), ignore_index=True)
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    d['mkey'] = [MN.test_key(bench, 'own' if o else 'control', r) for o, r in zip(d['own'], d.to_dict('records'))]
    d.loc[pd.isna(d['mkey']), 'mkey'] = None
    d = d.reset_index(drop=True)
    data = MN.TEST_DATA[bench]
    S, G = np.zeros(len(d)), np.zeros(len(d))
    for key, idx in d[d['mkey'].notna()].groupby('mkey').groups.items():
        b = MN.bg(data, key)
        if len(b['best']) < MN.MIN_VIEWS:
            continue
        ii = d.index.get_indexer(idx)
        S[ii] = -np.log10(MN.tail_p(d.loc[idx, 's'].to_numpy(float), MN.tail_model(b['best'])))
        G[ii] = -np.log10(MN.tail_p(d.loc[idx, 'g'].to_numpy(float), MN.tail_model(b['lead'])))
    est = d['est'].notna().to_numpy()
    d['acc'] = est & (S >= 3) & (G >= 3)
    d['sc'] = np.where(est, np.minimum(S, G), -np.inf)
    return rows_item('map_null', d)


def rows_item(m, d):
    own, acc = d['own'].to_numpy(bool), d['acc'].to_numpy(bool)
    pos = d['pos'].to_numpy(bool) & own
    te, re_, R = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
    has = np.isfinite(te)
    pose = (te <= 2.0) & (re_ <= 5.0)
    return (m, d['sc'].to_numpy(float), acc, pos & (te <= R), pos & has & (te > R), int(pos.sum()),
            own & pose, (own & (te > 15.0)) | (~own & has), int(own.sum()))


PR2 = []


def pr2(bench):
    items = [it for it in bench_items(bench) if it[0] != 'ours'] + [mapnull_item(bench)]
    fa, aa = plt.subplots(figsize=(5.5, 5))
    fb, ab = plt.subplots(figsize=(5.5, 5))
    for m, sc, acc, ra, fa_, na, rb, fb_, nb in items:
        for ax, r, f, n, form in ((aa, ra, fa_, na, 'papers'), (ab, rb, fb_, nb, 'all')):
            rec, prec, r100 = curve(sc, r, f, n)
            tp, fp = int((acc & r).sum()), int((acc & f).sum())
            p = tp / (tp + fp) if tp + fp else np.nan
            draw(ax, m, rec, prec, tp / max(n, 1), p)
            PR2.append((f'pr2_{bench}_{form}', STY[m]['label'], round(100 * r100, 1), round(100 * tp / max(n, 1), 1),
                        '-' if not np.isfinite(p) else round(100 * p, 2), tp, fp))
    t = TITLE[bench]
    save(fa, aa, f'{t}, place within {3 if bench == "mlc" else 5} m', f'pr2_{bench}_papers')
    save(fb, ab, f'{t}, all queries', f'pr2_{bench}_all')


STY['ours_u']['label'] = 'ours'


def main():
    if sys.argv[1] in ('mapsize', 'mapsize2'):
        mapsize(sys.argv[1] == 'mapsize2')
        return
    if sys.argv[1] == 'pr2':
        STY['ours_u'].update(color='dimgray', lw=1.6, ls='-', label='ours, one threshold pair per data set')
        STY['map_null'] = dict(color='black', lw=2.6, ls='-', label='ours, threshold from the map')
        for b in sys.argv[2:]:
            pr2(b)
        out = ['| Figure | Method | Recall at 100% precision % | Recall at the dot % | Precision at the dot % | '
               'Right at the dot | False at the dot |', '|---|---|---|---|---|---|---|']
        out += [f'| {a} | {b} | {c} | {d} | {e} | {f:,} | {g:,} |' for a, b, c, d, e, f, g in PR2]
        (FIG / f"pr2_markers_{'_'.join(sys.argv[2:])}.md").write_text('\n'.join(out) + '\n')
        print('\n'.join(out))
        return
    for b in sys.argv[2:] or ['kgl', 'klc', 'mlc', 'mxs', 'nclt', 'spires']:
        items = spires_items() if b == 'spires' else bench_items(b)
        both(b, items, '_sem' if (b == 'kgl' and SEM) else '')
    out = ['| Benchmark | Rule | Method | Recall denominator | Right at the marker | False at the marker | '
           'Recall at 100% precision % |', '|---|---|---|---|---|---|---|']
    out += [f'| {a} | {b} | {c} | {d:,} | {e:,} | {f:,} | {g} |' for a, b, c, d, e, f, g in R100]
    name = 'u_r100' + ('_sem' if SEM else '') + '_' + '_'.join(sys.argv[2:] or ['all']) + '.md'
    (FIG / name).write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
