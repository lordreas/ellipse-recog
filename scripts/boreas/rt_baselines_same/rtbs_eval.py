"""Evaluator of the joined-scan Road Trip baselines (docs/boreas_rt_baselines_same.md); reads the truth.

  rtbs_eval.py thrA              threshold A from the 4 Glen Shields development drives (joined rows), written with a
                                 time stamp to OUT/thresholds_A.json (refused if the file exists)
  rtbs_eval.py all [OURS_DIR]    rtb_eval.py on the joined rows: tables.md, eval.json, falloff.md; ours = the stored
                                 accumulated rows (runs_acc) or the rows in OURS_DIR (e.g. ours_ufa3 of agent A2);
                                 the farm control drives: the single-scan rows of ours (no accumulated run there)
  rtbs_eval.py single            joined against single scans for each baseline, on the queries both have

Labels, recall, directions, bands and thresholds are those of scripts/boreas/rt_baselines/rtb_eval.py. Rows:
A = development value (file above), B = oracle per route (truth; a ceiling), C = frozen joined-cloud values of
scripts/baselines_same/frozen.json for MulRan across sessions, K = frozen joined-cloud KITTI global value (information).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('RTB_CACHE', '/media/leonard/T9/ellipse-recog/rt_baselines_same')
os.environ['RTB_EVAL'] = 'bevplace egonn sc'
MAIN = Path('/home/leonard/git/ellipse-recog')
sys.path.insert(0, str(MAIN / 'scripts' / 'boreas' / 'rt_baselines'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rtb  # noqa: E402
import rtb_eval as E  # noqa: E402

ACC = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc')
OUT = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines_same'
SINGLE_CACHE = Path('/media/leonard/T9/ellipse-recog/rt_baselines')
SINGLE_EVAL = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines' / 'eval.json'
FZ = json.loads((MAIN / 'scripts' / 'baselines_same' / 'frozen.json').read_text())['thresholds']
METHODS = ('bevplace', 'egonn', 'sc')
rtb.OUT = OUT
rtb.FROZEN_C = {m: float(FZ[f'{m}_same']['mxs']['threshold']) for m in METHODS}
rtb.FROZEN_KITTI = {m: float(FZ[f'{m}_same']['kgl']['threshold']) for m in METHODS}
E.EVAL = METHODS
E.ROWS = [('ours', '-')] + [(m, r) for m in METHODS for r in 'ABC']
E.NAME['ours'] = 'Ours, accumulation'
THR_A = OUT / 'thresholds_A.json'


def set_ours(ours_dir=None):
    single = dict(rtb.OURS_FILES)
    d = Path(ours_dir) if ours_dir else ACC
    rtb.OURS_FILES = {k: (d if k != 'rt_farm_control_full' else single[k]) for k in single}


def present(f):
    """Queries with joined rows of BEVPlace++ and Scan Context (has_base); EgoNN coverage in egonn_have."""
    return f[f['has_base']].reset_index(drop=True)


def cmd_thra():
    if THR_A.exists():
        raise SystemExit(f'{THR_A} exists; threshold A is written once')
    set_ours()
    keep = dict(rtb.OURS_FILES)
    rtb.OURS_FILES = {'rt_glen_map': keep['rt_glen_map']}
    f = E.load()
    f = f[f['seq'].isin(rtb.GLEN_DEV)]
    dev = f[f['has_base']]
    out = dict(written=time.strftime('%F %T'), rule='highest score of a wrong answer (beyond 15 m) on the 4 Glen '
               'Shields development drives with joined clouds; accept above it',
               drives=rtb.GLEN_DEV, queries=int(len(dev)), drives_with_rows=sorted(dev['seq'].unique().tolist()),
               odometry=os.environ.get('RTBS_ODO', 'A'), thresholds={})
    for m in METHODS:
        g = dev[dev[f'{m}_have']]
        w = g.loc[g[f'{m}_raw'] == 'wrong', f'{m}_score']
        thr = float(w.max()) if len(w) else float(np.nanmin(g[f'{m}_score'])) - 1e-9
        out['thresholds'][m] = dict(threshold=thr, queries=int(len(g)), wrong_raw=int(len(w)),
                                    found_above=int(((g[f'{m}_raw'] == 'found') & (g[f'{m}_score'] > thr)).sum()))
    THR_A.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


UFA3 = MAIN / 'data' / 'work' / 'demos' / 'final_f' / 'rt_acc'      # agent A2: ours_ufa3 (A odometry, third test)


def use_ufa3(label='label3'):
    """Ours = the rows of ours_ufa3 (label3 = decision with the three tests), joined on drive and stamp; queries
    without such a row are left out (like for like). Place for ours: answer within 5 m of the truth (te, 3D)."""
    load = E.load

    def load3():
        f = load()
        d = {}
        for g in UFA3.glob('*.jsonl'):
            for y in map(json.loads, g.read_text().splitlines()):
                d[(y['map'], y['seq'], int(y['stamp']))] = (y[label], y['te'])
        k = [d.get((a, b, int(c))) for a, b, c in zip(f['key'], f['seq'], f['stamp'])]
        ok = np.array([x is not None for x in k])
        f = f[ok].reset_index(drop=True)
        k = [x for x in k if x is not None]
        f['ours_label'] = [x[0] for x in k]
        f['ours_place'] = [x[0] != 'none' and x[1] is not None and x[1] <= 5.0 for x in k]
        return f
    E.load = load3


def cmd_all(ours_dir=None):
    a = json.loads(THR_A.read_text())['thresholds']
    set_ours(None if ours_dir in ('ufa3', 'ufa_a') else ours_dir)
    if ours_dir == 'ufa3':
        use_ufa3('label3')
        E.NAME['ours'] = 'Ours, accumulation, A odometry, three tests (ours_ufa3)'
    elif ours_dir == 'ufa_a':                  # the decision of ours_ufa (two tests) in the same rows of A2
        use_ufa3('label2')
        E.NAME['ours'] = 'Ours, accumulation, A odometry (ours_ufa)'
    tag = '' if not ours_dir else '_' + Path(ours_dir).name
    rtb.OUT = OUT / f'eval{tag}'
    rtb.OUT.mkdir(parents=True, exist_ok=True)
    th = E.thresholds

    def thresholds(f):
        t = th(f)
        for m in METHODS:
            if abs(t[(m, 'A')] - a[m]['threshold']) > 1e-9:
                print(f'NOTE {m}: A from the rows {t[(m, "A")]} differs from the file {a[m]["threshold"]}; file used')
            t[(m, 'A')] = a[m]['threshold']
        return t
    E.thresholds = thresholds
    E.main()
    falloff(rtb.OUT)
    f = present(E.load())
    summary(f, E.thresholds(f), rtb.OUT)


def summary(f, t, o):
    """Like for like per method: ours and the method's rows A / B / C on the queries where the method has rows."""
    L = {(m, r): E.labels(f, m, r, t) for m, r in E.ROWS}
    f = f.copy()
    f['band'] = pd.cut(f['d_map'], E.BANDS, right=False, labels=E.BAND_LABELS).astype(str)
    own = f[f['key'] != 'rt_farm_control_full']
    out = ['## Per method, all routes except the control (queries where the method has rows): found / near / wrong, '
           'recall', '', '| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |',
           '|---|---|---|---|---|---|---|---|']
    js = []
    for m in METHODS:
        for dr, g in own[own[f'{m}_have']].groupby('direction'):
            cells = []
            for mm, r in (('ours', '-'), (m, 'A'), (m, 'B'), (m, 'C')):
                c = E.counts(g, L[(mm, r)][0][g.index], L[(mm, r)][1][g.index])
                js.append(dict(method=m, direction=dr, row=f'{mm}|{r}', **c))
                cells.append(f'{c["found"]:,} / {c["near"]:,} / {c["wrong"]:,}, {100 * c["recall"]:.1f}%')
            out.append(f'| {E.NAME[m]} | {dr} | {len(g):,} | {int((g["d_map"] <= 5).sum()):,} | ' + ' | '.join(cells) + ' |')
    out += ['', '## Per method and route: recall % / wrong (queries where the method has rows)', '',
            '| Route | Direction | Method | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |',
            '|---|---|---|---|---|---|---|---|---|']
    for (gname, dr), g0 in sorted(f.groupby(['group', 'direction']), key=lambda kv: (E.GROUP_ORDER.index(kv[0][0]), kv[0][1])):
        for m in METHODS:
            g = g0[g0[f'{m}_have']]
            if not len(g):
                out.append(f'| {gname} | {dr} | {E.NAME[m]} | {len(g0):,} | | not run | | | |')
                continue
            cells = []
            for mm, r in (('ours', '-'), (m, 'A'), (m, 'B'), (m, 'C')):
                c = E.counts(g, L[(mm, r)][0][g.index], L[(mm, r)][1][g.index])
                cells.append(f'{100 * c["recall"]:.1f} / {c["wrong"]:,}')
            out.append(f'| {gname} | {dr} | {E.NAME[m]} | {len(g):,} | {int((g["d_map"] <= 5).sum()):,} | ' + ' | '.join(cells) + ' |')
    out += ['', '## Fall-off: found (wrong) by distance to the map drive, all routes except the control', '',
            '| Method | Direction | Distance (m) | Queries | Ours | Row A | Row B (oracle) | Row C |', '|---|---|---|---|---|---|---|---|']
    for m in METHODS:
        for (dr, b), g in own[own[f'{m}_have']].groupby(['direction', 'band']):
            if b not in ('15-30', '30-50', '50-200'):
                continue
            cells = []
            for mm, r in (('ours', '-'), (m, 'A'), (m, 'B'), (m, 'C')):
                lab = L[(mm, r)][0][g.index]
                cells.append(f'{int((lab == "found").sum()):,} ({int((lab == "wrong").sum()):,})')
            out.append(f'| {E.NAME[m]} | {dr} | {b} | {len(g):,} | ' + ' | '.join(cells) + ' |')
    out += ['', '## Places not in the map: answers / wrong (queries where the method has rows)', '',
            '| Set | Direction | Method | Queries | Ours | Row A | Row B (oracle) | Row C |', '|---|---|---|---|---|---|---|---|']
    sets = (('Glen Shields, more than 200 m from the map route', f[(f['key'] == 'rt_glen_map') & (f['d_map'] > 200)]),
            ('Farm control (freeway map)', f[f['key'] == 'rt_farm_control_full']))
    for name, h0 in sets:
        for m in METHODS:
            for dr, h in h0[h0[f'{m}_have']].groupby('direction'):
                cells = []
                for mm, r in (('ours', '-'), (m, 'A'), (m, 'B'), (m, 'C')):
                    lab = L[(mm, r)][0][h.index]
                    cells.append(f'{int((lab != "none").sum()):,} / {int((lab == "wrong").sum()):,}')
                out.append(f'| {name} | {dr} | {E.NAME[m]} | {len(h):,} | ' + ' | '.join(cells) + ' |')
    (o / 'summary.md').write_text('\n'.join(out) + '\n')
    (o / 'summary.json').write_text(json.dumps(js, indent=1, default=float))


def falloff(o):
    j = json.loads((o / 'eval.json').read_text())
    F = pd.DataFrame(j['falloff'])
    rows = E.ROWS
    lines = ['| Route | Direction | Distance (m) | Queries | ' + ' | '.join(E._rowname(m, r) for m, r in rows) + ' |',
             '|---|---|---|---|' + '---|' * len(rows)]
    F['go'] = F['group'].map(E.GROUP_ORDER.index)
    F['bo'] = F['band'].astype(str).map(E.BAND_LABELS.index)
    for x in F[F['band'].isin(['15-30', '30-50', '50-200'])].sort_values(['go', 'direction', 'bo']).to_dict('records'):
        cells = ['not run' if x.get(f'{m}_{r}_nr') else f'{x[f"{m}_{r}_found"]} ({x[f"{m}_{r}_wrong"]})' for m, r in rows]
        lines.append(f'| {x["group"]} | {x["direction"]} | {x["band"]} | {x["queries"]:,} | ' + ' | '.join(cells) + ' |')
    # all routes except the control, per direction and band
    G = F[F['group'] != 'Farm control (freeway map)'].groupby(['direction', 'band']).sum(numeric_only=True)
    lines += ['', '| Direction | Distance (m) | Queries | ' + ' | '.join(E._rowname(m, r) for m, r in rows) + ' |',
              '|---|---|---|' + '---|' * len(rows)]
    for (dr, b), x in G.iterrows():
        if b not in ('15-30', '30-50', '50-200'):
            continue
        cells = [f'{int(x[f"{m}_{r}_found"])} ({int(x[f"{m}_{r}_wrong"])})' for m, r in rows]
        lines.append(f'| {dr} | {b} | {int(x["queries"]):,} | ' + ' | '.join(cells) + ' |')
    (o / 'falloff.md').write_text('found (wrong) by distance to the map drive\n\n' + '\n'.join(lines) + '\n')


def oracle(f, m, suf, r):
    g = f[(f['route'] == r) & (f['key'] != 'rt_farm_control_full') & f[f'{m}_have'] & f[f'{m}_have_s']]
    w = g.loc[g[f'{m}_raw{suf}'] == 'wrong', f'{m}_score{suf}']
    return float(w.max()) if len(w) else float(np.nanmin(g[f'{m}_score{suf}'])) - 1e-9


def cmd_single():
    """Per method, route group and direction, on the queries with both rows: found / wrong of the single-scan rows at
    their own row A (stored eval.json of rtb_eval) and of the joined rows at theirs (A file); row B = oracle per route
    on these queries for each side."""
    set_ours()
    fj = present(E.load())
    rtb.CACHE = SINGLE_CACHE
    fs = E.load()
    fs = fs[fs['has_base']]
    ts = json.loads(SINGLE_EVAL.read_text())['thresholds']
    a = json.loads(THR_A.read_text())['thresholds']
    k = ['key', 'seq', 'stamp']
    cols = ['group', 'direction', 'd_map', 'route']
    m_ = fj.merge(fs[k + [c for c in fs.columns if c.split('_')[0] in METHODS]], on=k, suffixes=('', '_s'))
    lines = ['| Route | Direction | Method | Queries | Positives | Single A | Joined A | Single B | Joined B |',
             '|---|---|---|---|---|---|---|---|---|']
    res = []
    for (gname, dr), g in m_.groupby(['group', 'direction']):
        pos = g['d_map'] <= 5.0
        for m in METHODS:
            h = g[g[f'{m}_have'] & g[f'{m}_have_s']]
            if not len(h):
                continue
            p = h['d_map'] <= 5.0
            cell = {}
            for side, suf in (('Single', '_s'), ('Joined', '')):
                for row in 'AB':
                    if row == 'A':
                        thr = float(ts[f'{m}|A']) if side == 'Single' else a[m]['threshold']
                    else:                                   # oracle per route on the queries both have
                        thr = h['route'].map(lambda r: oracle(m_, m, suf, r))
                    acc = h[f'{m}_score{suf}'] > thr
                    lab = h[f'{m}_raw{suf}'].where(acc, 'none')
                    fnd, wr = int((lab == 'found').sum()), int((lab == 'wrong').sum())
                    rec = float(((lab == 'found') & p).sum() / max(p.sum(), 1))
                    cell[f'{side} {row}'] = (fnd, wr, rec)
                    res.append(dict(group=gname, direction=dr, method=m, side=side, row=row, queries=len(h),
                                    found=fnd, wrong=wr, recall=rec))
            lines.append(f'| {gname} | {dr} | {E.NAME[m]} | {len(h):,} | {int(p.sum()):,} | ' + ' | '.join(
                f'{cell[c][0]:,} / {cell[c][1]:,} ({100 * cell[c][2]:.1f}%)'
                for c in ('Single A', 'Joined A', 'Single B', 'Joined B')) + ' |')
        del pos
    R = pd.DataFrame(res)
    own = R[R['group'] != 'Farm control (freeway map)']
    S = own.groupby(['direction', 'method', 'side', 'row'])[['found', 'wrong', 'queries']].sum().reset_index()
    lines += ['', 'All routes except the control (found / wrong; queries with both rows):', '',
              '| Direction | Method | Queries | Single A | Joined A | Single B | Joined B |', '|---|---|---|---|---|---|---|']
    for (dr, m), g in S.groupby(['direction', 'method']):
        g = g.set_index(['side', 'row'])
        lines.append(f'| {dr} | {E.NAME[m]} | {int(g["queries"].iloc[0]):,} | ' + ' | '.join(
            f'{int(g.loc[(s, r), "found"]):,} / {int(g.loc[(s, r), "wrong"]):,}'
            for s, r in (('Single', 'A'), ('Joined', 'A'), ('Single', 'B'), ('Joined', 'B'))) + ' |')
    (OUT / 'eval' / 'single_vs_joined.md').write_text('\n'.join(lines) + '\n')
    R.to_csv(OUT / 'eval' / 'single_vs_joined.csv', index=False)
    print('\n'.join(lines[-8:]))
    del cols


def main():
    cmd = sys.argv[1]
    if cmd == 'thrA':
        cmd_thra()
    elif cmd == 'all':
        cmd_all(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == 'single':
        cmd_single()


if __name__ == '__main__':
    main()
