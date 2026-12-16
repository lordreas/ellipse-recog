"""Tables and figures of the farm-loop check (docs/farm_check.md) from the stored rows of farm_run.py (evaluation; reads
the ground truth stored with the rows).

  report.py tables     test1 / test2 tables (markdown to stdout, json to OUT/summary.json)
  report.py figure     top views of the keyframe scan's landmarks on the map, at the true pose and at our answer
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/farm_check')
KEY_STAMP = 1755090882861847


def load(name):
    return pd.DataFrame([json.loads(x) for x in (OUT / f'{name}.jsonl').read_text().splitlines()])


def summary(f):
    res = {}
    for meth, g in f.groupby('method'):
        c = g['label'].value_counts()
        a = g[g['accept']]
        r = dict(queries=len(g), found=int(c.get('found', 0)), near=int(c.get('near', 0)),
                 wrong=int(c.get('wrong', 0)), none=int(c.get('none', 0)))
        if len(a):
            r.update(along_abs_median=float(a['along'].abs().median()), along_abs_max=float(a['along'].abs().max()),
                     across_abs_median=float(a['across'].abs().median()),
                     across_abs_max=float(a['across'].abs().max()),
                     te_median=float(a['te'].median()), te_max=float(a['te'].max()))
            w = a[a['label'] != 'found']
            r['not_found_answers'] = w[['frame', 's_query', 's_answer', 'te', 're', 'along', 'across', 'count', 'lead',
                                        'S', 'G']].round(2).to_dict('records')
        # all raw estimates (before the decision): do the rejected poses slide along the road?
        e = g[g['est'].notna()]
        r['raw_estimates'] = len(e)
        if len(e):
            r['raw_found'] = int(((e['te'] <= 2) & (e['re'] <= 5)).sum())
            r['raw_beyond15'] = int((e['te'] > 15).sum())
            r['raw_along_abs_median'] = float(e['along'].abs().median())
            r['raw_across_abs_median'] = float(e['across'].abs().median())
            far = e[e['te'] > 15]
            r['raw_beyond15_along_share'] = float((far['along'].abs() > 3 * far['across'].abs()).mean()) if len(far) else None
            r['S_max_rejected'] = float(g.loc[~g['accept'] & g['est'].notna(), 'S'].max())
            r['G_max_rejected'] = float(g.loc[~g['accept'] & g['est'].notna(), 'G'].max())
        k = g[g['stamp'] == KEY_STAMP]
        if len(k):
            k = k.iloc[0]
            r['keyframe'] = {c: (k[c] if not isinstance(k[c], float) else round(k[c], 3)) for c in
                             ('label', 'accept', 'te', 're', 'along', 'across', 'count', 'lead', 'S', 'G', 'theta',
                              'delta', 'views', 'n_lm', 'q_views', 'counts5', 's_answer') if c in k}
        res[meth] = r
    return res


def cmd_tables():
    out = {}
    for t in ('test1', 'test2'):
        if (OUT / f'{t}.jsonl').exists():
            f = load(t)
            if t == 'test2':
                f = f[f.get('map_keyframes', 0) > 0] if 'map_keyframes' in f else f
            out[t] = summary(f)
            if t == 'test2':
                out['test2_blocks'] = f.groupby('block').agg(keyframes=('map_keyframes', 'first'),
                                                            theta=('theta', 'first'), views=('views', 'first'),
                                                            answers=('accept', 'sum')).reset_index().to_dict('records')
    for m in ('test1_meta', 'test2_meta'):
        if (OUT / f'{m}.json').exists():
            out[m] = json.loads((OUT / f'{m}.json').read_text())
    if (OUT / 'lmstat.csv').exists():
        s = pd.read_csv(OUT / 'lmstat.csv')
        cols = ['landmarks', 'objects', 'corners', 'pole', 'tree / bush', 'low object', 'ground', 'points']
        out['lmstat_median'] = s.groupby('set')[cols].median().round(3).to_dict('index')
        out['lmstat_n'] = s.groupby('set').size().to_dict()
    (OUT / 'summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def cmd_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import lc as L
    import farm_run as R
    from ellipse_recog.landmarks.base import Landmarks
    D = R.Stretch('09-01')
    i = D.index(KEY_STAMP)
    lcm = L.unified('ours_uf', 'boreas')
    p = lcm.m.extract.path(D.uid(None, i))
    lm = Landmarks.load(p)
    Tg = D.poses()[i]
    for t, mapdir, title in (('test1', OUT / 'maps' / 'm1012' / 'map', 'map: drive 10-12'),
                             ('test2', None, 'map: own drive 09-01, at least 10 s older')):
        if not (OUT / f'{t}.jsonl').exists():
            continue
        f = load(t)
        k = f[(f['stamp'] == KEY_STAMP) & (f['method'] == 'single')].iloc[0]
        if mapdir is None:
            mapdir = OUT / 'maps' / f'own_b{int(k["block"]):03d}' / 'map'
        z = np.load(mapdir / 'landmarks.npz')
        mx, mtag = z['xyz'], (z['tag'] if 'tag' in z.files else np.zeros(len(z['xyz']), int))
        poses = [('true pose', Tg)]
        if k['est'] is not None and k['te'] > 2.0:
            poses.append(('our pose' + ('' if k['accept'] else ' (refused)'), np.asarray(k['est']).reshape(4, 4)))
        fig, axs = plt.subplots(1, len(poses), figsize=(6.5 * len(poses), 6.5), squeeze=False)
        for ax, (name, T) in zip(axs[0], poses):
            q = np.asarray(lm.xyz, float) @ T[:3, :3].T + T[:3, 3]
            c = T[:2, 3]
            near = np.hypot(*(mx[:, :2] - c).T) < 60
            qt = np.zeros(len(q), int) if lm.tag is None else np.asarray(lm.tag)
            for tg, mk, lab in ((0, 'o', 'objects'), (1, 's', 'corners')):
                s = near & (mtag == tg)
                ax.scatter(mx[s, 0] - c[0], mx[s, 1] - c[1], s=10, marker=mk, c='0.6', label=f'map {lab}')
            for tg, mk, lab in ((0, 'o', 'objects'), (1, 's', 'corners')):
                s = qt == tg
                ax.scatter(q[s, 0] - c[0], q[s, 1] - c[1], s=8, marker=mk, facecolors='none',
                           edgecolors='tab:red' if tg == 0 else 'tab:blue', label=f'scan {lab}')
            ax.plot(0, 0, 'k+', ms=12, label=name)
            ax.set_xlim(-60, 60), ax.set_ylim(-60, 60), ax.set_aspect('equal')
            base = name.split(' (')[0]
            ax.set_xlabel(f'east from {base} (m)'), ax.set_ylabel(f'north from {base} (m)')
            ax.legend(loc='upper right', fontsize=7)
        fig.suptitle(f'Keyframe scan 1755090882861847 on the {title}')
        fig.tight_layout()
        fig.savefig(OUT / f'fig_keyframe_{t}.png', dpi=130)
        print(OUT / f'fig_keyframe_{t}.png')


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
    {'tables': cmd_tables, 'figure': cmd_figure}[sys.argv[1]]()
