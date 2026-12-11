"""Precision-recall figures of the Notion page "LiDAR place recognition ablations": the final design (single scan,
method ours_uf; accumulation, method ours_ufa) with the thresholds from the map against the baselines, the car test
sets (the five of docs/map_null.md and MulRan Sejong), both count forms. Stored test rows only (runs no method); reads the ground truth (evaluation).

Count forms (scripts/lidar_benchmarks/u_test_eval.py, map_null.test_table):
  papers   queries with a map scan within R (5 m; 3 m MulRan loop closure): right = answer within R, false = beyond R;
           recall over these queries
  all      all queries: right = pose within 2 m and 5 deg, false = answer beyond 15 m or any answer to a control
           query; an answer between the two limits counts neither way; recall over all own queries
Precision = right / (right + false). Score of ours: min(S, G) of the map rule; marker = answers with S >= 3 and G >= 3.
Baselines: the stored score, marker at the frozen threshold.

  ablations_pr.py [bench,bench,...]     figures data/work/demos/_viz/ablations/pr_<bench>_<form>.png and pr_check.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = Path(__file__).resolve().parents[1]
for p in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    sys.path.insert(0, str(S / p))
import data as Dm  # noqa: E402

OUT = Dm.OUT.parent / '_viz' / 'ablations'
BENCH = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
FORM = {'papers': 'rule of the papers', 'all': 'all queries'}
# (key, label, colour, line style, line width, z order); ours drawn last
METHODS = [('btc', 'BTC', 'tab:purple', '-', 1.4), ('std', 'STD', 'tab:red', '-', 1.4),
           ('sc', 'Scan Context', 'tab:green', '-', 1.4), ('egonn', 'EgoNN', 'tab:orange', '-', 1.4),
           ('imlpr', 'ImLPR', 'tab:brown', '-', 1.4), ('unilgl', 'UniLGL', 'tab:cyan', '-', 1.4),
           ('unilgl_j10', 'UniLGL, 10 joined scans', 'tab:cyan', ':', 1.4),
           ('bevplace', 'BEVPlace++', 'tab:blue', '-', 1.6),
           ('ours_ufa', 'ours, accumulation', 'black', '--', 2.0), ('ours_uf', 'ours, single scan', 'black', '-', 2.4)]


def rows(bench, m):
    """Arrays of one method on one benchmark: own, pos, te, re, R, sc, acc (cached)."""
    c = OUT / 'cache' / f'{bench}_{m}.pkl'
    if c.exists():
        return pickle.load(open(c, 'rb'))
    if bench == 'sejong':                 # its own test set (docs/baseline_scale.md section 5)
        sys.path.insert(0, str(S / 'baseline_scale'))
        import sejong_eval as SE
        d = SE.frame(m)
        if d is None:
            return None
    elif m in ('ours_uf', 'ours_ufa'):
        if os.environ.get('KITTI_POSES') is None and bench == 'kgl':
            raise RuntimeError('KITTI global localisation needs KITTI_POSES=semantic')
        import map_null as MN
        d = MN.rule_frame(bench, m, 'final' if m == 'ours_uf' else 'final_accrw', None if m == 'ours_uf' else 100)
        MN.set_mode('')
    else:
        import pandas as pd
        import u_test_eval as UT
        fs = UT.frames(bench, m)
        if not fs:
            return None
        d = pd.concat(fs, ignore_index=True)
    r = dict(own=d['own'].to_numpy(bool), pos=d['pos'].to_numpy(bool) & d['own'].to_numpy(bool),
             te=d['te'].to_numpy(float), re=d['re'].to_numpy(float), R=d['R'].to_numpy(float),
             sc=np.where(np.isfinite(d['sc'].to_numpy(float)), d['sc'].to_numpy(float), -np.inf),
             acc=d['acc'].to_numpy(bool))
    c.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(r, open(c, 'wb'))
    return r


def form_arrays(r, form):
    """right, false, score, acc, total of a count form."""
    te, re, R, own, pos = r['te'], r['re'], r['R'], r['own'], r['pos']
    if form == 'papers':
        return (te <= R)[pos], (te > R)[pos], r['sc'][pos], r['acc'][pos], int(pos.sum())
    pose = (te <= 2.0) & (re <= 5.0)
    return own & pose, (own & (te > 15.0)) | ~own, r['sc'], r['acc'], int(own.sum())


def curve(right, false, sc, total):
    """Sweep of the score from high to low; ties form one step. Returns recall, precision, recall at 100% precision."""
    ok = np.isfinite(sc)
    right, false, sc = right[ok], false[ok], sc[ok]
    o = np.argsort(-sc, kind='stable')
    right, false, sc = right[o], false[o], sc[o]
    last = np.r_[sc[1:] != sc[:-1], True] if len(sc) else np.zeros(0, bool)
    tp, fp = np.cumsum(right)[last], np.cumsum(false)[last]
    with np.errstate(all='ignore'):
        prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    rec = tp / max(total, 1)
    clean = tp[fp == 0]
    return rec, prec, round(100 * (int(clean[-1]) if len(clean) else 0) / max(total, 1), 1)


def figure(bench, check):
    data = {m: rows(bench, m) for m, *_ in METHODS}
    for form in FORM:
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        for m, lab, col, ls, lw in METHODS:
            r = data[m]
            if r is None:
                continue
            right, false, sc, acc, total = form_arrays(r, form)
            rec, prec, r100 = curve(right, false, sc, total)
            if not len(rec):
                continue
            tp, fp = int((acc & right).sum()), int((acc & false).sum())
            check[f'{bench}/{m}/{form}'] = dict(r100=r100, marker_right=tp, marker_false=fp, total=total)
            ax.plot(np.r_[0, rec], np.r_[prec[0], prec], color=col, ls=ls, lw=lw, label=lab, drawstyle='steps-post')
            if tp + fp:
                ax.plot([tp / total], [tp / (tp + fp)], 'o', ms=6.5, mfc='white', mec=col, mew=1.8, zorder=5)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel('recall')
        ax.set_ylabel('precision')
        ax.set_title(f'{BENCH[bench]}, {FORM[form]}', fontsize=11)
        ax.grid(alpha=0.25, lw=0.5)
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[::-1], lab[::-1], fontsize=7.5, loc='lower left', frameon=True, framealpha=0.9)
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f'pr_{bench}_{form}.png', dpi=170, bbox_inches='tight')
        plt.close(fig)
        print('wrote', OUT / f'pr_{bench}_{form}.png', flush=True)


def main():
    benches = sys.argv[1].split(',') if len(sys.argv) > 1 else list(BENCH)
    f = OUT / 'pr_check.json'
    check = json.loads(f.read_text()) if f.exists() else {}
    for b in benches:
        figure(b, check)
        f.write_text(json.dumps(check, indent=1))
    for k, v in check.items():
        if k.split('/')[0] in benches:
            print(k, v)


if __name__ == '__main__':
    main()
