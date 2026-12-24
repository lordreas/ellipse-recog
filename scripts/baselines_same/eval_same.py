"""Evaluation of experiment 1 (docs/baselines_same_and_mapthreshold.md): baselines with the same scans as ours_ufa.
Reads the ground truth. Threshold rule, count forms and tables: those of scripts/unilgl/eval_unilgl.py (imported, the
method name set to each same-data row), so the rows are read by the same code as every stored baseline row.

  eval_same.py devrule                 threshold per task by the stored rule, found / near / wrong at it (development)
  eval_same.py thresholds              written under <method>_same into each task's thresholds.json (others untouched)
  eval_same.py freeze                  scripts/baselines_same/frozen.json (commit before the test runs)
  eval_same.py tables                  six test sets, forms (a), (b), (c), beside the native rows and ours
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'unilgl'))
import eval_unilgl as EU  # noqa: E402
import u_test_eval as UT  # noqa: E402

SAME = ('bevplace_same', 'egonn_same', 'sc_same')
OWN = EU.Dm.OUT.parent / 'baselines_same'
FROZEN = HERE / 'frozen.json'
UT.BASE = tuple(UT.BASE) + SAME               # stage-1 threshold read for these names too (u_test_eval.frames)
EU.ROWS.update({'bevplace_same': 'BEVPlace++, same scans as ours_ufa', 'egonn_same': 'EgoNN, same scans as ours_ufa',
                'sc_same': 'Scan Context, same scans as ours_ufa', 'egonn': 'EgoNN', 'sc': 'Scan Context',
                'segmap_same': 'SegMap, same scans as ours_ua (docs/baseline_segmap.md 12)'})


def use(m):
    EU.M = m
    EU.OWN = OWN


def cmd_devrule(a):
    res = {}
    for m in SAME:
        use(m)
        for task in ('kgl', 'klc', 'mlc', 'mxs', 'nclt'):
            runs = EU.dev_runs(task)
            if runs:
                res[f'{m}/{task}'] = EU.rule(runs, 'score')
                print(m, task, json.dumps(res[f'{m}/{task}']), flush=True)
    OWN.mkdir(parents=True, exist_ok=True)
    (OWN / 'devrule.json').write_text(json.dumps(res, indent=1, default=float))


def cmd_thresholds(a):
    for m in SAME:
        use(m)
        EU.cmd_thresholds(a)


def cmd_freeze(a):
    z = dict(rows=list(SAME), written=datetime.date.today().isoformat(),
             input=('the query scan plus one earlier scan per 10 m of path back to 60 m (same_data_cloud.SameData, '
                    'rule of lc.Accum), all points joined in the frame of the newest scan; query side the stored '
                    'scan-to-scan GICP odometry, map side the 2 m keyframes (our map entries) with the same window on '
                    'the map poses; released weights; values of the stored native rows (EgoNN ground cut per data '
                    'set: KITTI -1.5 m, MulRan -0.9 m, NCLT -0.1 m)'),
             score={'bevplace_same': 'inliers of the 2-point RANSAC (native score)',
                    'egonn_same': 'RANSAC inliers (native score)', 'sc_same': '1 - Scan Context distance (native)'},
             rule='threshold per task = the largest score of a wrong place (beyond 15 m) or of a control or negative '
                  'answer on the development runs; accept above it; MulRan Sejong uses the MulRan across-sessions value',
             thresholds={m: json.loads((OWN / f'thresholds_{m}.json').read_text()) for m in SAME
                         if (OWN / f'thresholds_{m}.json').exists()})
    FROZEN.write_text(json.dumps(z, indent=1, default=float) + '\n')
    print(FROZEN.read_text(), flush=True)


def cmd_tables(a):
    use('bevplace_same')
    a.methods = a.methods or 'ours_ufa,ours_uf,bevplace,bevplace_same,egonn,egonn_same,sc,sc_same,segmap_same'
    a.tag = a.tag or '_same'
    EU.cmd_tables(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['devrule', 'thresholds', 'freeze', 'tables'])
    ap.add_argument('--methods', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    {'devrule': cmd_devrule, 'thresholds': cmd_thresholds, 'freeze': cmd_freeze, 'tables': cmd_tables}[a.cmd](a)


if __name__ == '__main__':
    main()
