"""False-answer audit (docs/fp_audit.md): the list of every false answer with its values (markdown rows), the
calibration of the map statistics on the out-of-map queries of the city route, and the hub check.

  fp_report.py list         markdown table of the false answers (stored rows, rt_diag.py, fail_diag of map_null 16)
  fp_report.py calib        share of out-of-map queries above each level against the nominal rate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import fp_frames as F  # noqa: E402
import fp_rules as R  # noqa: E402
import map_null as MN  # noqa: E402

FAIL = Path('/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/map_null/fail_diag/diag.json')
NAME = {'mlc': 'MulRan loop closure', 'klc': 'KITTI loop closure', 'rt_glen': 'Road Trip city route',
        'rt_short': 'Road Trip short road', 'rt_l1204': 'Road Trip loop of 2024-12-04'}


def cmd_list(a):
    f = F.load()
    w = f[f['lab'].isin(['wrong', 'control'])]
    diag = {(r['row'], r['seq'], int(r['frame'])): r for r in
            json.loads((F.OUT / 'rt_diag' / 'diag_wrong.json').read_text())}
    fd = json.loads(FAIL.read_text())
    fd = {('ours_uf', 'DCC03', 2795): fd['dcc03'], ('ours_ufa', '08', 913): fd['kitti08']}
    print('| # | Set | Row | Query | Truth to map (m) | Answer error (m / deg) | Answer to map (m) | s / g | S / G | '
          'map level theta / delta | rank of pick (count order) / votes | matched objects / corners (0.3 m) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for n, (_, r) in enumerate(w.iterrows(), 1):
        b, l = R.sample(r['set'], r['row'], r['mkey'])
        th, de = MN.level(MN.tail_model(b)), MN.level(MN.tail_model(l))
        key = (r['row'], r['seq'], int(r['frame']))
        d = diag.get(key) or fd.get(key)
        if d is not None:
            pk = d['run']['lm_pick']
            rank = f"{pk + 1} / {d['run']['group_votes'][0]:.0f}"
            m = d.get('match_answer') or d.get('match_wrong')
            mt = f"{m['objects']} / {m['corners']}"
            dm = d.get('nearest_map_kf_m', d.get('nearest_map_keyframe_m'))
            da = d.get('answer_nearest_map_kf_m', d.get('wrong_nearest_map_keyframe_m'))
        else:
            rank, mt, dm, da = '-', '-', r.get('d_map'), r.get('ans_d_map')
        row = 'single' if r['row'] == 'ours_uf' else 'accumulated'
        print(f"| {n} | {NAME.get(r['set'], r['set'])} | {row} | {r['seq']} / {int(r['frame'])} | {dm:,.0f} | "
              f"{r['te']:,.1f} / {r['re']:.0f} | {da:.1f} | {r['s']:.2f} / {r['g']:.2f} | {r['S']:.2f} / {r['G']:.2f} | "
              f"{th:.1f} / {de:.1f} | {rank} | {mt} |")


def cmd_calib(a):
    f = F.load()
    for row in ('ours_uf', 'ours_ufa'):
        x = f[(f['set'] == 'rt_glen') & (f['row'] == row) & (f['d_map'] > 200)]
        out = []
        for lv in (1, 2, 3, 3.5, 4, 4.5):
            out.append(f"{lv}: S {(x['S'] >= lv).mean():.1e}, G {(x['G'] >= lv).mean():.1e}, both "
                       f"{((x['S'] >= lv) & (x['G'] >= lv)).mean():.1e} (nominal {10 ** -lv:.1e})")
        print(row, len(x), '; '.join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['list', 'calib'])
    a = ap.parse_args()
    {'list': cmd_list, 'calib': cmd_calib}[a.cmd](a)


if __name__ == '__main__':
    main()
