"""BEVPlace++ forest rows checked on x, y and yaw only (docs/baseline_forest_retrain.md section 9), from the stored
per-query files. BEVPlace++ estimates x, y and yaw; roll and pitch of its answer come from the levelled scans. Here
the position error is the horizontal distance and the rotation error is the yaw error, in the development rule (no
answer outside 1 m and 5 deg on the development pair) and in the count form (found 2 m and 5 deg, wrong beyond 15 m).
The 3D lines reproduce the stored rows.

  bev_forest_se2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forest as FB
import forest_mapnull_table as T
import bev_forest_table as BT

def f2d(r, lim=1.0):
    return 'txy' in r and r['txy'] <= lim and abs(r['yaw']) <= 5.0
def thr2d(rows):
    bad = [r['score'] for r in rows if r['score'] is not None and not f2d(r)]
    return max(bad) if bad else 0.0
def frame(rows, t, planar):
    out = []
    for x in rows:
        has = 'te' in x
        out.append(dict(in_map=x['in_map'], answered=x['score'] is not None and x['score'] > t and has,
                        te=(x.get('txy') if planar else x.get('te')), txy=x.get('txy'),
                        re=(abs(x['yaw']) if (planar and has) else x.get('re')), score=x['score'] if has else np.nan))
    return pd.DataFrame(out)
for kind, pairs, dev in (('wp', T.WP_TEST, 'wp:q04_m03'), ('df', T.DF_TEST, 'df:c1_2023-10')):
    for m in ('bevplace_rt', 'bevplace_map', 'bevplace'):
        devrows = FB.load(BT.jsonl(dev, m))
        t3, t2 = FB.dev_threshold(devrows), thr2d(devrows)
        raw = sum((FB.load(BT.jsonl(p, m)) for p in pairs), [])
        for planar, t in ((False, t3), (True, t2)):
            c = T.forms(frame(raw, t, planar))
            print(f"{kind} {m:13s} {'x, y, yaw' if planar else '3D      '} threshold {t:6.1f}: n {c['n']} (in map {c['pos']}); "
                  f"(b) found / near / wrong {c['found']} / {c['near']} / {c['wrong']}; R100 (b) {c['rb']:.1f}; "
                  f"(a) place / pose {c['pa']} / {c['pp']} (A {c['A']}, W {c['W']}); R100 (a) {c['ra']:.1f}; found 1 m {c['f1']}")
        # answers of queries outside the map at the planar threshold, and no-threshold planar counts
        d = frame(raw, -1.0, True)
        print(f"      without a threshold, x, y, yaw: within 1 m and 5 deg {int(((d.te<=1)&(d.re<=5)).sum())}, within 2 m and 5 deg {int(((d.te<=2)&(d.re<=5)).sum())}, beyond 15 m {int((d.te>15).sum())}")
