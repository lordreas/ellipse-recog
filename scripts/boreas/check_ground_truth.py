"""M1 ground-truth check (plan section 13): how accurate is the yardstick?

For up to 50 frames each from sets A and B, start the fine ICP stage at the
ground-truth pose against the dense map and report the correction ICP makes
(median and 95th percentile, translation and rotation). Writes
WORK_ROOT/checks/ground_truth.json.
"""
import argparse
import json

import numpy as np

from ellipse_recog.boreas import splits
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval.refine import LEVELS, Refiner, build_dense_map, dense_map_dir
from ellipse_recog.eval.runner import SequenceCache
from ellipse_recog.geometry import pose_errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map-split', default='outbound')
    ap.add_argument('--n', type=int, default=50)
    a = ap.parse_args()
    wroot = work_root()
    seqs = SequenceCache(None)
    d = dense_map_dir(a.map_split, wroot)
    if not (d / 'info.json').exists():
        build_dense_map(a.map_split, wroot, splits.SPLITS_DIR, seqs)
    fine = Refiner(d, levels=LEVELS[-1:])
    q = splits.load_queries(a.map_split)
    out = {'dense_map': json.loads((d / 'info.json').read_text())}
    for s in ('A', 'B'):
        sub = q[q['set'] == s]
        sub = sub.iloc[np.linspace(0, len(sub) - 1, min(a.n, len(sub))).astype(int)]
        te, re, fit = [], [], []
        for _, r in sub.iterrows():
            seq = seqs(r['sequence'])
            if not seq.has_frame(int(r['lidar_stamp'])):
                continue
            rec = seq.record(int(r['lidar_stamp']), with_image=False)
            T, f, _ = fine.refine(rec.frame, rec.T_map_lidar)
            t, ro = pose_errors(T, rec.T_map_lidar)
            te.append(t)
            re.append(ro)
            fit.append(f)
        if te:
            out[s] = {'frames': len(te), 'translation_m_median': float(np.median(te)),
                      'translation_m_p95': float(np.percentile(te, 95)), 'rotation_deg_median': float(np.median(re)),
                      'rotation_deg_p95': float(np.percentile(re, 95)), 'fitness_median': float(np.median(fit))}
        print(s, out.get(s))
    p = wroot / 'checks' / 'ground_truth.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(p)


if __name__ == '__main__':
    main()
