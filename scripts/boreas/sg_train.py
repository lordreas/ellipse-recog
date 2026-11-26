"""Train the SegMatch random forest on Glen Shields and set its threshold at the paper's operating point.

Paper (section IV-B, IV-C): a target map is built; when the vehicle revisits the place, every segment of the local
cloud takes its 200 nearest map segments in feature space; the truth labels these pairs (same segment or not);
positives and negatives are kept at 1:50; 25 trees; the operating point of the classifier is a false positive
rate of 0.2. Here:

- target map: the Glen Shields outbound map (``segmatch`` map of the split ``outbound``);
- local clouds: the query form of sg_lib.py (40 m before the scan, scans 4 m apart, oracle odometry), one every
  ``--step`` metres of travel, at every place of the validation region (nearest map keyframe within 15 m and in the
  first 15% of the outbound arc length; boreas_plan.md section 9). The truth labels a pair true if the two
  centroids are within 1 m at the true pose;
- training sequences ``--train`` (default 2020-12-01, 2021-01-26, 2021-04-29); the threshold at a false positive
  rate of 0.2 is read on the pairs of the other sequences ``--hold`` (2021-07-20, 2021-09-14). The map drive is in
  neither. Nothing of the freeway is used.

Output: ``<SEG_ROOT>/forest/<tag>/forest.xml``, ``forest.json`` (threshold, ROC points, counts).

  env -u PYTHONPATH uv run python scripts/boreas/sg_train.py --tag gs-val --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib  # noqa: E402
from sg_lib import SEG_ROOT, TRUE_M, Seqs, query_cloud  # noqa: E402

from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.methods.segmatch import Forest, match, pair_features, segment_cloud  # noqa: E402
from ellipse_recog.submap.motion import travelled  # noqa: E402

TRAIN = ['boreas-2020-12-01-13-26', 'boreas-2021-01-26-11-22', 'boreas-2021-04-29-15-55']
HOLD = ['boreas-2021-07-20-17-33', 'boreas-2021-09-14-20-00']
G: dict = {}


def positions(seqs: Seqs, name: str, step: float) -> list[int]:
    """LiDAR stamps of the sequence, one every ``step`` m of travel, whose nearest outbound map keyframe is within
    15 m and in the first 15% of the outbound arc length (the validation region)."""
    from scipy.spatial import cKDTree
    m = splits_mod.load_map('outbound')
    s_max = m['s'].max()
    tree = cKDTree(m[['x', 'y']].values)
    seq = seqs(name)
    xy = seq.lidar.T[:, :2, 3]
    d, j = tree.query(xy)
    inreg = (d <= 15.0) & (m['s'].values[j] <= 0.15 * s_max) & (seq.pairing >= 0)
    s = travelled(seq.lidar.T)
    out, last = [], -1e9
    for i in np.flatnonzero(inreg):
        if s[i] - last >= step and seq.scan_path(int(seq.lidar.stamps[i])).exists():
            out.append(int(seq.lidar.stamps[i]))
            last = s[i]
    return out


def _pairs(job):
    name, stamp = job
    m, seqs = G['m'], G['seqs']
    V, rec, _ = query_cloud(m, seqs, name, stamp, 'submap')
    seg, _ = segment_cloud(V, m.p, center=np.zeros(3))
    cand, _ = match(seg, m.smap, None, m.p)
    if not len(cand['q']):
        return name, stamp, np.zeros((0, 35), np.float32), np.zeros(0, np.int8), len(seg), 0
    T = rec.T_map_lidar
    cw = seg.centroids @ T[:3, :3].T + T[:3, 3]
    y = (np.linalg.norm(cw[cand['q']] - m.smap.centroids[cand['m']], axis=1) <= TRUE_M).astype(np.int8)
    X = pair_features(seg.features[cand['q']], m.smap.features[cand['m']])
    from scipy.spatial import cKDTree
    has = int((cKDTree(m.smap.centroids).query(cw, 1)[0] <= TRUE_M).sum())
    return name, stamp, X, y, len(seg), has


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--train', nargs='*', default=TRAIN)
    ap.add_argument('--hold', nargs='*', default=HOLD)
    ap.add_argument('--step', type=float, default=5.0)
    ap.add_argument('--ratio', type=int, default=50)
    ap.add_argument('--trees', type=int, default=25)
    ap.add_argument('--max-depth', type=int, default=25)
    ap.add_argument('--min-sample', type=int, default=10)
    ap.add_argument('--fpr', type=float, default=0.2)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    out = SEG_ROOT / 'forest' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    m = make_method('segmatch', {})
    from ellipse_recog.eval.runner import map_workdir  # noqa: E402
    wd = map_workdir(m, 'outbound', sg_lib.work_root())
    m.load_map(wd)
    G['m'], G['seqs'] = m, Seqs()
    jobs = []
    for name in a.train + a.hold:
        st = positions(G['seqs'], name, a.step)
        jobs += [(name, s) for s in st]
        print(name, len(st), 'clouds', flush=True)
    t0 = time.time()
    res = []
    with get_context('fork').Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_pairs, jobs)):
            res.append(r)
            if k % 100 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f} s', flush=True)
    t_pairs = time.time() - t0
    rng = np.random.default_rng(a.seed)

    def stack(names):
        rr = [r for r in res if r[0] in names]
        X = np.concatenate([r[2] for r in rr])
        y = np.concatenate([r[3] for r in rr])
        return X, y, rr

    Xt, yt, rt = stack(set(a.train))
    pos = np.flatnonzero(yt == 1)
    neg = np.flatnonzero(yt == 0)
    neg = rng.choice(neg, min(len(neg), a.ratio * len(pos)), replace=False)
    sel = np.concatenate([pos, neg])
    t0 = time.time()
    forest = Forest.train(Xt[sel], yt[sel], ntrees=a.trees, max_depth=a.max_depth, min_sample=a.min_sample,
                          seed=a.seed)
    t_train = time.time() - t0
    forest.save(out / 'forest.xml')
    Xh, yh, rh = stack(set(a.hold))
    ph = forest.predict(Xh)
    pn = np.sort(ph[yh == 0])
    thr = float(np.quantile(pn, 1 - a.fpr))          # share of negatives above thr = fpr
    roc = []
    for t in np.unique(np.r_[np.linspace(0, 1, 26), thr]):
        roc.append(dict(threshold=float(t), fpr=float((ph[yh == 0] > t).mean()), tpr=float((ph[yh == 1] > t).mean())))
    info = dict(tag=a.tag, map_dir=str(wd), map_segments=len(m.smap.centroids), train=a.train, hold=a.hold,
                step_m=a.step, clouds_train=len(rt), clouds_hold=len(rh), pairs_train=int(len(yt)),
                positives_train=int(len(pos)), negatives_train_used=int(len(neg)), pairs_hold=int(len(yh)),
                positives_hold=int(yh.sum()), trees=forest.ntrees, max_depth=a.max_depth, min_sample=a.min_sample,
                ratio=a.ratio, fpr=a.fpr, threshold=thr, tpr_at_threshold=float((ph[yh == 1] > thr).mean()),
                segments_per_cloud_median=float(np.median([r[4] for r in res])),
                true_segments_per_cloud_median=float(np.median([r[5] for r in res])),
                knn_true_share=float(sum(int(r[3].sum() > 0) for r in res) / max(len(res), 1)),
                pairs_s=t_pairs, train_s=t_train, roc=roc)
    (out / 'forest.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != 'roc'}, indent=1))


if __name__ == '__main__':
    main()
