"""Landmarks of the query front-end against reference landmarks (docs/runtime_frontend.md).

  landmarks_check.py dump  --set S --out NAME     landmarks of the package on the path, every scan of the set
  landmarks_check.py compare --set S A B          count of differing landmarks and largest differences

``dump`` runs ``make_extractor(kind, **landmark_params)`` of the final design row (the extractor that the method
uses) on the 200 scans of the profile set and stores positions, saliency, size and tag per scan in
<T9>/runtime_frontend/lm_<set>_<NAME>.npz. The reference is a dump with the package of ``devel`` (an export of its
``src`` on the path). ``compare``: per scan, same count, same tags in the same order, largest absolute difference of
position, saliency and size; a landmark differs if its tag differs or its position differs by more than 1e-6 m.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def dump(a):
    import ellipse_recog
    from ellipse_recog.landmarks.base import make_extractor
    kind, lp = C.landmark_params(a.set)
    ex = make_extractor(kind, **lp)
    xs, ss, zs, ts, ns, cfg = [], [], [], [], [], ex.config()
    for uid, p in C.scans(a.set):
        lm = ex.extract(C.frame(uid, p))
        xs.append(np.asarray(lm.xyz, np.float32).reshape(-1, 3))
        ss.append(np.asarray(lm.saliency, np.float32))
        zs.append(np.asarray(lm.size, np.float32))
        ts.append(np.zeros(len(lm), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
        ns.append(len(lm))
    out = C.T9 / f'lm_{a.set}_{a.out}.npz'
    np.savez(out, xyz=np.concatenate(xs), sal=np.concatenate(ss), size=np.concatenate(zs), tag=np.concatenate(ts),
             n=np.array(ns), package=str(Path(ellipse_recog.__file__).resolve()), config=json.dumps(cfg, default=str))
    print('dump', out, 'package', ellipse_recog.__file__, 'landmarks', sum(ns), 'config hash', ex.config_hash(),
          flush=True)


def compare(a):
    A, B = (np.load(C.T9 / f'lm_{a.set}_{x}.npz') for x in (a.a, a.b))
    oa, ob = np.r_[0, np.cumsum(A['n'])], np.r_[0, np.cumsum(B['n'])]
    res = dict(set=a.set, a=a.a, b=a.b, scans=len(A['n']), landmarks_a=int(A['n'].sum()), landmarks_b=int(B['n'].sum()),
               scans_count_differs=0, landmarks_differ=0, max_pos=0.0, max_sal=0.0, max_size=0.0,
               scans_bit_equal=0, config_equal=str(A['config']) == str(B['config']))
    for k in range(len(A['n'])):
        sa, sb = slice(oa[k], oa[k + 1]), slice(ob[k], ob[k + 1])
        if A['n'][k] != B['n'][k]:
            res['scans_count_differs'] += 1
            res['landmarks_differ'] += int(max(A['n'][k], B['n'][k]))
            continue
        ta, tb = A['tag'][sa], B['tag'][sb]
        dp = np.abs(A['xyz'][sa].astype(np.float64) - B['xyz'][sb]).max(1) if A['n'][k] else np.zeros(0)
        bad = (ta != tb) | (dp > 1e-6)
        res['landmarks_differ'] += int(bad.sum())
        if A['n'][k]:
            res['max_pos'] = max(res['max_pos'], float(dp.max()))
            res['max_sal'] = max(res['max_sal'], float(np.abs(A['sal'][sa] - B['sal'][sb]).max()))
            res['max_size'] = max(res['max_size'], float(np.abs(A['size'][sa] - B['size'][sb]).max()))
        if (np.array_equal(A['xyz'][sa], B['xyz'][sb]) and np.array_equal(A['sal'][sa], B['sal'][sb])
                and np.array_equal(A['size'][sa], B['size'][sb]) and np.array_equal(ta, tb)):
            res['scans_bit_equal'] += 1
    print(json.dumps(res), flush=True)
    with open(C.T9 / 'landmarks_check.jsonl', 'a') as f:
        f.write(json.dumps(res) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['dump', 'compare'])
    ap.add_argument('--set', required=True, choices=list(C.SETS))
    ap.add_argument('--out', default='')
    ap.add_argument('a', nargs='?')
    ap.add_argument('b', nargs='?')
    a = ap.parse_intermixed_args()
    dump(a) if a.cmd == 'dump' else compare(a)


if __name__ == '__main__':
    main()
