"""Outram (Yin et al., ICRA 2024; release Pamphlett/Outram 54a3419) with our object landmarks as nodes: size of its
correspondence set per query (docs/baselines_extra.md section 3). Not a run of Outram: this counts, with the release's
rules, the vertex correspondences that its maximum-clique step (TEASER++ with PMC_EXACT) would receive.

Release rules re-stated (src/STDesc.cpp, BuildMapSTD / BuildSingleScanSTD / naive_selector; config
global_localization.yaml): every node forms triangles with pairs of its descriptor_near_num - 1 = 9 nearest nodes;
sides in [descriptor_min_len 0.5 m, descriptor_max_len 50 m]; one triangle per sorted side triple at 1 mm; hash key =
int(sorted sides / std_side_resolution 1 m) and the angles of the node normals (zero here: our nodes have no
normal); a query triangle searches the 27 neighbouring keys within 1.5 of its side vector and keeps every map
triangle with side difference below rough_dis_threshold 0.03 x |sides|; each kept pair gives three vertex
correspondences, duplicates removed. Nodes: map = the fused object landmarks of our KITTI global-localisation map
(objects only), query = the object landmarks of single scans (our processor extractor, car values).

  outram_check.py --seq 00 --n 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
MAPS = Path('/home/leonard/git/ellipse-recog/data/work/demos/kitti_baselines/sem/maps/ours_u')


def triangles(xyz, near=10, lo=0.5, hi=50.0):
    tree = cKDTree(xyz)
    _, nn = tree.query(xyz, k=min(near, len(xyz)))
    seen, tri = set(), []
    for i in range(len(xyz)):
        for m in range(1, nn.shape[1] - 1):
            for n in range(m + 1, nn.shape[1]):
                a, b, c = i, nn[i, m], nn[i, n]
                s = sorted((np.linalg.norm(xyz[a] - xyz[b]), np.linalg.norm(xyz[a] - xyz[c]),
                            np.linalg.norm(xyz[b] - xyz[c])))
                if s[0] < lo or s[2] > hi:
                    continue
                key = tuple(int(v * 1000) for v in s)
                if key in seen:
                    continue
                seen.add(key)
                tri.append((s, (a, b, c)))
    return tri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='00')
    ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    import kitti as K
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.api import Frame
    z = np.load(MAPS / f'u_{a.seq}' / 'map' / 'landmarks.npz')
    tag = z['tag']
    obj = z['xyz'][tag == 0]
    t0 = time.perf_counter()
    mt = triangles(obj)
    db: dict = {}
    for s, _ in mt:
        db.setdefault(tuple(int(v) for v in s), []).append(np.asarray(s))
    db = {k: np.stack(v) for k, v in db.items()}
    print(f'map {a.seq}: {len(obj)} object nodes ({len(z["xyz"])} landmarks), {len(mt)} triangles, '
          f'{len(db)} keys, {time.perf_counter() - t0:.0f} s', flush=True)
    ex = make_extractor('objects', max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)
    q = K.query_frames(a.seq)
    q = q[np.linspace(0, len(q) - 1, a.n).astype(int)]
    rows = []
    offs = [np.array(v) for v in np.ndindex(3, 3, 3)]
    for i in q:
        p = K.scan(a.seq, int(i))
        fr = Frame(f'k{a.seq}_{i}', p, np.zeros(len(p), np.float32), np.zeros(len(p), np.uint8),
                   np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
        lm = ex.extract(fr)
        xyz = np.asarray(lm.xyz, float)
        qt = triangles(xyz) if len(xyz) >= 3 else []
        pairs = 0
        for s, _ in qt:
            s = np.asarray(s)
            for o in offs:
                key = tuple((s + o - 1).astype(int))
                if np.linalg.norm(s - np.asarray(key, float)) >= 1.5 or key not in db:
                    continue
                pairs += int((np.linalg.norm(db[key] - s, axis=1) < 0.03 * np.linalg.norm(s)).sum())
        rows.append(dict(frame=int(i), nodes=int(len(xyz)), triangles=len(qt), triangle_pairs=pairs,
                         correspondences_max=3 * pairs))
        print(rows[-1], flush=True)
    c = np.array([r['correspondences_max'] for r in rows])
    out = dict(seq=a.seq, map_object_nodes=int(len(obj)), map_triangles=len(mt), queries=rows,
               median_nodes=float(np.median([r['nodes'] for r in rows])),
               median_correspondences_max=float(np.median(c)), max_correspondences_max=int(c.max()))
    o = Path('/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/baselines_extra/outram_check.json')
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'queries'}), flush=True)


if __name__ == '__main__':
    main()
