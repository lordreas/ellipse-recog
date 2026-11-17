"""Objects of accumulated scans (form i) against single scans: count, extent and repeatability, and the effect
of the extractor values that a denser cloud might need changed (docs/scale_submap.md, section 1).

On a stretch of the Glen Shields map drive (160 keyframes from keyframe 300, about 320 m; ground-truth poses, map
builder side): windows of n keyframes (2 m apart) accumulated in the frame of the centre keyframe, objects
extracted once (``ObjectsGPU``, frozen values unless changed). Repeatability: share of the objects of a window
with an object of the window 10 m further (5 keyframes) within 0.8 m, both in the map frame; per range band of
the object from the window centre. ``scan`` is one keyframe.

Extractor values tried: the link distance of the clustering (``base + slope * range``, capped; frozen 0.3 m,
0.012, 0.9 m; module constant ``objects_gpu.LINK``, swapped for the call), ``max_footprint`` (4 m), ``min_points``
(6 voxels), ``max_range`` (100 m).

  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/lidar_submap_objects.py
Output: ``data/work/demos/scale/submap/objects_repeatability.csv``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence  # noqa: E402
from ellipse_recog.landmarks import objects_gpu as og  # noqa: E402
from ellipse_recog.landmarks.objects_gpu import ObjectsGPU  # noqa: E402
from ellipse_recog.methods.ours_submap import submap_root  # noqa: E402
from ellipse_recog.submap.build import frame_of  # noqa: E402

FROZEN = dict(max_range=100.0, max_footprint=4.0, min_extent_z=0.25, min_points=6)
VARIANTS = [('scan', 0, None, {}), ('window 10 m', 5, None, {}), ('window 20 m', 10, None, {}),
            ('window 40 m', 20, None, {}),
            ('window 20 m, slope 0.006', 10, dict(slope=0.006), {}),
            ('window 20 m, slope 0', 10, dict(slope=0.0), {}),
            ('window 20 m, slope 0.006, cap 0.6', 10, dict(slope=0.006, cap=0.6), {}),
            ('window 20 m, footprint 8 m', 10, None, dict(max_footprint=8.0)),
            ('window 20 m, min points 12', 10, None, dict(min_points=12)),
            ('scan, footprint 8 m', 0, None, dict(max_footprint=8.0))]


def main():
    m = splits_mod.load_map('outbound').iloc[300:460]
    seq = Sequence(m['sequence'].iloc[0], require_complete=False)
    recs = [seq.record(int(s), with_image=False) for s in m['lidar_stamp']]
    P = [r.frame.points for r in recs]
    T = [r.T_map_lidar for r in recs]

    def extract(pts, link, kw):
        ex = ObjectsGPU(**{**FROZEN, **kw})
        old = dict(og.LINK)
        if link:
            og.LINK.update(link)
        try:
            return ex.extract(frame_of(pts))
        finally:
            og.LINK.update(old)

    def window(c, n, link, kw):
        Tinv = np.linalg.inv(T[c])
        parts = []
        for k in range(c - n // 2, c + n // 2 + 1):
            M = (Tinv @ T[k]).astype(np.float32)
            parts.append(P[k] @ M[:3, :3].T + M[:3, 3])
        lm = extract(np.concatenate(parts), link, kw)
        x = lm.xyz.astype(np.float64)
        return x @ T[c][:3, :3].T + T[c][:3, 3], np.linalg.norm(x[:, :2], axis=1), lm

    rows = []
    for name, n, link, kw in VARIANTS:
        parts, count, size = [], [], []
        for c in range(20, 140, 10):
            a, ra, lm = window(c, n, link, kw)
            b, _, _ = window(c + 5, n, link, kw)
            d, _ = cKDTree(b).query(a)
            parts.append(pd.DataFrame(dict(r=ra, d=d)))
            count.append(len(a))
            size.append(np.median(lm.size))
        d = pd.concat(parts)
        r = dict(variant=name, keyframes=max(n, 0) + 1, objects=float(np.mean(count)), size_med=float(np.median(size)),
                 repeat_08=100 * float((d['d'] <= 0.8).mean()))
        for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 100)):
            s = d[(d['r'] > lo) & (d['r'] <= hi)]
            r[f'repeat_{lo}_{hi}'] = 100 * float((s['d'] <= 0.8).mean()) if len(s) else np.nan
        rows.append(r)
        print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(submap_root() / 'objects_repeatability.csv', index=False)
    print(out.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
