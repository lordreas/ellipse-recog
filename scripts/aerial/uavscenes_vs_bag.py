"""AMtown01: the prepared UAVScenes truth (``aerial/uavscenes.SeqFrames``) against the bag truth of the demo
(``aerial/data.Frames`` with the fitted mount and shifts, docs/aerial_satellite.md section 2), frame by frame:
the image-to-map similarity (heading, nadir point, scale) and the LiDAR height above ground. Truth side only.

    env -u PYTHONPATH uv run python scripts/aerial/uavscenes_vs_bag.py
"""
from __future__ import annotations

import json

import numpy as np

from ellipse_recog.aerial import uavscenes as U
from ellipse_recog.aerial.data import Frames, Mount

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/uavscenes_vs_bag_AMtown01.json'


def main():
    F, M = Frames(), Mount.load()
    S = U.SeqFrames('AMtown01')
    j = np.searchsorted(F.z['t'], S.z['t'])
    j = np.clip(j, 0, F.n - 1)
    same = np.abs(F.z['t'][j] - S.z['t']) < 1e-3
    qs = S.queries()
    qs = qs[same[qs] & F.ok[j[qs]]]
    dth, dt_en, dagl = [], [], []
    for i in qs:
        H = 80.0
        Rb, tb, sb = F.true_similarity(int(j[i]), M, H)
        Ru, tu, su = S.true_similarity(int(i), None, H)
        dth.append(np.degrees(np.arctan2(Ru[1, 0], Ru[0, 0]) - np.arctan2(Rb[1, 0], Rb[0, 0])))
        dt_en.append(tu - tb)
        dagl.append(S.agl[i] - F.agl[j[i]])
    dth = (np.array(dth) + 180) % 360 - 180
    dt_en, dagl = np.array(dt_en), np.array(dagl)
    out = dict(queries=len(qs), heading_diff_median_deg=float(np.median(dth)),
               heading_diff_p95_abs_deg=float(np.percentile(np.abs(dth), 95)),
               nadir_diff_median_m=float(np.median(np.linalg.norm(dt_en, axis=1))),
               nadir_diff_p95_m=float(np.percentile(np.linalg.norm(dt_en, axis=1), 95)),
               nadir_diff_mean_en=np.mean(dt_en, 0).round(2).tolist(),
               agl_diff_median_m=float(np.nanmedian(dagl)), agl_diff_p95_abs_m=float(np.nanpercentile(np.abs(dagl), 95)),
               note='UAVScenes minus bag truth; bag truth includes shift_en (map georeference of the footprints) and '
                    'shift_q (mount tilt) of demos/aerial/mount.json; UAVScenes truth has no shift')
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
