"""Time of the triple enumeration (map triples of every view and the stop list, on the processor, one thread) per km of
map, on own maps and parts (docs/scale_lookup.md section 12; nothing is written)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402
import mapsize as Ms  # noqa: E402


def main():
    from ellipse_recog.core.tuples import map_tuples, select_map_tuples
    from ellipse_recog.core.types import LandmarkSet
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    rows = []
    for qs in ('k13', 'n0526'):
        m = B.method(qs)
        ecfg, sel = m.m.ecfg, m.m._map_select()
        dirs = [('own', B.own_dir(qs))]
        plan = B.plan(qs)['steps']['100']
        for p in plan[:4]:
            kf = Ms.part_frames(p)
            pre = f'ours_u_{B.QSETS[qs]["data"]}'
            dirs.append((p['data'] + ' ' + p['seq'], B.MS / 'parts' / pre / Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf)) / 'map'))
        for name, wd in dirs:
            lm = LandmarkMap.load(wd / 'landmarks.npz')
            km = float(np.linalg.norm(np.diff(lm.keyframes[:, :3, 3], axis=0), axis=1).sum() / 1e3)
            t0 = time.perf_counter()
            ls = LandmarkSet(lm.xyz, views=boreas_views(lm))
            t, h = map_tuples(ls.x, ls.views, ecfg)
            t1 = time.perf_counter()
            r, info = select_map_tuples(t, h, sel, ecfg.hash_radius, None, None)
            t2 = time.perf_counter()
            rows.append(dict(qset=qs, map=name, km=km, triples=int(len(r)), enumerate_s=t1 - t0, stop_list_s=t2 - t1,
                             s_per_km=(t2 - t0) / max(km, 1e-9)))
            print(json.dumps(rows[-1]), flush=True)
    (B.OUT / 'enum_time.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
