"""Engine change of 2026-12-30 (docs/boreas_log.md): GPU memory of the map lookup table without and with the pruned sub-cells (entries a query never reads).
Development maps: KITTI 13 own map (small) and the 100 km joint map ours_u_k13_all_100 (largest that fits 4 GB)."""
import json, os, sys
from pathlib import Path
W = Path(__file__).resolve().parents[2]
M = Path('/home/leonard/git/ellipse-recog')
for p in ('scripts/kitti_baselines', 'scripts/lidar_benchmarks', 'src'):
    sys.path.insert(0, str(W / p))
import numpy as np
import torch
DEMOS = M / 'data' / 'work' / 'demos'
LOCAL = M / 'data' / 'work' / 'cleanup' / 'prune_mirror'    # symlinks to the maps (layout files land here)
MAPS = {'k13_own': (DEMOS / 'scale_lookup' / 'parts', 'ours_u_kitti', 'ours_u_kitti_own_k13'),
        'k13_100km': (DEMOS / 'scale_lookup' / 'maps', 'ours_u', 'ours_u_k13_all_100')}


def mirror(name):
    parts, grp, mname = MAPS[name]
    out = LOCAL / name
    wd = out / grp / mname / 'map'
    wd.mkdir(parents=True, exist_ok=True)
    for f in (parts / grp / mname / 'map').iterdir():
        if not (wd / f.name).exists():
            (wd / f.name).symlink_to(f)
    eng = out / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for f in (parts / 'demos' / 'boreas' / 'engine').glob(f'{mname}-*'):
        if not (eng / f.name).exists():
            (eng / f.name).symlink_to(f)
    return wd


import lc as L
import ellipse_recog.gpu.backend_tri as BT
res = {}
for name in MAPS:
    wd = mirror(name)
    for prune in (False, True):
        BT.PRUNE_UNREAD = prune
        torch.cuda.empty_cache()
        a0 = torch.cuda.memory_allocated()
        m = L.unified('ours_uf', 'kitti')
        m.load(wd)
        g = m.m.backend.grid
        nb = g.nbytes()
        r = dict(entries=int(g.M), pruned_cap=m.m.backend.pruned_cap, table_bytes=int(sum(nb.values())), **nb,
                 gpu_allocated_after_load=int(torch.cuda.memory_allocated() - a0))
        res[f'{name}/{"pruned" if prune else "full"}'] = r
        print(name, prune, json.dumps(r), flush=True)
        del m, g
        import gc; gc.collect()
print(json.dumps(res, indent=1))
(LOCAL / 'prune_memory.json').write_text(json.dumps(res, indent=1))
