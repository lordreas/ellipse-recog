"""Storage of the map at the steps of plan_1000 (docs/baseline_scale.md section 4.6), per method, from the part files.

Baselines: bytes per entry of their stored files (BEVPlace++ global float32 and local features; float16 table on the
GPU; Scan Context float32 descriptor, float64 + ring key in memory; EgoNN global float32 and local features). The
local features of the Argoverse 2 parts of BEVPlace++ are not stored (on demand); their full-store size is counted
with the mean bytes per entry of the stored parts. Ours: 13 bytes per landmark + 4 per observation + 24 bytes of
map-null thresholds per map (the on-robot form of docs/map_null.md), counted from the landmark parts.

  BS_PLAN=plan_1000.json storage.py <query set> [steps...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullscale as F  # noqa: E402

q = sys.argv[1]
steps = sys.argv[2:] or ['100', '316', '1000']
blocks, n_own, st, _ = F.layout(q, 'all')
pre = f'ours_u_{F.QSETS[q][0]}'
root = F.MS.OUT / 'parts'


def bev_local(name):
    d = root / 'bevplace' / name
    if (d / 'src.txt').exists():
        sd = root / 'bevplace' / (d / 'src.txt').read_text().strip()
        off, rows = np.load(sd / 'off.npy'), np.load(d / 'rows.npy')
        return int((off[rows + 1] - off[rows]).sum()) * 260, len(rows)
    if (d / 'ondemand').exists():
        return None, len(np.load(d / 'G.npy', mmap_mode='r'))
    off = np.load(d / 'off.npy')
    return int(off[-1]) * 260, len(off) - 1


def ours_bytes(b):
    if b['mirror']:
        name = F.MS.part_name(dict(data=b['data'], seq=b['seq'], mirror=False,
                                   kind_frames={'_u_': 'unique', '_r_': 'repeated'}.get(
                                       next((k for k in ('_u_', '_r_') if k in b['name']), ''), '')), b['frames'])
    else:
        name = b['name']
    wd = root / pre / F.MS.uname(pre, name) / 'map' / 'landmarks.npz'
    if not wd.exists():
        return None
    z = np.load(wd)
    return 13 * len(z['xyz']) + 4 * len(z['obs_kf']) + 24


for s in steps:
    if s not in st:
        print(q, s, 'not in the plan')
        continue
    k = st[s]['parts']
    E = n_own + st[s]['E']
    used = blocks[:k + 1]
    loc, n_loc, n_od, ob, miss = 0, 0, 0, 0, 0
    for b in used[1:]:
        lb, n = bev_local(b['name'])
        if lb is None:
            n_od += n
        else:
            loc += lb
            n_loc += n
        o = ours_bytes(b)
        if o is None:
            miss += 1
        else:
            ob += o
    per = loc / max(n_loc, 1)
    print(json.dumps(dict(qset=q, step=s, km=st[s]['km'], entries=E, bev_global_disk_gb=E * 32768 / 1e9,
                          bev_gpu_fp16_gb=E * 16384 / 1e9, bev_local_stored_gb=loc / 1e9,
                          bev_local_full_store_gb=(loc + per * n_od) / 1e9, bev_local_bytes_per_entry=per,
                          sc_disk_gb=E * 4800 / 1e9, sc_memory_gb=E * 9760 / 1e9, egonn_global_gb=E * 1024 / 1e9,
                          egonn_local_gb=E * 67058 / 1e9, ours_gb=ob / 1e9, ours_parts_missing=miss)))
