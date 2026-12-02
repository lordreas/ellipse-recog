"""Where the scale space front-end spends its time on one Spires submap (torch profiler; docs/jetson_runtime.md).

    WORK_ROOT=... python scripts/jetson/ss_profile.py
"""
from __future__ import annotations

import json
import time

import numpy as np

from common import BENCH, proc_mem_mb
from frontend import level_rotation


def main():
    import torch
    from ellipse_recog.landmarks.scale_space import ScaleSpace
    z = np.load(BENCH / 'fe' / 'sp.npz')
    pts = np.split(z['pts'], np.cumsum(z['n'])[:-1])
    k = int(z['first_end'])
    p = np.concatenate([x.astype(np.float64) for x in pts[:k + 1]])   # a cloud of the submap's size (no registration)
    pl = p @ level_rotation(z['up'][k]).T
    ss = ScaleSpace(**json.loads(str(z['dets']))['ss_tsdf@D030'])
    print({k_: v for k_, v in ss.params.items()})
    for _ in range(2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ss.run(pl, None)
        torch.cuda.synchronize()
        print('run ms', 1e3 * (time.perf_counter() - t0), 'GPU peak MB', torch.cuda.max_memory_allocated() / 2 ** 20,
              proc_mem_mb(), flush=True)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        ss.run(pl, None)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=15, max_name_column_width=40))


if __name__ == '__main__':
    main()
