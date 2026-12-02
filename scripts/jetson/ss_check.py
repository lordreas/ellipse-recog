"""Scale space landmarks of one cloud on the graphics processor and on the processor (docs/jetson_runtime.md: why the
Jetson's scale space landmarks differ from the workstation's).

    WORK_ROOT=... python scripts/jetson/ss_check.py --tag jetson
Output: WORK_ROOT/demos/jetson/out/<tag>/ss_check.npz (keys cuda, cpu).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import BENCH
from frontend import level_rotation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--no-tf32', action='store_true', help='cuDNN convolutions without TF32')
    a = ap.parse_args()
    if a.no_tf32:
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    from ellipse_recog.landmarks.scale_space import ScaleSpace
    z = np.load(BENCH / 'fe' / 'sp.npz')
    pts = np.split(z['pts'], np.cumsum(z['n'])[:-1])
    k = int(z['first_end'])
    pl = pts[k].astype(np.float64) @ level_rotation(z['up'][k]).T          # one scan, levelled
    P = json.loads(str(z['dets']))['ss_tsdf@D030']
    out = {}
    for dev in ('cuda', 'cpu'):
        out[dev] = np.asarray(ScaleSpace(**P, device=dev).run(pl, None)[0], np.float64).reshape(-1, 3)
        print(dev, len(out[dev]), flush=True)
    (BENCH / 'out' / a.tag).mkdir(parents=True, exist_ok=True)
    np.savez(BENCH / 'out' / a.tag / f"ss_check{'_notf32' if a.no_tf32 else ''}.npz", **out)


if __name__ == '__main__':
    main()
