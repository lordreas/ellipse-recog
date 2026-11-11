"""Monocular metric depth with Depth Anything 3 (DA3METRIC-LARGE), run in its own environment.

The package needs numpy < 2, so it lives in WORK_ROOT/envs/da3 (see docs/boreas_log.md), separate
from the project environment. Usage:

    data/work/envs/da3/bin/python scripts/boreas/mono_depth_da3.py LIST OUT_DIR [--res 1008] [--focal FX]

LIST holds one "<key> <image path>" per line. For each image, OUT_DIR/<key[:2]>/<key>.npz gets
``depth`` (float16, metres along the camera z axis, at the processing resolution) and ``sky`` (bool)
when the model provides it. The model output is canonical depth; metric depth = output * focal / 300
with the focal length in pixels at the processing resolution (model card).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('list')
    ap.add_argument('out', type=Path)
    ap.add_argument('--res', type=int, default=1008)
    ap.add_argument('--focal', type=float, default=1440.16, help='focal length in pixels at full image width')
    ap.add_argument('--width', type=int, default=2448, help='full image width the focal length refers to')
    ap.add_argument('--model', default='depth-anything/DA3METRIC-LARGE')
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[2] / 'data/work/models/hf'))
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(a.model).to('cuda').eval()
    items = [line.split(maxsplit=1) for line in Path(a.list).read_text().splitlines() if line.strip()]
    todo = [(k, p) for k, p in items if not (a.out / k[:2] / f'{k}.npz').exists()]
    print(f'{len(items)} images, {len(todo)} to do', flush=True)
    t0 = time.time()
    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        for key, path in chunk:                      # one image per call: the model treats a list as views of one scene
            with torch.no_grad():
                pred = model.inference([path], process_res=a.res, process_res_method='upper_bound_resize')
            d = np.asarray(pred.depth[0], dtype=np.float32)
            focal = a.focal * d.shape[1] / a.width
            out = {'depth': (d * focal / 300.0).astype(np.float16)}
            sky = getattr(pred, 'sky', None)
            if sky is not None:
                out['sky'] = np.asarray(sky[0]).astype(bool)
            target = a.out / key[:2] / f'{key}.npz'
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, **out)
            tmp.replace(target)
        if (s // a.batch) % 50 == 0:
            print(f'{s + len(chunk)}/{len(todo)} {time.time() - t0:.0f} s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    sys.exit(main())
