"""RoMa v2 on image pairs (oracle at the true place; never part of a method). Runs in its own environment:

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/roma_pairs.py LIST OUT_DIR

LIST: text file, one pair per line "<name> <image A> <image B>". Output per pair: OUT_DIR/<name>.npz with
kpts_a, kpts_b (pixels), certainty (per sampled match) and the dense certainty map of A (low resolution).
Licence: RoMa v2 code MIT, DINOv3 backbone under the DINOv3 licence (weights in the RoMa v2 checkpoint).
"""
import os
import sys
import time

os.environ.setdefault('TORCH_HOME', '/home/leonard/git/ellipse-recog/data/work/models/torch')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    lst, out = sys.argv[1], sys.argv[2]
    n_sample = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    setting = sys.argv[4] if len(sys.argv) > 4 else 'base'      # 'base': 640 x 640, no high-resolution pass
    os.makedirs(out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 10 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
    from romav2 import RoMaV2
    model = RoMaV2()
    model.apply_setting(setting)
    model.bidirectional = True                       # matches in both directions (more, and more diverse)
    for line in open(lst):
        if not line.strip():
            continue
        name, a, b = line.split()
        dst = os.path.join(out, name + '.npz')
        if os.path.exists(dst):
            continue
        t0 = time.time()
        wa, ha = Image.open(a).size
        wb, hb = Image.open(b).size
        with torch.inference_mode():
            preds = model.match(a, b)
            matches, overlaps, pab, pba = model.sample(preds, n_sample)
            ka, kb = model.to_pixel_coordinates(matches, ha, wa, hb, wb)
        cert = overlaps.float().cpu().numpy()
        dense = {k: v.float().cpu().numpy() for k, v in preds.items()
                 if torch.is_tensor(v) and v.ndim >= 3 and 'overlap' in k.lower()}
        np.savez_compressed(dst, kpts_a=ka.float().cpu().numpy(), kpts_b=kb.float().cpu().numpy(), certainty=cert,
                            size_a=(wa, ha), size_b=(wb, hb), **{f'dense_{k}': v for k, v in dense.items()})
        print(f'{name}: {len(ka)} matches, {time.time() - t0:.2f} s', flush=True)


if __name__ == '__main__':
    main()
