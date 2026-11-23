"""Image check, second stage, step 2: RoMa v2 on the pairs of ic_roma_prep.py. Runs in the existing RoMa environment
(read-only, no download; weights romav2.0.1.pt in data/work/models/torch). Licence: RoMa v2 code MIT, DINOv3
backbone under the DINOv3 licence (weights in the RoMa v2 checkpoint). No image leaves this machine.

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/ic_roma_pairs.py \
        LIST OUT_DIR [n_sample=5000] [gpu_gb=6]

Output per pair OUT_DIR/<name>.npz: kpts_a, kpts_b (pixels of A and B), certainty, ms (match and sample time),
gpu_peak_mb.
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
    gpu_gb = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
    torch.set_num_threads(2)
    os.makedirs(out, exist_ok=True)
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb / total))
    from romav2 import RoMaV2
    model = RoMaV2()
    model.apply_setting('base')                        # 640 x 640, no high-resolution pass
    model.bidirectional = True
    n = 0
    for line in open(lst):
        if not line.strip():
            continue
        name, a, b = line.split()
        dst = os.path.join(out, name + '.npz')
        if os.path.exists(dst):
            continue
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wa, ha = Image.open(a).size
        wb, hb = Image.open(b).size
        with torch.inference_mode():
            preds = model.match(a, b)
            matches, overlaps, pab, pba = model.sample(preds, n_sample)
            ka, kb = model.to_pixel_coordinates(matches, ha, wa, hb, wb)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        np.savez_compressed(dst, kpts_a=ka.float().cpu().numpy(), kpts_b=kb.float().cpu().numpy(),
                            certainty=overlaps.float().cpu().numpy(), size_a=(wa, ha), size_b=(wb, hb), ms=ms,
                            gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
        n += 1
        if n % 50 == 1:
            print(f'{name}: {len(ka)} matches, {ms:.0f} ms, GPU peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB',
                  flush=True)
    print(f'done, {n} pairs', flush=True)


if __name__ == '__main__':
    main()
