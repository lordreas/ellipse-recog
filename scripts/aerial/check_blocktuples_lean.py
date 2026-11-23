"""Check: the memory-lean block_tuples (int32 rows, one lexsort, filled in place) gives the same tuples and
descriptors in the same order as the cached map file of the 100 km2 box (built with np.unique before).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/check_blocktuples_lean.py
"""
import glob
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial.blocktuples import block_tuples  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    cfg, _ = load_config(f'{REPO}/configs/aerial/p3_final/tri_harris5k.toml')
    mp = MP.build_map('big_d_harris05_d5k_z19', 5000.0)
    old = np.load(glob.glob(f'{OUT}/maps/big_d_harris05_d5k_z19_h5000_*_blocks.npz')[0])
    x = np.c_[mp.x, np.zeros(len(mp))]                # as run.py: triples with gravity use 3D points with z = 0
    t0 = time.time()
    tu, hu = block_tuples(x, cfg)
    print(f'{len(tu):,} tuples in {time.time() - t0:.0f} s, '
          f'host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB')
    same = len(tu) == len(old['tuples']) and np.array_equal(tu, old['tuples']) and np.array_equal(hu, old['hashes'])
    print('same tuples and descriptors in the same order as the cached file:', same)
    sys.exit(0 if same else 1)


if __name__ == '__main__':
    main()
