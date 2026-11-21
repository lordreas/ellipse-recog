"""Check: block-wise map tuples (aerial/blocktuples.py) equal core.tuples.map_tuples on the flight-area map.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/check_blocktuples.py d_harris05_d5k
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial.blocktuples import block_tuples  # noqa: E402
from ellipse_recog.core.tuples import map_tuples  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    v = sys.argv[1] if len(sys.argv) > 1 else 'd_harris05_d5k'
    cfg, _ = load_config(f'{REPO}/configs/aerial/sat_tri3d_known.toml')
    m = MP.build_map(f'sat_{v}', 650)
    x = np.c_[m.x, np.zeros(len(m))]
    t1, h1 = map_tuples(x, None, cfg)
    t2, h2 = block_tuples(x, cfg, block_m=300.0)
    k1 = {tuple(r) for r in np.asarray(t1, np.int64)}
    k2 = {tuple(r) for r in np.asarray(t2, np.int64)}
    print(f'{v}: map_tuples {len(t1):,}, block_tuples {len(t2):,}, same tuples {k1 == k2}; '
          f'only in one build {len(k1 ^ k2)}')
    o1 = np.lexsort(np.asarray(t1, np.int64).T[::-1])
    o2 = np.lexsort(np.asarray(t2, np.int64).T[::-1])
    if k1 == k2:
        print('largest descriptor difference (float32)', float(np.abs(h1[o1] - h2[o2]).max()))


if __name__ == '__main__':
    main()
