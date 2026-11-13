"""Debug files of the object front-end (item V7) for the common viewer and figures: the sensor image becomes the
rectified left image with the SAM segments of the window's last labelled frame, the landmark pixels the object
centres in that image (``objects.sensor_view``). Everything else of the debug file stays.

Usage: env -u PYTHONPATH uv run python scripts/vio/objects_debug_view.py data/work/demos/euroc/debug/obj_t8
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import objects as O  # noqa: E402


def main():
    for f in sorted(Path(sys.argv[1]).glob('*.npz')):
        z = dict(np.load(f, allow_pickle=False))
        seq, t_end = f.stem.split('@')[0], int(f.stem.split('@')[1].split('__')[0])
        Tq = z['T_query_to_body']
        xb = z['q_x'] @ Tq[:3, :3].T + Tq[:3, 3]
        path, uv = O.sensor_view(seq, t_end, xb)
        z['image'], z['landmark_uv'] = str(path), uv
        np.savez(f, **z)
        print(f.name, int(np.isfinite(uv).all(1).sum()), 'of', len(uv), 'in view')


if __name__ == '__main__':
    main()
