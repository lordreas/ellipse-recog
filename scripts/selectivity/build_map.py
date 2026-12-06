"""Build the U map of KITTI 13 (development; 2 m keyframes of frames [0, 900)) and its triple engine cache.

  build_map.py kitti13
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    name = sys.argv[1]
    import lc as L
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    s = C.SETS[name]
    D = C.Dm.dataset(s['data'])
    m = L.unified('ours_u', s['data'])
    wd = C.map_dir(name)
    kf = C.map_frames(name)
    if not (wd / '.built').exists():
        print(f'building {wd}: {len(kf)} keyframes', flush=True)
        m.build(D, s['mseq'], kf, wd)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    if not engine_cache_path(wd, ecfg, sel).exists():
        build_engine(wd, ecfg, sel, gpu=False)
    print(engine_cache_path(wd, ecfg, sel))


if __name__ == '__main__':
    main()
