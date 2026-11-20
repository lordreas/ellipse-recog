"""The moved Glen Shields maps of the count test (docs/scale_limits.md, item 3): joint maps with the one part ``gs``
(the stored Glen Shields map), yaw 0, moved by an offset, and their engine caches (the union of the own caches: the
same map tuples and descriptors, the objects moved) and chance tables.

Offsets: ``limits-s0`` (0, 0), ``limits-s250`` (176,778, 176,778) m = 250.0 km, ``limits-s1000`` (707,106, 707,106) m
= 1,000.0 km; multiples of the 3 m vote cells of the triples (their bins are fixed to the frame origin; the other grids
start at the map minimum and move with the map).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/shift_maps.py
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
OFFSETS = {'limits-s0': 0.0, 'limits-s250': 176_778.0, 'limits-s1000': 707_106.0}
CONFIG = REPO / 'configs' / 'limits' / 'cross_limits.toml'
METHODS = ('v3_quat_nb_q8', 'ours_gpu_tri_comb')         # the two caches (quads, triples)


def main():
    from ellipse_recog.api import make_method
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cross import joint as J
    from ellipse_recog.landmarks.map import LandmarkMap
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    ms = {}
    for name in METHODS:
        p = json.loads(json.dumps(cfg[name]))
        m = make_method(p.pop('method'), p)
        ms[name] = (m, (m.ecfg if m.triple else EngineConfig(), m._map_select()))
    for name, off in OFFSETS.items():
        o = [off, off, 0.0]
        G = J._transform(0.0, o, False)
        wd = J.build(name, [J.Part('gs', 'gs')], fixed={'gs': dict(source='gs', mirror=False, yaw=0.0, offset=o,
                                                                   G=G.tolist())})
        J.union_caches(name, {k: v[1] for k, v in ms.items()})
        for k, (m, _) in ms.items():
            m.lmap = LandmarkMap.load(wd / 'landmarks.npz')
            m._prepare_accept(wd)
        print(name, 'offset', o, 'ready', flush=True)


if __name__ == '__main__':
    main()
