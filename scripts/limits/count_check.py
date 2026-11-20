"""The match count of the methods against the float64 count at the same pose (docs/scale_limits.md, item 3).

For every query of a pack and every group with a pooled pose (at least 3 pooled pairs), the count of the method's
back-end (``run_backend``: kernels or CPU engine) is compared with the count rule in float64 at the group's pooled pose
(the rule of ``scripts/cross/precision.py`` at D = 0, ``gpu/count_grid.count_float64``: the nearest map object of every
moved query object within the radius, every map object once). With ``count_local`` the two should agree; the reference
count with its centre far from the place (``count_center`` pinned, the map moved) shows the float32 effect.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/limits/count_check.py --map joint:limits-s250 --methods v3_quat_nb_q8_cl v3_quat_nb_q8_pin
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
CONFIG = REPO / 'configs' / 'limits' / 'cross_limits.toml'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--pack', default='gs-val')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from scipy.spatial import cKDTree
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.cross import data as D
    kind, name = a.map.split(':', 1)
    wd = D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name
    P = D.Pack.load(a.pack)
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    out = Path(a.out) if a.out else work_root() / 'demos' / 'limits' / 'tables' / 'count_check.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    for meth in a.methods:
        p = json.loads(json.dumps(cfg[meth]))
        m = make_method(p.pop('method'), p)
        m.name = meth
        m.load_map(wd)
        xm = np.asarray(m.lmap.xyz, np.float64)
        tree = cKDTree(xm)
        r = float(m.ecfg.count_radius) if m.triple else float(m.cfg.verification_radius)
        groups = differ = tops = top_differ = 0
        delta = []
        per = []
        for i in range(0, len(P), a.every):
            x = np.asarray(P.landmarks(i), np.float64)
            res = m.run_backend(x)
            g_n = int(res.get('groups', 0))
            if not g_n:
                continue
            top = int(np.lexsort((-np.asarray(res['votes']), -res['count']))[0])
            for g in range(g_n):
                if res['pairs'][g] < 3:
                    continue
                q = x @ res['R_pool'][g].T + res['t_pool'][g]
                d, j = tree.query(q, distance_upper_bound=r)
                c64 = len(set(j[np.isfinite(d) & (d <= r)].tolist()))
                c = int(res['count'][g])
                groups += 1
                differ += c != c64
                if c != c64:
                    delta.append(c - c64)
                if g == top:
                    tops += 1
                    top_differ += c != c64
                    per.append(dict(uid=str(P.uid[i]), count=c, count64=c64))
        row = dict(map=a.map, method=meth, pack=a.pack, every=a.every, groups=groups, groups_differ=differ,
                   tops=tops, tops_differ=top_differ, delta_min=min(delta) if delta else 0,
                   delta_max=max(delta) if delta else 0)
        print(json.dumps(row), flush=True)
        with open(out, 'a') as f:
            f.write(json.dumps({**row, 'tops_list': per}) + '\n')
        del m


if __name__ == '__main__':
    main()
