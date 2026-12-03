"""Workstation side of the BEVPlace++ Jetson bench (docs/jetson_bevplace.md): export of the query inputs and map list.

    SPIRES_ROOT=... WORK_ROOT=... env -u PYTHONPATH uv run python scripts/jetson/bev_export.py [--n 100]

Writes WORK_ROOT/demos/jetson/bev/<set>.npz for the sets sub, scan (Spires tuning queries of Keble College, evenly
spaced) and kitti (stored queries of KITTI 07, own map 07), plus <set>.json (map folders relative to WORK_ROOT, the
parameters of our chain). Per query: the raw scans of the window (de-skewed), their poses, the levelling rotation
(input of our chain, as runtime_cuda.py chain) and the levelled cloud of BEVPlace++ (as timing.py base). No ground truth.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ['WORK_ROOT'])
sys.path[:0] = [str(REPO / 'scripts' / 'spires'), str(REPO / 'scripts' / 'spires_baselines')]
import runtime_cuda as RC  # noqa: E402
import common as SC  # noqa: E402  (scripts/spires_baselines/common.py)
import run as Rn  # noqa: E402

OUT = WORK / 'demos' / 'jetson' / 'bev'
SITE = 'keble'
ROWS = {'sub': ('C', 50, 'r6_C'), 'scan': ('C', 50, 'r6_C'), 'kitti': ('objects', 8, '')}
MEMBER_CAP = 65536


def our_params(variant, groups, lmrule, site, cloud):
    """Parameters and map folder of runtime_cuda.chain_method (the method is not built here)."""
    import ellipse_recog.api as api
    got = {}

    class Stub:
        def load_map(self, wd):
            got['wd'] = str(Path(wd).resolve().relative_to(WORK.resolve()))
    orig = api.make_method
    api.make_method = lambda name, p: (got.update(method=name, params=p), Stub())[1]
    try:
        rule = None
        if lmrule:
            import tomllib
            rule = tomllib.loads((REPO / 'configs' / 'spires' / 'lmrules.toml').read_text())['rows'][lmrule]['lmrule']
        spec, cap = RC.VARIANT_SPEC[variant]
        RC.chain_method(spec, site, 'v5scan' if cloud == 'scan' else 'v5sub', groups, cap, rule, cloud == 'kitti',
                        MEMBER_CAP)
    finally:
        api.make_method = orig
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    Q = RC.E.queries('tune')
    Q = Q[Q['site'].str.lower().str.contains(SITE)].reset_index(drop=True)
    site = Q['site'].iloc[0]
    Q = Q.iloc[np.linspace(0, len(Q) - 1, a.n).astype(int)].to_dict('records')
    for cloud, (variant, groups, lmrule) in ROWS.items():
        z, names = {}, []
        if cloud == 'kitti':
            items = list(RC.timing_items('kitti', 0))
            items = [it for it in items if it[1].startswith('kitti07_') and it[0] == '07'][:a.n]
            bev_wd = WORK / 'demos' / 'kitti_baselines' / 'maps' / 'bevplace' / '07'
            msite = '07'
        else:
            items = [(site, r['uid'], *RC.spires_input(r, cloud), r) for r in Q]
            bev_wd = Rn.map_dir('bevplace', site, cloud)
            msite = site
        for i, (_, name, scans, T, R, row) in enumerate(items):
            names.append(name)
            for j, s in enumerate(scans):
                z[f'q{i}_s{j}'] = np.ascontiguousarray(s, np.float32)
            z[f'q{i}_T'] = np.asarray(T)
            z[f'q{i}_ns'] = np.int64(len(scans))
            if R is not None:
                z[f'q{i}_R'] = np.asarray(R)
            if cloud == 'kitti':
                z[f'q{i}_bev'] = np.ascontiguousarray(scans[0], np.float32)
            else:
                p, Rq = SC.query_cloud(name, cloud)
                z[f'q{i}_bev'] = SC.level(SC.min_range(p), Rq).astype(np.float32)
        np.savez(OUT / f'{cloud}.npz', names=np.array(names), **z)
        meta = dict(set=cloud, site=msite, names=names, row=dict(variant=variant, groups=groups, lmrule=lmrule,
                                                                 member_cap=MEMBER_CAP),
                    ours=our_params(variant, groups, lmrule, msite, cloud),
                    bev_map=str(Path(bev_wd).resolve().relative_to(WORK.resolve())),
                    bev_query='levelled cloud beyond the minimum range (timing.py base)' if cloud != 'kitti'
                    else 'raw scan')
        (OUT / f'{cloud}.json').write_text(json.dumps(meta, indent=1, default=str))
        print(cloud, len(names), meta['ours']['wd'], meta['bev_map'], f"{(OUT / f'{cloud}.npz').stat().st_size / 1e6:.0f} MB",
              flush=True)


if __name__ == '__main__':
    main()
