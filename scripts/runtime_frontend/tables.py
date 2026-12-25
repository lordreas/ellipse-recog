"""Markdown tables of the front-end study from the JSON outputs (docs/runtime_frontend.md).

  tables.py profile TAG_BEFORE TAG_AFTER    stage table, before / after per set
  tables.py chain TAG                       full chain before / after (chain_<set>_{before,after}_TAG.json)
  tables.py variants TAG                    gain of each change (variants_<set>_TAG.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SETS = ('kitti', 'nclt', 'mulran')
NAMES = {
    'chain': 'whole front-end call (extraction + landmark file write)', 'extract': 'extraction alone', 'save': 'landmark file write',
    'host_pack': 'host: scan into the pinned buffer', 'upload': 'upload of the scan', 'join_level': 'float64 / float32 copies of the cloud',
    'obj_ground': 'objects: range, ground grid, height, voxel keys', 'obj_voxel_sort': 'objects: voxel sort (+ wait)',
    'obj_voxel_mean': 'objects: voxel means', 'obj_grid': 'objects: link grid', 'obj_link_union': 'objects: links (union-find)',
    'obj_components': 'objects: components (+ wait)', 'obj_statistics': 'objects: cluster statistics (+ download)',
    'host_obj_features': 'host: object filters and features',
    'cpu_obj_crop': 'processor objects: range crop', 'cpu_obj_ground': 'processor objects: ground and height',
    'cpu_obj_voxel': 'processor objects: voxels', 'cpu_obj_cluster': 'processor objects: clusters (k-d tree pairs, components)',
    'cpu_obj_statistics': 'processor objects: cluster statistics',
    'tv_gpu': 'corners: range crop, ground grid, band images (GPU)', 'tv_wait': 'corners: counts to the host (wait)',
    'tv_download': 'corners: band images to the host', 'host_tv_opencv': 'corners: OpenCV step on the host (sum of the next five)',
    'cv_blur': '  blur', 'cv_harris': '  Harris response', 'cv_peaks': '  peaks (3 x 3 maximum)', 'cv_ground': '  ground under the peaks, range crop',
    'cv_nms': '  radius suppression', 'tv_corners_gpu': 'corners: blur, Harris, peaks on the GPU (+ download of the peaks)',
    'host_tv_finish': 'corners: steps after the peaks on the host',
}
ORDER = list(NAMES)


def load(name):
    f = C.T9 / name
    return json.loads(f.read_text()) if f.exists() else None


def cell(d, k):
    if d is None or k not in d['stages']:
        return '-'
    v = d['stages'][k]
    return f"{v['median']:.2f} / {v['p90']:.2f}"


def profile(tb, ta):
    print('| stage | ' + ' | '.join(f'{s} before | {s} after' for s in SETS) + ' |')
    print('|---|' + '---|---|' * len(SETS))
    P = {s: (load(f'profile_{s}_{tb}.json'), load(f'profile_{s}_{ta}.json')) for s in SETS}
    keys = [k for k in ORDER if any(k in d['stages'] for pair in P.values() for d in pair if d)]
    for k in keys:
        print(f'| {NAMES[k]} | ' + ' | '.join(f'{cell(b, k)} | {cell(a, k)}' for b, a in P.values()) + ' |')
    for s, (b, a) in P.items():
        for d in (b, a):
            if d:
                m = d['meta']
                print(f"\n{s} {m['tag']}: {m['scans']} scans, {m['reps']} calls per scan, load {[round(x, 1) for x in m['load']]}, "
                      f"{m['time']}, landmarks per scan {d['stages']['n_lm']['median']:.0f} (median)", end='')
    print()


def chain(tag):
    print('| set | whole call before | whole call after | front-end before | front-end after | engine and decision before | engine and decision after | same answers |')
    print('|---|---|---|---|---|---|---|---|')
    for s in SETS:
        b, a = load(f'chain_{s}_before_{tag}.json'), load(f'chain_{s}_after_{tag}.json')
        if not (b and a):
            continue
        keys = ('T', 'score', 'lm_score', 'lm_pick', 'lm_margin', 'top_t', 'n_lm')
        same = sum(all(x.get(k) == y.get(k) for k in keys) for x, y in zip(b['rows'], a['rows']))
        f = lambda d, k: f"{d['stages'][k]['median']:.2f} / {d['stages'][k]['p90']:.2f}"  # noqa: E731
        print(f"| {s} | {f(b, 'wall')} | {f(a, 'wall')} | {f(b, 'frontend')} | {f(a, 'frontend')} | {f(b, 'engine')} | "
              f"{f(a, 'engine')} | {same} / {len(b['rows'])} |")
    for s in SETS:
        for w in ('before', 'after'):
            d = load(f'chain_{s}_{w}_{tag}.json')
            if d:
                m = d['meta']
                print(f"\n{s} {w}: {m['time']}, load {[round(x, 1) for x in m['load']]}, map load {m['map_load_s']:.1f} s, "
                      f"package {m['package']}", end='')
    print()


def variants(tag):
    cols = ('cpu_objects', 'ref', 'serial', 'parallel', 'overlap', 'gpu', 'gpu_overlap', 'peaks_dilate', 'peaks_new',
            'nms_ball', 'nms_pairs')
    print('| set | ' + ' | '.join(cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for s in SETS:
        d = load(f'variants_{s}_{tag}.json')
        if not d:
            continue
        r = d['res']
        print(f'| {s} | ' + ' | '.join(f"{r[c]['median']:.2f} / {r[c]['p90']:.2f}" if c in r else '-' for c in cols) + ' |')
    for s in SETS:
        d = load(f'variants_{s}_{tag}.json')
        if d:
            m = d['meta']
            print(f"\n{s}: {m['time']}, load {[round(x, 1) for x in m['load']]}", end='')
    print()


if __name__ == '__main__':
    cmd = sys.argv[1]
    {'profile': lambda: profile(sys.argv[2], sys.argv[3]), 'chain': lambda: chain(sys.argv[2]),
     'variants': lambda: variants(sys.argv[2])}[cmd]()
