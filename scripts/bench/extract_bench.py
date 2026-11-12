"""Object extraction of ``ours``: processor (``objects.Objects``) against GPU (``objects_gpu.ObjectsGPU``).

Per frame: frame loading (points only, deskewed; not part of the extraction), processor extraction
per stage, GPU extraction per stage (each stage waits for the GPU) and end to end (no waits between
stages), each GPU timing the minimum over ``--repeats`` runs; then the agreement of the two outputs:
voxels and voxel labels (bit-identical?), number of objects, one-to-one assignment of positions,
position and feature differences. With ``--cache`` the GPU output is also compared with the cached
processor landmarks of the same parameters (``data/work/landmarks/objects-<hash>``).

Frames: validation queries of the given sets (``--limit`` per set, evenly spaced; 0 = all) and every
``--map-stride``-th map keyframe (0 = none). No ground truth is read.

Output: ``data/work/bench/extract/<name>/frames.jsonl`` and ``summary.md`` (timing table, agreement).

Usage (timing table on the idle machine, 120 validation queries, about 2 minutes):
  env -u PYTHONPATH uv run python scripts/bench/extract_bench.py --name idle --device-times
Agreement on all validation queries and every 10th map frame:
  env -u PYTHONPATH uv run python scripts/bench/extract_bench.py --name compare --limit 0 --map-stride 10 --cache
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ellipse_recog.boreas.paths import work_root
from ellipse_recog.boreas.sequence import Sequence, frame_uid
from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, normalise
from ellipse_recog.landmarks.lidar_corners import voxel_downsample
from ellipse_recog.landmarks.objects import Objects, cluster_statistics, height_above_ground
from ellipse_recog.landmarks.objects_gpu import STAGES as GPU_ROWS
from ellipse_recog.landmarks.objects_gpu import ObjectsGPU, Stages

REPO = Path(__file__).resolve().parents[2]
CPU_ROWS = ['range', 'ground', 'height_filter', 'voxel', 'pairs', 'links', 'components', 'statistics', 'features']
# common rows: processor stages / GPU stages that do the same work
COMMON = [('upload', [], ['upload']),
          ('range + ground + height filter', ['range', 'ground', 'height_filter'], ['ground']),
          ('voxel downsampling', ['voxel'], ['voxel_sort', 'voxel_mean']),
          ('neighbours + links', ['pairs', 'links'], ['grid', 'link_union']),
          ('connected components', ['components'], ['components']),
          ('cluster statistics + features', ['statistics', 'features'], ['grouping', 'statistics', 'features'])]


def cpu_staged(frame, P: dict):
    """``Objects.extract`` (centroid, euclidean, no CLIP) with ``objects.cluster`` split in its three steps."""
    T, t = {}, [time.perf_counter()]

    def lap(name):
        now = time.perf_counter()
        T[name] = now - t[0]
        t[0] = now

    p = frame.points.astype(np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    sel = (r > 2.5) & (r < P['max_range'])
    p, ring = p[sel], frame.ring[sel]
    lap('range')
    h = height_above_ground(p)
    ground_z = p[:, 2] - h
    lap('ground')
    keep = (h > P['min_height']) & (h < P['max_height'])
    p, ground_z, ring = p[keep], ground_z[keep], ring[keep]
    lap('height_filter')
    if len(p) < P['min_points']:
        return Landmarks.empty('objects'), T, None
    v = voxel_downsample(p, P['voxel'])
    lap('voxel')
    base, slope, cap = 0.3, 0.012, 0.9                          # defaults of objects.cluster
    rv = np.linalg.norm(v[:, :2], axis=1)
    pairs = cKDTree(v).query_pairs(cap, output_type='ndarray')
    lap('pairs')
    if len(pairs):
        d = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1)
        lim = np.clip(base + slope * 0.5 * (rv[pairs[:, 0]] + rv[pairs[:, 1]]), base, cap)
        pairs = pairs[d <= lim]
    lap('links')
    if len(pairs):
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(v), len(v)))
        lab = connected_components(g, directed=False)[1]
    else:
        lab = np.arange(len(v))
    lap('components')
    xyz, sal, size, geom, _ = cluster_statistics(v, lab, P)
    lap('statistics')
    lm = Landmarks.empty('objects') if not xyz else Landmarks(
        np.asarray(xyz, np.float32), np.asarray(sal, np.float32), np.asarray(size, np.float32),
        {'geom': normalise(np.asarray(geom))}, 'objects')
    lap('features')
    return lm, T, (v, lab)


def compare(a: Landmarks, b: Landmarks, gate: float = 0.5) -> dict:
    """One-to-one assignment of b to a by position (gate in metres); differences of matched pairs."""
    out = {'n_a': len(a), 'n_b': len(b), 'identical_xyz': bool(a.xyz.shape == b.xyz.shape and np.array_equal(a.xyz, b.xyz))}
    if not len(a) or not len(b):
        out.update(matched=0, dpos=[], dgeom=[])
        return out
    D = np.linalg.norm(a.xyz[:, None].astype(np.float64) - b.xyz[None].astype(np.float64), axis=2)
    i, j = linear_sum_assignment(np.where(D <= gate, D, 1e6))
    ok = D[i, j] <= gate
    i, j = i[ok], j[ok]
    ga, gb = a.features['geom'][i], b.features['geom'][j]
    out.update(matched=int(len(i)), dpos=D[i, j].tolist(),
               dgeom=np.nan_to_num(np.abs(ga - gb).max(1), nan=np.inf).tolist() if len(i) else [],
               dsal=float(np.abs(a.saliency[i] - b.saliency[j]).max()) if len(i) else 0.0,
               dsize=float(np.abs(a.size[i] - b.size[j]).max()) if len(i) else 0.0)
    return out


def load_state() -> dict:
    s = {'uptime': subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()}
    try:
        s['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                                  capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return s


def frames(args) -> pd.DataFrame:
    sdir = REPO / 'configs' / 'splits' / 'outbound'
    q = pd.read_csv(sdir / 'queries.csv')
    q = q[q['set'].isin(args.sets) & (q['split'] == 'validation')]
    parts = []
    for s, sub in q.groupby('set', sort=False):
        if args.limit:
            sub = sub.iloc[np.unique(np.linspace(0, len(sub) - 1, min(args.limit, len(sub))).round().astype(int))]
        parts.append(sub.assign(kind='query'))
    if args.map_stride:
        m = pd.read_csv(sdir / 'map.csv').iloc[::args.map_stride]
        parts.append(m.assign(set='map', kind='map'))
    return pd.concat(parts)[['sequence', 'lidar_stamp', 'set', 'kind']].reset_index(drop=True)


def device_time(gpu: ObjectsGPU, frame, reps: int = 3) -> float:
    """GPU time of all kernels, copies and memsets of one extraction (minimum over reps). Kernel times
    are little disturbed by other processes on the GPU, unlike wall-clock times."""
    from torch.profiler import ProfilerActivity, profile
    best = np.inf
    for _ in range(reps):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            gpu.extract(frame)
        torch.cuda.synchronize()
        best = min(best, sum(e.device_time_total for e in prof.events()
                             if e.device_type == torch.autograd.DeviceType.CUDA) * 1e-6)
    return best


def stats(x) -> tuple[float, float, float]:
    x = np.asarray(x, float) * 1e3
    return float(np.median(x)), float(np.percentile(x, 90)), float(x.max())


def summary(rows: list[dict], args, state0: dict, state1: dict, mem: dict) -> str:
    L = [f'# Object extraction: processor vs GPU ({args.name})', '',
         f'{len(rows)} frames ({", ".join(f"{k}: {v}" for k, v in pd.Series([r["set"] for r in rows]).value_counts().items())}); '
         f'parameters `{json.dumps(rows[0]["params"])}`.',
         f'GPU times: minimum over {args.repeats} runs per frame. Load at start: {state0}; at end: {state1}.', '',
         '| stage | processor median / p90 / max (ms) | GPU median / p90 / max (ms) |', '|---|---|---|']
    for name, cs, gs in COMMON:
        c = [sum(r['cpu'].get(s, 0.0) for s in cs) for r in rows] if cs else None
        g = [sum(r['gpu'].get(s, 0.0) for s in gs) for r in rows]
        fc = ' / '.join(f'{v:.2f}' for v in stats(c)) if c else '-'
        L.append(f'| {name} | {fc} | {" / ".join(f"{v:.3f}" for v in stats(g))} |')
    L.append(f'| sum of stages | {" / ".join(f"{v:.1f}" for v in stats([sum(r["cpu"].values()) for r in rows]))} | '
             f'{" / ".join(f"{v:.3f}" for v in stats([sum(r["gpu"].values()) for r in rows]))} |')
    L.append(f'| end to end (`extract`) | {" / ".join(f"{v:.1f}" for v in stats([r["cpu_total"] for r in rows]))} | '
             f'{" / ".join(f"{v:.3f}" for v in stats([r["gpu_total"] for r in rows]))} |')
    if all('gpu_device_s' in r for r in rows):
        L.append(f'| GPU device time (kernels + copies, no launch gaps) | | '
                 f'{" / ".join(f"{v:.3f}" for v in stats([r["gpu_device_s"] for r in rows]))} |')
    L.append(f'| frame loading (not in the totals) | {" / ".join(f"{v:.1f}" for v in stats([r["load_s"] for r in rows]))} | |')
    L += ['', 'GPU stages in detail (median / p90 / max, ms): ' + ', '.join(
        f'{s} {"/".join(f"{v:.3f}" for v in stats([r["gpu"].get(s, 0.0) for r in rows]))}' for s in GPU_ROWS),
          'Processor stages in detail (median / p90 / max, ms): ' + ', '.join(
        f'{s} {"/".join(f"{v:.1f}" for v in stats([r["cpu"].get(s, 0.0) for r in rows]))}' for s in CPU_ROWS),
          f'GPU memory: peak allocated by PyTorch {mem["peak_mb"]:.1f} MB per frame (max over frames), '
          f'reserved {mem["reserved_mb"]:.1f} MB; plus the CUDA context of the process.',
          f'Sizes (median / max): points {np.median([r["n_points"] for r in rows]):.0f} / {max(r["n_points"] for r in rows)}, '
          f'voxels {np.median([r["n_voxels"] for r in rows]):.0f} / {max(r["n_voxels"] for r in rows)}, '
          f'objects {np.median([r["cmp"]["n_a"] for r in rows]):.0f} / {max(r["cmp"]["n_a"] for r in rows)}.', '']
    c = [r['cmp'] for r in rows]
    dpos = np.concatenate([x['dpos'] for x in c if x['dpos']] or [np.zeros(0)])
    dgeom = np.concatenate([x['dgeom'] for x in c if x['dgeom']] or [np.zeros(0)])
    L += ['## Agreement (processor = `Objects.extract`, GPU = `ObjectsGPU.extract`)', '',
          f'- voxel centroids bit-identical: {sum(r["vox_equal"] for r in rows)} / {len(rows)} frames',
          f'- voxel labels identical (same partition, same order): {sum(r["lab_equal"] for r in rows)} / {len(rows)} frames',
          f'- same number of objects: {sum(x["n_a"] == x["n_b"] for x in c)} / {len(rows)} frames; '
          f'objects {sum(x["n_a"] for x in c)} (processor) vs {sum(x["n_b"] for x in c)} (GPU), '
          f'matched one-to-one within 0.5 m: {sum(x["matched"] for x in c)}',
          f'- positions bit-identical (float32): {sum(x["identical_xyz"] for x in c)} / {len(rows)} frames; '
          f'position difference max {dpos.max() if len(dpos) else 0:.3g} m, p99 {np.percentile(dpos, 99) if len(dpos) else 0:.3g} m',
          f'- `geom` feature difference (max abs per object): max {dgeom.max() if len(dgeom) else 0:.3g}, '
          f'p99 {np.percentile(dgeom, 99) if len(dgeom) else 0:.3g}; saliency max {max(x.get("dsal", 0) for x in c):.3g}, '
          f'size max {max(x.get("dsize", 0) for x in c):.3g} m',
          f'- staged processor code = `Objects.extract`: {sum(r["staged_equal"] for r in rows)} / {len(rows)} frames']
    cc = [r['cache'] for r in rows if r.get('cache')]
    if cc:
        dpc = np.concatenate([x['dpos'] for x in cc if x['dpos']] or [np.zeros(0)])
        dgc = np.concatenate([x['dgeom'] for x in cc if x['dgeom']] or [np.zeros(0)])
        L.append(f'- against the cached processor landmarks ({len(cc)} frames in the cache): same count '
                 f'{sum(x["n_a"] == x["n_b"] for x in cc)}, positions bit-identical {sum(x["identical_xyz"] for x in cc)}, '
                 f'position difference max {dpc.max() if len(dpc) else 0:.3g} m, `geom` difference max '
                 f'{dgc.max() if len(dgc) else 0:.3g} (cache stores float16)')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='bench')
    ap.add_argument('--config', default=str(REPO / 'configs' / 'boreas' / 'main.toml'))
    ap.add_argument('--method', default='ours')
    ap.add_argument('--sets', nargs='+', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--limit', type=int, default=20, help='validation queries per set (0 = all)')
    ap.add_argument('--map-stride', type=int, default=0, help='every n-th map keyframe (0 = none)')
    ap.add_argument('--repeats', type=int, default=5, help='GPU runs per frame (minimum reported)')
    ap.add_argument('--cache', action='store_true', help='also compare with the cached processor landmarks')
    ap.add_argument('--device-times', action='store_true', help='also record GPU device time (profiler)')
    args = ap.parse_args()
    for s in ('H', 'HD'):
        if s in args.sets:
            raise SystemExit('hold-out sets are not used here')
    P = tomllib.loads(Path(args.config).read_text())['methods'][args.method].get('landmark_params', {})
    cpu, gpu = Objects(**P), ObjectsGPU(**P)
    assert cpu.params == gpu.params
    cache = CachedExtractor(cpu) if args.cache else None
    out = work_root() / 'bench' / 'extract' / args.name
    out.mkdir(parents=True, exist_ok=True)
    df = frames(args)
    print(f'{len(df)} frames -> {out}', flush=True)
    seqs: dict[str, Sequence] = {}
    state0 = load_state()
    rows, peak, warm = [], 0, False
    for _, q in df.iterrows():
        seq = seqs.setdefault(q['sequence'], Sequence(q['sequence'], require_complete=False))
        stamp = int(q['lidar_stamp'])
        if not seq.has_frame(stamp):
            continue
        t0 = time.perf_counter()
        frame = seq.record(stamp, with_image=False).frame
        load_s = time.perf_counter() - t0
        if not warm:                                  # warm-up: kernel compilation, allocator
            for _ in range(3):
                gpu.extract(frame)
            warm = True
        t0 = time.perf_counter()
        ref = cpu.extract(frame)
        cpu_total = time.perf_counter() - t0
        lm_c, Tc, vl = cpu_staged(frame, cpu.params)
        staged_equal = bool(np.array_equal(lm_c.xyz, ref.xyz) and all(
            np.array_equal(lm_c.features[k], ref.features[k], equal_nan=True) for k in ref.features))
        Tg, tot = None, []
        for _ in range(args.repeats):
            st = Stages(True)
            torch.cuda.reset_peak_memory_stats()
            dbg = {}
            gpu.run(frame, st, dbg)
            peak = max(peak, torch.cuda.max_memory_allocated())
            Tg = st.times if Tg is None else {k: min(Tg.get(k, np.inf), v) for k, v in st.times.items()}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lm_g = gpu.extract(frame)
            tot.append(time.perf_counter() - t0)
        vox_equal = lab_equal = False
        if vl is not None and 'v' in dbg:
            v, lab = vl
            vox_equal = bool(v.shape == dbg['v'].shape and np.array_equal(v, dbg['v']))
            first = np.full(lab.max() + 1, len(v))
            np.minimum.at(first, lab, np.arange(len(v)))          # SciPy label -> smallest voxel index
            lab_equal = bool(vox_equal and np.array_equal(first[lab], dbg['label']))
        elif vl is None and 'v' not in dbg:
            vox_equal = lab_equal = True                          # both found too few points
        row = {'uid': frame_uid(q['sequence'], stamp), 'sequence': q['sequence'], 'lidar_stamp': stamp,
               'set': q['set'], 'kind': q['kind'], 'n_points': int(len(frame.points)),
               'n_voxels': int(len(vl[0])) if vl is not None else 0, 'load_s': load_s, 'cpu': Tc,
               'cpu_total': cpu_total, 'gpu': Tg, 'gpu_total': min(tot), 'gpu_total_median': float(np.median(tot)),
               'vox_equal': vox_equal, 'lab_equal': lab_equal, 'staged_equal': staged_equal,
               'cmp': compare(ref, lm_g), 'params': cpu.params}
        if args.device_times:
            row['gpu_device_s'] = device_time(gpu, frame)
        if cache is not None and cache.path(frame.uid).exists():
            row['cache'] = compare(Landmarks.load(cache.path(frame.uid)), lm_g)
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f'{len(rows)}/{len(df)} cpu {np.median([r["cpu_total"] for r in rows]) * 1e3:.0f} ms, '
                  f'gpu {np.median([r["gpu_total"] for r in rows]) * 1e3:.2f} ms, '
                  f'identical labels {sum(r["lab_equal"] for r in rows)}', flush=True)
    state1 = load_state()
    mem = {'peak_mb': peak / 2 ** 20, 'reserved_mb': torch.cuda.memory_reserved() / 2 ** 20}
    with open(out / 'frames.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    text = summary(rows, args, state0, state1, mem)
    (out / 'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
