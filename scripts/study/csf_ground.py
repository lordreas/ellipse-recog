"""Cloth simulation filter (CSF) as the ground step of the object extractor: an ablation (docs/extractor_csf.md).

The extractor option is ``ground = "csf"`` of ``landmarks/objects.py`` (off by default). Variants: ``[base]`` and
``[variants.<name>]`` of configs/boreas/csf.toml (landmark parameters of ``objects``). Map split ``outbound`` (Glen
Shields outbound keyframes); queries: Glen Shields validation, sets A, B, B2, C, D (414 in map) and E (109 not in
map).

Stages:
  extract  fill the object cache of one variant (``CachedExtractor``, data/work/landmarks/objects-<hash>) for the
           map keyframes and the validation queries. Worker processes with one thread each: the library's
           parallel cloth step writes to neighbouring particles from several threads, so its result depends on
           the thread count and the timing (measured: up to 0.35 m between 1 and 4 threads on one scan). A cache
           folder that this script did not create is never written (marker file ``csf_owner.json``).
  objects  object level: the landmark map of the variant (same merge as ``ours``: 0.6 m, seen in 2 keyframes),
           then per query: objects, extent, share of the query objects with a map object within 0.8 m at the
           true pose, the same share at the true pose moved 10 m forward (chance level). Ground truth is read
           here only (evaluation), never by an extractor or a method.
  time     ground step per scan: 3 x 3 cell minimum (``height_above_ground``) against the cloth
           (``height_above_cloth``), and the whole extraction, on 20 validation queries per set (the frames of
           scripts/bench/extract_bench.py --limit 20); the thread count is OMP_NUM_THREADS of the process.
  table    one row per variant from the stored outputs.

Outputs: data/work/demos/csf/ (maps/, <variant>/queries.csv, <variant>/summary.json, time_*.jsonl, tables).

  OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/csf_ground.py \
      extract --variant csf_base --workers 4
  env -u PYTHONPATH uv run python scripts/study/csf_ground.py objects --variant csf_base
  OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/study/csf_ground.py time --variant csf_base
  env -u PYTHONPATH uv run python scripts/study/csf_ground.py table
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402

CFG = REPO / 'configs' / 'boreas' / 'csf.toml'
OUT = work_root() / 'demos' / 'csf'
SETS = ('A', 'B', 'B2', 'C', 'D', 'E')
IN_MAP = ('A', 'B', 'B2', 'C', 'D')
RADIUS, CONTROL_M = 0.8, 10.0
MERGE = dict(merge_radius=0.6, min_obs=2)          # ours defaults (map of ours_gpu_tri_comb / ours_gpu_quad_comb)
STORED_MAP = 'ours-681279b46ff1'                    # map folder of the stored combined variants


def variant_params(name: str) -> dict:
    cfg = tomllib.loads(CFG.read_text())
    if name not in cfg['variants']:
        raise SystemExit(f'unknown variant {name}; known: {sorted(cfg["variants"])}')
    return {**cfg['base'], **cfg['variants'][name]}


def extractor(params: dict):
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    return CachedExtractor(make_extractor('objects', **params))


def frames_table() -> pd.DataFrame:
    """Map keyframes, then the validation queries (sets A, B, B2, C, D, E), with the frame uid."""
    from ellipse_recog.boreas.sequence import frame_uid
    m = splits_mod.load_map('outbound')[['sequence', 'lidar_stamp']].assign(role='map', set='')
    q = splits_mod.load_queries('outbound')
    q = q[q['set'].isin(SETS) & (q['split'] == 'validation')][['sequence', 'lidar_stamp', 'set']].assign(role='query')
    d = pd.concat([m, q], ignore_index=True)
    d['uid'] = [frame_uid(s, int(t)) for s, t in zip(d['sequence'], d['lidar_stamp'])]
    return d


# ---- extract ------------------------------------------------------------------------------------------------
_EX, _SEQS = None, {}


def _init(params: dict) -> None:
    global _EX
    os.environ['OMP_NUM_THREADS'] = '1'           # read by the library's OpenMP runtime when CSF is first imported
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    _EX = extractor(params)


def _one(seq: str, stamp: int) -> str:
    from ellipse_recog.boreas.sequence import Sequence
    if seq not in _SEQS:
        _SEQS[seq] = Sequence(seq, require_complete=False)
    s = _SEQS[seq]
    if not s.has_frame(stamp, image=False):
        return 'missing'
    from ellipse_recog.boreas.sequence import frame_uid
    if _EX.path(frame_uid(seq, stamp)).exists():
        return 'cached'
    _EX(s.record(stamp, with_image=False).frame)
    return 'done'


def extract(a) -> None:
    params = variant_params(a.variant)
    if params.get('ground', 'grid') != 'csf':
        raise SystemExit('extract is for cloth-filter variants; the stored ground step has its cache already')
    from ellipse_recog.landmarks.base import make_extractor
    ex = make_extractor('objects', **params)
    d = work_root() / 'landmarks' / f'{ex.kind}-{ex.config_hash()}'
    marker = d / 'csf_owner.json'
    if d.exists() and not marker.exists() and any(p.is_dir() for p in d.iterdir()):
        raise SystemExit(f'{d} holds objects that this script did not make: not written')
    d.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text(json.dumps(dict(script='scripts/study/csf_ground.py', variant=a.variant,
                                          created=time.strftime('%Y-%m-%d %H:%M:%S'), config=ex.config()), indent=1))
    jobs = frames_table()
    if a.limit:
        jobs = jobs.iloc[::max(len(jobs) // a.limit, 1)]
    print(f'{a.variant}: {len(jobs)} frames -> {d}', flush=True)
    counts, t0 = {}, time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(params,)) as pool:
        futs = [pool.submit(_one, s, int(t)) for s, t in zip(jobs['sequence'], jobs['lidar_stamp'])]
        for k, f in enumerate(as_completed(futs)):
            try:
                r = f.result()
            except Exception as e:          # report and continue
                r = 'error'
                print('error', repr(e), flush=True)
            counts[r] = counts.get(r, 0) + 1
            if k % 250 == 0:
                print(f'{k}/{len(jobs)} {counts} {time.time() - t0:.0f} s', flush=True)
    print('final', counts, f'{time.time() - t0:.0f} s', flush=True)


# ---- objects ------------------------------------------------------------------------------------------------
def landmark_map(name: str, params: dict, frames: pd.DataFrame):
    """Landmark map of the variant from its cached map objects (built once, stored under OUT/maps)."""
    from ellipse_recog.api import Frame, MapFrame
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.landmarks.map import LandmarkMap, build_landmark_map
    ex = extractor(params)
    key = hashlib.sha1(json.dumps({'extractor': ex.extractor.config(), **MERGE}, sort_keys=True,
                                  default=str).encode()).hexdigest()[:12]
    path = OUT / 'maps' / f'{name}-{key}.npz'
    if path.exists():
        return LandmarkMap.load(path), path
    m = frames[frames['role'] == 'map']
    seqs = {s: Sequence(s, require_complete=False) for s in m['sequence'].unique()}
    empty = np.zeros((0, 3), np.float32)

    def gen():
        for s, t, uid in zip(m['sequence'], m['lidar_stamp'], m['uid']):
            if not ex.path(uid).exists():
                raise FileNotFoundError(f'no cached objects for map frame {uid} (run the extract stage)')
            f = Frame(uid, empty, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((0, 0, 3), np.uint8),
                      np.eye(3), np.eye(4))
            yield MapFrame(f, seqs[s].gt_T_map_lidar(int(t)))
    lm = build_landmark_map(gen(), ex, log=lambda *_: None, **MERGE)
    path.parent.mkdir(parents=True, exist_ok=True)
    lm.save(path)
    return lm, path


def objects(a) -> None:
    from scipy.spatial import cKDTree
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.landmarks.base import Landmarks
    params = variant_params(a.variant)
    frames = frames_table()
    t0 = time.time()
    lm, mpath = landmark_map(a.variant, params, frames)
    info = dict(variant=a.variant, params=params, map=str(mpath), map_objects=len(lm))
    stored = work_root() / 'maps' / 'outbound' / STORED_MAP / 'landmarks.npz'
    if params.get('ground', 'grid') == 'grid' and stored.exists():      # driver check against the stored map
        from ellipse_recog.landmarks.map import LandmarkMap
        s = LandmarkMap.load(stored)
        info['same_as_stored_map'] = bool(s.xyz.shape == lm.xyz.shape and np.array_equal(s.xyz, lm.xyz))
    print(f'{a.variant}: map {len(lm)} objects ({time.time() - t0:.0f} s)', flush=True)
    tree = cKDTree(np.asarray(lm.xyz, np.float64))
    ex = extractor(params)
    q = frames[frames['role'] == 'query']
    seqs = {s: Sequence(s, require_complete=False) for s in q['sequence'].unique()}
    rows = []
    for s, t, st, uid in zip(q['sequence'], q['lidar_stamp'], q['set'], q['uid']):
        L = Landmarks.load(ex.path(uid))
        x = L.xyz.astype(np.float64)
        T = seqs[s].gt_T_map_lidar(int(t))                 # evaluation only
        R, tt = T[:3, :3], T[:3, 3]
        r = dict(uid=uid, sequence=s, lidar_stamp=int(t), set=st, n_obj=len(x), extract_s=L.extract_s,
                 extent_med=float(np.median(L.size)) if len(x) else np.nan,
                 z_med=float(np.median(x[:, 2])) if len(x) else np.nan,
                 range_med=float(np.median(np.linalg.norm(x[:, :2], axis=1))) if len(x) else np.nan)
        if len(x):
            xm = x @ R.T + tt
            d, _ = tree.query(xm)
            dc, _ = tree.query(xm + CONTROL_M * R[:, 0])
            ok = d <= RADIUS
            r.update(n_matched=int(ok.sum()), share_08=float(ok.mean()), control_08=float((dc <= RADIUS).mean()),
                     d_med_matched=float(np.median(d[ok])) if ok.any() else np.nan)
        else:
            r.update(n_matched=0, share_08=np.nan, control_08=np.nan, d_med_matched=np.nan)
        rows.append(r)
    df = pd.DataFrame(rows)
    out = OUT / a.variant
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'queries.csv', index=False)
    im = df[df['set'].isin(IN_MAP)]
    summ = dict(info, queries=len(df), in_map=len(im),
                objects_per_scan_med=float(df['n_obj'].median()), objects_per_scan_mean=float(df['n_obj'].mean()),
                extent_med=float(df['extent_med'].median()),
                share_08_med=float(im['share_08'].median()), share_08_pooled=float(im['n_matched'].sum() / im['n_obj'].sum()),
                matched_med=float(im['n_matched'].median()), control_08_med=float(im['control_08'].median()),
                d_matched_med=float(im['d_med_matched'].median()),
                per_set={k: dict(n=len(g), objects_med=float(g['n_obj'].median()), share_08_med=float(g['share_08'].median()),
                                 matched_med=float(g['n_matched'].median()), control_08_med=float(g['control_08'].median()))
                         for k, g in df.groupby('set')},
                extract_s_med=float(df['extract_s'].median()))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k not in ('params', 'per_set')}, default=str))


# ---- time ---------------------------------------------------------------------------------------------------
def timing(a) -> None:
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.landmarks.objects import height_above_cloth, height_above_ground
    params = variant_params(a.variant)
    csf = make_extractor('objects', **params)
    grid = make_extractor('objects', **variant_params('grid'))
    q = frames_table()
    q = q[q['role'] == 'query']
    sel = []
    for _, g in q.groupby('set', sort=False):           # evenly spaced, as extract_bench.py --limit
        sel.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(a.per_set, len(g))).round().astype(int))])
    q = pd.concat(sel)
    threads = os.environ.get('OMP_NUM_THREADS', 'unset')
    load = os.getloadavg()
    rows = []
    seqs = {}
    for s, t, st in zip(q['sequence'], q['lidar_stamp'], q['set']):
        seqs.setdefault(s, Sequence(s, require_complete=False))
        f = seqs[s].record(int(t), with_image=False).frame
        p = f.points.astype(np.float64)
        rr = np.linalg.norm(p[:, :2], axis=1)
        p = p[(rr > 2.5) & (rr < params['max_range'])]
        r = dict(set=st, points=len(p))
        for name, fn in (('grid', lambda: height_above_ground(p)), ('csf', lambda: height_above_cloth(p, **csf.params['csf']))):
            best = np.inf
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                fn()
                best = min(best, time.perf_counter() - t0)
            r[f'ground_{name}_ms'] = 1e3 * best
        for name, ex in (('grid', grid), ('csf', csf)):
            t0 = time.perf_counter()
            lm = ex.extract(f)
            r[f'extract_{name}_ms'] = 1e3 * (time.perf_counter() - t0)
            r[f'objects_{name}'] = len(lm)
        rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'time_{a.variant}_omp{threads}'
    df.to_csv(OUT / f'{tag}.csv', index=False)
    cols = [c for c in df if c.endswith('_ms')]
    summ = {c: dict(median=float(df[c].median()), p90=float(df[c].quantile(0.9)), max=float(df[c].max())) for c in cols}
    summ.update(frames=len(df), threads=threads, repeats=a.repeats, load_start=load, load_end=os.getloadavg(),
                csf=csf.params['csf'])
    (OUT / f'{tag}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# ---- runs ---------------------------------------------------------------------------------------------------
def runs(a) -> None:
    """End to end from the run files: found (within 2 m and 5 deg), near (answered, not found, within 15 m), wrong
    place (more than 15 m), not-in-map queries (set E) answered; per set; queries gained and lost against the
    first method given."""
    from ellipse_recog.eval.runner import load_results
    d = pd.concat([load_results(work_root() / 'runs' / r).assign(run=r) for r in a.runs], ignore_index=True)
    d['key'] = d['run'] + ':' + d['method']
    te, re = d['te'].astype(float), d['re'].astype(float)
    d['answered'] = d['est'].notna()
    d['found'] = d['answered'] & (te <= 2) & (re <= 5)
    d['near'] = d['answered'] & ~d['found'] & (te <= 15)
    d['wrong'] = d['answered'] & (te > 15)
    d['in_map'] = d['set'] != 'E'
    rows = []
    found = {k: set(g.loc[g['in_map'] & g['found'], 'uid']) for k, g in d.groupby('key', sort=False)}
    pairs = dict(p.split('=')[::-1] for p in a.pairs)          # compared -> reference
    for k, g in d.groupby('key', sort=False):
        im = g[g['in_map']]
        r = dict(run_method=k, queries=len(g), in_map=len(im), found=int(im['found'].sum()),
                 near=int(g['near'].sum()), wrong=int(g['wrong'].sum()),
                 not_in_map_answered=int(g.loc[~g['in_map'], 'answered'].sum()), not_in_map=int((~g['in_map']).sum()),
                 errors=int((g['status'] == 'error').sum()),
                 **{f'found_{s}': int(im.loc[im['set'] == s, 'found'].sum()) for s in IN_MAP})
        if k in pairs:
            f, ref = found[k], found[pairs[k]]
            r.update(reference=pairs[k], gained=len(f - ref), lost=len(ref - f))
        if 't_frontend_s' in g:
            r['frontend_ms_med'] = round(1e3 * float(g['t_frontend_s'].median()), 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.tag:
        df.to_csv(OUT / f'runs_{a.tag}.csv', index=False)
    print(df.to_string(index=False))


# ---- forest -------------------------------------------------------------------------------------------------
def forest(a) -> None:
    """DigiForests D2 results (data/work/demos/forest/results/<name>.csv; frozen line applied by d2_apply_frozen.py):
    in-map queries found (answered, within 1 m and 5 deg in 3D), all answers outside that limit (wrong), of them
    outside 5 m or 10 deg (wrong place), answered not-in-map queries, found in 2D; objects per scan, repeatability at
    the true pose (``found_again``: share within the count radius) and the chance level."""
    res = work_root() / 'demos' / 'forest' / 'results'
    rows = []
    for n in a.names:
        d = pd.read_csv(res / f'{n}.csv')
        im = d[d['in_map']]
        rows.append(dict(name=n, queries=len(d), in_map=len(im), found=int(im['found'].sum()),
                         wrong_in_map=int(im['wrong'].sum()), wrong=int(d['wrong'].sum()), wrong_place=int((d['answered'] & ((d['txy'] > 5) | (d['yaw_deg'] > 10))).sum()),
                         not_in_map_answered=int((d['answered'] & ~d['in_map']).sum()),
                         found_2d_in_map=int((im['answered'] & (im['txy'] <= 1) & (im['yaw_deg'] <= 5)).sum()),
                         objects_med=float(d['n'].median()), found_again_in_map=round(float(im['found_again'].mean()), 3),
                         chance_mean=round(float(d['chance_mean'].mean()), 3) if 'chance_mean' in d else np.nan))
    df = pd.DataFrame(rows)
    if a.tag:
        df.to_csv(OUT / f'forest_{a.tag}.csv', index=False)
    print(df.to_string(index=False))


# ---- table --------------------------------------------------------------------------------------------------
def table(a) -> None:
    rows = []
    for p in sorted(OUT.glob('*/summary.json')):
        s = json.loads(p.read_text())
        q = pd.read_csv(p.parent / 'queries.csv')
        im = q[q['set'].isin(IN_MAP)]
        rows.append(dict(variant=s['variant'], map_objects=s['map_objects'], objects_in_map_med=im['n_obj'].median(),
                         extent_in_map_med=round(im['extent_med'].median(), 2), objects_med=s['objects_per_scan_med'],
                         objects_mean=round(s['objects_per_scan_mean'], 1), extent_med=round(s['extent_med'], 2),
                         share_08_med=round(s['share_08_med'], 3), share_08_pooled=round(s['share_08_pooled'], 3),
                         matched_med=s['matched_med'], control_08_med=round(s['control_08_med'], 3),
                         d_matched_med=round(s['d_matched_med'], 3), extract_s_med=round(s['extract_s_med'], 3)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'objects_table.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['extract', 'objects', 'time', 'table', 'runs', 'forest'])
    ap.add_argument('--names', nargs='*', default=[], help='forest: result names (results/<name>.csv)')
    ap.add_argument('--variant', default='csf_base')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='extract: about this many frames (smoke test)')
    ap.add_argument('--per-set', type=int, default=20)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--runs', nargs='*', default=[], help='runs: run ids (data/work/runs/<id>)')
    ap.add_argument('--tag', default='', help='runs: write OUT/runs_<tag>.csv')
    ap.add_argument('--pairs', nargs='*', default=[],
                    help='runs: <run>:<method>=<run>:<method> (reference=compared) for queries gained and lost')
    a = ap.parse_args()
    {'extract': extract, 'objects': objects, 'time': timing, 'table': table, 'runs': runs, 'forest': forest}[a.stage](a)
