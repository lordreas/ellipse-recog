"""Scaling study with SYNTHETIC distractor areas: time, found rate and false groups of ``ours_gpu_vote`` as the
map grows.

Map of size s = the real map of ``ours`` (``maps/outbound/ours-681279b46ff1``) plus s - 1 distractor areas.
A distractor area is the real map with every object moved by a Gaussian jitter (``--sigma`` per axis), a
random 30% of the objects dropped and the same number added near the road (10 m around a random kept
object, taking over that object's keyframe observations), rotated by a random angle about the vertical
axis and placed on a lattice cell away from the real map. Its tuples follow the per-keyframe rule of the
real map (``methods.ours.keyframe_index`` on the keyframe observation lists) and are hashed from the
moved positions. Lattice spacing: twice the largest object distance from the map centre plus ``--gap``;
the dense object grid of the match count (one cell per 1.6 m) bounds the extent of the whole map, so
the areas are packed with a gap of ``--gap`` (default 500 m) instead of tens of kilometres.

Queries: the validation split (A B B2 C D E), objects extracted live on the GPU (``objects_gpu``, the same
objects as the cache), the vote-first decision of ``ours_gpu_vote`` with its frozen acceptance line.
An answer in a distractor area is a wrong answer. False groups: the best group count of a not-in-map
query, and the best count of a group in a distractor area for an in-map query, divided by the
acceptance line ``accept_count + accept_slope * N``.

Usage (one command repeats the study):
  env -u PYTHONPATH uv run python scripts/bench/scale_bench.py all --sigma 1.0 --sizes 1 4 16 64
Subcommands: build (areas, cached), check (tuples per object, descriptor density), run (one size), summary.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/boreas/gpu.toml'
METHOD = 'ours_gpu_vote'                      # --method ours_gpu_vote_dense: the denser map tuples


def method():
    from ellipse_recog.api import make_method
    from ellipse_recog.eval.runner import RunConfig
    p = dict(RunConfig.load(CONFIG).methods[METHOD])
    return make_method(p.pop('method'), p)


def paths():
    """Map folder of the method (that of ``ours`` with its map key) and the output folder."""
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import map_workdir
    return map_workdir(method(), 'outbound', work_root()), work_root() / 'bench' / 'scale'


def mtag() -> str:
    return '' if METHOD == 'ours_gpu_vote' else METHOD.removeprefix('ours_gpu_vote_') + '_'


def lattice(n: int):
    """Lattice cells of the distractor areas: 2 x 2, then 4 x 4, then 8 x 8 blocks (real map at (0, 0))."""
    side = 1
    while side * side < n + 1:
        side *= 2
    cells = sorted(((i, j) for i in range(side) for j in range(side) if (i, j) != (0, 0)),
                   key=lambda c: (max(c), c))
    return cells[:n]


def geometry(xyz: np.ndarray, gap: float):
    c = (xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2
    rmax = float(np.linalg.norm(xyz[:, :2] - c, axis=1).max()) + 20.0
    return c, 2 * rmax + gap


class _KfMap:
    """The attributes of a LandmarkMap that ``keyframe_index`` reads."""

    def __init__(self, xyz, obs_kf, obs_owner):
        self.xyz, self.obs_kf, self.obs_owner = xyz, obs_kf, obs_owner

    def __len__(self):
        return len(self.xyz)


def area_path(root: Path, sigma: float, k: int) -> Path:
    return root / f'areas_{mtag()}s{sigma:g}' / f'area_{k:03d}.npz'


def make_area(args):
    """Distractor area k (process worker; no GPU)."""
    global METHOD
    k, sigma, gap, METHOD = args
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours import keyframe_index
    mapdir, root = paths()
    out = area_path(root, sigma, k)
    if out.exists():
        return str(out)
    m = method()
    lm = LandmarkMap.load(mapdir / 'landmarks.npz')
    xyz = lm.xyz.astype(np.float64)
    c, spacing = geometry(xyz, gap)
    rng = np.random.default_rng([int(sigma * 1000), k])
    n = len(xyz)
    jit = xyz + rng.normal(0.0, sigma, (n, 3))
    drop = np.zeros(n, bool)
    drop[rng.choice(n, int(round(0.3 * n)), replace=False)] = True
    kept = np.flatnonzero(~drop)
    nd = int(drop.sum())
    anchor = rng.choice(kept, nd)
    rad, ang = 10.0 * np.sqrt(rng.random(nd)), 2 * np.pi * rng.random(nd)
    added = jit[anchor] + np.c_[rad * np.cos(ang), rad * np.sin(ang), rng.normal(0.0, sigma, nd)]
    new_xyz = np.concatenate([jit[kept], added])
    newid = np.full(n, -1, np.int64)
    newid[kept] = np.arange(len(kept))
    owner, kf = lm.obs_owner.astype(np.int64), lm.obs_kf
    own_new = np.where(owner >= 0, newid[np.clip(owner, 0, None)], -1)
    # added objects take over the keyframe observations of their anchor
    valid = np.flatnonzero(owner >= 0)
    rows = valid[np.argsort(owner[valid], kind='stable')]
    cnt = np.bincount(owner[valid], minlength=n)
    start = np.cumsum(cnt) - cnt
    reps = cnt[anchor]
    ridx = np.repeat(start[anchor], reps) + (np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps))
    obs_kf = np.concatenate([kf, kf[rows[ridx]]])
    obs_owner = np.concatenate([own_new, np.repeat(len(kept) + np.arange(nd), reps)])
    theta = rng.uniform(0, 2 * np.pi)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    cell = np.array(lattice(k + 1)[k], float)
    final = new_xyz.copy()
    final[:, :2] = (new_xyz[:, :2] - c) @ rot.T + c + cell * spacing
    t0 = time.perf_counter()
    index = keyframe_index(_KfMap(final, obs_kf, obs_owner), np.zeros((len(final), 1)), m.desc, m.cfg,
                           m.params['record_bytes_per_point'], take=m.params['tuple_take'])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, xyz=final, tuples=index.tuples.astype(np.int32), hashes=index.hashes, theta=theta, cell=cell,
             spacing=spacing, build_s=time.perf_counter() - t0)
    return str(out)


def build(sigma: float, n: int, gap: float, workers: int):
    from multiprocessing import get_context
    todo = [(k, sigma, gap, METHOD) for k in range(n)]
    with get_context('spawn').Pool(workers) as pool:
        for i, p in enumerate(pool.imap_unordered(make_area, todo)):
            print(f'{time.strftime("%H:%M:%S")} area {i + 1}/{n}: {p}', flush=True)


def combined(size: int, sigma: float):
    """Map of ``size`` areas: objects, tuples (int32), hashes, the lattice geometry."""
    from ellipse_recog.landmarks.map import LandmarkMap
    mapdir, root = paths()
    xyz = LandmarkMap.load(mapdir / 'landmarks.npz').xyz.astype(np.float64)
    z = np.load(mapdir / 'index.npz')
    xs, ts, hs, off = [xyz], [z['tuples'].astype(np.int32)], [z['hashes']], len(xyz)
    spacing = None
    for k in range(size - 1):
        a = np.load(area_path(root, sigma, k))
        xs.append(a['xyz'])
        ts.append(a['tuples'] + off)
        hs.append(a['hashes'])
        off += len(a['xyz'])
        spacing = float(a['spacing'])
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(hs), spacing, xyz


def vote_backend(index, cfg, cap: int, take=None, lookup: str = 'grid'):
    """``Backend`` with only the structures of ``run_vote`` (the dense grid of the top_count counts is not built)."""
    import torch
    from ellipse_recog.gpu import backend as B
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.gpu import torch_ops as TO
    be = B.Backend.__new__(B.Backend)
    be.index, be.cfg, be.cap, be.impl, be.fused, be.device = index, cfg, cap, 'kernels', False, 'cuda'
    be.take, be.lookup_chunk, be.fused_votes, be.no_kept_wait = take, None, True, True
    be._pinned = torch.empty((0, 3), dtype=torch.float64).pin_memory()
    be.xm = torch.as_tensor(index.xy, dtype=torch.float64, device='cuda').contiguous()
    be.mtuples = torch.as_tensor(index.tuples, device='cuda').contiguous()
    be._cap_order = None
    be.lookup = B.make_lookup(lookup, index.hashes, cfg.hash_radius)
    if not hasattr(be.lookup, 'pairs'):
        be.prepare_cap_order()
    be._vote_grid = K.ObjectGridT(TO.ObjectGrid(index.xy, cfg.verification_radius))
    return be


def check(sigma: float, nq: int):
    """Tuples per object and descriptor density (pairs per probe) of the real map and of one distractor area."""
    import torch
    from ellipse_recog.eval.runner import RunConfig, select_queries
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.boreas.sequence import frame_uid
    mapdir, root = paths()
    m = method()
    z = np.load(mapdir / 'index.npz')
    a = np.load(area_path(root, sigma, 0))
    real = K.HashGridK(z['hashes'], m.cfg.hash_radius)
    dist = K.HashGridK(a['hashes'], m.cfg.hash_radius)
    from ellipse_recog.gpu.backend import Backend
    from ellipse_recog.tuplehash.index import SpatialIndex
    from ellipse_recog.landmarks.map import LandmarkMap
    xyz = LandmarkMap.load(mapdir / 'landmarks.npz').xyz
    be = Backend.__new__(Backend)
    be.cfg, be.cap, be.take = m.cfg, m.params['query_cap'], None
    run = RunConfig.load(CONFIG)
    run.sets, run.split, run.limit = ['A', 'B', 'B2', 'C', 'D', 'E'], 'validation', max(1, nq // 6)
    q = select_queries(run)
    acc = {k: [0, 0, 0] for k in ('in map', 'not in map')}          # probes, real pairs, area pairs
    for r in q.itertuples():
        x = Landmarks.load(m.extract.path(frame_uid(r.sequence, r.lidar_stamp))).xyz.astype(np.float64)
        if len(x) < 8:
            continue
        xt = torch.as_tensor(x, device='cuda')
        pool, nt = K.pool(xt, m.cfg, m.params['query_cap'], m.params['vote']['query_take'] or m.params['tuple_take'])
        h, good = K.descriptors(xt, pool, nt, m.cfg.noise)
        v = acc['in map' if r.label in ('same', 'opposite') else 'not in map']
        v[0] += int(good.sum())
        v[1] += len(real.pairs(h, good))
        v[2] += len(dist.pairs(h, good))
    res = dict(sigma=sigma, real_objects=len(xyz), real_tuples=len(z['tuples']), area_objects=len(a['xyz']),
               area_tuples=len(a['tuples']), real_tuples_per_object=len(z['tuples']) / len(xyz),
               area_tuples_per_object=len(a['tuples']) / len(a['xyz']), queries=len(q),
               **{f'{k}: probes, pairs per probe real map, pairs per probe distractor area':
                  (v[0], v[1] / max(v[0], 1), v[2] / max(v[0], 1)) for k, v in acc.items()})
    print(json.dumps(res, indent=1))
    (root / f'check_{mtag()}s{sigma:g}.json').write_text(json.dumps(res, indent=1))


def run(size: int, sigma: float, cap: int | None, tag: str, lookup: str | None = None):
    import torch
    from ellipse_recog.eval import metrics as M
    from ellipse_recog.eval.runner import RunConfig, SequenceCache, select_queries
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.methods.ours_vote import decide
    from ellipse_recog.tuplehash.index import SpatialIndex
    _, root = paths()
    m = method()
    vote = dict(m.params['vote'])
    if cap:
        vote['max_candidates'] = cap
    t0 = time.perf_counter()
    xyz, tuples, hashes, spacing, real = combined(size, sigma)
    c, _ = geometry(real, 0.0)
    index = SpatialIndex(xyz, np.zeros((len(xyz), 1)), m.desc, 'geometry', tuples, hashes, None, None)
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    lookup = lookup or m.params['gpu']['lookup']
    be = vote_backend(index, m.cfg, m.params['query_cap'], vote['query_take'] or m.params['tuple_take'], lookup)
    torch.cuda.synchronize()
    mem = torch.cuda.memory_allocated() - m0
    build_s = time.perf_counter() - t0
    del hashes
    extractor = make_extractor('objects_gpu', **m.params['landmark_params'])
    local = real[np.linalg.norm(real[:, :2] - real[0, :2], axis=1) < 50] - real[0]
    be.run_vote(local, vote)
    rc = RunConfig.load(CONFIG)
    rc.sets, rc.split = ['A', 'B', 'B2', 'C', 'D', 'E'], 'validation'
    queries = select_queries(rc)
    seqs = SequenceCache(None)
    line = lambda n: vote['accept_count'] + vote['accept_slope'] * n  # noqa: E731

    def area(p):
        p = np.asarray(p)
        if spacing is None:
            return np.zeros(p.shape[:-1], int)
        ij = np.round((p[..., :2] - c) / spacing).astype(int)
        return ij[..., 0] * 1000 + ij[..., 1]

    rows = []
    torch.cuda.reset_peak_memory_stats()
    print(f'{time.strftime("%H:%M:%S")} size {size}: {len(xyz)} objects, {len(tuples)} tuples, structures '
          f'{mem / 2**30:.2f} GiB, built in {build_s:.0f} s', flush=True)
    for k, r in enumerate(queries.itertuples()):
        rec = seqs(r.sequence).record(int(r.lidar_stamp), with_image=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lm = extractor.extract(rec.frame)
        t2 = time.perf_counter()
        row = dict(uid=rec.frame.uid, set=r.set, label=r.label, objects=len(lm), extract_s=t2 - t1)
        res, best = None, None
        if len(lm) >= m.desc.points + m.cfg.min_extra:
            x = lm.xyz.astype(np.float64)
            res = be.run_vote(x, vote)
            t3 = time.perf_counter()
            best, score = decide(res, vote)
            t4 = time.perf_counter()
            row.update(backend_s=t3 - t2, decision_s=t4 - t3, total_s=t4 - t1, candidates=res['candidates'],
                       fits=res['fits'], groups=res['groups'], capped=res['candidates'] > vote['max_candidates'],
                       **{f'st_{a}': b for a, b in res.get('timing', {}).items()})
            if res['groups']:
                cnt = np.asarray(res['count'], float) / line(len(x))
                ga = area(res['t'])
                row['best_ratio'] = float(cnt.max())
                d = ga != 0
                row['distractor_ratio'] = float(cnt[d].max()) if d.any() else None
        else:
            row.update(backend_s=0.0, decision_s=0.0, total_s=t2 - t1, candidates=0, fits=0, groups=0, capped=False)
        row['answered'] = best is not None
        if best is not None:
            t = res['t'][best]
            row.update(te=float(np.linalg.norm(t - rec.T_map_lidar[:3, 3])), answer_area=int(area(t)))
        if r.label not in M.IN_MAP:
            row['outcome'] = 'not in map'
        elif best is None:
            row['outcome'] = 'none'
        else:
            row['outcome'] = 'found' if row['te'] <= 15.0 else 'wrong'
        rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(queries)}', flush=True)
    out = root / f'run_{mtag()}s{sigma:g}_x{size}{tag}.jsonl'
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    info = dict(size=size, sigma=sigma, cap=vote['max_candidates'], lookup=lookup, objects=len(xyz), tuples=len(tuples),
                structures_gib=mem / 2**30, peak_query_gib=(torch.cuda.max_memory_allocated() - m0 - mem) / 2**30,
                spacing_m=spacing, build_s=build_s)
    (root / f'run_{mtag()}s{sigma:g}_x{size}{tag}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def summary(sigma: float, tags: list[str]):
    import pandas as pd
    _, root = paths()
    rows = []
    q = lambda v: f'{v.median():.2f} / {v.quantile(.99):.2f} / {v.max():.2f}'  # noqa: E731
    print(f'{METHOD}, distractor sigma {sigma:g} m; times in ms, median / 99th percentile / maximum')
    print('| map size | objects | tuples | GPU structures GiB | cap | candidates median / max | queries over cap | '
          'total time | back-end | A | B | B2 | C | D | found in map | wrong (in distractor) | not-in-map answered | '
          'false groups not-in-map, median / max | distractor groups in-map, median / max |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    stage_rows = []
    for f in sorted(root.glob(f'run_{mtag()}s{sigma:g}_x*.json'), key=lambda p: (int(p.stem.split('_x')[1].split('_')[0]), p.stem)):
        tag = f.stem.split('_x')[1]
        if tags and not any(tag.endswith(t) for t in tags):
            continue
        info = json.loads(f.read_text())
        df = pd.read_json(f.with_suffix('.jsonl'), lines=True)
        inm = df[df.label.isin(['same', 'opposite'])]
        per = {s: f"{100 * (g.outcome == 'found').mean():.0f}" for s, g in inm.groupby('set')}
        e = df[~df.label.isin(['same', 'opposite'])]
        wrong = df[df.outcome == 'wrong']
        wd = int((wrong.answer_area != 0).sum()) if len(wrong) else 0
        nb = e.best_ratio.dropna()
        db = inm.distractor_ratio.dropna() if 'distractor_ratio' in inm else pd.Series([], dtype=float)
        ran = df[df.candidates > 0]
        print(f"| {tag} | {info['objects']:,} | {info['tuples']:,} | {info['structures_gib']:.2f} | {info['cap']:,} | "
              f"{ran.candidates.median():,.0f} / {ran.candidates.max():,.0f} | {int(df.capped.sum())} | "
              f"{q(1000 * df.total_s)} | {q(1000 * ran.backend_s)} | " + ' | '.join(per.get(s, '–') for s in
              ('A', 'B', 'B2', 'C', 'D')) + f" | {int((inm.outcome == 'found').sum())} of {len(inm)} | "
              f"{len(wrong)} ({wd}) | {int(e.answered.sum())} of {len(e)} | "
              f"{nb.median():.2f} / {nb.max():.2f} | " + (f"{db.median():.2f} / {db.max():.2f} (n {len(db)})" if len(db) else '–')
              + ' |')
        stage_rows.append((tag, info, ran))
        rows.append(dict(size=info['size'], tag=tag, tuples=info['tuples'], backend_ms=1000 * ran.backend_s.median(),
                         total_ms=1000 * df.total_s.median(), candidates=ran.candidates.median()))
    print('\nper stage, ms, median / 99th percentile / maximum')
    for tag, info, ran in stage_rows:
        cols = [c for c in ran.columns if c.startswith('st_')]
        print(f'{tag}: extraction {q(1000 * ran.extract_s)}; ' + '; '.join(
            f"{c[3:-2]} {q(1000 * ran[c].dropna())}" for c in cols if ran[c].notna().any()))
    s = pd.DataFrame(rows)
    s = s[~s.tag.str.contains('cap|cell')]
    if len(s) >= 2:
        # unit: tuples of the real map of this configuration (1.90 M standard, 6.15 M dense)
        unit = s.tuples[s['size'] == 1].iloc[0] if (s['size'] == 1).any() else 1_896_835
        b, a = np.polyfit(s.tuples, s.total_ms, 1)
        bb, ab = np.polyfit(s.tuples, s.backend_ms, 1)
        print(f'\nmodel over the sizes (least squares): total median time = {a:.2f} ms + {b * 1e6:.3f} ms per million '
              f'map tuples (back-end {ab:.2f} + {bb * 1e6:.3f}); 42 ms at {(42 - a) / b / 1e6:,.0f} million tuples = '
              f'{(42 - a) / b / unit:,.1f} times the real map (in tuples of these distractor areas)')
        bc, ac = np.polyfit(s.candidates, s.total_ms, 1)
        c1 = s.candidates[s['size'] == 1].iloc[0] if (s['size'] == 1).any() else 28819.0
        c42 = (42 - ac) / bc
        print(f'per candidate: total median time = {ac:.2f} ms + {bc * 1e6:.1f} us per thousand candidates per query '
              f'(median); 42 ms at {c42:,.0f} candidates per query = {c42 / c1:,.1f} times the candidates of the real map '
              f'alone (a map of real places with the real map\'s descriptor density)')


def main():
    global METHOD
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'check', 'run', 'summary', 'all'])
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--sizes', type=int, nargs='*', default=[1, 4, 16, 64])
    ap.add_argument('--gap', type=float, default=500.0)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--cap', type=int, help='candidate cap (default: the frozen value of ours_gpu_vote)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--check-queries', type=int, default=60)
    ap.add_argument('--method', default=METHOD, choices=['ours_gpu_vote', 'ours_gpu_vote_dense'])
    ap.add_argument('--lookup', help='lookup spec (default: gpu.lookup of the method in configs/boreas/gpu.toml)')
    a = ap.parse_args()
    METHOD = a.method
    if a.cmd in ('build', 'all'):
        build(a.sigma, max(a.sizes) - 1, a.gap, a.workers)
    if a.cmd in ('check', 'all'):
        check(a.sigma, a.check_queries)
    if a.cmd == 'run':
        for s in a.sizes:
            run(s, a.sigma, a.cap, a.tag, a.lookup)
    if a.cmd == 'all':
        import subprocess
        import sys
        for s in a.sizes:            # one process per size: the GPU memory of the previous size is released
            subprocess.run([sys.executable, __file__, 'run', '--sigma', str(a.sigma), '--sizes', str(s), '--method',
                            METHOD], check=True)
        big = max(a.sizes)
        subprocess.run([sys.executable, __file__, 'run', '--sigma', str(a.sigma), '--sizes', str(big),
                        '--cap', str(10 ** 8), '--tag', '_nocap', '--method', METHOD], check=True)
    if a.cmd in ('summary', 'all'):
        summary(a.sigma, [])


if __name__ == '__main__':
    main()
