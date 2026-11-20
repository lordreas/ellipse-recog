"""Cross-dataset localisation: one joint map of several LiDAR datasets (docs/cross_dataset.md).

Commands (data under WORK_ROOT; run ids ``cross-*`` in data/work/runs/):

  packs     [--names ...]                         query packs (cross/data.py) of every dataset
  maps                                            forest maps (common and forest values)
  inventory                                       step A: landmark sets, values, scans, landmarks per scan, km
  joint     --name N --parts gs fw cc ...         step B: joint map (cross/joint.py)
  prebuild  --map joint:N --methods ...           engine caches and chance table on the processor
  run       --map own:gs|joint:N --packs ... --methods ... --run-id cross-...   step C/D/E (GPU)
  report    ...                                   tables (scripts/cross/report.py)

A method gets the query landmarks only (an empty frame; ``extract`` returns the landmarks); its answer T (input
frame -> map) is turned back to the sensor frame, T [R_in 0; 0 1], and compared with the truth moved into the map
frame of the run (G T_gt, G = the placement of the query's dataset in the joint map; identity for its own map).
Classes: found = within 2 m and 5 deg; wrong = answered beyond 15 m; near = the other answers; none = refused.
A query whose dataset is not in the map (step D) has no truth in it: every answer is a false answer.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/cross/cross.py run --map own:gs --packs gs-val --methods v3_quat_nb_q --run-id cross-own-gs
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'cross'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.cross import data as D  # noqa: E402
from ellipse_recog.cross import joint as J  # noqa: E402

CONFIG = REPO / 'configs' / 'cross' / 'cross.toml'
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0


def methods_config(path: Path | None = None) -> dict:
    """The methods of configs/cross/cross.toml, checked against their source configs (values unchanged); ``path``:
    another config (``--config``; e.g. configs/limits/cross_limits.toml, written by its own generator), not checked."""
    from make_config import SOURCES, source
    if path is not None and Path(path).resolve() != CONFIG:
        return tomllib.loads(Path(path).read_text())['methods']
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    for name in SOURCES:
        if cfg[name] != source(name):
            raise RuntimeError(f'{CONFIG}: {name} differs from its source config')
    return cfg


def map_dir(spec: str) -> Path:
    kind, name = spec.split(':', 1)
    return D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name


# ---- data -----------------------------------------------------------------------------------------------------------
def cmd_packs(a):
    for name in a.names or list(D.DATASETS):
        t0 = time.time()
        p = D.build_pack(name)
        n = np.diff(p.off)
        print(f'{name}: {len(p)} queries, landmarks per query median {np.median(n):.0f}, sets '
              f'{dict(zip(*np.unique(p.set, return_counts=True)))}, {time.time() - t0:.0f} s', flush=True)


def cmd_maps(a):
    for forest in ('venman', 'd2'):
        for values in ('common', 'trunks'):
            wd = D.build_forest_map(forest, values)
            print(forest, values, json.loads((wd / '.built').read_text()), flush=True)


EXTRACTORS = {
    'common': "today's objects, frozen Boreas values " + json.dumps(D.FROZEN),
    'trunks': 'objects, forest values "trunks" (configs/forest/d2.toml): min_height 0.5, max_height 3.0, '
              'max_footprint 1.2, min_extent_z 1.0, min_points 8, max_range 40, voxel 0.1',
}
LANDMARK_SOURCE = {
    'gs': 'data/work/landmarks/objects-ec9a8b6d43 (CachedExtractor of the reference methods)',
    'fw': 'data/work/landmarks/objects-ec9a8b6d43',
    'cc': 'data/work/demos/extractors/spires/cache (key objects; IMU-levelled; docs/extractor_planes.md)',
    'venman': 'data/work/demos/cross/forest/venman_<session>_common.npz (scripts/cross/forest_extract.py)',
    'd2': 'data/work/demos/cross/forest/d2_<session>_common.npz (scripts/cross/forest_extract.py)',
    'venman_trunks': 'data/work/demos/forest/d2/venman_<session>_trunks.npz + _level2.npz (forest pipeline)',
    'd2_trunks': 'data/work/demos/forest/d2/d2_<session>_trunks.npz + _level2.npz (forest pipeline)',
}


def cmd_inventory(a):
    """Step A: per map, the landmark set, its extractor and values, scans, landmarks per scan and km."""
    from ellipse_recog.landmarks.map import LandmarkMap
    lines = ['| Map | Extractor and values | Landmark source | Map scans | Landmarks per map scan (median) | Map objects | '
             'Map km | Objects per km | Query packs: queries, landmarks per query (median, p10-p90) |',
             '|' + '---|' * 9]
    rows = []
    for mname, packs in D.PACKS_OF_MAP.items():
        lm = LandmarkMap.load(D.MAPS[mname] / 'landmarks.npz')
        per_kf = np.bincount(lm.obs_kf, minlength=len(lm.keyframes))
        km = D.map_length_km(lm.keyframes)
        qtxt = []
        for pk in packs:
            P = D.Pack.load(pk)
            n = np.diff(P.off)
            qtxt.append(f'{pk} {len(P)}, {np.median(n):.0f} ({np.percentile(n, 10):.0f}-{np.percentile(n, 90):.0f})')
            rows.append(dict(map=mname, pack=pk, queries=len(P), q_median=float(np.median(n))))
        ext = EXTRACTORS[D.DATASETS[packs[0]].extractor]
        lines.append(f'| {mname} | {ext} | {LANDMARK_SOURCE[mname]} | {len(lm.keyframes)} | {np.median(per_kf):.0f} | '
                     f'{len(lm.xyz)} | {km:.2f} | {len(lm.xyz) / km:.0f} | {"; ".join(qtxt)} |')
    txt = '\n'.join(lines)
    print(txt)
    out = D.CROSS / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inventory.md').write_text(txt + '\n')


def cmd_joint(a):
    """Joint map of ``--parts`` (real datasets); ``--like M``: the parts keep their places in joint map M (leave-one-out
    maps); ``--distractors src:k ...``: k mirrored copies of map src (keep ``--keep`` of the objects, jitter
    ``--jitter`` m, own seed per copy), placed after the real parts."""
    fixed = None
    if a.like:
        fixed = {}
        for p in J.placement(D.JOINT_MAPS / a.like)['parts']:
            fixed[p['name']] = p
            for m in p.get('members') or []:          # a member alone keeps the place of its combined part
                fixed[m['name']] = {**p, 'name': m['name'], 'source': m['name'], 'members': None}
    for p in a.parts:
        if p in D.COMBINED:
            D.build_combined(p)
    parts = [J.Part(name=p, source=p) for p in a.parts]
    s = 0
    for spec in a.distractors or []:                    # src:k or src:k:a-b (keyframes a to b of the source only)
        f = spec.split(':')
        src, k = f[0], int(f[1])
        kfr = [int(v) for v in f[2].split('-')] if len(f) > 2 else None
        for i in range(k):
            s += 1
            parts.append(J.Part(name=f'{src}~{s}', source=src, mirror=True, keep=a.keep, jitter=a.jitter, seed=1000 + s,
                                kind='distractor', kf_range=kfr))
    wd = J.build(a.name, parts, seed=a.seed, gap=a.gap, fixed=fixed)
    print(wd)


def cmd_union(a):
    """Engine caches of a joint map as the union of the parts' own caches (cross/joint.union_caches), then the chance
    table of the decision (the method's own rule on the joint map)."""
    from ellipse_recog.api import make_method
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.landmarks.map import LandmarkMap
    cfg = methods_config(a.config)
    ms = {}
    for name in a.methods:
        p = dict(cfg[name])
        m = make_method(p.pop('method'), p)
        ms[name] = (m.ecfg if m.triple else EngineConfig(), m._map_select())
    t0 = time.time()
    if a.shard:                                         # i/k: build the distractor part caches of one shard only
        J.union_caches(a.map.split(':', 1)[1], ms, shard=tuple(int(v) for v in a.shard.split('/')))
        return
    J.union_caches(a.map.split(':', 1)[1], ms)
    t1 = time.time()
    p = dict(cfg[a.methods[0]])
    m = make_method(p.pop('method'), p)
    wd = map_dir(a.map)
    m.lmap = LandmarkMap.load(wd / 'landmarks.npz')
    m._prepare_accept(wd)
    print(f'{a.map}: union caches {t1 - t0:.0f} s, chance table {time.time() - t1:.0f} s', flush=True)


def cmd_prebuild(a):
    from ellipse_recog.api import make_method
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_gpu import engine_map
    cfg = methods_config(a.config)
    wd = map_dir(a.map)
    for name in a.methods:
        p = dict(cfg[name])
        m = make_method(p.pop('method'), p)
        m.name = name
        ecfg = m.ecfg if m.triple else EngineConfig()
        t0 = time.time()
        _, tuples, _ = engine_map(wd, ecfg, m._map_select())
        t1 = time.time()
        m.lmap = LandmarkMap.load(wd / 'landmarks.npz')
        m._prepare_accept(wd)
        print(f'[{name}] {a.map}: {len(tuples)} map tuples ({t1 - t0:.0f} s), chance table ({time.time() - t1:.0f} s)',
              flush=True)


# ---- runs -----------------------------------------------------------------------------------------------------------
def _frame(uid: str):
    from ellipse_recog.api import Frame
    e = np.zeros((0, 3), np.float32)
    return Frame(uid, e, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((1, 1, 3), np.uint8), np.eye(3),
                 np.eye(4))


def _stats(text: str) -> dict:
    out = {}
    for tok in str(text).split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def classify(T, Tg) -> tuple[str, float | None, float | None]:
    from ellipse_recog.geometry import pose_errors
    if T is None:
        return 'none', None, None
    if Tg is None:
        return 'false', None, None
    te, re = pose_errors(T, Tg)
    if te <= FOUND_M and re <= FOUND_DEG:
        return 'found', te, re
    return ('wrong' if te > WRONG_M else 'near'), te, re


def decision_details(debug: dict, n_views: int, regions) -> dict:
    """The decision of the top group from the method's debug record: count, rival (best group more than 5 m away),
    bound with and without the local term, the rule that refused it, and the parts (datasets) of the groups."""
    from ellipse_recog.core.decision import log10_nfa
    out = {}
    gt, gc_ = debug.get('group_t'), debug.get('group_count')
    if gt is None or not len(gt):
        return dict(groups_n=0)
    gt = np.asarray(gt, np.float64)
    gc_ = np.asarray(gc_, np.int64)
    k = int(gc_[0])
    n = int(debug['n'])
    far = np.linalg.norm(gt[:, :2] - gt[0, :2], axis=1) > 5.0
    k2 = int(gc_[far].max()) if far.any() else 0
    H = max(int(debug.get('vote_total', 0)), int(n_views))
    p = float(debug['chance_p']) if 'chance_p' in debug else None
    out.update(groups_n=len(gt), top_count=k, top_votes=float(np.asarray(debug['group_votes'])[0]), rival_count=k2,
               count_far=int(debug['count_far']) if 'count_far' in debug else None, H=H, chance_p=p,
               log10_nfa=float(debug['log10_nfa']) if 'log10_nfa' in debug else None,
               log10_local=float(debug['log10_local']) if 'log10_local' in debug else None,
               accepted=bool(debug.get('accepted', False)))
    if p is not None:
        out['log10_global'] = float(log10_nfa(k, n, p, H))
    out['ratio_ok'] = bool(k > 0 and k >= 3.0 * max(k2, 1))
    if out.get('log10_nfa') is not None:
        out['bound_ok'] = bool(k > 0 and out['log10_nfa'] < -2.0)
        out['global_ok'] = bool(k > 0 and out.get('log10_global', 0.0) < -2.0)
    if regions is not None:
        out['top_part'], out['top_part_m'] = regions.of(gt[0])
        if far.any():
            j = int(np.flatnonzero(far)[np.argmax(gc_[far])])
            out['rival_part'], out['rival_part_m'] = regions.of(gt[j])
            out['rival_t'] = [float(v) for v in gt[j]]
    out['groups_t'] = [[round(float(v), 3) for v in row] for row in gt[:8]]
    out['groups_count'] = [int(v) for v in gc_[:8]]
    return out


def _map_tuples(m) -> int | None:
    be = getattr(m, 'backend', None)
    for attr in ('n_tuples', 'T'):
        if be is not None and hasattr(be, attr):
            return int(getattr(be, attr))
    lk = getattr(be, 'lookup', None)
    if lk is not None and hasattr(lk, 'mtup'):
        return int(len(lk.mtup))
    return None


def cmd_run(a):
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.eval.runner import git_commit
    cfg = methods_config(a.config)
    wd = map_dir(a.map)
    joint = a.map.startswith('joint:')
    regions = J.Regions(wd) if joint else None
    rd = work_root() / 'runs' / a.run_id
    (rd / 'results').mkdir(parents=True, exist_ok=True)
    man_path = rd / 'manifest.json'
    man = json.loads(man_path.read_text()) if man_path.exists() else dict(methods={}, packs={})
    cfg_path = Path(a.config).resolve() if a.config else CONFIG
    man.update(map=a.map, map_dir=str(wd), git=git_commit(), config=str(cfg_path.relative_to(REPO)),
               placement=J.placement(wd) if joint else None, gpu_gb=a.gpu_gb)
    packs = {}
    for spec in a.packs:                                # name or name@k (every k-th query of that pack)
        name, k = (spec.split('@') + [None])[:2]
        every = int(k) if k else a.every
        p = D.Pack.load(name)
        if every > 1:
            p = p.take(np.arange(0, len(p), every))
        if a.limit:
            p = p.take(np.arange(min(a.limit, len(p))))
        packs[name] = p
        man['packs'][name] = dict(queries=len(p), every=every, limit=a.limit)
    for name in a.methods:
        todo = [pk for pk in packs if a.force or not (rd / 'results' / pk / f'{name}.jsonl').exists()]
        if not todo:
            print(f'{a.run_id}/{name}: done', flush=True)
            continue
        p = json.loads(json.dumps(cfg[name]))
        p['gpu']['gpu_memory_gb'] = float(a.gpu_gb)
        m = make_method(p.pop('method'), p)
        m.name = name
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        m.load_map(wd)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        load_peak = torch.cuda.max_memory_allocated() / 2 ** 20
        # the load-time scratch (descriptor grid, sorts) stays in the caching allocator; give it back to the shared GPU
        # (no effect on the answers)
        torch.cuda.empty_cache()
        info = dict(load_map_s=load_s, gpu_load_peak_mb=load_peak,
                    gpu_map_mb=(torch.cuda.memory_allocated() - before) / 2 ** 20,
                    map_objects=int(len(m.lmap.xyz)), map_tuples=_map_tuples(m), n_views=int(m.n_views),
                    km=D.map_length_km(m.lmap.keyframes) if not joint else J.placement(wd)['km'],
                    config=m.config())
        man['methods'][name] = info
        man_path.write_text(json.dumps(man, indent=1, default=str))
        print(f'{a.run_id}/{name}: map {a.map} loaded in {load_s:.1f} s, GPU {info["gpu_map_mb"]:.1f} MB, '
              f'{info["map_objects"]} objects, {info["map_tuples"]} tuples, {info["n_views"]} views', flush=True)
        provider = {}
        m.extract = lambda frame: provider[frame.uid]          # the query landmarks; no ground truth
        for pk in todo:
            P = packs[pk]
            dmap = D.DATASETS[pk].map
            G = None
            if not joint:
                G = np.eye(4)
            elif regions.part_of(dmap) is not None:
                G = regions.G(dmap)
            elif a.truth_like:          # dataset left out (step D): its true place where the full joint map holds it
                G = J.Regions(D.JOINT_MAPS / a.truth_like).G(dmap)
            out = rd / 'results' / pk / f'{name}.jsonl'
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            t_start = time.time()
            for i in range(len(P)):
                uid = str(P.uid[i])
                x = P.landmarks(i)
                provider[uid] = Landmarks(x, np.ones(len(x), np.float32), np.zeros(len(x), np.float32), {}, 'objects')
                status, err = 'ok', ''
                try:
                    est = m.localize(_frame(uid), None)
                except Exception as e:                          # recorded per query
                    from ellipse_recog.api import Estimate
                    est, status, err = Estimate.none(), 'error', f'{type(e).__name__}: {e}'[-300:]
                T = None
                if est.T_map_lidar is not None:
                    L = np.eye(4)
                    L[:3, :3] = P.R_in[i]
                    T = np.asarray(est.T_map_lidar) @ L
                Tg = None if G is None else G @ P.T_gt[i]
                cls, te, re = classify(T, Tg)
                st = _stats(est.debug.get('text', ''))
                row = dict(pack=pk, dataset=dmap, method=name, uid=uid, set=str(P.set[i]), n=int(len(x)),
                           view_m=float(P.view_m[i]), status=status, error=err, cls=cls, te=te, re=re,
                           est=None if T is None else [float(v) for v in T.ravel()],
                           gt=None if Tg is None else [float(v) for v in Tg.ravel()],
                           **{k: int(st[k]) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'members')
                              if k in st},
                           **decision_details(est.debug, m.n_views, regions),
                           **{f't_{k}': float(v) for k, v in est.timing.items()})
                if regions is not None and T is not None:
                    row['ans_part'], row['ans_part_m'] = regions.of(T[:3, 3])
                rows.append(row)
                provider.pop(uid, None)
            with open(out, 'w') as f:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
            cls = [r['cls'] for r in rows]
            ms = np.median([r.get('t_backend_s', np.nan) for r in rows]) * 1000
            print(f'{a.run_id}/{pk}/{name}: ' + ', '.join(f'{c} {cls.count(c)}' for c in
                                                         ('found', 'near', 'wrong', 'false', 'none'))
                  + f' of {len(rows)}; engine {ms:.2f} ms median; {time.time() - t_start:.0f} s', flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['packs', 'maps', 'inventory', 'joint', 'union', 'prebuild', 'run'])
    ap.add_argument('--names', nargs='*')
    ap.add_argument('--name')
    ap.add_argument('--parts', nargs='*', default=list(D.JOINT_ORDER))
    ap.add_argument('--distractors', nargs='*')
    ap.add_argument('--like')
    ap.add_argument('--keep', type=float, default=0.8)
    ap.add_argument('--jitter', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=20261120)
    ap.add_argument('--gap', type=float, default=5000.0)
    ap.add_argument('--map')
    ap.add_argument('--packs', nargs='*', default=[])
    ap.add_argument('--methods', nargs='*', default=['v3_quat_nb_q', 'ours_gpu_tri_comb'])
    ap.add_argument('--run-id')
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    ap.add_argument('--every', type=int, default=1, help='every k-th query of each pack')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--shard', help='union: i/k, build the distractor part caches of shard i of k only')
    ap.add_argument('--truth-like', help='step D: the true place of a left-out dataset from this joint map')
    ap.add_argument('--config', help='methods config (default configs/cross/cross.toml, checked against its sources)')
    a = ap.parse_args()
    {'packs': cmd_packs, 'maps': cmd_maps, 'inventory': cmd_inventory, 'joint': cmd_joint, 'union': cmd_union,
     'prebuild': cmd_prebuild,
     'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
