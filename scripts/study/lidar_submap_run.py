"""Submap ablation (scale plan S6 C, decision D4): query = one scan or a submap, map = per scan or per window.

One run = one query variant against one map variant, on a set of queries of a map split. Per query: the query
objects (frozen cached objects of the scan, or the objects of the query submap), the unchanged engine
(``methods/ours_submap.py``, decision without a line; the frozen line is evaluated on the same groups), the
common ICP on the query scan, and (``--oracle``) the map oracle numbers of ``scripts/study/map_oracle.py``
(share of query objects with a map object within 0.8 m at the true pose, share of query triples with a true
hit). Ground truth: the evaluator and the oracle read it; the method reads only the query objects. Exception,
labelled: the oracle odometry inside a query submap (``motion = oracle``) uses the relative poses of the pose
file.

Rows in the runner's format: ``<work>/runs/<run id>/results/<method>.s<shard>.jsonl`` with the methods
``<query>__<map>__nfa`` and ``<query>__<map>__line``; oracle rows in ``oracle.s<shard>.csv``. ``--finalize``
writes ``results.parquet`` and ``report.md`` (``eval.runner.finalize``).

  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/lidar_submap_run.py \\
      --query L20:2:points --map scan --oracle --run-id scale-s-val-q20
Specs: ``scan`` or a name of ``configs/boreas/scale_submap.toml`` or ``length:spacing:form[:motion[:min_obs]]``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import RunConfig, SequenceCache, _pose, finalize, git_commit, select_queries  # noqa: E402
from ellipse_recog.geometry import pose_errors  # noqa: E402
from ellipse_recog.methods.ours_submap import FROZEN_MAP_DIR, OursSubmap, submap_root  # noqa: E402
from ellipse_recog.submap.build import QuerySubmap, ScanObjectCache, SubmapSpec  # noqa: E402

CONFIG = REPO / 'configs' / 'boreas' / 'scale_submap.toml'


def parse_spec(text: str, table: dict) -> SubmapSpec | None:
    if text == 'scan':
        return None
    if text in table:
        return SubmapSpec(**table[text]) if table[text] else None
    p = text.split(':')
    length = float(p[0].lstrip('L'))
    kw = dict(length=length, spacing=float(p[1]) if len(p) > 1 else 0.0, form=p[2] if len(p) > 2 else 'points')
    if len(p) > 3:
        kw['motion'] = p[3]
    if len(p) > 4:
        kw['min_obs'] = int(p[4])
    return SubmapSpec(**kw)


def tag(spec: SubmapSpec | None, map_min_obs: int | None = None) -> str:
    if spec is None:
        return 'scan'
    return spec.name() + (f'-w{map_min_obs}' if map_min_obs not in (None, 2) and spec.form == 'points' else '')


class Motions:
    """Motion source per sequence (oracle: pose file; odometry: ``submap.odometry``)."""

    def __init__(self, kind: str):
        self.kind, self.cache = kind, {}

    def __call__(self, seq):
        if seq.name not in self.cache:
            if self.kind == 'oracle':
                from ellipse_recog.submap.motion import OracleMotion
                self.cache[seq.name] = OracleMotion(seq)
            else:
                from ellipse_recog.submap.odometry import OdometryMotion
                self.cache[seq.name] = OdometryMotion(seq, cache_root=submap_root() / 'odometry')
        return self.cache[seq.name]


class QueryObjects:
    """Query objects of a variant, cached per query uid (submaps) or the frozen object cache (one scan)."""

    def __init__(self, spec: SubmapSpec | None, method: OursSubmap, split: str):
        self.spec, self.method = spec, method
        if spec is not None:
            from ellipse_recog.landmarks.objects_gpu import ObjectsGPU
            ex = ObjectsGPU(**method.params['landmark_params'])
            # odometry: the de-skew rate of a scan depends on the query window, so no cache across queries
            scans = ScanObjectCache(submap_root() / 'scan_objects', ex) if spec.motion == 'oracle' else None
            self.builder = QuerySubmap(spec, ex, Motions(spec.motion), scans,
                                       available=lambda seq, i: seq.scan_path(int(seq.lidar.stamps[i])).exists())
            self.dir = submap_root() / 'query_objects' / f'{spec.name()}-{spec.key()}'
            self.dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, seq, rec) -> tuple[np.ndarray, dict]:
        if self.spec is None:
            lm = self.method.extract(rec.frame)
            return lm.xyz.astype(np.float64), {}
        p = self.dir / rec.frame.uid[:2] / f'{rec.frame.uid}.npz'
        if p.exists():
            z = np.load(p)
            return z['x'], json.loads(str(z['info']))
        t0 = time.perf_counter()
        x, info = self.builder.build(seq, rec.lidar_stamp)
        info['build_s'] = time.perf_counter() - t0
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + '.tmp.npz')
        np.savez(tmp, x=x, info=json.dumps(info))
        tmp.replace(p)
        return x, info


def load_map(method: OursSubmap, spec: SubmapSpec | None, cfg: RunConfig, seqs, log,
             build_only: bool = False) -> tuple[Path, Path, dict]:
    """Map folder and the paths the oracle reads (landmarks, map tuples); builds a window map if needed.
    ``build_only``: do not load the PyTorch engine (a kernel method answers)."""
    from ellipse_recog.eval.runner import map_frames
    from ellipse_recog.methods.ours_engine import engine_cache_path
    wroot = work_root()
    scan_dir = wroot / 'maps' / cfg.map_split / FROZEN_MAP_DIR
    if spec is None:
        if not build_only:
            method.load_map(scan_dir)
        return scan_dir / 'landmarks.npz', engine_cache_path(scan_dir, method.ecfg), {}
    d = method.map_dir(cfg.map_split)
    if not (d / 'info.json').exists():
        log(f'building window map {d}')
        frames = map_frames(cfg, seqs, 1, False) if spec.form == 'points' else iter(())
        method.build_submap_map(frames, scan_dir, d, log=log)
    if not build_only:
        method.load_map(d)
    return d / 'landmarks.npz', d / 'engine.npz', json.loads((d / 'info.json').read_text())


def npz_rows(path: Path, key: str) -> int:
    """Number of rows of one array of an ``npz`` file, from its header (the array is not read)."""
    import zipfile
    with zipfile.ZipFile(path) as zf, zf.open(f'{key}.npy') as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return int(read(f)[0][0])


class KernelMethod:
    """A kernel method of the agent "kernels" (``methods/ours_gpu.py``, triples on custom CUDA kernels) behind the
    interface the driver uses (``localize_objects``, ``ecfg``, ``engine``): query objects in, groups and decision
    out, as ``scripts/study/kernel_bench.py`` does. Scan map: the method's own ``load_map`` (its map folder, its
    engine cache, its stop list). Window map: the method's ``TripleBackend`` built from the window map's objects and
    triples (the structures the method builds from any map triples; the map views give the number of views of the
    decision without a line, the chance table is measured on the window map's objects as the method does)."""

    def __init__(self, spec: str):
        from ellipse_recog.api import make_method
        cfg_path, _, name = spec.partition(':')
        run = RunConfig.load(REPO / cfg_path)
        params = dict(run.methods[name])
        self.m = make_method(params.pop('method'), params)
        self.m.name = self.name = name
        self.spec = spec
        if not self.m.triple:
            raise ValueError('kernel methods of the triples only')
        self.ecfg = self.m.ecfg
        self.map_select = self.m.map_select

    def load_scan(self, map_split: str) -> Path:
        from ellipse_recog.eval.runner import map_workdir
        wd = map_workdir(self.m, map_split, work_root())
        self.m.load_map(wd)
        self._summary(self.m.lmap.xyz, None)
        return wd

    def load_window(self, d: Path) -> None:
        import torch
        from ellipse_recog.core.decision import chance_table
        from ellipse_recog.gpu.backend_tri import TripleBackend
        from ellipse_recog.gpu.lookup_inplace import parse_spec
        g = self.m.params['gpu']
        if self.map_select:
            raise ValueError('window maps with a stop list are not built here')
        if g['gpu_memory_gb']:
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, g['gpu_memory_gb'] / total))
        z = np.load(d / 'engine.npz', allow_pickle=False)
        lookup = parse_spec(g['lookup']) if g['lookup'] != 'grid' else None
        if lookup and lookup.get('idx') == 16:
            raise ValueError('object order of idx=16 needs the observation records of a scan map')
        self.m.backend = TripleBackend(z['x'], z['tuples'], z['hashes'], self.ecfg, lookup=lookup)
        self.m.backend.warmup(compact=bool(g['compact']))
        views = np.split(z['views_flat'], np.cumsum(z['views_len'])[:-1]) if len(z['views_len']) else []
        if g['accept'] == 'nfa':
            self.m.n_views = len(views)
            self.m.chance = chance_table(z['x'], float(self.ecfg.count_radius))
        self._summary(z['x'], views, n_tuples=len(z['tuples']))

    def _summary(self, x, views, n_tuples=None):
        from types import SimpleNamespace
        from ellipse_recog.core.engine import EXTRA
        nv = self.m.n_views if views is None else len(views)
        nt = n_tuples if n_tuples is not None else int(getattr(self.m.backend, 'n_tuples', 0) or 0)
        self.engine = SimpleNamespace(map=SimpleNamespace(x=np.asarray(x), views=[None] * nv),
                                      map_tuples=range(nt), opt={**EXTRA, **self.ecfg.extra})

    def localize_objects(self, x: np.ndarray, timing: dict | None = None):
        from types import SimpleNamespace
        timing = dict(timing or {})
        x = np.asarray(x, np.float64)
        t1 = time.perf_counter()
        g = self.m.params['gpu']
        res = self.m.backend.run_compact(x) if g['compact'] else self.m.backend.run(x)
        best, score, det = self.m._decide(res, x)
        timing['backend_s'] = time.perf_counter() - t1
        stats = {k: float(res.get(k, 0)) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups')}
        stats.update({k: float(det[k]) for k in ('count_far', 'log10_nfa', 'chance_p', 'log10_local', 'shift_max')
                      if k in det})
        groups = {}
        if res.get('groups'):
            order = np.lexsort((-res['votes'], -res['count']))
            if best is not None:
                order = np.r_[best, order[order != best]]
            groups = dict(R=res['R'][order], t=res['t'][order], count=res['count'][order], votes=res['votes'][order])
        return SimpleNamespace(accepted=best is not None, score=float(score) if best is not None else -np.inf,
                               groups=groups, stats=stats), timing


def line_accept(res, n: int, ecfg) -> bool:
    g = res.groups
    if not len(g.get('count', [])):
        return False
    return bool(g['count'][0] >= ecfg.accept_count + ecfg.accept_slope * n and g['votes'][0] >= 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(CONFIG))
    ap.add_argument('--query', nargs='+', default=['scan'], help='one or more query variants, run on the same map')
    ap.add_argument('--map', nargs='+', default=['scan'], help='one or more maps, run one after the other')
    ap.add_argument('--map-min-obs', type=int, default=2, help='window map (form points): windows that must see an object')
    ap.add_argument('--query-cap', type=int, default=None,
                    help='labelled ablation: query triples (frozen 1,024); part of the method name')
    ap.add_argument('--kernel', default=None,
                    help='answer with a kernel method instead of the PyTorch engine: <config.toml>:<method>')
    ap.add_argument('--extra', nargs='*', default=[],
                    help='engine.extra options key=value (labelled variant, e.g. nfa_local=true); part of the name')
    ap.add_argument('--map-split', default=None)
    ap.add_argument('--sets', nargs='+', default=None)
    ap.add_argument('--split', default=None, help='validation | test | all')
    ap.add_argument('--every', type=int, default=1, help='every k-th query per set (route order)')
    ap.add_argument('--uids', default=None, help='file with query uids to keep (a fixed subsample)')
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--part', default=None, help='file tag of this job in a run with several jobs (default s<shard>)')
    ap.add_argument('--oracle', action='store_true', help='map oracle numbers per query')
    ap.add_argument('--count', action='store_true', help='oracle: candidates per probe and the cap')
    ap.add_argument('--no-icp', action='store_true')
    ap.add_argument('--objects-only', action='store_true', help='build the query objects, no engine')
    ap.add_argument('--build-map', action='store_true',
                    help='build the window map of --map (form objects: processor only) and stop')
    ap.add_argument('--gpu-gb', type=float, default=5.0)
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--threads', type=int, default=4, help='CPU threads (PyTorch, ICP); shared machine')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    run_dir = work_root() / 'runs' / a.run_id
    if a.finalize:
        finalize(run_dir)
        print((run_dir / 'report.md').read_text()[:3000])
        return
    with open(a.config, 'rb') as f:
        conf = tomllib.load(f)
    run = dict(conf.get('run', {}))
    run.update({k: v for k, v in dict(map_split=a.map_split, sets=a.sets, split=a.split).items() if v is not None})
    cfg = RunConfig(name=a.run_id, map_split=run['map_split'], sets=run['sets'], split=run['split'], images=False)
    qspecs = [parse_spec(t, conf.get('query', {})) for t in a.query]
    mspecs = [parse_spec(t, conf.get('map', {})) for t in a.map]
    mparams = dict(conf['method'])
    if a.query_cap:
        mparams['engine'] = {**mparams['engine'], 'query_cap': a.query_cap}
    extra_tag = ''
    if a.extra:
        ex = dict(mparams['engine'].get('extra', {}))
        for kv in a.extra:
            k, v = kv.split('=', 1)
            ex[k] = json.loads(v)
            extra_tag += f'-{k.replace("_", "")}{"" if v == "true" else v}'
        mparams['engine'] = {**mparams['engine'], 'extra': ex}

    def make_method(mspec):
        return OursSubmap(map_submap=None if mspec is None else {k: getattr(mspec, k) for k in
                                                                 ('length', 'spacing', 'form', 'merge_radius',
                                                                  'min_obs', 'motion')},
                          map_min_obs=a.map_min_obs, gpu_memory_gb=a.gpu_gb, **mparams)

    def names_of(mspec):
        ktag = f'@{a.kernel.partition(":")[2]}' if a.kernel else ''
        return [f'{tag(qs)}{f"-qc{a.query_cap}" if a.query_cap else ""}{extra_tag}{ktag}__{tag(mspec, a.map_min_obs)}'
                for qs in qspecs]

    mspec = mspecs[0]
    method = make_method(mspec)
    names = [nm for ms in mspecs for nm in names_of(ms)]
    part = a.part or f's{a.shard}'
    log_path = run_dir / f'run.{part}.log'
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'results').mkdir(exist_ok=True)

    def log(msg):
        line = time.strftime('%H:%M:%S ') + str(msg)
        print(line, flush=True)
        with open(log_path, 'a') as fh:
            fh.write(line + '\n')

    seqs = SequenceCache(None)
    queries = select_queries(cfg)
    if a.every > 1:
        queries = pd.concat([g.iloc[::a.every] for _, g in queries.groupby('set', sort=False)]).reset_index(drop=True)
    if a.uids:
        keep = set(Path(a.uids).read_text().split())
        queries = queries[queries['uid'].isin(keep)].reset_index(drop=True)
    queries.to_csv(run_dir / f'queries.{part}.csv', index=False)
    queries = queries.iloc[a.shard::a.shards]
    log(f'{names}: {len(queries)} queries (shard {a.shard}/{a.shards}): {queries["set"].value_counts().to_dict()}')
    qobjs = [QueryObjects(qs, method, cfg.map_split) for qs in qspecs]
    if a.objects_only:
        for k, (_, q) in enumerate(queries.iterrows()):
            seq = seqs(q['sequence'])
            rec = seq.record(int(q['lidar_stamp']), with_image=False)
            for qobj in qobjs:
                qobj(seq, rec)
            if k % 50 == 0:
                log(f'objects {k + 1}/{len(queries)}')
        return
    if a.build_map:
        d = method.map_dir(cfg.map_split)
        if mspec is not None and not (d / 'info.json').exists():
            from ellipse_recog.eval.runner import map_frames
            log(f'building window map {d}')
            frames = map_frames(cfg, seqs, 1, False) if mspec.form == 'points' else iter(())
            method.build_submap_map(frames, work_root() / 'maps' / cfg.map_split / FROZEN_MAP_DIR, d, log=log)
        log(f'map {d}: {(d / "info.json").read_text() if (d / "info.json").exists() else "scan map"}')
        return
    refiner = None
    if not a.no_icp:
        from ellipse_recog.eval.refine import Refiner
        refiner = Refiner.for_split(cfg.map_split, work_root(), cfg.roots()[2], seqs, log=log)
        refiner.threads = a.threads
    import torch
    for mspec in mspecs:
        import torch
        mem0 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        method = make_method(mspec)
        names = names_of(mspec)
        lm_path, tuples_path, map_info = load_map(method, mspec, cfg, seqs, log, build_only=bool(a.kernel))
        if a.kernel:                                  # the kernel method answers; PyTorch only built the map files
            from ellipse_recog.methods.ours_engine import engine_cache_path
            method = KernelMethod(a.kernel)
            if mspec is None:
                wd = method.load_scan(cfg.map_split)
                lm_path, tuples_path = wd / 'landmarks.npz', engine_cache_path(wd, method.ecfg, method.map_select)
                method.engine.map_tuples = range(npz_rows(tuples_path, 'tuples'))
            else:
                method.load_window(tuples_path.parent)
        eng = method.engine
        map_gpu_mb = ((torch.cuda.memory_allocated() - mem0) / 2 ** 20) if torch.cuda.is_available() else None
        log(f'map: {len(eng.map.x)} objects, {len(eng.map_tuples)} triples, {len(eng.map.views)} views')
        if True:
            man = dict(run=dict(name=a.run_id, map_split=cfg.map_split, sets=cfg.sets, split=cfg.split, every=a.every,
                                budget_s=None), git=git_commit(), started=time.strftime('%Y-%m-%d %H:%M:%S'),
                       query=[None if qs is None else qs.__dict__ for qs in qspecs],
                       map=None if mspec is None else mspec.__dict__,
                       map_info=map_info, map_objects=int(len(eng.map.x)), map_triples=int(len(eng.map_tuples)),
                       map_views=int(len(eng.map.views)), map_gpu_mb=map_gpu_mb,
                       methods={nm: (method.m.config() if a.kernel else method.config()) for nm in names},
                       maps={f'{nm}__{d}': dict(map_dir=str(tuples_path.parent)) for nm in names for d in ('nfa', 'line')})
            man['map_stats'] = {nm: dict(map_objects=int(len(eng.map.x)), map_triples=int(len(eng.map_tuples)),
                                         map_views=int(len(eng.map.views)), map_gpu_mb=map_gpu_mb) for nm in names}
            mp = run_dir / 'manifest.json'
            if mp.exists():                               # another job or map on the same run adds its variants
                old = json.loads(mp.read_text())
                for k in ('methods', 'maps', 'map_stats'):
                    man[k] = {**old.get(k, {}), **man[k]}
            (run_dir / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
        oracle = None
        if a.oracle:
            import map_oracle
            from ellipse_recog.core.engine import EXTRA
            ocfg, _ = map_oracle.frozen_engine_cfg()
            cap = int({**EXTRA, **ocfg.extra}['max_candidates'])
            M = map_oracle.MapData(lm_path, tuples_path, count=a.count)
            oracle = (map_oracle, M, ocfg, cap)
        variants = []
        for nm, qobj in zip(names, qobjs):
            files = {d: run_dir / 'results' / f'{nm}__{d}.{part}.jsonl' for d in ('nfa', 'line')}
            done = set()
            if files['nfa'].exists():
                for line in files['nfa'].read_text().splitlines():
                    try:
                        done.add(json.loads(line)['uid'])
                    except json.JSONDecodeError:
                        pass
            ofile = run_dir / f'oracle.{nm}.{part}.csv'
            orows = pd.read_csv(ofile).to_dict('records') if (oracle and ofile.exists()) else []
            variants.append(dict(name=nm, qobj=qobj, fh={d: open(p, 'a') for d, p in files.items()}, done=done,
                                 ofile=ofile, orows=orows))
        qcap = int(method.ecfg.query_cap)
        mcap = int(eng.opt['max_candidates'])
        t_start = time.time()
        for k, (_, q) in enumerate(queries.iterrows()):
            todo = [v for v in variants if q['uid'] not in v['done']]
            if not todo:
                continue
            seq = seqs(q['sequence'])
            stamp = int(q['lidar_stamp'])
            rec = seq.record(stamp, with_image=False)
            for v in todo:
                one(v, q, seq, rec, method, refiner, oracle, qcap, mcap, a, log)
            if k % 25 == 0:
                log(f'query {k + 1}/{len(queries)} ({(time.time() - t_start) / 60:.1f} min)')
        for v in variants:
            for f in v['fh'].values():
                f.close()
            if oracle is not None:
                pd.DataFrame(v['orows']).to_csv(v['ofile'], index=False)
        del oracle, eng
        method.engine = None
        if a.kernel:
            method.m.backend = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log('done')
    if a.shards == 1:
        finalize(run_dir)


def one(v, q, seq, rec, method, refiner, oracle, qcap, mcap, a, log) -> None:
    """One query variant of one query: objects, engine, both decision rules, ICP, oracle; rows appended."""
    name, qobj, fh = v['name'], v['qobj'], v['fh']
    status, err = 'ok', ''
    t0 = time.perf_counter()
    try:
        x, info = qobj(seq, rec)
        t1 = time.perf_counter()
        res, timing = method.localize_objects(x, {'frontend_s': t1 - t0})
    except Exception as e:  # noqa: BLE001  (recorded per query)
        err = ''.join(traceback.format_exception_only(type(e), e)).strip()[-500:]
        log(f'{rec.frame.uid}: {err}')
        x, info, res, timing, status = np.zeros((0, 3)), {}, None, {}, 'error'
    n = len(x)
    st = res.stats if res is not None else {}
    g = res.groups if res is not None else {}
    T_top = None
    if len(g.get('count', [])):
        T_top = np.eye(4)
        T_top[:3, :3], T_top[:3, 3] = g['R'][0], g['t'][0]
    acc = {'nfa': bool(res is not None and res.accepted), 'line': res is not None and line_accept(res, n, method.ecfg)}
    te_top, re_top = pose_errors(T_top, rec.T_map_lidar)
    icp = None
    if refiner is not None and T_top is not None and (acc['nfa'] or acc['line']):
        icp = refiner.refine(rec.frame, T_top)
    common = dict(uid=rec.frame.uid, sequence=rec.sequence, lidar_stamp=rec.lidar_stamp,
                  camera_stamp=rec.camera_stamp, set=q['set'], label=q['label'], split=q['split'], s=float(q['s']),
                  gt=_pose(rec.T_map_lidar), budget_s=None, error=err, n_obj=n,
                  tuples=int(st.get('tuples', 0)), query_cap_hit=bool(st.get('tuples', 0) >= qcap),
                  candidates=int(st.get('candidates', 0)), cand_cap_hit=bool(st.get('candidates', 0) >= mcap),
                  fits=int(st.get('fits', 0)), groups=int(st.get('groups', 0)),
                  count=int(g['count'][0]) if len(g.get('count', [])) else 0,
                  votes=int(g['votes'][0]) if len(g.get('count', [])) else 0,
                  count_far=int(st.get('count_far', 0)), log10_nfa=float(st.get('log10_nfa', np.nan)),
                  log10_local=float(st.get('log10_local', np.nan)), shift_max=int(st.get('shift_max', -1)),
                  chance_p=float(st.get('chance_p', np.nan)), top_te=te_top if np.isfinite(te_top) else None,
                  top_re=re_top if np.isfinite(re_top) else None,
                  **{f'sub_{kk}': v for kk, v in info.items()}, **{f't_{kk}': float(v) for kk, v in timing.items()})
    for d in ('nfa', 'line'):
        T = T_top if acc[d] else None
        te, re = pose_errors(T, rec.T_map_lidar)
        row = dict(common, method=f'{name}__{d}', est=_pose(T),
                   score=(float(res.score) if d == 'nfa' else float(common['count'] - method.ecfg.accept_count
                                                                   - method.ecfg.accept_slope * n)) if T is not None else None,
                   te=te if np.isfinite(te) else None, re=re if np.isfinite(re) else None,
                   status=status if status != 'ok' else ('ok' if T is not None else 'none'),
                   total_s=time.perf_counter() - t0, backend_s=timing.get('backend_s'))
        if T is not None and icp is not None:
            te2, re2 = pose_errors(icp[0], rec.T_map_lidar)
            row.update(est_icp=_pose(icp[0]), te_icp=te2, re_icp=re2, fitness=icp[1], refine_s=icp[2])
        fh[d].write(json.dumps(row, default=float) + '\n')
        fh[d].flush()
    if oracle is not None and n:
        mo, M, ocfg, cap = oracle
        orow, _, _ = mo.one_query(M, x, rec.T_map_lidar, ocfg, cap, a.count)
        v['orows'].append(dict(uid=rec.frame.uid, set=q['set'], variant=name, **orow))
        if len(v['orows']) % 25 == 0:
            pd.DataFrame(v['orows']).to_csv(v['ofile'], index=False)


if __name__ == '__main__':
    main()
