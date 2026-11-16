"""Query runner (plan section 9).

For every query: build the :class:`Frame` (no ground truth in it), call each
method's ``localize`` under a wall clock, refine a copy of the estimate with
the common ICP, compute both errors against ground truth and append one row.
Rows are written per method as JSON lines, so runs resume and partial runs are
readable; ``finalize`` collects them into ``results.parquet`` and writes the
summary and report.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api import Estimate, MapFrame, PlaceRecognizer, make_method
from ..boreas import splits as splits_mod
from ..boreas.paths import REPO, allow_incomplete, boreas_root, work_root
from ..boreas.sequence import Sequence, frame_uid
from ..geometry import pose_errors

LATE_FACTOR, LATE_SLACK_S = 1.1, 0.05


@dataclass
class RunConfig:
    name: str = 'run'
    map_split: str = 'outbound'
    sets: list[str] = field(default_factory=lambda: ['A', 'B', 'B2'])
    split: str = 'all'                    # validation | test | all
    limit: int = 0                        # per set, evenly spaced along the route; 0 = all
    budget_s: float | None = 2.0
    refine: bool = True
    sequence: str | None = None           # sequence mode
    stride_m: float = 5.0
    methods: dict[str, dict] = field(default_factory=dict)   # run name -> params (key 'method' = registry name)
    splits_dir: str | None = None
    boreas_root: str | None = None
    work_root: str | None = None
    images: bool = True                   # false: LiDAR-only runs; frames need no image on disk and carry none

    @classmethod
    def load(cls, path: Path) -> 'RunConfig':
        with open(path, 'rb') as f:
            data = tomllib.load(f)
        run = data.get('run', {})
        methods = data.get('methods', {})
        return cls(**run, methods=methods)

    def roots(self) -> tuple[Path, Path, Path]:
        return (Path(self.boreas_root) if self.boreas_root else boreas_root(),
                Path(self.work_root) if self.work_root else work_root(),
                Path(self.splits_dir) if self.splits_dir else splits_mod.SPLITS_DIR)


# ---------------------------------------------------------------------------------------
def select_queries(cfg: RunConfig) -> pd.DataFrame:
    broot, _, sdir = cfg.roots()
    if cfg.sequence:
        seq = Sequence(cfg.sequence, broot)
        tr = splits_mod.resample(splits_mod.track(seq), cfg.stride_m)
        mdf = splits_mod.load_map(cfg.map_split, sdir)
        m = splits_mod.Track('map', mdf.lidar_stamp.values, mdf.camera_stamp.values,
                             mdf[['x', 'y', 'z']].values, mdf.yaw.values, np.zeros(len(mdf)), mdf.s.values)
        labels, near = splits_mod.label_queries(tr, m)
        q = pd.DataFrame({'sequence': cfg.sequence, 'lidar_stamp': tr.lidar_stamp, 'camera_stamp': tr.camera_stamp,
                          'x': tr.xyz[:, 0], 'y': tr.xyz[:, 1], 'z': tr.xyz[:, 2], 'yaw': tr.yaw, 's': tr.s,
                          'label': labels, 'near_map_m': near, 'set': 'seq', 'split': 'test'})
    else:
        q = splits_mod.load_queries(cfg.map_split, sdir)
        q = q[q['set'].isin(cfg.sets)]
        if cfg.split != 'all':
            q = q[q['split'] == cfg.split]
        if cfg.limit:
            parts = []
            for _, sub in q.groupby('set', sort=False):
                idx = np.unique(np.linspace(0, len(sub) - 1, min(cfg.limit, len(sub))).round().astype(int))
                parts.append(sub.iloc[idx])
            q = pd.concat(parts)
    q = q.reset_index(drop=True).copy()
    q['uid'] = [frame_uid(s, t) for s, t in zip(q['sequence'], q['lidar_stamp'])]
    return q


def git_commit() -> str:
    try:
        out = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return out + ('+dirty' if dirty else '')
    except OSError:
        return 'unknown'


def package_versions() -> dict[str, str]:
    import importlib.metadata as md
    out = {}
    for p in ('numpy', 'scipy', 'pandas', 'asrl-pyboreas', 'small-gicp', 'torch', 'open-clip-torch',
              'transformers', 'kornia', 'lightglue', 'rerun-sdk', 'opencv-python'):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def hardware() -> dict[str, Any]:
    info = {'cpu': platform.processor() or platform.machine(), 'cores': os.cpu_count(), 'python': sys.version.split()[0]}
    try:
        info['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                     capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return info


# ---------------------------------------------------------------------------------------
class SequenceCache:
    """Sequences opened without the whole-sequence ``.complete`` check: the runner checks
    instead that every frame it uses is on disk (``check_frames``)."""

    def __init__(self, root: Path | None):
        self.root, self.cache = root, {}

    def __call__(self, name: str) -> Sequence:
        if name not in self.cache:
            self.cache[name] = Sequence(name, self.root, require_complete=False)
        return self.cache[name]


def missing_map_frames(cfg: RunConfig, seqs: SequenceCache) -> int:
    mdf = splits_mod.load_map(cfg.map_split, cfg.roots()[2])
    return sum(not seqs(s).has_frame(int(t), cfg.images) for s, t in zip(mdf['sequence'], mdf['lidar_stamp']))


def check_frames(cfg: RunConfig, queries: pd.DataFrame, seqs: SequenceCache, log=print) -> dict:
    """Every map keyframe and query frame must have its scan and image on disk."""
    missing = {'map': missing_map_frames(cfg, seqs),
               'queries': sum(not seqs(s).has_frame(int(t), cfg.images)
                              for s, t in zip(queries['sequence'], queries['lidar_stamp']))}
    info = {'queries': int(len(queries)), 'missing': missing}
    if any(missing.values()):
        msg = f'frames missing on disk: {missing}'
        if not allow_incomplete():
            raise RuntimeError(msg + ' (set BOREAS_ALLOW_INCOMPLETE=1 for a development run)')
        log(msg + '; development run')
    return info


def _clear_incomplete_shared(split_dir: Path) -> None:
    """Remove shared landmark maps once; they are rebuilt from the complete keyframes."""
    flag = split_dir / '_landmark_maps' / '.complete_keyframes'
    if flag.exists():
        return
    for p in (split_dir / '_landmark_maps').glob('*.npz'):
        p.unlink()
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text('shared landmark maps after this flag are built from all keyframes')


def map_workdir(method: PlaceRecognizer, map_split: str, wroot: Path) -> Path:
    key = hashlib.sha1(json.dumps(method.map_key(), sort_keys=True, default=str).encode()).hexdigest()[:12]
    # a method that reads another method's map names it in ``map_registry_name``
    base = getattr(method, 'map_registry_name', None) or getattr(method, 'registry_name', method.name.split('@')[0])
    return wroot / 'maps' / map_split / f'{base}-{key}'


def map_frames(cfg: RunConfig, seqs: SequenceCache, stride: int, with_images: bool):
    _, _, sdir = cfg.roots()
    mdf = splits_mod.load_map(cfg.map_split, sdir)
    for _, row in mdf.iloc[::max(stride, 1)].iterrows():
        seq = seqs(row['sequence'])
        stamp = int(row['lidar_stamp'])
        if not seq.has_frame(stamp, cfg.images):
            continue
        rec = seq.record(stamp, with_image=with_images and cfg.images)
        yield MapFrame(rec.frame, rec.T_map_lidar)


def prepare_map(method: PlaceRecognizer, cfg: RunConfig, seqs: SequenceCache, log) -> dict:
    _, wroot, _ = cfg.roots()
    wd = map_workdir(method, cfg.map_split, wroot)
    marker = wd / '.built'
    if marker.exists() and json.loads(marker.read_text()).get('incomplete_data') and missing_map_frames(cfg, seqs) == 0:
        log(f'[{method.name}] map was built from incomplete data and all keyframes are now on disk; rebuilding')
        marker.unlink()
        _clear_incomplete_shared(wd.parent)   # shared landmark maps were built from the same incomplete frames
    if not marker.exists():
        wd.mkdir(parents=True, exist_ok=True)
        log(f'[{method.name}] building map in {wd}')
        t0 = time.perf_counter()
        method.build_map(map_frames(cfg, seqs, method.map_frame_stride(), method.needs_images_for_map()), wd)
        miss = missing_map_frames(cfg, seqs)
        info = {'build_s': time.perf_counter() - t0, 'config': method.map_key(), 'incomplete_data': miss > 0,
                'missing_keyframes': int(miss),
                'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
        marker.write_text(json.dumps(info, default=str, indent=1))
    info = json.loads(marker.read_text())
    method.load_map(wd)
    size = sum(p.stat().st_size for p in wd.rglob('*') if p.is_file())
    info.update(map_dir=str(wd), map_bytes=size)
    return info


def _pose(T):
    return None if T is None else [float(v) for v in np.asarray(T, float).ravel()]


def save_debug(path: Path, est: Estimate) -> None:
    if not est.debug:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, v in est.debug.items():
        if isinstance(v, str):
            arrays[k] = np.array(v)
        else:
            a = np.asarray(v)
            if a.dtype.kind == 'f' and k not in ('hyp_poses',):
                a = a.astype(np.float16) if np.all(np.abs(a[np.isfinite(a)]) < 6e4) else a.astype(np.float32)
            arrays[k] = a
    np.savez_compressed(path, **arrays)


class Runner:
    def __init__(self, cfg: RunConfig, run_dir: Path, *, log=print):
        self.cfg, self.run_dir, self.log = cfg, run_dir, log
        self.broot, self.wroot, self.sdir = cfg.roots()
        self.seqs = SequenceCache(self.broot)

    def write_manifest(self, queries: pd.DataFrame, methods: dict[str, PlaceRecognizer], maps: dict) -> None:
        listing = {}
        for s in sorted(set(queries['sequence'])):
            p = self.broot / s / '.complete'
            listing[s] = json.loads(p.read_text()) if p.exists() else 'incomplete'
        manifest = {
            'run': dataclasses.asdict(self.cfg), 'git': git_commit(), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
            'methods': {n: m.config() for n, m in methods.items()}, 'maps': maps, 'dataset': listing,
            'incomplete_data': any(self.frames_info['missing'].values()), 'frames': self.frames_info,
            'packages': package_versions(), 'hardware': hardware(),
            'queries': int(len(queries)),
        }
        (self.run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))

    def run(self, resume: bool = True) -> Path:
        cfg = self.cfg
        self.run_dir.mkdir(parents=True, exist_ok=True)
        queries = select_queries(cfg)
        queries.to_csv(self.run_dir / 'queries.csv', index=False)
        self.frames_info = check_frames(cfg, queries, self.seqs, self.log)
        self.log(f'{len(queries)} queries: ' + ', '.join(f'{k} {v}' for k, v in queries['set'].value_counts().items()))
        methods = {name: make_method(p.get('method', name), {k: v for k, v in p.items() if k != 'method'})
                   for name, p in cfg.methods.items()}
        for name, m in methods.items():
            m.name = name
        gt_table = None
        if any(getattr(m, 'uses_ground_truth', False) for m in methods.values()):
            gt_table = {}
            for _, r in queries.iterrows():
                gt_table[r['uid']] = (self.seqs(r['sequence']).gt_T_map_lidar(int(r['lidar_stamp'])), r['label'])
        maps = {}
        for name, m in methods.items():
            if getattr(m, 'uses_ground_truth', False):
                m.set_ground_truth(gt_table)
            maps[name] = prepare_map(m, cfg, self.seqs, self.log)
        refiner = None
        if cfg.refine:
            from .refine import Refiner
            refiner = Refiner.for_split(cfg.map_split, self.wroot, self.sdir, self.seqs, log=self.log)
        self.write_manifest(queries, methods, maps)
        res_dir = self.run_dir / 'results'
        res_dir.mkdir(exist_ok=True)
        done = {n: set() for n in methods}
        files = {}
        for n in methods:
            path = res_dir / f'{n}.jsonl'
            if resume and path.exists():
                for line in path.read_text().splitlines():
                    try:
                        done[n].add(json.loads(line)['uid'])
                    except json.JSONDecodeError:
                        pass
            files[n] = open(path, 'a')
        t_start = time.time()
        for qi, (_, q) in enumerate(queries.iterrows()):
            todo = [n for n in methods if q['uid'] not in done[n]]
            if not todo:
                continue
            seq = self.seqs(q['sequence'])
            stamp = int(q['lidar_stamp'])
            if not seq.has_frame(stamp, cfg.images):
                continue
            t0 = time.perf_counter()
            rec = seq.record(stamp, with_image=cfg.images)
            load_s = time.perf_counter() - t0
            for n in todo:
                row = self.run_one(methods[n], rec, q, load_s, refiner)
                files[n].write(json.dumps(row) + '\n')
                files[n].flush()
            if qi % 25 == 0:
                el = time.time() - t_start
                self.log(f'query {qi + 1}/{len(queries)} ({el / 60:.1f} min)')
        for f in files.values():
            f.close()
        for m in methods.values():
            m.close()
        finalize(self.run_dir)
        return self.run_dir

    def run_one(self, method: PlaceRecognizer, rec, q, load_s: float, refiner) -> dict:
        budget = self.cfg.budget_s
        status, err = 'ok', ''
        t0 = time.perf_counter()
        try:
            est = method.localize(rec.frame, budget)
        except Exception as e:  # recorded per query, never aborts the run
            est = Estimate.none()
            status, err = 'error', ''.join(traceback.format_exception_only(type(e), e)).strip()[-500:]
            self.log(f'[{method.name}] {rec.frame.uid}: {err}')
        total = time.perf_counter() - t0
        if status == 'ok' and est.T_map_lidar is None:
            status = 'none'
        # the budget limits the back-end; front-end time (landmarks, networks) is reported separately
        backend = total - float(est.timing.get('frontend_wall_s', 0.0))
        if status == 'ok' and budget is not None and backend > budget * LATE_FACTOR + LATE_SLACK_S:
            status = 'late'
        te, re = pose_errors(est.T_map_lidar, rec.T_map_lidar)
        row = {
            'method': method.name, 'uid': rec.frame.uid, 'sequence': rec.sequence, 'lidar_stamp': rec.lidar_stamp,
            'camera_stamp': rec.camera_stamp, 'set': q['set'], 'label': q['label'], 'split': q['split'],
            's': float(q['s']), 'gt': _pose(rec.T_map_lidar), 'est': _pose(est.T_map_lidar),
            'score': float(est.score) if est.T_map_lidar is not None else None,
            'te': te if np.isfinite(te) else None, 're': re if np.isfinite(re) else None,
            'total_s': total, 'backend_s': backend, 'load_s': load_s, 'budget_s': budget, 'status': status, 'error': err,
            **{f't_{k}': float(v) for k, v in est.timing.items()},
        }
        if refiner is not None and est.T_map_lidar is not None:
            T_icp, fitness, refine_s = refiner.refine(rec.frame, est.T_map_lidar)
            te2, re2 = pose_errors(T_icp, rec.T_map_lidar)
            row.update(est_icp=_pose(T_icp), te_icp=te2, re_icp=re2, fitness=fitness, refine_s=refine_s)
        if est.debug:
            save_debug(self.run_dir / 'debug' / method.name / f'{rec.frame.uid}.npz', est)
        return row


def load_results(run_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((run_dir / 'results').glob('*.jsonl')):
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows)


def finalize(run_dir: Path) -> None:
    from .report import write_report
    df = load_results(run_dir)
    if df.empty:
        return
    df.to_parquet(run_dir / 'results.parquet', index=False)
    write_report(run_dir, df)


def refine_only(run_dir: Path, cfg: RunConfig, log=print) -> None:
    """Recompute the after-ICP columns of an existing run from its stored estimates."""
    from .refine import Refiner
    broot, wroot, sdir = cfg.roots()
    seqs = SequenceCache(broot)
    refiner = Refiner.for_split(cfg.map_split, wroot, sdir, seqs, log=log)
    for path in sorted((run_dir / 'results').glob('*.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for k, row in enumerate(rows):
            if row.get('est') is None:
                continue
            rec = seqs(row['sequence']).record(int(row['lidar_stamp']), with_image=False)
            T, fit, dt = refiner.refine(rec.frame, np.asarray(row['est']).reshape(4, 4))
            te2, re2 = pose_errors(T, rec.T_map_lidar)
            row.update(est_icp=_pose(T), te_icp=te2, re_icp=re2, fitness=fit, refine_s=dt)
            if k % 500 == 0:
                log(f'{path.name}: row {k + 1}/{len(rows)}')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(path)
        log(f'refined {path.name}: {len(rows)} rows')
    finalize(run_dir)
