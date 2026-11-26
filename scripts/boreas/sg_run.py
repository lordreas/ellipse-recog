"""Run the SegMatch baseline on a query list; one JSON line per query (resumable), the runner's errors.

Forms: ``--form scan`` (the runner's single-scan frame; the same path as ``SegMatch.localize``) or ``--form submap``
(local cloud of the 40 m before the query, scans at least 4 m apart, oracle odometry; sg_lib.py). The method gets
the voxelised cloud only; the truth is read after ``localize_cloud`` returns (errors, ORACLE numbers).

  env -u PYTHONPATH uv run python scripts/boreas/sg_run.py --map-split freeway --sets FA --form scan \
      --forest <rf.xml> --rf-threshold <t> --gc-mins 3 4 5 6 8 10 12 15 --workers 6 --run-id sg-fw-scan-FA
  guard (Glen Shields set E against the freeway map): --map-split freeway --from-split outbound --sets E --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib  # noqa: E402
from sg_lib import SEG_ROOT, Seqs, classify, errors, load_query_table, oracle, query_cloud  # noqa: E402

from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.methods.segmatch import SegmentMap  # noqa: E402

G: dict = {}


def _init(args):
    G['args'] = args
    G['seqs'] = Seqs()


def _one(q: dict) -> dict:
    a = G['args']
    m = G['method']
    seqs = G['seqs']
    row = {k: q[k] for k in ('uid', 'sequence', 'lidar_stamp', 'set', 'label', 'split') if k in q}
    for k in ('s', 'near_map_m', 'x', 'y'):
        if k in q:
            row[k] = float(q[k])
    try:
        t0 = time.perf_counter()
        V, rec, info = query_cloud(m, seqs, q['sequence'], int(q['lidar_stamp']), a.form, a.length, a.spacing)
        if a.oracle_window:
            # ORACLE diagnosis only: the map is cut to the segments within the window around the true position
            full = G['full_map']
            keep = ((full.centroids[:, :2] - rec.T_map_lidar[:2, 3]) ** 2).sum(1) <= a.oracle_window ** 2
            m.smap = SegmentMap(full.centroids[keep], full.eig[keep], full.npts[keep])
            row['window_segments'] = int(keep.sum())
        t1 = time.perf_counter()
        est = m.localize_cloud(V, {'cloud_s': info['cloud_s']})
        t_loc = time.perf_counter() - t1
        ex = est.extra
        T_gt = rec.T_map_lidar
        te, re = errors(est.T_map_lidar, T_gt)
        row.update(status='ok' if est.T_map_lidar is not None else 'none', gt=[float(v) for v in T_gt.ravel()],
                   est=None if est.T_map_lidar is None else [float(v) for v in est.T_map_lidar.ravel()],
                   score=float(est.score) if est.T_map_lidar is not None else None, te=te, re=re,
                   cls=classify(te, re, est.T_map_lidar is not None),
                   load_s=info['load_s'], scans=info['scans'], span_m=info['span_m'],
                   method_s=info['cloud_s'] + t_loc, wall_s=time.perf_counter() - t0,
                   **{f't_{k}': float(v) for k, v in est.timing.items()},
                   **{k: v for k, v in ex.items() if not k.endswith('_T') and k not in ('seg', 'cand', 'members')})
        for g in a.gc_mins:
            Tg = ex.get(f'gc{g}_T')
            teg, reg = errors(Tg, T_gt)
            row[f'gc{g}_te'], row[f'gc{g}_re'] = teg, reg
            row[f'gc{g}_cls'] = classify(teg, reg, Tg is not None)
        row.update(oracle(ex['seg'], ex['cand'], m.smap, T_gt, m.p.rf_threshold, ex['members']))
        row['n_first'] = int(len(ex['cand']['q']))
    except Exception as e:  # noqa: BLE001  (recorded per query, never aborts the run)
        row.update(status='error', cls='none', error=''.join(traceback.format_exception_only(type(e), e))[-400:])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map-split', required=True)
    ap.add_argument('--from-split', default=None, help='take the queries from this split (default: --map-split)')
    ap.add_argument('--sets', nargs='*')
    ap.add_argument('--split', default=None, help='validation | test')
    ap.add_argument('--uids', default=None)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='evenly spaced subset of this size')
    ap.add_argument('--form', choices=['scan', 'submap'], required=True)
    ap.add_argument('--length', type=float, default=40.0)
    ap.add_argument('--spacing', type=float, default=4.0)
    ap.add_argument('--forest', required=True)
    ap.add_argument('--rf-threshold', type=float, required=True)
    ap.add_argument('--params', default='{}', help='JSON overrides of SegParams (query side)')
    ap.add_argument('--map-params', default='{}', help='JSON overrides of SegParams that select the map')
    ap.add_argument('--gc-mins', type=int, nargs='*', default=[3, 4, 5, 6, 7, 8, 10, 12, 15, 20])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--oracle-window', type=float, default=0.0,
                    help='ORACLE diagnosis: keep only the map segments within this distance (m) of the true position')
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()

    q = load_query_table(a.map_split, a.sets, a.split, a.uids, a.every, a.from_split)
    if a.limit and len(q) > a.limit:
        q = q.iloc[np.unique(np.linspace(0, len(q) - 1, a.limit).round().astype(int))].reset_index(drop=True)
    out = SEG_ROOT / 'runs' / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / 'rows.jsonl'
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get('status') != 'error':
                    done.add(r['uid'])
            except json.JSONDecodeError:
                pass
    todo = [r for r in q.to_dict('records') if r['uid'] not in done]

    # the map is chosen by the map parameters; the query side may differ (e.g. the single-scan input filter)
    map_m = make_method('segmatch', {'params': json.loads(a.map_params)})
    from ellipse_recog.eval.runner import map_workdir  # noqa: E402
    wd = map_workdir(map_m, a.map_split, sg_lib.work_root())
    prm = {**json.loads(a.map_params), **json.loads(a.params), 'rf_threshold': a.rf_threshold}
    m = make_method('segmatch', {'forest': a.forest, 'params': prm, 'gc_mins': a.gc_mins, 'keep_debug': True})
    t0 = time.perf_counter()
    m.load_map(wd)
    load_map_s = time.perf_counter() - t0
    G['method'] = m
    G['full_map'] = m.smap
    manifest = dict(args=vars(a), map_dir=str(wd), map_segments=len(m.smap.centroids), load_map_s=load_map_s,
                    params=m.p.key(), queries=len(q), todo=len(todo), started=time.strftime('%Y-%m-%d %H:%M:%S'),
                    forest_trees=m.forest.ntrees if m.forest else 0,
                    git=os.popen(f'git -C {sg_lib.REPO} rev-parse HEAD').read().strip())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    (out / 'queries.csv').write_text(q.to_csv(index=False))
    print(f'{a.run_id}: {len(q)} queries, {len(todo)} to do, map {wd.name} ({len(m.smap.centroids)} segments)',
          flush=True)
    ctx = get_context('fork')
    t0 = time.time()
    with open(rows_path, 'a') as f, ctx.Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for k, row in enumerate(pool.imap_unordered(_one, todo, chunksize=1)):
            f.write(json.dumps(row) + '\n')
            f.flush()
            if k % 50 == 0:
                el = time.time() - t0
                print(f'{k + 1}/{len(todo)} {el / 60:.1f} min  last: {row.get("cls")} segs {row.get("segments")} '
                      f'gc {row.get("gc_size")} t {row.get("method_s", 0):.2f}s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
