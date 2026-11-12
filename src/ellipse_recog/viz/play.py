"""Playback of a run (plan section 10): results from the run log, data from BOREAS_ROOT.

``python -m ellipse_recog.viz.play <run_dir> --method ours [--set B] [--only failures]
[--from <uid>] [--pose before|after] [--debug-dir <dir>] [--save clip.rrd]``

Per query (one timeline step): the image with projected query landmarks
(inliers green, others red, winning tuple yellow); the scan placed by the
estimate (orange) and by ground truth (blue); estimated, ICP-refined and
ground-truth pose axes; correspondence lines to map landmarks; errors, score,
fitness and timing as scalars; status as text. The map landmarks and map
trajectory are logged once as static context. Rerun cannot ask the script for
data while scrubbing, so the player streams in order with a viewer memory
limit; ``--from`` restarts at a given query.

Vote cloud (item X2): when the debug files hold the candidate votes (``vote_t``, ``vote_yaw``,
``vote_w``, ``vote_group``, as written by ``scripts/viz/boreas_votes.py`` or a method with a vote
payload), two more views show them as in the common player ``viz/demo.py``: the votes summed in
(x, y, heading) bins over the whole map (colour = group, size = votes; answer orange, truth blue) and
the votes near the best group in a fixed window. ``--debug-dir`` reads the debug files from another
folder than ``<run_dir>/debug/<method>`` (for example ``data/work/demos/boreas/debug/ours_vote``);
queries without a debug file there are skipped when ``--only-debug`` is given.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..boreas import splits as splits_mod
from ..boreas.sequence import Sequence
from ..eval import metrics as M
from ..landmarks.lidar_corners import voxel_downsample


def _T(row, key):
    v = row.get(key)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return np.asarray(v, dtype=float).reshape(4, 4)


def _axes(rr, path, T, length=2.0):
    if T is None:
        rr.log(path, rr.Clear(recursive=False))
        return
    R, t = T[:3, :3], T[:3, 3]
    rr.log(path, rr.Arrows3D(origins=np.repeat(t[None], 3, 0), vectors=(R * length).T,
                             colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))


def load_run(run_dir: Path) -> pd.DataFrame:
    if (run_dir / 'results.parquet').exists():
        return pd.read_parquet(run_dir / 'results.parquet')
    from ..eval.runner import load_results
    return load_results(run_dir)


def main(argv=None):
    import rerun as rr
    import rerun.blueprint as rrb

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--method', required=True)
    ap.add_argument('--set', dest='sets', nargs='*')
    ap.add_argument('--only', choices=['all', 'failures', 'successes'], default='all')
    ap.add_argument('--level', default='0.5m5d', help='success level used by --only')
    ap.add_argument('--from', dest='start', help='start at this query uid')
    ap.add_argument('--pose', choices=['before', 'after'], default='before')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--save', type=Path, help='write an .rrd file instead of spawning the viewer')
    ap.add_argument('--memory-limit', default='8GB')
    ap.add_argument('--debug-dir', type=Path, help='debug files (default: <run_dir>/debug/<method>)')
    ap.add_argument('--only-debug', action='store_true', help='only queries with a debug file')
    a = ap.parse_args(argv)
    debug_dir = a.debug_dir or a.run_dir / 'debug' / a.method

    df = load_run(a.run_dir)
    df = df[df['method'] == a.method]
    if a.sets:
        df = df[df['set'].isin(a.sets)]
    if a.only != 'all':
        ok = M.correct(df, a.level, icp=a.pose == 'after')
        df = df[~ok] if a.only == 'failures' else df[ok]
    df = df.sort_values(['sequence', 'lidar_stamp']).reset_index(drop=True)
    if a.only_debug:
        df = df[[(debug_dir / f'{u}.npz').exists() for u in df['uid']]].reset_index(drop=True)
    if a.start:
        hit = np.flatnonzero(df['uid'] == a.start)
        df = df.iloc[hit[0]:] if len(hit) else df
    if a.max:
        df = df.iloc[:a.max]
    manifest = json.loads((a.run_dir / 'manifest.json').read_text())
    map_dir = Path(manifest['maps'][a.method]['map_dir'])
    run_cfg = manifest['run']
    sdir = Path(run_cfg['splits_dir']) if run_cfg.get('splits_dir') else splits_mod.SPLITS_DIR
    broot = Path(run_cfg['boreas_root']) if run_cfg.get('boreas_root') else None

    # The camera view keeps the bounds of the image: without them the viewer fits the view to
    # whatever was logged, and landmarks that project outside the image move the picture around.
    scale = 0.5
    bounds = None
    if len(df):
        r0 = df.iloc[0]
        img0 = Sequence(r0['sequence'], broot, require_complete=False).record(int(r0['lidar_stamp'])).frame.image
        bounds = rrb.VisualBounds2D(x_range=[0.0, img0.shape[1] * scale], y_range=[0.0, img0.shape[0] * scale])
    # vote cloud: only when the debug files hold votes
    vrec = None
    vote_files = [debug_dir / f'{u}.npz' for u in df['uid']]
    vote_files = [f for f in vote_files if f.exists() and 'vote_t' in np.load(f).files]
    if vote_files and (map_dir / 'landmarks.npz').exists():
        from . import demo_data as D
        from .demo import Recorder
        vq = [D.load_query(f) for f in vote_files[:50]]
        vmap = D.DemoMap('objects', np.load(map_dir / 'landmarks.npz')['xyz'].astype(float))
        vrec = Recorder(debug_dir, a.method, vmap, vq, follow='off')
    camera = rrb.Spatial2DView(origin='camera', name='camera', visual_bounds=bounds)
    if vrec is None:
        blueprint = rrb.Blueprint(rrb.Horizontal(
            rrb.Spatial3DView(origin='world', name='map'),
            rrb.Vertical(camera, rrb.TimeSeriesView(origin='metrics', name='metrics'),
                         rrb.TextLogView(origin='status', name='status'), row_shares=[3, 2, 1]),
            column_shares=[3, 2]))
    else:
        votes, zoom = vrec.vote_views()
        blueprint = rrb.Blueprint(rrb.Horizontal(
            rrb.Vertical(rrb.Spatial3DView(origin='world', name='map'), camera, row_shares=[3, 2]),
            rrb.Vertical(votes, rrb.Horizontal(zoom, rrb.TimeSeriesView(origin='metrics', name='metrics')),
                         rrb.TextLogView(origin='status', name='status'), row_shares=[3, 2, 1]),
            column_shares=[1, 1]), collapse_panels=True)
    rr.init('ellipse_recog_play', default_blueprint=blueprint)
    if a.save:
        rr.save(a.save, default_blueprint=blueprint)
    else:
        rr.spawn(memory_limit=a.memory_limit, default_blueprint=blueprint)

    mlm = None
    if (map_dir / 'landmarks.npz').exists():
        z = np.load(map_dir / 'landmarks.npz')
        mlm = z['xyz']
        rr.log('world/map/landmarks', rr.Points3D(mlm, radii=0.08, colors=[150, 150, 150]), static=True)
    if vrec is not None:
        vrec.log_static_votes()
    kf = splits_mod.load_map(run_cfg['map_split'], sdir)
    rr.log('world/map/trajectory', rr.LineStrips3D([kf[['x', 'y', 'z']].to_numpy()], colors=[[90, 90, 220]],
                                                   radii=0.15), static=True)
    seqs = {}
    for i, row in df.iterrows():
        row = row.to_dict()
        rr.set_time('query', sequence=int(i))
        seq = seqs.setdefault(row['sequence'], Sequence(row['sequence'], broot, require_complete=False))
        rec = seq.record(int(row['lidar_stamp']))
        T_gt = rec.T_map_lidar
        T_est = _T(row, 'est')
        T_icp = _T(row, 'est_icp')
        T_show = T_icp if a.pose == 'after' and T_icp is not None else T_est
        dbg_path = debug_dir / f"{row['uid']}.npz"
        dbg = dict(np.load(dbg_path, allow_pickle=True)) if dbg_path.exists() else {}
        if vrec is not None:
            if 'vote_t' in dbg:
                vrec._log_votes(D.load_query(dbg_path))
            else:
                for p_ in ('votes/bins', 'votes/groups', 'votes/answer', 'votes/truth', 'zoom/votes', 'zoom/answer',
                           'zoom/truth'):
                    rr.log(p_, rr.Clear(recursive=True))
        # camera
        img = rec.frame.image
        small = cv2.resize(img, None, fx=scale, fy=scale)
        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rr.log('camera/image', rr.EncodedImage(contents=jpg.tobytes(), media_type='image/jpeg'))
        q = dbg.get('q_landmarks', dbg.get('q_x'))
        if 'q_inlier' not in dbg and 'matches' in dbg and q is not None and T_est is not None:
            inl_ = np.zeros(len(q), bool)          # debug format of the demos: inliers from the matches
            inl_[np.asarray(dbg['matches'], int).reshape(-1, 2)[:, 0]] = True
            dbg['q_inlier'] = inl_
        if q is not None and len(q):
            q = q.astype(np.float64)
            pc = q @ rec.frame.T_cam_lidar[:3, :3].T + rec.frame.T_cam_lidar[:3, 3]
            uvw = pc @ rec.frame.K.T
            uv = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6) * scale
            # only landmarks inside the image (in front of the camera and within its field of view)
            vis = ((pc[:, 2] > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < small.shape[1])
                   & (uv[:, 1] >= 0) & (uv[:, 1] < small.shape[0]))
            inl = dbg.get('q_inlier', np.zeros(len(q), bool)).astype(bool)
            col = np.where(inl[:, None], [[40, 220, 40]], [[230, 50, 50]])
            rr.log('camera/image/landmarks', rr.Points2D(uv[vis], colors=col[vis], radii=4))
            tq = dbg.get('tuple_q')
            if tq is not None and len(tq):
                tq = tq.astype(int)
                rr.log('camera/image/tuple', rr.Points2D(uv[tq][vis[tq]], colors=[255, 220, 0], radii=9))
            else:
                rr.log('camera/image/tuple', rr.Clear(recursive=False))
        else:
            rr.log('camera/image/landmarks', rr.Clear(recursive=False))
            rr.log('camera/image/tuple', rr.Clear(recursive=False))
        # 3D
        pts = voxel_downsample(rec.frame.points.astype(np.float64), 0.4)
        rr.log('world/scan_gt', rr.Points3D(pts @ T_gt[:3, :3].T + T_gt[:3, 3], colors=[70, 130, 255], radii=0.05))
        if T_show is not None:
            rr.log('world/scan_est', rr.Points3D(pts @ T_show[:3, :3].T + T_show[:3, 3], colors=[255, 150, 30],
                                                 radii=0.05))
        else:
            rr.log('world/scan_est', rr.Clear(recursive=False))
        _axes(rr, 'world/pose/gt', T_gt)
        _axes(rr, 'world/pose/estimate', T_est)
        _axes(rr, 'world/pose/icp', T_icp, 1.5)
        m = dbg.get('matches')
        if m is not None and len(m) and mlm is not None and T_show is not None and q is not None:
            m = m.astype(int)
            a_ = q[m[:, 0]] @ T_show[:3, :3].T + T_show[:3, 3]
            b_ = mlm[m[:, 1]]
            rr.log('world/matches', rr.LineStrips3D(np.stack([a_, b_], 1), colors=[40, 220, 40], radii=0.03))
        else:
            rr.log('world/matches', rr.Clear(recursive=False))
        # scalars and status
        for k in ('te', 're', 'te_icp', 're_icp', 'score', 'fitness', 'total_s'):
            v = row.get(k)
            if v is not None and np.isfinite(float(v)):
                rr.log(f'metrics/{k}', rr.Scalars(float(v)))
        text = (f"{row['set']} {row['label']} {row['sequence']} {row['lidar_stamp']} | {row['status']} | "
                f"err {row.get('te')} m {row.get('re')} deg | after ICP {row.get('te_icp')} m | "
                f"{str(dbg.get('text', ''))}")
        rr.log('status', rr.TextLog(text, level='INFO' if M.correct(pd.DataFrame([row]), a.level).all() else 'WARN'))
        print(i, text, flush=True)


if __name__ == '__main__':
    main()
