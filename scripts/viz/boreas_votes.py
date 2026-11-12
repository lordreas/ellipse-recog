"""Boreas examples with the vote cloud (item X2), written in the debug format of the demos.

The debug files of the existing runs hold no votes. This script runs ``VoteFirst.run(...,
keep_candidates=True)`` of ``methods/ours_vote.py`` (frozen ``ours_vote`` of configs/boreas/vote.toml) on
selected validation queries of a standard run, rebuilds the group of every candidate with the same
vote functions (``gpu/vote_ops.py``; checked: the rebuilt group votes equal the engine's) and writes

- ``<out>/map_objects.npz``: map objects (``x``), map keyframe trajectory (``trajectory``);
- ``<out>/results/ours_vote.csv`` (and ``bevplace.csv``, the feature-only baseline): every query of the
  chosen sets, errors before and after the common ICP (``te``/``re``, ``te_icp``/``re_icp``), found =
  2 m and 5 deg before ICP, ``found_icp`` after ICP;
- ``<out>/debug/ours_vote/<uid>.npz``: the debug format of the agent rules, with ``vote_yaw``,
  ``best_group``, ``group_count``, ``group_votes``, ``vote_cell``, ``accept_line`` (count needed to
  accept), the camera image path and the landmark pixels.

Ground truth is read only to draw it and to score. Needs the GPU (a few hundred MB).

With ``--from-debug`` no engine runs: the debug files of the run itself are used (method ``ours_engine``
of ``core/engine.py`` writes the votes), and only the truth, the camera image and the landmark pixels
are added. The same queries are chosen as without it (same selection rule on the same sets).

  env -u PYTHONPATH uv run python scripts/viz/boreas_votes.py --run vote-val --sets B D --n 20
  env -u PYTHONPATH uv run python scripts/viz/boreas_votes.py --run engine-val --method ours_engine --from-debug
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.boreas import splits as splits_mod
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.boreas.sequence import Sequence
from ellipse_recog.eval import metrics as M
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.methods.ours_vote import decide

REPO = Path(__file__).resolve().parents[2]
LEVEL = '2m5d'


def _vote_first():
    spec = importlib.util.spec_from_file_location('vote_first', REPO / 'scripts/bench/vote_first.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def choose(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Failures first (at most a quarter), the two found queries with the smallest margin (hard cases),
    the rest found queries spread over the sets and sequences."""
    ok = M.correct(df, LEVEL)
    bad = df[~ok]
    good = df[ok].sort_values('score')
    n_bad = min(len(bad), max(1, n // 4))
    pick = [bad.iloc[np.linspace(0, len(bad) - 1, n_bad).astype(int)]] if n_bad else []
    hard = good.iloc[:2]
    rest = good.iloc[2:]
    k = n - n_bad - len(hard)
    parts = [g for _, g in rest.groupby(['set', 'sequence'])]
    each = max(1, k // max(len(parts), 1) + 1)
    spread = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(len(g), each)).astype(int)] for g in parts])
    spread = spread.sample(frac=1.0, random_state=seed).iloc[:k]
    out = pd.concat(pick + [hard, spread]).drop_duplicates('uid')
    return out.sort_values(['set', 'sequence', 'lidar_stamp'])


def groups_of_candidates(eng, res, x):
    """Group of every candidate, rebuilt with the engine's vote functions; and a weight per candidate so
    that the summed weight of a bin equals its distinct-pair vote count (grid without offset)."""
    import torch
    from ellipse_recog.gpu import vote_ops as V
    R, tr, qv, mv = res['cand']
    yaw = V.yaw_of(R)
    key = torch.cat([qv.sort(1).values, mv.sort(1).values], 1)
    _, pair = torch.unique(key, dim=0, return_inverse=True)
    grids = [V.distinct_votes(tr, yaw, pair, eng.cell, eng.yaw_step, s) for s in (0.0, 0.5)]
    gid, votes = V.select_groups(grids, eng.groups, eng.cell, eng.yaw_step)
    inv0 = grids[0][0]
    n = int(pair.max()) + 1
    _, dup_inv, dup_cnt = torch.unique(inv0 * n + pair, return_inverse=True, return_counts=True)
    w = 1.0 / dup_cnt[dup_inv].double()
    return (tr.cpu().numpy(), yaw.cpu().numpy(), w.cpu().numpy(), gid.cpu().numpy(), votes.cpu().numpy())


def project(x, K, T_cam_lidar, shape):
    pc = x @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    uvw = pc @ K.T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6)
    vis = (pc[:, 2] > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    uv[~vis] = np.nan
    return uv


def results_table(df: pd.DataFrame, counts: dict, n_obj: dict) -> pd.DataFrame:
    ok, ok_icp = M.correct(df, LEVEL), M.correct(df, LEVEL, icp=True)
    answered = df['status'] == 'ok'
    return pd.DataFrame(dict(
        query=df['uid'], part='tune', set=df['set'], sequence=df['sequence'], in_map=df['label'].isin(M.IN_MAP),
        answered=answered, found=ok, wrong=answered & ~ok, found_icp=ok_icp, wrong_icp=answered & ~ok_icp,
        te=df['te'], re=df['re'], te_icp=df.get('te_icp'), re_icp=df.get('re_icp'),
        n=[n_obj.get(u, np.nan) for u in df['uid']], count=[counts.get(u, np.nan) for u in df['uid']],
        score=df['score'], time_ms=1000 * df['backend_s']))


def from_debug(a, run_dir: Path, df: pd.DataFrame, sel: pd.DataFrame):
    """The run's own debug files (with votes) plus truth, camera image and landmark pixels."""
    import json
    from PIL import Image
    (a.out / 'debug' / a.method).mkdir(parents=True, exist_ok=True)
    (a.out / 'results').mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads((run_dir / 'manifest.json').read_text())['run']
    broot = Path(run_cfg['boreas_root']) if run_cfg.get('boreas_root') else None
    # the runner keeps only array fields: the scalars of the engine's debug payload come from its config
    from dataclasses import fields
    from ellipse_recog.core.types import EngineConfig
    ecfg = run_cfg['methods'][a.method].get('engine', {})
    ecfg = EngineConfig(**{k: v for k, v in ecfg.items() if k in {f.name for f in fields(EngineConfig)}})
    counts, n_obj = {}, {}
    for u in df['uid']:
        p = run_dir / 'debug' / a.method / f'{u}.npz'
        if p.exists():
            z = np.load(p)
            n_obj[u], counts[u] = len(z['q_x']), int(z['count'])
    results_table(df, counts, n_obj).to_csv(a.out / 'results' / f'{a.method}.csv', index=False)
    seqs = {}
    for r in sel.itertuples():
        p = run_dir / 'debug' / a.method / f'{r.uid}.npz'
        if not p.exists():
            print(f'{r.uid}: no debug file in the run')
            continue
        rec = dict(np.load(p, allow_pickle=True))
        gt = np.asarray(r.gt).reshape(4, 4)
        rec.update(true_R=gt[:3, :3], true_t=gt[:3, 3], true_s=1.0, vote_cell=ecfg.vote_cell,
                   vote_angle_deg=ecfg.vote_angle_deg, best_group=0,      # the engine ranks groups best first
                   accept_line=ecfg.accept_count + ecfg.accept_slope * len(rec['q_x']))
        seq = seqs.setdefault(r.sequence, Sequence(r.sequence, broot, require_complete=False))
        img = seq.image_path(int(r.camera_stamp))
        with Image.open(img) as im:
            shape = (im.size[1], im.size[0])
        x = np.asarray(rec['q_x'], np.float64)
        rec.update(image=str(img), landmark_uv=project(x, seq.K, seq.T_cam_lidar, shape))
        np.savez_compressed(a.out / 'debug' / a.method / f'{r.uid}.npz', **rec)
        print(r.uid, str(rec.get('text', '')), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', default='vote-val')
    ap.add_argument('--method', default='ours_vote')
    ap.add_argument('--baseline-run', default='bevplace-val')
    ap.add_argument('--baseline', default='bevplace')
    ap.add_argument('--sets', nargs='*', default=['B', 'D'])
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', type=Path, default=REPO / 'data/work/demos/boreas')
    ap.add_argument('--gpu-gb', type=float, default=3.0)
    ap.add_argument('--from-debug', action='store_true', help='use the votes in the run\'s debug files (no GPU)')
    ap.add_argument('--uids-from', help='take the queries of an earlier variant in <out>/debug/<name> (same examples)')
    a = ap.parse_args()

    run_dir = work_root() / 'runs' / a.run
    df = pd.read_parquet(run_dir / 'results.parquet')
    df = df[(df['method'] == a.method) & df['set'].isin(a.sets)].reset_index(drop=True)
    sel = choose(df, a.n)
    if a.uids_from:
        uids = {f.stem for f in (a.out / 'debug' / a.uids_from).glob('*.npz')}
        sel = df[df['uid'].isin(uids)].sort_values(['set', 'sequence', 'lidar_stamp'])
    print(f'{len(df)} queries in sets {a.sets}; {len(sel)} chosen, {int((~M.correct(sel, LEVEL)).sum())} failures', flush=True)
    if a.from_debug:
        return from_debug(a, run_dir, df, sel)

    vf = _vote_first()
    m = vf.load_method(REPO / 'configs/boreas/vote.toml', a.method, {'gpu_memory_gb': a.gpu_gb}, {}, {})
    eng = m.engine
    (a.out / 'debug' / a.method).mkdir(parents=True, exist_ok=True)
    (a.out / 'results').mkdir(parents=True, exist_ok=True)
    manifest = __import__('json').loads((run_dir / 'manifest.json').read_text())
    run_cfg = manifest['run']
    kf = splits_mod.load_map(run_cfg['map_split'], Path(run_cfg['splits_dir']) if run_cfg.get('splits_dir') else splits_mod.SPLITS_DIR)
    np.savez_compressed(a.out / 'map_objects.npz', x=m.index.xy, trajectory=kf[['x', 'y', 'z']].to_numpy())
    broot = Path(run_cfg['boreas_root']) if run_cfg.get('boreas_root') else None

    # counts and object numbers of every query (from the run's debug text and the cached objects)
    counts, n_obj = {}, {}
    for u in df['uid']:
        p = run_dir / 'debug' / a.method / f'{u}.npz'
        if p.exists():
            z = np.load(p)
            n_obj[u] = len(z['q_landmarks'])
            t = str(z['text'])
            if 'inliers=' in t:
                counts[u] = int(t.split('inliers=')[1].split()[0])
    results_table(df, counts, n_obj).to_csv(a.out / 'results' / f'{a.method}.csv', index=False)
    bdir = work_root() / 'runs' / a.baseline_run
    if (bdir / 'results.parquet').exists():
        b = pd.read_parquet(bdir / 'results.parquet')
        b = b[(b['method'] == a.baseline) & b['set'].isin(a.sets) & b['uid'].isin(df['uid'])]
        results_table(b.reset_index(drop=True), {}, n_obj).to_csv(a.out / 'results' / f'{a.baseline}.csv', index=False)

    seqs = {}
    for r in sel.itertuples():
        lm = Landmarks.load(m.extract.path(r.uid))
        x = lm.xyz.astype(np.float64)
        pool = m.pool(x, None, m.desc, m.cfg, 'geometry')
        res = eng.run(x, pool, keep_candidates=True)
        best, score = decide(res, m.params['vote'])
        gt = np.asarray(r.gt).reshape(4, 4)
        pv = m.params['vote']
        rec = dict(q_x=x, true_R=gt[:3, :3], true_t=gt[:3, 3], true_s=1.0, n=len(x), vote_cell=eng.cell,
                   accept_line=pv['accept_count'] + pv['accept_slope'] * len(x),
                   vote_angle_deg=math.degrees(eng.yaw_step))
        txt = f"{r.set} {r.sequence} {r.lidar_stamp}: {res.get('candidates', 0)} candidates, {res.get('fits', 0)} fits"
        if res.get('groups'):
            vt, vy, vw, vg, votes = groups_of_candidates(eng, res, x)
            same = np.array_equal(np.asarray(votes, float), np.asarray(res['votes'], float))
            g = best if best is not None else int(np.lexsort((-res['votes'], -res['count']))[0])
            selm = res['match_pose'] == g
            rec.update(vote_t=vt, vote_yaw=vy, vote_w=vw, vote_group=vg, best_group=g, group_count=res['count'],
                       group_votes=res['votes'], group_t=res['t'], group_R=res['R'],
                       matches=np.c_[res['match_q'][selm], res['match_m'][selm]], count=int(res['count'][g]))
            txt += f", {len(res['votes'])} groups, best votes {int(res['votes'][g])} count {int(res['count'][g])}"
            if not same:
                print(f'  {r.uid}: rebuilt group votes differ from the engine: {votes[:8]} vs {res["votes"][:8]}')
        else:
            rec.update(matches=np.zeros((0, 2), int), count=0)
        rec['accepted'] = best is not None
        if best is not None:
            rec.update(est_R=res['R'][best], est_t=res['t'][best], est_s=1.0)
            est = np.asarray(r.est).reshape(4, 4) if r.est is not None else None
            if est is not None:
                d = np.linalg.norm(est[:3, 3] - res['t'][best])
                if d > 1e-3:
                    print(f'  {r.uid}: estimate differs from the run by {d:.4f} m')
            txt += f', accepted (margin {score:.1f})'
        else:
            txt += f', not accepted (margin {score:.1f})'
        seq = seqs.setdefault(r.sequence, Sequence(r.sequence, broot, require_complete=False))
        img = seq.image_path(int(r.camera_stamp))
        from PIL import Image
        with Image.open(img) as im:
            shape = (im.size[1], im.size[0])
        rec.update(image=str(img), landmark_uv=project(x, seq.K, seq.T_cam_lidar, shape), text=txt)
        np.savez_compressed(a.out / 'debug' / a.method / f'{r.uid}.npz', **rec)
        print(r.uid, txt, flush=True)


if __name__ == '__main__':
    main()
