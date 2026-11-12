"""D3: the shared engine on the tree observations of TreeLoc++, with the TreeLoc++ query sets and metrics.

Map: the trees of every frame of the map session, moved to the world by the trajectory (ground truth;
map building only), merged (``[map] merge_radius``, ``min_obs``); one map view per frame (tuples are
formed inside a view). Query: the trees of one frame in its levelled frame (no ground truth). The engine
answers a pose (query levelled frame -> world) or "not in map".

Modes:
- ``inter``: queries = frames of the query session inside the Wild-Places test polygons; in map = a map
  frame within 5 m (XY), as TreeLoc++ ``GroundTruth``; queries without one are "not in map".
- ``intra``: one session; query i sees a map of the frames with index < c, c <= i - 50 (maps rebuilt every
  ``--chunk`` frames); in map = a frame of that map within 5 m.

Metrics per query (``treeloc_data.relative_error``): txy, txyz, yaw, rotation norm of ZYX Euler angle
differences (TreeLoc++ R@50: 0.5 m and 5 deg), also against the true pose shifted by the constant
offset between the two sessions (``--offset``, measured from the trees by ``session_offset``).

Usage:
  env -u PYTHONPATH uv run python scripts/forest/d3_treeloc.py --mode inter --query V04 --map V03 --part tune --name inter_q04_m03
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treeloc_data import FOREST, REPO, Session, in_test_polygons, load_session, relative_error  # noqa: E402
from vote_engine import VoteEngine  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402
from ellipse_recog.core.types import EngineConfig, LandmarkSet  # noqa: E402


def merge_trees(obs: np.ndarray, frame_of: np.ndarray, radius: float, min_obs: int):
    """Greedy merge in XY (as ``landmarks/map.merge``, without saliency): returns positions (M, 3), the
    owner of every observation (-1 = dropped) and the number of frames per tree."""
    tree = cKDTree(obs[:, :2])
    owner = np.full(len(obs), -1)
    k = 0
    for i in range(len(obs)):
        if owner[i] >= 0:
            continue
        nb = np.asarray(tree.query_ball_point(obs[i, :2], radius), int)
        nb = nb[owner[nb] < 0]
        owner[nb] = k
        k += 1
    key = np.unique(np.c_[owner, frame_of], axis=0)          # distinct frames per tree
    nfr = np.bincount(key[:, 0], minlength=k)
    keep = nfr >= min_obs
    remap = np.full(k, -1)
    remap[keep] = np.arange(keep.sum())
    owner = remap[owner]
    M = int(keep.sum())
    cnt = np.bincount(owner[owner >= 0], minlength=M)
    x = np.zeros((M, 3))
    np.add.at(x, owner[owner >= 0], obs[owner >= 0])
    x /= np.maximum(cnt, 1)[:, None]
    return x, owner, nfr[keep]


def build_map(S: Session, frames: np.ndarray, radius: float, min_obs: int) -> LandmarkSet:
    obs, fr = [], []
    for k in frames:
        w = S.world(k)
        obs.append(w)
        fr.append(np.full(len(w), k))
    obs, fr = np.concatenate(obs), np.concatenate(fr)
    x, owner, nfr = merge_trees(obs, fr, radius, min_obs)
    views = []
    order = np.argsort(fr, kind='stable')
    fr_s, ow_s = fr[order], owner[order]
    cuts = np.flatnonzero(np.diff(fr_s)) + 1
    for ids in np.split(ow_s, cuts):
        ids = np.unique(ids[ids >= 0])
        if len(ids) >= 4:
            views.append(ids)
    return LandmarkSet(x=x, views=views, kind=np.zeros(len(x), int), meta=dict(n_frames=nfr, frames=frames))


def session_offset(Q: Session, M: Session, step: int = 5) -> np.ndarray:
    """Median vector from a query-session tree (world, ground truth) to the nearest map-session tree
    within 1.5 m: a constant offset between the ground truths of the two sessions (diagnosis only)."""
    W = np.concatenate([M.world(k) for k in range(len(M.index))])
    tr = cKDTree(W)
    v = []
    for k in range(0, len(Q.index), step):
        w = Q.world(k)
        d, j = tr.query(w, distance_upper_bound=1.5)
        ok = np.isfinite(d)
        v.append(W[j[ok]] - w[ok])
    return np.median(np.concatenate(v), axis=0)


def make_engine(lm: LandmarkSet, ecfg: EngineConfig, kind: str):
    """``core``: the shared engine (core/engine.py); ``standin``: VoteFirst behind the same contract."""
    if kind == 'core':
        from ellipse_recog.core.engine import Engine, limit_gpu_memory
        limit_gpu_memory(2.0)
        eng = Engine(lm, ecfg)
        eng.n_tuples = len(eng.map_tuples)
        return eng
    return VoteEngine(lm, ecfg, gpu_memory_gb=2.0)


def second_count(res, ecfg: EngineConfig) -> float:
    """Largest count of a group whose pose differs from the best group (2 vote cells or 2 angle steps)."""
    g = res.groups
    if not g or not len(g.get('count', [])):
        return 0.0
    cnt = np.asarray(g['count'], float)
    b = int(np.lexsort((-np.asarray(g['votes'], float), -cnt))[0])
    R, t = np.asarray(g['R']), np.asarray(g['t'])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    dyaw = np.abs((yaw - yaw[b] + np.pi) % (2 * np.pi) - np.pi)
    other = (np.linalg.norm(t[:, :2] - t[b, :2], axis=1) > 2 * ecfg.vote_cell) | (dyaw > np.radians(2 * ecfg.vote_angle_deg))
    return float(cnt[other].max()) if other.any() else 0.0


def unscale(res, zs: np.ndarray) -> None:
    """Pose and votes back from z-scaled coordinates: p = S^-1 (R' S q + t'); the rotation is the nearest
    rotation to S^-1 R' S (its roll and pitch are near 0 when z is scaled down)."""
    Si = np.diag(1.0 / zs)
    S = np.diag(zs)
    def back(R, t):
        U, _, Vt = np.linalg.svd(Si @ R @ S)
        Rn = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        return Rn, Si @ t
    if res.R is not None:
        res.R, res.t = back(res.R, res.t)
    if res.groups and 'R' in res.groups:
        out = [back(R, t) for R, t in zip(res.groups['R'], res.groups['t'])]
        res.groups['R'] = np.array([o[0] for o in out])
        res.groups['t'] = np.array([o[1] for o in out])
    if res.votes and 't' in res.votes:
        res.votes['t'] = np.asarray(res.votes['t']) / zs


def engine_config(c: dict) -> EngineConfig:
    c = dict(c)
    c['pool_radii'] = tuple(c['pool_radii'])
    return EngineConfig(**c)


def vote_groups(res, cell, step_deg):
    """Group label of every candidate pose for the vote cloud: the group whose pose is within one cell
    (XY) and one angle step (yaw); -1 = none (visualisation only)."""
    t = res.votes.get('t')
    if t is None or not len(t) or not res.groups:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int), np.zeros(0)
    Rv = np.asarray(res.votes['R'])
    yaw_all = np.arctan2(Rv[:, 1, 0], Rv[:, 0, 0])
    if 'group' in res.votes:                     # the shared engine labels the votes itself
        lab = np.asarray(res.votes['group'])
        w = np.asarray(res.votes.get('weight', np.ones(len(t))))
        if len(t) > 20000:
            rng = np.random.default_rng(0)
            free = np.flatnonzero(lab < 0)
            keep = np.r_[np.flatnonzero(lab >= 0), rng.choice(free, min(len(free), 20000), replace=False)]
            t, w, lab, yaw_all = np.asarray(t)[keep], w[keep], lab[keep], yaw_all[keep]
        return np.asarray(t), w, lab, yaw_all
    R = res.votes['R']
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    gt, gR = res.groups['t'], res.groups['R']
    gyaw = np.arctan2(gR[:, 1, 0], gR[:, 0, 0])
    lab = np.full(len(t), -1)
    for g in np.argsort(-res.groups['count']):
        dyaw = np.abs((yaw - gyaw[g] + np.pi) % (2 * np.pi) - np.pi)
        near = (np.linalg.norm(t[:, :2] - gt[g, :2], axis=1) <= cell) & (dyaw <= np.radians(step_deg)) & (lab < 0)
        lab[near] = g
    if len(t) > 20000:          # keep the file small: all grouped votes, a sample of the rest
        rng = np.random.default_rng(0)
        free = np.flatnonzero(lab < 0)
        keep = np.r_[np.flatnonzero(lab >= 0), rng.choice(free, min(len(free), 20000), replace=False)]
        t, lab, yaw = t[keep], lab[keep], yaw[keep]
    return t, np.ones(len(t)), lab, yaw


def evaluate(S_q: Session, qi: int, res, offset, ecfg: dict):
    P_true = S_q.pose_lev(qi)
    row = dict(answered=bool(res.accepted), te=np.nan, te_raw=np.nan, re=np.nan, txy=np.nan, txyz=np.nan, yaw_deg=np.nan,
               rot_norm_deg=np.nan, txy_off=np.nan, txyz_off=np.nan)
    if res.accepted:
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = res.R, res.t
        e = relative_error(P, P_true)
        Pc = P_true.copy()
        Pc[:3, 3] += offset
        eo = relative_error(P, Pc)
        row.update(te=eo['txyz'], te_raw=e['txyz'], re=e['angle_deg'], txy=e['txy'], txyz=e['txyz'], yaw_deg=e['yaw_deg'],
                   rot_norm_deg=e['rot_norm_deg'], txy_off=eo['txy'], txyz_off=eo['txyz'])
    return row


def run(args):
    cfg = tomllib.loads(Path(args.config).read_text())
    ecfg = engine_config(cfg['engine'])
    if not args.debug:
        ecfg.extra['keep_votes'] = False         # the vote cloud is needed only for debug files
    out = FOREST / 'results'
    out.mkdir(parents=True, exist_ok=True)
    Sq = load_session(args.variant, args.query)
    Sm = Sq if args.mode == 'intra' else load_session(args.variant, args.map)
    offset = np.zeros(3) if args.mode == 'intra' else (np.array(args.offset) if args.offset else session_offset(Sq, Sm))
    gt_r = cfg['eval']['gt_radius']
    rows, debug_pick = [], []
    t_all = time.perf_counter()
    if args.mode == 'inter':
        qsel = np.flatnonzero(in_test_polygons(Sq.xy))
        plan = [(np.arange(len(Sm.index)), qsel)]
    else:
        n = len(Sq.index)
        plan = []
        for c in range(args.chunk, n, args.chunk):
            qs = np.arange(c + 50, min(c + 50 + args.chunk, n))
            if len(qs):
                plan.append((np.arange(c), qs))
    if args.limit:
        plan = [(m, q[::max(1, len(q) // args.limit)][:args.limit]) for m, q in plan]
    map_info = []
    for mframes, qsel in plan:
        lm = build_map(Sm, mframes, cfg['map']['merge_radius'], cfg['map']['min_obs'])
        zs = np.array([1.0, 1.0, args.zscale])      # front-end option: tree z scaled in map and query alike
        eng = make_engine(LandmarkSet(x=lm.x * zs, views=lm.views, kind=lm.kind), ecfg, args.engine)
        map_info.append(dict(frames=len(mframes), trees=len(lm), views=len(lm.views), tuples=eng.n_tuples,
                             build_s=eng.build_s))
        mtree = cKDTree(Sm.xy[mframes])
        ltree = cKDTree(lm.x)
        for qi in qsel:
            x = Sq.trees[qi]
            q = LandmarkSet(x=x)
            in_map = bool(len(mtree.query_ball_point(Sq.xy[qi], gt_r)))
            t0 = time.perf_counter()
            qs = LandmarkSet(x=x * zs)
            res = eng.localize(qs, keep_candidates=args.debug > 0) if args.engine == 'standin' else eng.localize(qs)
            if args.zscale != 1.0:
                unscale(res, zs)
            ms = 1e3 * (time.perf_counter() - t0)
            r = dict(query=int(Sq.index[qi]), part=args.part, in_map=in_map, n=len(x), count=res.count,
                     second=second_count(res, ecfg), score=res.score, time_ms=ms,
                     candidates=res.stats.get('candidates', 0), map_trees=len(lm))
            r.update(evaluate(Sq, qi, res, offset, ecfg))
            # found-again share at the true pose (diagnosis with ground truth)
            P_true = Sq.pose_lev(qi)
            fa = found_again(q, lm, P_true[:3, :3], P_true[:3, 3] + offset, radius=ecfg.count_radius, tree=ltree)
            r['found_again'] = fa['share']
            rows.append(r)
            if args.debug:
                debug_pick.append((qi, res, lm, r))
                if len(debug_pick) > 400:
                    debug_pick = debug_pick[-400:]
        del eng
    df = pd.DataFrame(rows)
    fte, fre = cfg['eval']['found_te'], cfg['eval']['found_re']
    # found: pose error inside the limits against the offset-corrected truth, whatever the in-map label says
    # (a query more than 5 m from every map frame can still see the map's trees)
    df['found'] = df.answered & (df.txyz_off <= fte) & (df.re <= fre)
    df['wrong'] = df.answered & ~df.found
    df['ok2d'] = df.answered & (df.txy <= 0.5) & (df.yaw_deg <= 5)
    df['ok3d'] = df.answered & (df.txyz <= 0.5) & (df.rot_norm_deg <= 5)
    df['ok2d_off'] = df.answered & (df.txy_off <= 0.5) & (df.yaw_deg <= 5)
    df['ok3d_off'] = df.answered & (df.txyz_off <= 0.5) & (df.rot_norm_deg <= 5)
    df.to_csv(out / f'{args.name}.csv', index=False)
    summ = summarize(df)
    summ.update(name=args.name, engine=args.engine, zscale=args.zscale, mode=args.mode, query=args.query, map=args.map, variant=args.variant,
                offset=[float(v) for v in offset], maps=map_info[:3], n_maps=len(map_info),
                wall_s=time.perf_counter() - t_all, config=cfg)
    (out / f'{args.name}.summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != 'config'}, indent=1, default=float))
    if args.debug:
        write_debug(args, Sq, df, debug_pick, offset, ecfg)
    if args.chance:
        lm = build_map(Sm, plan[0][0], cfg['map']['merge_radius'], cfg['map']['min_obs'])
        ch = [chance_level(LandmarkSet(x=Sq.trees[qi]), lm, radius=ecfg.count_radius, samples=100, seed=int(qi))
              for qi in plan[0][1][::max(1, len(plan[0][1]) // 60)]]
        c = dict(chance_mean=float(np.mean([v['mean'] for v in ch])), chance_max=float(np.mean([v['max'] for v in ch])),
                 found_again_in_map=float(df.found_again[df.in_map].mean()))
        print('chance', c)
        summ['chance'] = c
        (out / f'{args.name}.summary.json').write_text(json.dumps(summ, indent=1, default=float))


def summarize(df: pd.DataFrame) -> dict:
    im = df[df.in_map]
    nim = df[~df.in_map]
    return dict(n=len(df), in_map=len(im), not_in_map=len(nim), answered=int(df.answered.sum()),
                found=int(im.found.sum()), wrong=int(df.wrong.sum()), wrong_in_map=int(im.wrong.sum()),
                answered_not_in_map=int(nim.answered.sum()), found_not_in_map=int(nim.found.sum()),
                found_rate=float(im.found.mean()) if len(im) else 0.0,
                r50_2d=float(im.ok2d.mean()) if len(im) else 0.0, r50_3d=float(im.ok3d.mean()) if len(im) else 0.0,
                r50_2d_off=float(im.ok2d_off.mean()) if len(im) else 0.0,
                r50_3d_off=float(im.ok3d_off.mean()) if len(im) else 0.0,
                place_5m=float((im.answered & (im.txy <= 5)).mean()) if len(im) else 0.0,
                found_again_in_map=float(im.found_again.mean()) if len(im) else 0.0,
                time_ms_median=float(df.time_ms.median()),
                ate_3d_found=float(im.txyz[im.found].mean()) if im.found.any() else float('nan'),
                ate_3d_off_found=float(im.txyz_off[im.found].mean()) if im.found.any() else float('nan'),
                are_found=float(im.re[im.found].mean()) if im.found.any() else float('nan'))


def write_debug(args, Sq, df, picks, offset, ecfg):
    d = FOREST / 'debug' / args.name
    d.mkdir(parents=True, exist_ok=True)
    by_q = {int(Sq.index[qi]): (qi, res, lm) for qi, res, lm, _ in picks}
    sel = []
    cats = [df[df.found], df[df.wrong], df[df.in_map & ~df.answered], df[~df.in_map]]
    for c in cats:
        c = c[c['query'].isin(by_q)]
        sel += list(c['query'].iloc[np.linspace(0, len(c) - 1, min(len(c), args.debug // len(cats) + 4)).astype(int)]) if len(c) else []
    for qid in sorted(set(sel))[:50]:
        qi, res, lm = by_q[qid]
        P_true = Sq.pose_lev(qi)
        vt, vw, vg, vy = vote_groups(res, ecfg.vote_cell, ecfg.vote_angle_deg)
        if res.groups and len(res.groups.get('count', [])):
            cnt = np.asarray(res.groups['count'], float)
            best_group = int(np.lexsort((-np.asarray(res.groups['votes'], float), -cnt))[0])
        else:
            best_group = -1
        r = df[df['query'] == qid].iloc[0]
        np.savez_compressed(
            d / f'{qid}.npz', q_x=Sq.trees[qi], est_R=res.R if res.R is not None else np.full((3, 3), np.nan),
            est_t=res.t if res.t is not None else np.full(3, np.nan), est_s=1.0, accepted=res.accepted,
            true_R=P_true[:3, :3], true_t=P_true[:3, 3] + offset, true_s=1.0,
            matches=res.matches if res.matches is not None else np.zeros((0, 2), int),
            vote_t=vt, vote_w=vw, vote_group=vg, vote_yaw=vy, vote_cell=ecfg.vote_cell,
            group_count=np.asarray(res.groups.get('count', np.zeros(0))) if res.groups else np.zeros(0),
            accept_line=ecfg.accept_count + ecfg.accept_slope * res.n,
            vote_angle_deg=ecfg.vote_angle_deg, best_group=best_group, count=res.count, n=res.n, image='',
            landmark_uv=np.full((res.n, 2), np.nan),
            text=f"{args.name} query {qid}: in_map={r.in_map} answered={r.answered} found={r.found} "
                 f"te={r.te:.2f} m (raw GT {r.te_raw:.2f} m) re={r.re:.2f} deg count={r['count']} second={r.second:.0f} "
                 f"n={r.n} (true pose includes the session offset {np.round(offset, 2).tolist()})")
    # the map of this run (last map for intra)
    lm = picks[-1][2]
    np.savez_compressed(FOREST / f'map_{args.name}.npz', x=lm.x, kind=lm.kind, n_frames=lm.meta['n_frames'],
                        dataset=f'Wild-Places Venman {args.map if args.mode == "inter" else args.query} (TreeLoc++ tree observations)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['inter', 'intra'], default='inter')
    ap.add_argument('--variant', default='inter', help='exported frames: inter | intra | inter_noaug')
    ap.add_argument('--query', default='V03')
    ap.add_argument('--map', default='V04')
    ap.add_argument('--part', default='report')
    ap.add_argument('--name', required=True)
    ap.add_argument('--config', default=str(REPO / 'configs' / 'forest' / 'd3.toml'))
    ap.add_argument('--offset', type=float, nargs=3, default=None)
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--limit', type=int, default=0, help='at most this many queries per map (quick runs)')
    ap.add_argument('--debug', type=int, default=0, help='number of debug files')
    ap.add_argument('--chance', action='store_true')
    ap.add_argument('--engine', choices=['core', 'standin'], default='core')
    ap.add_argument('--zscale', type=float, default=1.0, help='scale of tree z in map and query (1 = unchanged)')
    run(ap.parse_args())
