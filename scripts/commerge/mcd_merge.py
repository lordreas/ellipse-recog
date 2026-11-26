"""Task C3, the map-merging part: one rigid alignment of the two sessions.

Robot A holds session `--map` in the world frame W; robot B holds session `--query` in its own frame B, which is W
moved by a fixed rigid transform G (B's poses are G T_W_Q; a robot does not know where its start lies in the other's
map). The truth of the alignment is T_A_B = G^-1. Rows:

1. ours: every accepted answer k gives T_A_B,k = T_A_q,k (P_k)^-1 with P_k = B's pose of that keyframe; one robust
   transform from these (`robust_mean`: consensus on B's keyframe positions, 2 m, then a least-squares fit).
2. the Commerge front part (KISS-Matcher pose, accepted with the thresholds of thresholds_<dataset>.json): the same.
3. the full Commerge matching stage from its release (`commerge` 2.1.0, HiGHS solver, no Gurobi): affinity of the
   R-SOLiD descriptors of both sessions, steps (A), (B), (C), the exchange policy, submaps of the exchanged scans
   (3 m minimum range), KISS-Matcher + GICP on the submaps. Values: the release's recipe (threshold = 99.9th
   percentile of the affinity, min. area from the guide), the same for both pairs.

Errors: of the transform (translation, rotation) and the stand-in for e_rmse: the RMSE of B's keyframe positions after
the merge against their truth (B's poses are true, so this measures the alignment only; the paper's e_rmse also holds
the SLAM drift of both robots). Bytes: see `exchange` in the output JSON.

    env -u PYTHONPATH uv run python scripts/commerge/mcd_merge.py --map ntu_day_01 --query ntu_day_02
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402
from mcd_run import KF, MCDW, dataset, objects  # noqa: E402

G_SEED = 20261126


def secret_move(seed: int = G_SEED) -> np.ndarray:
    """G: robot B's frame relative to W (yaw uniform, 100-300 m away, height +-5 m)."""
    rng = np.random.default_rng(seed)
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler('z', rng.uniform(-np.pi, np.pi)).as_matrix()
    ang = rng.uniform(-np.pi, np.pi)
    G[:3, 3] = [np.cos(ang) * rng.uniform(100, 300), np.sin(ang) * rng.uniform(100, 300), rng.uniform(-5, 5)]
    return G


def rot_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def robust_mean(Ta: np.ndarray, Pb: np.ndarray, gate: float = 2.0) -> tuple[np.ndarray | None, int]:
    """One rigid T_A_B from the accepted answers: answer k says keyframe k (pose Pb_k in B's frame) lies at Ta_k in A's
    frame, so T_k = Ta_k Pb_k^-1. Consensus (every T_k is a hypothesis; the one that puts the most answers' keyframe
    positions within `gate` m of their answers wins), then a least-squares fit of the positions of its inliers (Kabsch,
    3 rounds with the same gate). Comparing the hypotheses on B's keyframe positions, not on the transforms
    themselves, keeps a small rotation error at a long lever arm (B's frame origin is 100-300 m away) from splitting
    the consensus. Returns (T, number of answers in the fit)."""
    n = len(Ta)
    if n == 0:
        return None, 0
    ta, pb = Ta[:, :3, 3], Pb[:, :3, 3]
    best, inl = None, None
    for i in range(n):
        T = Ta[i] @ np.linalg.inv(Pb[i])
        m = np.linalg.norm(pb @ T[:3, :3].T + T[:3, 3] - ta, axis=1) <= gate
        if inl is None or m.sum() > inl.sum():
            best, inl = T, m
    if inl.sum() < 3:
        return best, int(inl.sum())
    T = best
    for _ in range(3):
        a, b = pb[inl], ta[inl]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        T = np.eye(4)
        T[:3, :3] = U @ D @ Vt
        T[:3, 3] = mb - T[:3, :3] @ ma
        new = np.linalg.norm(pb @ T[:3, :3].T + T[:3, 3] - ta, axis=1) <= gate
        if new.sum() < 3 or (new == inl).all():
            break
        inl = new
    return T, int(inl.sum())


def errors(T_A_B: np.ndarray | None, G: np.ndarray, P_B: np.ndarray, T_W: np.ndarray) -> dict:
    if T_A_B is None:
        return dict(trans_m=None, rot_deg=None, rmse_m=None)
    E = G @ T_A_B                                        # identity if exact (T_A_B = G^-1)
    merged = np.einsum('ij,njk->nik', T_A_B, P_B)[:, :3, 3]
    rmse = float(np.sqrt(np.mean(np.sum((merged - T_W[:, :3, 3]) ** 2, axis=1))))
    return dict(trans_m=float(np.linalg.norm(E[:3, 3])), rot_deg=rot_angle(E[:3, :3]), rmse_m=rmse)


def from_answers(T_A_q: dict, P_B: np.ndarray) -> tuple[np.ndarray | None, int, int]:
    ks = sorted(T_A_q)
    if not ks:
        return None, 0, 0
    T, n = robust_mean(np.stack([T_A_q[k] for k in ks]), P_B[ks])
    return T, n, len(ks)


def commerge_full(M: KF, Q: KF, G: np.ndarray, out_dir, threshold_pct: float, min_area: int, consistency: float,
                  voxel: float, repeats: int = 0) -> dict:
    """The release's matching stage on the two sessions (A in W, B in its own frame)."""
    from commerge.merge import alignment_error, choose_regions, register
    from commerge.selection import cosine_affinity, select
    from commerge.submap import voxel_downsample
    sm = np.load(MCDW / M.seq / 'solid.npz')
    sq = np.load(MCDW / Q.seq / 'solid.npz')
    P_A = M.T
    P_B = np.einsum('ij,njk->nik', G, Q.T)
    t0 = time.perf_counter()
    aff = cosine_affinity(sm['rsolid'], sq['rsolid'])
    thr = float(np.percentile(aff, threshold_pct))
    t_aff = time.perf_counter() - t0
    log = []
    sel = select(aff, P_A[:, :3, 3], P_B[:, :3, 3], thr, min_area, consistency, 'ABC', 'highs',
                 log=lambda s: log.append(s))
    t_sel = time.perf_counter() - t0 - t_aff
    chosen = choose_regions(sel, aff, P_A[:, :3, 3], P_B[:, :3, 3], 'score', consistency)
    ka = sorted({a for k in chosen for a in sel.regions[k].keyframes_a})
    kb = sorted({b for k in chosen for b in sel.regions[k].keyframes_b})
    res = dict(threshold=thr, threshold_pct=threshold_pct, min_area=min_area, consistency=consistency,
               regions=len(sel.regions), chosen=chosen, scans_a=len(ka), scans_b=len(kb), log=log,
               t_affinity_s=t_aff, t_select_s=t_sel)
    if not ka or not kb:
        res.update(T_A_B=None)
        return res

    def submap(kf: KF, ks, P):
        clouds = []
        for k in ks:
            p = L.drop_near(kf.scan(k), 3.0)
            clouds.append(p @ P[k][:3, :3].T + P[k][:3, 3])
        return np.concatenate(clouds)
    sub_a, sub_b = submap(M, ka, P_A), submap(Q, kb, P_B)
    # what the robots send: the exchanged scans at the session voxel (`voxel`), x y z intensity float32 (16 bytes
    # per point, as Commerge's PCD files), and all descriptors (448 bytes each)
    pts = sum(len(voxel_downsample(M.scan(k), voxel)) for k in ka) + sum(len(voxel_downsample(Q.scan(k), voxel))
                                                                         for k in kb)
    pts_paper = sum(len(voxel_downsample(M.scan(k), 1.0)) for k in ka) + \
        sum(len(voxel_downsample(Q.scan(k), 1.0)) for k in kb)
    t1 = time.perf_counter()
    reg = register(sub_a, sub_b, voxel=0.5)
    t_reg = time.perf_counter() - t1
    pairs = [p for k in chosen for p in sel.regions[k].pairs]
    true_pairs = sum(np.linalg.norm(M.T[a][:3, 3] - Q.T[b][:3, 3]) <= 5.0 for a, b in pairs)
    res.update(pairs=len(pairs), pairs_within_5m=int(true_pairs), t_register_s=t_reg,
               bytes_scans=int(pts * 16), bytes_scans_1m=int(pts_paper * 16),
               bytes_descriptors=int((len(M) + len(Q)) * L.SOLID_BYTES),
               T_A_B=None if reg is None else reg.T_a_b.tolist(),
               inliers=None if reg is None else reg.inliers)
    if reg is not None:
        et, er, em = alignment_error(reg.T_a_b, P_A, P_B, M.T, Q.T)
        res.update(release_error=dict(trans_m=et, rot_deg=er, merged_mean_m=em))
    # KISS-Matcher + GICP on the same two submaps does not always give the same transform (seen on the Venman tune
    # pair: 1.25 m, then 7.49 m): register `repeats` more times and keep every result
    reps = []
    for _ in range(repeats):
        rr = register(sub_a, sub_b, voxel=0.5)
        reps.append(None if rr is None else errors(rr.T_a_b, G, P_B, Q.T))
    res['repeats'] = reps
    return res


def grid(M: KF, Q: KF, G: np.ndarray, a) -> None:
    """Tune pair: the full matching stage for every threshold percentile and minimum area of the grid (the release's
    recipe gives a percentile near 99.9 and a minimum area of 'a few tens of keyframes in sequence'); the pair with the
    smallest translation error of the merge is written to merge_values.json and used on the report pairs."""
    P_B = np.einsum('ij,njk->nik', G, Q.T)
    rows = []
    for pct in (99.0, 99.5, 99.9):
        for area in (50, 300, 2000, 10000):      # 10,000: the paper's tau_area
            r = commerge_full(M, Q, G, None, pct, area, a.consistency, a.voxel)
            e = errors(None if r.get('T_A_B') is None else np.asarray(r['T_A_B']), G, P_B, Q.T)
            rows.append(dict(pct=pct, min_area=area, regions=r['regions'], scans=r['scans_a'] + r['scans_b'],
                             pairs=r.get('pairs', 0), within5=r.get('pairs_within_5m', 0), **e))
            print(rows[-1], flush=True)
    ok = [r for r in rows if r['trans_m'] is not None]
    best = min(ok, key=lambda r: (r['trans_m'], -r['pct'])) if ok else None
    out = dict(tune_pair=[M.seq, Q.seq], grid=rows, chosen=best)
    (L.WORK / 'tables' / f'cm-mcd-merge-grid-{M.seq}-{Q.seq}.json').write_text(json.dumps(out, indent=1, default=float))
    if best:
        (L.WORK / f'merge_values_{dataset(M.seq)}.json').write_text(json.dumps(dict(pct=best['pct'], min_area=best['min_area'],
                                                                  tune_pair=[M.seq, Q.seq]), indent=1))
    print('chosen', best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='ntu_day_01')
    ap.add_argument('--query', required=True)
    ap.add_argument('--pct', type=float, default=None, help='default: merge_values.json (tune pair), else 99.9')
    ap.add_argument('--min-area', type=int, default=None, help='default: merge_values.json (tune pair), else 2000')
    ap.add_argument('--consistency', type=float, default=3.0)
    ap.add_argument('--voxel', type=float, default=0.4, help='voxel of the stored session scans (SOLiD default 0.4 m)')
    ap.add_argument('--grid', action='store_true', help='tune pair only: the release values of step (A) on a grid')
    ap.add_argument('--no-full', action='store_true', help='skip the full matching stage')
    a = ap.parse_args()
    M, Q = KF(a.map), KF(a.query)
    G = secret_move()
    if a.grid:
        grid(M, Q, G, a)
        return
    mv = L.WORK / f'merge_values_{dataset(a.map)}.json'
    vals = json.loads(mv.read_text()) if mv.exists() else {'pct': 99.9, 'min_area': 2000}
    a.pct = vals['pct'] if a.pct is None else a.pct
    a.min_area = vals['min_area'] if a.min_area is None else a.min_area
    P_B = np.einsum('ij,njk->nik', G, Q.T)
    t = pd.read_csv(L.WORK / 'tables' / f'cm-mcd-{a.map}-{a.query}.csv')
    raw_f = {}
    from mcd_run import _jsonl_all
    fr = _jsonl_all(L.WORK / 'raw' / f'mcd-front-{a.map}-{a.query}')
    ou = _jsonl_all(L.WORK / 'raw' / f'mcd-ours-{a.map}-{a.query}')
    for r in t.itertuples():
        if getattr(r, 'acc', 0) == 1:
            raw_f[int(r.k)] = np.reshape(fr[r.uid]['T_kiss'], (4, 4))
    ran = set(t.loc[t.top1.notna(), 'k'].astype(int))              # the keyframes both methods ran on
    raw_o = {int(r['k']): np.reshape(r['T'], (4, 4)) for r in ou.values() if r['T'] is not None and int(r['k']) in ran}
    out = {'map': a.map, 'query': a.query, 'G': G.tolist(), 'keyframes': [len(M), len(Q)]}
    for name, ans in (('ours', raw_o), ('front', raw_f)):
        T, n, tot = from_answers(ans, P_B)
        out[name] = dict(answers=tot, averaged=n, **errors(T, G, P_B, Q.T))
    off, xyz, _ = objects(a.query)
    from mcd_run import ours_map
    lm = np.load(MCDW / 'maps' / ours_map(a.map, a.query) / 'landmarks.npz')
    ranl = sorted(ran)
    q_obj = int(sum(off[k + 1] - off[k] for k in ranl))
    out['exchange'] = dict(
        # B's side counts the keyframes both methods ran on; A's side its whole map
        query_keyframes=len(ranl),
        ours_queries_objects=q_obj, ours_queries_bytes=q_obj * 12,
        ours_map_objects=int(len(lm['xyz'])), ours_map_bytes=int(len(lm['xyz']) * 12 + len(lm['obs_kf']) * 8
                                                                + len(lm['keyframes']) * 48),
        front_descriptors_bytes=int((len(M) + len(ranl)) * L.SOLID_BYTES),
        front_accepted=int(len(raw_f)))
    # the front part also sends both scans of every accepted match (session voxel, 16 bytes per point)
    from commerge.submap import voxel_downsample
    from mcd_run import front_map
    a.front_map = ''
    FM = KF(front_map(a))                                  # the map keyframes the front part registered against
    sb = 0
    for k, T in raw_f.items():
        j = int(t.loc[t.k == k, 'top1'].iloc[0])
        sb += (len(voxel_downsample(Q.scan(k), a.voxel)) + len(voxel_downsample(FM.scan(j), a.voxel))) * 16
    out['exchange']['front_scans_bytes'] = int(sb)
    if a.no_full:                     # query forms that Commerge does not use (accumulated sweeps): no full stage
        cf = {}
    else:
        out['commerge_full'] = commerge_full(M, Q, G, None, a.pct, a.min_area, a.consistency, a.voxel, repeats=9)
        cf = out['commerge_full']
        out['commerge_full']['errors'] = errors(None if cf.get('T_A_B') is None else np.asarray(cf['T_A_B']), G, P_B,
                                                Q.T)
    p = L.WORK / 'tables' / f'cm-mcd-merge-{a.map}-{a.query}.json'
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != 'commerge_full'}, indent=1, default=float))
    print(json.dumps({k: v for k, v in cf.items() if k != 'log'}, indent=1, default=float))


if __name__ == '__main__':
    main()
