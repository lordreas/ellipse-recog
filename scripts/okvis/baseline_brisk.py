"""Item V5, baseline A: feature-only localisation of the SAME query windows with the BRISK descriptors of OKVIS.

Same input as the engine (agent ``vio``): queries, maps, truth, parts and categories come from
``scripts/vio/sets.py`` with the ``[sets]`` values of ``configs/euroc/radius.toml``; the acceptance line and the
summary come from ``scripts/vio/decide.py``. Only the retrieval differs: appearance instead of geometry.

- Map landmark: its BRISK descriptors = those of all its observations in the final graph (``obs_brisk.npz``).
- Query landmark: the descriptors of its observations INSIDE the window [t_end - T, t_end] only.
- Landmark distance = smallest Hamming distance over the two descriptor sets. Each query landmark takes its
  nearest map landmark; ratio test best / second-best (distinct landmark) <= ``ratio``. Nearest neighbours from
  OpenCV brute force, k = 32 per query descriptor; if all 32 belong to one map landmark, the 32nd distance stands
  in for the second-best one (a lower bound, so the test is then stricter).
- 3D-3D RANSAC: 3 pairs, rigid (Kabsch), inlier if |R q + t - m| <= count_radius of the engine (0.1 m),
  ``iters`` hypotheses; refit on the inliers (twice). Count = inliers, n = query landmarks.
- Decision: ``decide.py`` picks the line count >= c0 + c1 n on the tune part (zero wrong answers).
- Time per (query, map): descriptor matching + RANSAC of that variant (map descriptors prepared beforehand).

One run computes the matches once and evaluates all ratios: raw/baseline_brisk_r<ratio>.csv. The ratio with the
most tune found becomes baseline_brisk (results/baseline_brisk.csv + .summary.json).

Usage: env -u PYTHONPATH uv run python scripts/okvis/baseline_brisk.py [--max-queries 3] [--version final]
       env -u PYTHONPATH uv run python scripts/okvis/baseline_brisk.py --debug   (debug files for 20 pairs)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import tomllib
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'vio'))
sys.path.insert(0, str(REPO / 'src'))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402

RATIOS = [0.6, 0.7, 0.8, 0.9, 1.0]
K = 32


def obs_desc(seq: str) -> np.ndarray:
    z = np.load(E.okvis_dir(seq) / 'obs_brisk.npz')
    return z['desc']


class DescMap:
    """Map landmark set of ``Seq.map_set`` with the descriptors of all observations of each landmark."""

    def __init__(self, s: Seq, sets: dict):
        self.seq = s.seq
        self.m = s.map_set(int(sets.get('map_min_obs', 3)), float(sets.get('map_T', sets.get('T', 3.0))),
                           int(sets.get('view_min_obs', 2)), max_sd=float(sets.get('max_sd', 0.3)),
                           thin_radius=float(sets.get('thin', 0.0)), max_range=float(sets.get('max_range', 0.0)))
        rows = self.m.meta['rows']
        new = -np.ones(len(s.ex['lm_id']), int)
        new[rows] = np.arange(len(rows))
        lab = new[s.ex['obs_lm']]
        keep = lab >= 0
        order = np.argsort(lab[keep], kind='stable')
        self.desc = np.ascontiguousarray(obs_desc(s.seq)[keep][order])
        self.lab = lab[keep][order]
        self.x = self.m.x
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def query_desc(s: Seq, q, T: float, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descriptors of the query landmarks from their observations inside the window; label = query index."""
    ex = s.ex
    rows = q.lm_rows
    pos = -np.ones(len(ex['lm_id']) + 1, int)
    ok = rows >= 0
    pos[rows[ok]] = np.flatnonzero(ok)
    sel = (ex['obs_t'] > q.t_end - T * 1e9) & (ex['obs_t'] <= q.t_end)
    lab = pos[np.where(sel, ex['obs_lm'], -1)]
    k = lab >= 0
    return np.ascontiguousarray(D[k]), lab[k]


def match(qd: np.ndarray, ql: np.ndarray, nq: int, dm: DescMap):
    """Per query landmark: nearest map landmark, its distance, second-best distinct distance."""
    best_m = -np.ones(nq, int)
    best_d = np.full(nq, np.inf)
    second = np.full(nq, np.inf)
    if len(qd) == 0:
        return best_m, best_d, second
    kk = min(K, len(dm.desc))
    res = dm.bf.knnMatch(qd, dm.desc, k=kk)
    tr = np.array([[m.trainIdx for m in r] + [-1] * (kk - len(r)) for r in res])
    di = np.array([[m.distance for m in r] + [np.inf] * (kk - len(r)) for r in res])
    kth = di.max(1)                                        # per query descriptor: distance of its last neighbour
    lb = np.full(nq, np.inf)
    np.minimum.at(lb, ql, kth)                             # lower bound for map landmarks not among the candidates
    qq = np.repeat(ql, kk)
    mm = np.where(tr.ravel() >= 0, dm.lab[np.maximum(tr.ravel(), 0)], -1)
    dd = di.ravel()
    v = mm >= 0
    qq, mm, dd = qq[v], mm[v], dd[v]
    o = np.lexsort((dd, mm, qq))                           # min distance per (query landmark, map landmark)
    qq, mm, dd = qq[o], mm[o], dd[o]
    first = np.r_[True, (qq[1:] != qq[:-1]) | (mm[1:] != mm[:-1])]
    qq, mm, dd = qq[first], mm[first], dd[first]
    o = np.lexsort((dd, qq))                               # per query landmark, by distance
    qq, mm, dd = qq[o], mm[o], dd[o]
    head = np.r_[True, qq[1:] != qq[:-1]]
    hi = np.flatnonzero(head)
    best_m[qq[hi]], best_d[qq[hi]] = mm[hi], dd[hi]
    nxt = hi + 1
    has2 = (nxt < len(qq))
    has2[has2] = qq[nxt[has2]] == qq[hi[has2]]
    second[qq[hi[has2]]] = dd[nxt[has2]]
    second = np.minimum(second, lb)
    return best_m, best_d, second


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None):
    """Batched rigid fit: P, Q (B, n, 3) -> R (B, 3, 3), t (B, 3) with Q ~ R P + t."""
    if w is None:
        w = np.ones(P.shape[:2])
    w = w / w.sum(1, keepdims=True)
    pc = np.einsum('bn,bnk->bk', w, P)
    qc = np.einsum('bn,bnk->bk', w, Q)
    H = np.einsum('bn,bni,bnj->bij', w, P - pc[:, None], Q - qc[:, None])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, 1, 2) @ np.swapaxes(U, 1, 2)))
    Dm = np.tile(np.eye(3), (len(P), 1, 1))
    Dm[:, 2, 2] = d
    R = np.swapaxes(Vt, 1, 2) @ Dm @ np.swapaxes(U, 1, 2)
    t = qc - np.einsum('bij,bj->bi', R, pc)
    return R, t


def ransac(P: np.ndarray, Q: np.ndarray, radius: float, iters: int, rng: np.random.Generator, min_side: float = 0.1):
    n = len(P)
    out = dict(R=None, t=None, inl=np.zeros(n, bool), count=0, hyp_t=np.zeros((0, 3)), hyp_c=np.zeros(0, int))
    if n < 3:
        return out
    idx = np.argpartition(rng.random((iters, n)), 2, axis=1)[:, :3]
    A, B = P[idx], Q[idx]
    side = np.linalg.norm(A - A[:, [1, 2, 0]], axis=2).min(1)
    sideb = np.linalg.norm(B - B[:, [1, 2, 0]], axis=2).min(1)
    ok = (side >= min_side) & (np.abs(side - sideb) <= 2 * radius)   # rigid: triangle sides must agree
    if not ok.any():
        return out
    R, t = kabsch(A[ok], B[ok])
    r = np.linalg.norm(np.einsum('bij,nj->bni', R, P) + t[:, None] - Q[None], axis=2)
    c = (r <= radius).sum(1)
    b = int(np.argmax(c))
    inl = r[b] <= radius
    Rb, tb = R[b], t[b]
    for _ in range(2):                                     # refit on the inliers, recount
        if inl.sum() < 3:
            break
        R2, t2 = kabsch(P[inl][None], Q[inl][None])
        inl2 = np.linalg.norm(P @ R2[0].T + t2[0] - Q, axis=1) <= radius
        if inl2.sum() < inl.sum():
            break
        Rb, tb, inl = R2[0], t2[0], inl2
    out.update(R=Rb, t=tb, inl=inl, count=int(inl.sum()), hyp_t=t, hyp_c=c)
    return out


def load_sets(cfg: Path) -> tuple[dict, float]:
    d = tomllib.loads(cfg.read_text())
    return d.get('sets', {}), float(d.get('engine', {}).get('count_radius', 0.1))


def run_pair(S, maps, b, t_end, a, sets, T, min_obs, version, radius, iters, Dq, ratios):
    q = S[b].query(int(t_end), T, min_obs, version, map_seq=S[a], max_sd=float(sets.get('max_sd', 0.3)),
                   thin_radius=float(sets.get('thin', 0.0)), min_track=int(sets.get('min_track', 0)),
                   max_range=float(sets.get('max_range', 0.0)))
    if q is None:
        return None, None
    dm = maps[a]
    t0 = time.perf_counter()
    qd, ql = query_desc(S[b], q, T, Dq)
    bm, bd, sd = match(qd, ql, len(q.set), dm)
    t_match = time.perf_counter() - t0
    out = {}
    for ratio in ratios:
        t1 = time.perf_counter()
        sel = (bm >= 0) & (bd <= ratio * sd) if ratio < 1.0 else (bm >= 0)
        qi = np.flatnonzero(sel)
        rng = np.random.default_rng(zlib.crc32(f'{b}@{int(t_end)}@{a}'.encode()))
        r = ransac(q.set.x[qi], dm.x[bm[qi]], radius, iters, rng)
        ms = (t_match + time.perf_counter() - t1) * 1e3
        row = dict(query=q.name, map=a, qseq=b, t_end=int(t_end), part='tune' if E.room(b) == 'V1' else 'report',
                   in_map=q.true_T is not None, n=len(q.set), n_desc=len(qd), n_matches=len(qi), count=r['count'],
                   score=r['count'], has_pose=r['R'] is not None, time_ms=ms, est_s=1.0, s_true=1.0,
                   te=np.nan, re=np.nan)
        if r['R'] is not None and q.true_T is not None:
            row['te'] = float(np.linalg.norm(r['t'] - q.true_T[:3, 3]))
            row['re'] = E.rot_angle_deg(q.true_T[:3, :3].T @ r['R'])
        out[ratio] = (row, dict(q=q, qi=qi, bm=bm, r=r))
    return out, q


def write_debug(variant: str, S, b, a, q, dm: DescMap, info: dict, accepted: bool = False) -> None:
    """Debug file in the common format (rules file); query frame = body frame S at the window end."""
    r, qi, bm = info['r'], info['qi'], info['bm']
    out = E.WORK / 'debug' / variant / f'{q.name}__{a}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    if q.true_T is not None:
        true_R, true_t, true_s = q.true_T[:3, :3], q.true_T[:3, 3], 1.0
    else:
        true_R, true_t, true_s = np.full((3, 3), np.nan), np.full(3, np.nan), np.nan
    inl = r['inl']
    matches = np.c_[qi[inl], bm[qi[inl]]] if r['R'] is not None else np.zeros((0, 2), int)
    tentative = np.c_[qi, bm[qi]]
    hyp_t, hyp_c = r['hyp_t'], r['hyp_c']
    grp = np.where(np.linalg.norm(hyp_t - r['t'], axis=1) <= 0.25, 0, -1) if r['R'] is not None else -np.ones(len(hyp_t), int)
    cam = E.camera(b, 0)
    uv = E.project(cam, np.eye(4), q.set.x)
    text = (f'{q.name} in map {a}: BRISK descriptor matching (window observations only) + 3D-3D RANSAC; '
            f'n={len(q.set)}, tentative matches={len(qi)}, inliers={r["count"]}')
    np.savez(out, q_x=q.set.x, q_cov=q.set.cov, est_R=r['R'] if r['R'] is not None else np.full((3, 3), np.nan),
             est_t=r['t'] if r['t'] is not None else np.full(3, np.nan), est_s=1.0, accepted=bool(accepted),
             true_R=true_R, true_t=true_t, true_s=true_s, matches=matches, tentative_matches=tentative,
             vote_t=hyp_t, vote_w=hyp_c.astype(float), vote_group=grp, count=r['count'], n=len(q.set), text=text,
             image=E.image_path(b, q.t_end, 0), landmark_uv=uv, T_query_to_body=np.eye(4), map=a, t_end=q.t_end,
             map_x=dm.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=str(REPO / 'configs' / 'euroc' / 'radius.toml'))
    ap.add_argument('--variant', default='baseline_brisk')
    ap.add_argument('--version', default=None)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--max-queries', type=int, default=0)
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--debug', action='store_true', help='write debug files for the pairs chosen by select_debug.py')
    args = ap.parse_args()
    sets, radius = load_sets(Path(args.cfg))
    T, min_obs = float(sets.get('T', 3.0)), int(sets.get('min_obs', 3))
    version = args.version or sets.get('version', 'final')
    stride = float(sets.get('stride', 2.0))
    from diag import available
    seqs = args.seqs or available('okvis')
    S = {s: Seq(s, 'okvis') for s in seqs}
    Dq = {s: obs_desc(s) for s in seqs}
    for s in seqs:
        assert len(Dq[s]) == len(S[s].ex['obs_lm']), s
    maps = {a: DescMap(S[a], sets) for a in seqs}
    for a in seqs:
        print(f'map {a}: {len(maps[a].x)} landmarks, {len(maps[a].desc)} descriptors', flush=True)
    if args.debug:
        res = json.loads((E.WORK / 'results' / f'{args.variant}.summary.json').read_text())
        ratio = res['ratio']
        import select_debug
        sys.argv = ['select_debug.py', args.variant]
        select_debug.main()
        pairs = json.loads((E.WORK / 'debug' / f'{args.variant}_pairs.json').read_text())
        dec = pd.read_csv(E.WORK / 'results' / f'{args.variant}.csv').set_index(['query', 'map'])['answered']
        n = 0
        for a, qs in pairs.items():
            for name in qs:
                b, t_end = name.split('@')
                out, q = run_pair(S, maps, b, int(t_end), a, sets, T, min_obs, version, radius, args.iters, Dq[b],
                                  [ratio])
                if out is None:
                    continue
                write_debug(args.variant, S, b, a, q, maps[a], out[ratio][1], bool(dec.get((name, a), False)))
                n += 1
        print(n, 'debug files in', E.WORK / 'debug' / args.variant)
        return
    rows = {r: [] for r in RATIOS}
    for b in seqs:
        ends = S[b].window_ends(T, stride, version)
        if args.max_queries and len(ends) > args.max_queries:
            ends = ends[np.linspace(0, len(ends) - 1, args.max_queries).astype(int)]
        for t_end in ends:
            for a in seqs:
                if a == b:
                    continue
                out, _ = run_pair(S, maps, b, t_end, a, sets, T, min_obs, version, radius, args.iters, Dq[b], RATIOS)
                if out is None:
                    continue
                for ratio, (row, _) in out.items():
                    rows[ratio].append(row)
        print(b, 'done', len(rows[RATIOS[0]]), flush=True)
    import decide
    best = None
    for ratio in RATIOS:
        df = pd.DataFrame(rows[ratio])
        df['T'], df['min_obs'], df['version'], df['source'] = T, min_obs, version, 'okvis'
        name = f'{args.variant}_r{ratio:.1f}'
        out = E.WORK / 'raw' / f'{name}.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        out.with_suffix('.json').write_text(json.dumps(dict(method='BRISK descriptor matching + 3D-3D RANSAC',
                                                            ratio=ratio, k=K, iters=args.iters, radius=radius,
                                                            sets=sets, version=version, cfg=args.cfg), indent=1))
        sys.argv = ['decide.py', name, '--by-room']
        decide.main()
        s = json.loads((E.WORK / 'results' / f'{name}.summary.json').read_text())
        key = s['tune']['in_map']['found']
        print(f'ratio {ratio}: tune found {key}', flush=True)
        if best is None or key > best[0]:
            best = (key, ratio, name)
    # the chosen ratio (tune part) under the plain variant name
    _, ratio, name = best
    shutil.copy(E.WORK / 'raw' / f'{name}.csv', E.WORK / 'raw' / f'{args.variant}.csv')
    shutil.copy(E.WORK / 'raw' / f'{name}.json', E.WORK / 'raw' / f'{args.variant}.json')
    sys.argv = ['decide.py', args.variant, '--by-room']
    decide.main()
    p = E.WORK / 'results' / f'{args.variant}.summary.json'
    s = json.loads(p.read_text())
    s['ratio'] = ratio
    s['ratio_choice'] = 'most found on the tune part (in_map), zero wrong there by the line'
    p.write_text(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
