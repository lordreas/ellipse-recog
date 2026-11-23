"""Decision study of the piece method (brief "pieces", step 6; TUNE part only, choices on tune only).

    env -u PYTHONPATH uv run python scripts/aerial/pc_decide.py --tag h12500_p5_b512 --strip 0 --B 8 32 128 512 \
        [--nim-tag same --drop-flight]

Per query the groups of all pieces (first B per piece) are pooled; the top group (count, ties: votes) is the
answer if the rule accepts it. Rules (no ground truth; a threshold each, swept):
- present: the rule of the engine (ratio count / best count more than 5 m away >= r, and the bound with the fits of
  all pieces as tests): ``ratio`` = the ratio, gated by the bound (``bound`` column of pc_eval);
- gumbel (option, off by default): the best count of every OTHER piece (groups more than ``excl`` m from the top
  group left out) is a sample of the chance maximum of a piece for this query; a Gumbel law fitted to it (moments)
  gives the chance that the largest of P chance pieces reaches the top count: p = 1 - exp(-P exp(-(k - mu) / beta));
  score = -log10 p;
- margin: top count minus the best other-piece count (the rule without a fitted law).
For every rule: found (top within 10 m and 5 deg of the truth, accepted) and wrong place (accepted, beyond 50 m) at
each threshold; the table gives found at 0, 1 and 2 wrong answers. Ground truth: evaluation only.
With ``--nim-tag`` the not-in-map control (pieces of the flight area left out) sets the threshold instead: every answer
there is wrong.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_eval import ang_diff, flight_pieces, heading  # noqa: E402
from run import load_config  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.decision import decide_nfa  # noqa: E402


def load(tag: str, st: int):
    rdir = f'{OUT}/pieces_runs/{tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    files = sorted(f for f in glob.glob(f'{rdir}/s{st}/[0-9]*.npz') if '.tmp' not in f)
    return meta, np.load(f'{rdir}/s{st}/queries.npz'), [np.load(f) for f in files], \
        [int(os.path.basename(f)[:4]) for f in files]


def per_query(meta, qz, P, pids, B: int, cfg, drop=(), excl: float = 50.0):
    """Per query: top count, votes, position, heading, piece; the best count of every other piece (groups beyond
    ``excl`` of the top left out); the present rule (ratio and bound); truth labels."""
    kB = list(meta['prefixes']).index(B)
    keep = [j for j, p in enumerate(pids) if p not in set(drop)]
    out = []
    for k in range(len(qz['frame'])):
        C, V, T, H, J = [], [], [], [], []
        fits = 0
        for j in keep:
            z = P[j]
            c = z['g_count'][k, :B].astype(np.int64)
            m = c >= 0
            C.append(c[m])
            V.append(z['g_votes'][k, :B][m].astype(np.int64))
            T.append(z['g_t'][k, :B][m])
            H.append(z['g_head'][k, :B][m].astype(np.float64))
            J.append(np.full(m.sum(), j))
            fits += int(z['fits'][k])
        c, v = np.concatenate(C), np.concatenate(V)
        t, h, jj = np.concatenate(T).reshape(-1, 3), np.concatenate(H), np.concatenate(J)
        r = dict(frame=int(qz['frame'][k]), n=int(qz['n'][k]), top=-1)
        if not len(c):
            out.append(r)
            continue
        top = int(np.lexsort((-v, -c))[0])
        d_top = np.hypot(*(t[:, :2] - t[top, :2]).T)
        others = []
        for j in keep:
            if j == jj[top]:
                continue
            m = (jj == j) & (d_top > excl)
            others.append(int(c[m].max()) if m.any() else 0)
        z = P[jj[top]]
        shc = z['top_shc'][k, kB] if bool(cfg.extra.get('nfa_local', False)) and c[top] > 0 else None
        best, score, det = decide_nfa(c, v, t, r['n'], fits, float(z['top_p'][k, kB]), cfg.extra, 0, shc)
        far = d_top > 5.0
        k2 = int(c[far].max()) if far.any() else 0
        dt = float(np.hypot(*(t[top, :2] - qz['t'][k])))
        da = float(ang_diff(h[top], heading(qz['R'][k])))
        r.update(top=int(c[top]), votes=int(v[top]), others=np.array(others), ratio=c[top] / max(k2, 1),
                 bound=bool(det['bound_ok']), present=best is not None, true=bool(dt <= 10 and da <= 5),
                 wrong=bool(dt > 50), P=len(keep))
        out.append(r)
    return out


def gumbel_score(r) -> float:
    o = np.asarray(r['others'], np.float64)
    if len(o) < 3:
        return -np.inf
    mu_s, sd = o.mean(), o.std(ddof=1)
    beta = max(sd * math.sqrt(6) / math.pi, 0.5)                   # counts are integers: at least half a count
    mu = mu_s - 0.5772156649 * beta
    lam = r['P'] * math.exp(-(r['top'] - mu) / beta)
    p = -math.expm1(-lam) if lam < 50 else 1.0
    return -math.log10(max(p, 1e-300))


def sweep(rows, score, nim_rows=None, nim_score=None):
    """Found at 0, 1, 2 wrong answers (thresholds on tune; with nim: wrong = answers in the not-in-map control)."""
    s = np.array([score(r) if r['top'] >= 0 else -np.inf for r in rows])
    tr = np.array([r.get('true', False) for r in rows])
    wr = np.array([r.get('wrong', False) for r in rows])
    if nim_rows is not None:
        sn = np.array([nim_score(r) if r['top'] >= 0 else -np.inf for r in nim_rows])
    out = {}
    for w in (0, 1, 2):
        best = 0
        for thr in np.unique(np.r_[s[np.isfinite(s)], np.inf]):
            acc = s >= thr
            nw = int((acc & wr).sum()) if nim_rows is None else int((sn >= thr).sum())
            if nw <= w:
                best = max(best, int((acc & tr).sum()))
        out[w] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--B', type=int, nargs='+', default=[8, 32, 128, 512])
    ap.add_argument('--excl', type=float, default=50.0)
    ap.add_argument('--nim', action='store_true', help='also the not-in-map control (flight pieces left out)')
    a = ap.parse_args()
    meta, qz, P, pids = load(a.tag, a.strip)
    cfg, _ = load_config(meta['config'])
    drop = flight_pieces(meta) if a.nim else set()
    print(f'{a.tag} strip {a.strip}: {len(P)} pieces, {len(qz["frame"])} queries'
          + (f'; not-in-map control without pieces {sorted(drop)}' if a.nim else ''))
    for B in a.B:
        rows = per_query(meta, qz, P, pids, B, cfg, excl=a.excl)
        nim = per_query(meta, qz, P, pids, B, cfg, drop=drop, excl=a.excl) if a.nim else None
        tt = sum(r.get('true', False) for r in rows)
        pres_f = sum(r.get('present', False) and r['true'] for r in rows)
        pres_w = sum(r.get('present', False) and r['wrong'] for r in rows)
        line = f'B={B:4d}: true top {tt:3d}; present rule found {pres_f} wrong {pres_w}'
        if nim:
            line += f' (not in map answered {sum(r.get("present", False) for r in nim)})'
        rules = dict(ratio_with_bound=lambda r: r['ratio'] if r['bound'] else -np.inf,
                     ratio=lambda r: r['ratio'],
                     gumbel=gumbel_score,
                     margin=lambda r: r['top'] - (max(r['others']) if len(r['others']) else 0))
        for name, f in rules.items():
            sw = sweep(rows, f)
            line += f' | {name} {sw[0]}/{sw[1]}/{sw[2]}'
            if nim:
                sn = sweep(rows, f, nim, f)
                line += f' (nim-set {sn[0]}/{sn[1]})'
        print(line, flush=True)


if __name__ == '__main__':
    main()
