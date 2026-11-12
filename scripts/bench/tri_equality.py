"""Stage-by-stage comparison of the triple kernels (``gpu/backend_tri.py``) with the PyTorch engine (``core/engine.py``)
on Boreas queries (validation split): same query triples in the same order, same probes and descriptors, same
candidates in the same order, same residual-gate decisions, same vote groups (as sets of candidates), same
pooled fits, same regroup membership, same group votes and counts, same decision and pose.

Both sides get the same query objects (GPU extractor, ``landmarks/objects_gpu.py``). The reference stages are
the engine's own functions, called in the order of ``Engine._localize``.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/bench/tri_equality.py --limit 3
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.core.engine import Engine, map_key
from ellipse_recog.core.types import LandmarkSet
from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, select_queries
from ellipse_recog.landmarks.base import make_extractor

REPO = Path(__file__).resolve().parents[2]


def reference_stages(eng: Engine, xq_np: np.ndarray) -> dict:
    """The stages of ``Engine._localize`` for the triples (frozen options), with their intermediate tensors."""
    from ellipse_recog.core.fits import lift, segment_fit, tuple_fit
    from ellipse_recog.core.tuples import query_descriptors, query_pool
    from ellipse_recog.core.votes import distinct_count, regroup, vote_groups
    from ellipse_recog.gpu import vote_ops as V
    cfg, opt = eng.cfg, eng.opt
    out = {}
    pool = query_pool(xq_np, cfg)
    out['pool'] = pool
    xq = torch.as_tensor(xq_np, dtype=torch.float64, device='cuda')
    pl = torch.as_tensor(pool, device='cuda')
    h, length, ti, oi = query_descriptors(xq[pl], cfg)
    out.update(h=h, slot=(6 * ti + oi))
    hf = h.float()
    qrows, mrows, n = [], [], 0
    for a in range(0, len(h), int(opt['lookup_chunk'])):
        qr, mr = eng.grid.query(hf[a:a + int(opt['lookup_chunk'])])
        qrows.append(qr + a)
        mrows.append(mr)
        n += len(qr)
        if n >= opt['max_candidates']:
            break
    qrow, mrow = torch.cat(qrows)[:opt['max_candidates']], torch.cat(mrows)[:opt['max_candidates']]
    out.update(cand_slot=(6 * ti + oi)[qrow], cand_row=mrow)
    qv = pl[ti[qrow]].gather(1, eng.ord[oi[qrow]])
    mv = eng.tuples[mrow]
    R, tr, s, rms = tuple_fit(xq[qv], eng.x[mv], False, True)
    keep = rms <= cfg.fit_radius
    out.update(keep=keep, t=tr, heading=torch.atan2(R[:, 1, 0], R[:, 0, 0]), rms=rms)
    R, tr, s, qv, mv = R[keep], tr[keep], s[keep], qv[keep], mv[keep]
    pair = ti[qrow][keep] * len(eng.tuples) + mrow[keep]
    gid, votes = vote_groups(R, tr, s, pair, None, cfg)

    def pkeys(gid):
        sel = gid >= 0
        k = (gid[sel][:, None] << 56) | (qv[sel] << 36) | mv[sel]
        return torch.sort(k.reshape(-1)).values

    out.update(gid_vote=gid, votes_vote=votes, pkey_vote=pkeys(gid))
    G = len(votes)
    N = len(xq)

    def pooled_fit(gid):
        sel = gid >= 0
        g, q, m, _ = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, eng.n_map)
        w = torch.ones(len(g), dtype=torch.float64, device='cuda')
        src, dst = xq[q], eng.x[m]
        Rg, tg, sg, npair = segment_fit(src, dst, w, g, G, False, False)
        for radius in cfg.pool_radii:
            A, b = lift(Rg, tg, sg)
            ok = V.residuals(A, b, g, src, dst) <= radius
            Rg, tg, sg, npair = segment_fit(src[ok], dst[ok], w[ok], g[ok], G, False, False)
        return Rg, tg, sg, npair, (g, q, m)

    Rg, tg, sg, npair, pooled = pooled_fit(gid)
    out.update(R_pool1=Rg, t_pool1=tg, npair1=npair, pooled1=pooled)
    gid = regroup(Rg, tg, npair >= 3, qv, mv, xq, eng.x3, float(opt['regroup']))
    votes = distinct_count(gid, pair, G)
    out.update(gid_regroup=gid, votes=votes, pkey_regroup=pkeys(gid))
    Rg, tg, sg, npair, pooled = pooled_fit(gid)
    out.update(R_pool=Rg, t_pool=tg, npair=npair, pooled=pooled)
    return out


def compare(be, eng, x: np.ndarray, log) -> dict:
    """All stage checks for one query; returns the numbers of differences per stage."""
    ref = reference_stages(eng, x)
    got = be.run(x, keep=True)
    T = got['_t']
    d = {}
    nt = min(int(T['ntup'].item()), be.cap)
    gp = T['pool'][:nt].cpu().numpy()
    d['pool'] = int(not (gp.shape == ref['pool'].shape and np.array_equal(gp, ref['pool'])))
    slot = torch.nonzero(T['good']).squeeze(1)
    d['probes'] = int(not torch.equal(slot, ref['slot']))
    hd = (T['h'][slot] - ref['h']).abs().max().item() if d['probes'] == 0 and len(slot) else float('nan')
    d['descriptor_max_abs'] = hd
    cs, cr = be.rows_of(T['keys'])
    d['candidates'] = int(not (torch.equal(cs, ref['cand_slot']) and torch.equal(cr, ref['cand_row'])))
    d['n_candidates'] = len(cs)
    if d['candidates']:
        a = set(zip(cs.tolist(), cr.tolist()))
        b = set(zip(ref['cand_slot'].tolist(), ref['cand_row'].tolist()))
        d['candidates_only_kernel'], d['candidates_only_ref'] = len(a - b), len(b - a)
        log(f'  candidate lists differ: {len(a - b)} only in kernels, {len(b - a)} only in engine')
        return d
    ok = T['ok'] >= 0
    d['gate_differ'] = int((ok != ref['keep']).sum())
    tq = T['tq']
    d['t_max_abs'] = (tq[:, :3] - ref['t']).abs().max().item()
    d['heading_max_abs'] = (tq[:, 3] - ref['heading']).abs().max().item()
    d['t_bitequal_share'] = (tq[:, :3] == ref['t']).all(1).double().mean().item()
    # vote groups: candidates (index among the kept ones) per group, as sets
    idx = torch.nonzero(ok).squeeze(1)
    n = len(T['cand'])
    tab = T['table']
    g1 = tab[T['inv'][n:]]
    gk = torch.where(g1 >= 0, g1, tab[T['inv'][:n]])[idx]
    G = int(T['ng'].item())
    d['groups'] = int(G != len(ref['votes_vote']))
    d['vote_members_differ'] = int((gk != ref['gid_vote']).sum()) if not d['groups'] else -1
    d['vote_votes_differ'] = int((T['gvotes'][:G] != ref['votes_vote']).sum()) if not d['groups'] else -1
    if 'gpose' in T and not d['groups']:
        gp = T['gpose'][:G]
        d['npair1_differ'] = int((gp[:, 0].long() != ref['npair1']).sum())
        valid = ref['npair1'] >= 3
        d['pool1_t_max_abs'] = (gp[valid, 10:13] - ref['t_pool1'][valid]).abs().max().item() if valid.any() else 0.0
        d['pool1_R_max_abs'] = (gp[valid, 1:10] - ref['R_pool1'][valid].reshape(-1, 9)).abs().max().item() \
            if valid.any() else 0.0
        # regroup membership: the (group, query object, map object) keys of all members, as sorted lists
        sk = T['skey_regroup']
        sk = sk[sk != 0x7fffffffffffffff]
        d['regroup_keys_equal'] = int(torch.equal(sk, ref['pkey_regroup']))
        d['regroup_members'] = int(len(sk) // 3)
    sv = T['skey_vote']
    sv = sv[sv != 0x7fffffffffffffff]
    d['vote_keys_equal'] = int(torch.equal(sv, ref['pkey_vote']))
    # final groups
    d['votes_differ'] = int(not np.array_equal(got.get('votes', np.zeros(0)), ref['votes'].cpu().numpy()))
    d['npair_differ'] = int(not np.array_equal(got.get('pairs', np.zeros(0)), ref['npair'].cpu().numpy()))
    res = eng.localize(LandmarkSet(x))
    # the engine's groups are ranked best first; rank the kernel's groups the same way
    if got['groups']:
        order = np.lexsort((-got['votes'], -got['count']))
        d['count_differ'] = int(not np.array_equal(got['count'][order], res.groups['count']))
        d['final_t_max_abs'] = float(np.abs(got['t'][order] - res.groups['t']).max())
        d['final_R_max_abs'] = float(np.abs(got['R'][order] - res.groups['R']).max())
        d['pool_t_max_abs'] = float(np.abs(got['t_pool'][order] - res.groups['t_pool']).max())
    from ellipse_recog.methods.ours_vote import decide
    best, score = decide(got, dict(accept_count=eng.cfg.accept_count, accept_slope=eng.cfg.accept_slope, min_votes=1))
    d['decision_differ'] = int((best is not None) != bool(res.accepted))
    if best is not None and res.accepted:
        d['answer_t_diff'] = float(np.linalg.norm(got['t'][best] - res.t))
        d['answer_R_diff'] = float(np.abs(got['R'][best] - res.R).max())
        d['score_diff'] = float(abs(score - res.score))
    d['accepted'] = int(bool(res.accepted))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='ours_gpu_tri_live')
    ap.add_argument('--limit', type=int, default=3, help='queries per set (evenly spaced)')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    a = ap.parse_args()
    run = RunConfig.load(REPO / 'configs/boreas/gpu.toml')
    params = dict(run.methods[a.method])
    m = make_method(params.pop('method'), params)
    m.name = a.method
    workdir = map_workdir(m, run.map_split, work_root())
    m.load_map(workdir)
    be = m.backend
    import hashlib
    import json
    key = hashlib.sha1(json.dumps(map_key(m.ecfg), sort_keys=True).encode()).hexdigest()[:8]
    cache = workdir.parent.parent.parent / 'demos' / 'boreas' / 'engine' / f'{workdir.name}-{key}.npz'
    eng = Engine.load(cache, m.ecfg)
    eng.warmup()
    run.sets, run.split, run.limit = a.sets, 'validation', a.limit
    queries = select_queries(run)
    seqs = SequenceCache(None)
    extractor = make_extractor('objects_gpu', **m.params['landmark_params'])
    rows = []
    for r in queries.itertuples():
        rec = seqs(r.sequence).record(int(r.lidar_stamp), with_image=False)
        x = extractor.extract(rec.frame).xyz.astype(np.float64)
        d = compare(be, eng, x, print)
        d.update(uid=rec.frame.uid, set=r.set, objects=len(x))
        rows.append(d)
        print({k: (round(v, 15) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.to_string())


if __name__ == '__main__':
    main()
