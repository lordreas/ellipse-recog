"""Where the right answers are lost on large maps (docs/scale_robust.md section 1). ORACLE diagnosis: the ground truth
of the DEVELOPMENT queries labels the right map triples and the right pose after each run; it never reaches the method.

  robust_diag.py run --qset n0526|k13 --step own|100|... [--map-dir DIR] [--limit N] [--variant V] [--lookup L]
  robust_diag.py table

Final design: sub-cell index, fixed quota table of 256 per sub-cell without stored descriptors, member room, rule A
(own-map statistics of the design, data/work/demos/scale_lookup/null/<qset>_q256.npz). Per query:
- right entries in the map: query probes (orderings of query triples) whose three landmarks, moved with the true pose,
  have their nearest own-map landmark within 1 m, whose map triple (canonical order) exists in the own map's triple set
  and whose descriptors are within 0.8 m: the entries a perfect lookup would read;
- right entries read: those among the candidates of the bounded read (the quota table holds 256 entries of a sub-cell);
- the right pose group: the first group of the vote list within 2 m of the truth, its rank and votes, the votes of the
  best other group; right pose among the 5 candidates of the count check; the answer of rule A.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
sys.path.insert(0, str(C.REPO / 'scripts' / 'lidar_benchmarks'))
import bench as B  # noqa: E402
import map_null as MN  # noqa: E402

OUTD = C.OUT / 'robust'
NULL = B.OUT / 'null'


def own_triples(qs, ecfg, sel):
    from ellipse_recog.gpu.mapload import npz_mmap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    wd = B.own_dir(qs)
    z = np.load(engine_cache_path(wd, ecfg, sel), mmap_mode='r')
    xm = np.asarray(z['x'])
    mm = npz_mmap(engine_cache_path(wd, ecfg, sel), ('tuples', 'hashes'))
    tup = np.asarray(mm['tuples'], np.int64)
    key = (tup[:, 0] << 42) | (tup[:, 1] << 21) | tup[:, 2]
    o = np.argsort(key)
    return xm, key[o], o, np.asarray(mm['hashes'], np.float64)


def cmd_run(a):
    import torch
    from scipy.spatial import cKDTree
    from ellipse_recog.core.triples import PERM3, _descriptor
    qs = a.qset
    out = OUTD / f'{qs}_{a.step}{a.tag}.jsonl'
    OUTD.mkdir(parents=True, exist_ok=True)
    frames, lms = B.load_queries(qs, a.limit)
    m = B.method(qs)
    m.m.params['gpu']['gpu_memory_gb'] = a.gpu_gb
    m.m.params['gpu']['lookup'] = a.lookup
    wd = Path(a.map_dir) if a.map_dir else B.step_dir(qs, a.step)
    if B.MS in wd.parents:
        wd = B.link_dir(wd, m.m.ecfg, m.m._map_select())
    m.load(wd)
    be = m.m.backend
    spec = B.variant(a.variant)
    be.member_cap = int(spec.get('member_cap', be.member_cap))
    be.opt.update({k: v for k, v in spec.get('extra', {}).items() if k != 'scale_stats'})
    xo, okeys, oorder, ohash = own_triples(qs, m.m.ecfg, m.m._map_select())
    n_own = len(xo)
    assert np.allclose(be.xm[:n_own].cpu().numpy(), xo), 'the own map is not the first block of the joint map'
    otree = cKDTree(xo)
    rr = MN.file_rule(np.load(NULL / f'{qs}_q256.npz'))
    ok = np.isfinite(rr['best'])
    tb, tl = MN.tail_model(rr['best'][ok]), MN.tail_model(rr['lead'][ok])
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    stash = {}
    orig = be.run_compact

    def run_keep(x, *args, **kw):
        kw['keep'] = True
        r = orig(x, *args, **kw)
        stash['t'] = r.get('_t')
        stash['ntup'] = int(r.get('tuples', 0))
        return r
    be.run_compact = run_keep
    perm3 = np.asarray(PERM3)
    with open(out, 'w') as fo:
        for i, lm in zip(frames, lms):
            k = idx[int(i)]
            Tg, dmap = z['T'][k], float(z['dist'][k])
            x = lm.xyz.astype(np.float64)
            stash.clear()
            est = m.m._localize_vote(x, lm, {})
            d = est.debug
            rec = dict(frame=int(i), positive=dmap < 5.0, n_lm=len(x))
            t = stash.get('t')
            # oracle: right entries of the full own map
            xw = x @ Tg[:3, :3].T + Tg[:3, 3]
            dd, nn = otree.query(xw, distance_upper_bound=1.0)
            nn = np.where(np.isfinite(dd), nn, -1)
            right = set()
            if t is not None:
                pool = t['pool'].cpu().numpy().astype(np.int64)[:stash['ntup']]     # rows beyond are undefined
                qo = np.take_along_axis(pool[:, None, :].repeat(6, 1), perm3[None, :, :].repeat(len(pool), 0), axis=2)
                mo = nn[np.clip(qo, 0, len(x) - 1)]
                valid = (qo >= 0).all(2) & (qo < len(x)).all(2) & (mo >= 0).all(2)
                kq = (mo[..., 0] << 42) | (mo[..., 1] << 21) | mo[..., 2]
                pos = np.clip(np.searchsorted(okeys, kq), 0, len(okeys) - 1)
                hit = valid & (okeys[pos] == kq)
                ti, oi = np.nonzero(hit)
                if len(ti):
                    P = x[qo[ti, oi]]
                    hq, _ = _descriptor(P, np)
                    rows = oorder[pos[ti, oi]]
                    good = np.linalg.norm(hq - ohash[rows], axis=1) <= 0.8
                    for tt, oo, kk in zip(ti[good], oi[good], kq[ti, oi][good]):
                        right.add((int(6 * tt + oo), int(kk)))
            rec['right_map'] = len(right)
            read = 0
            if t is not None and right and len(t['cand']):
                cand = t['cand']
                slot = ((cand >> 32) & 0xffff)
                row = cand & 0xffffffff
                mt = be.mtup[row].long()
                own = (mt < n_own).all(1)                        # right entries are own-map triples (indices < 2^21)
                ck = (mt[:, 0] << 42) | (mt[:, 1] << 21) | mt[:, 2]
                rk = torch.as_tensor(np.array(sorted({kk for _, kk in right})), device=cand.device)
                sel = own & torch.isin(ck, rk)
                got = set(zip(slot[sel].cpu().tolist(), ck[sel].cpu().tolist()))
                read = len(right & got)
            rec['right_read'] = read
            rec['candidates'] = int(t['cand'].numel()) if t is not None else 0
            gt = np.asarray(d.get('group_t', np.zeros((0, 3))))
            gv = np.asarray(d.get('group_votes', np.zeros(0)))
            if len(gt):
                dist = np.linalg.norm(gt[:, :2] - Tg[:2, 3], axis=1)
                hitg = np.flatnonzero(dist <= 2.0)
                rec['right_rank'] = int(hitg[0]) if len(hitg) else -1
                rec['right_votes'] = float(gv[hitg[0]]) if len(hitg) else 0.0
                rec['best_other_votes'] = float(gv[dist > 15].max()) if (dist > 15).any() else 0.0
            else:
                rec['right_rank'], rec['right_votes'], rec['best_other_votes'] = -1, 0.0, 0.0
            lt = np.asarray(d.get('lm_t', np.zeros((0, 3)))).reshape(-1, 3)
            rec['right_in5'] = bool(len(lt) and (np.linalg.norm(lt[:, :2] - Tg[:2, 3], axis=1) <= 2.0).any())
            sc, pk, mg = d.get('lm_score'), d.get('lm_pick'), d.get('lm_margin')
            acc, found, wrong = False, False, False
            if sc is not None and pk is not None and mg is not None and est.T_map_lidar is not None:
                s = float(np.asarray(sc)[int(pk)])
                with np.errstate(all='ignore'):
                    S = -np.log10(MN.tail_p(np.array([s]), tb))[0]
                    G = -np.log10(MN.tail_p(np.array([float(mg)]), tl))[0]
                acc = bool(S >= 3 and G >= 3)
                T = np.asarray(est.T_map_lidar)
                te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                re = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1))))
                found, wrong = te <= 2 and re <= 5, te > 15
                rec.update(count=s, lead=float(mg))
            rec.update(accepted=acc, found=bool(acc and found), wrong=bool(acc and wrong))
            fo.write(json.dumps(rec) + '\n')
    print(out, flush=True)


def category(r):
    if r['found']:
        return 'found'
    if r['right_map'] == 0:
        return 'no right entry in the map'
    if r['right_read'] == 0:
        return 'right entries not read'
    if r['right_rank'] < 0:
        return 'read, right pose not in the vote list'
    if not r['right_in5']:
        return 'in the list, not among the 5 candidates'
    return 'among the 5, refused or another pick'


def cmd_table(a):
    cats = ['found', 'no right entry in the map', 'right entries not read', 'read, right pose not in the vote list',
            'in the list, not among the 5 candidates', 'among the 5, refused or another pick']
    print('| query set | step | queries | ' + ' | '.join(cats) + ' | right entries in the map (median) | read share (pooled) | '
          'right votes / best other (median, positives) |')
    print('|---|---|---|' + '---|' * len(cats) + '---|---|---|')
    for f in sorted(OUTD.glob('*.jsonl')):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r['positive']]
        cnt = {c: 0 for c in cats}
        for r in rows:
            cnt[category(r)] += 1
        rm = np.array([r['right_map'] for r in rows])
        rd = np.array([r['right_read'] for r in rows])
        rv = np.median([r['right_votes'] for r in rows])
        bo = np.median([r['best_other_votes'] for r in rows])
        qs, st = f.stem.split('_', 1)
        print(f'| {qs} | {st} | {len(rows)} | ' + ' | '.join(str(cnt[c]) for c in cats) +
              f' | {np.median(rm):.0f} | {rd.sum() / max(rm.sum(), 1):.3f} | {rv:.0f} / {bo:.0f} |')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('run')
    p.add_argument('--qset', required=True)
    p.add_argument('--step', required=True)
    p.add_argument('--map-dir', default='')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--variant', default='member=65536+ccap=256')
    p.add_argument('--lookup', default='inplace:fmt=none,sub=1,quota=256')
    p.add_argument('--gpu-gb', type=float, default=10.0)
    p.add_argument('--tag', default='')
    sp.add_parser('table')
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
