"""Evaluation of the key ablation (ground truth here only; docs/key_ablation.md). Reads the rows of run.py, applies
the frozen map-null rule with the statistics of the variant's own map (rule A: never refitted on a joint map) and
writes C.SMALL/eval.json and markdown tables to stdout.

  evaluate.py [--qsets k13,n0526,r03]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

STEPS = ('own', '100', 'x100')


def mn():
    import map_null as MN
    return MN


def levels(qs, variant):
    MN = mn()
    f = C.BIG / 'null' / f'{qs}_{variant}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    r = MN.file_rule(z)
    ok = np.isfinite(r['best'])
    if ok.sum() < MN.MIN_VIEWS:
        return dict(n=int(ok.sum()), tb=None, tl=None, theta=math.inf, delta=math.inf, seconds=float(z['seconds']))
    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
    return dict(n=int(ok.sum()), tb=tb, tl=tl, theta=float(MN.level(tb)), delta=float(MN.level(tl)),
                u_b=tb['u'], sigma_b=tb['sigma'], m_b=tb['m'], u_l=tl['u'], sigma_l=tl['sigma'], m_l=tl['m'],
                seconds=float(z['seconds']), views=int(z['n_views']))


def pose_err(T, Tg):
    te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
    re = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1))))
    return te, re


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def levels_file(f):
    MN = mn()
    z = np.load(f)
    r = MN.file_rule(z)
    ok = np.isfinite(r['best'])
    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
    return dict(n=int(ok.sum()), tb=tb, tl=tl, theta=float(MN.level(tb)), delta=float(MN.level(tl)), seconds=0.0)


def stored(qs, step, T, dist):
    """The stored rows of the final design (CUDA kernels) with the stored map-only statistics (k13, n0526) or, for
    r03, the statistics of row 3 on this path: the reference of the row 3 check."""
    MN = mn()
    rows_by = C.stored_rows(qs, step)
    frames = C.queries(qs)[0] if qs == 'r03' else C.bench().load_queries(qs)[0]
    rows = [rows_by[int(f)] for f in frames]
    if qs == 'r03':
        lev = levels(qs, 'tri5_t8_r0.8_c256')
    else:
        lev = levels_file(C.bench().OUT / 'null' / f'{qs}_sub256.npz')
    if lev is None:
        return None
    s, g, has = MN.sg(rows)
    with np.errstate(all='ignore'):
        acc = has & (-np.log10(MN.tail_p(s, lev['tb'])) >= 3) & (-np.log10(MN.tail_p(g, lev['tl'])) >= 3)
    c = dict(found=0, near=0, wrong=0)
    if not step.startswith('x'):
        for k, r in enumerate(rows):
            if acc[k]:
                te, re = pose_err(np.asarray(r['est']).reshape(4, 4), T[k])
                c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
    return dict(qset=qs, variant='stored_final_design', step=step, **c, answers=int(acc.sum()), queries=len(rows),
                theta=lev['theta'], delta=lev['delta'])


def evaluate(qs, variant, step, lev, T, dist):
    MN = mn()
    f = C.BIG / 'runs' / qs / step / f'{variant}.jsonl'
    if not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    meta = json.loads(f.with_suffix('.meta.json').read_text())
    s, g, has = MN.sg(rows)
    if lev is None or lev['tb'] is None:
        acc = np.zeros(len(rows), bool)
        S = G = np.zeros(len(rows))
    else:
        with np.errstate(all='ignore'):
            S, G = -np.log10(MN.tail_p(s, lev['tb'])), -np.log10(MN.tail_p(g, lev['tl']))
        acc = has & (S >= 3) & (G >= 3)
    out_map = step.startswith('x')
    c = dict(found=0, near=0, wrong=0, answers=int(acc.sum()), queries=len(rows))
    pos = dist < 5.0
    vt, vw, et, ew, rc, rcg, rq, best_wrong_votes, best_wrong_exc = [], [], [], [], [], [], [], [], []
    for k, r in enumerate(rows):
        hyp = r.get('hyp')
        if not out_map:
            Tg = T[k]
            if acc[k]:
                te, re = pose_err(np.asarray(r['est']).reshape(4, 4), Tg)
                c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
            if pos[k]:
                if 'right' in r:
                    rc.append(r['right']['cand'])
                    rcg.append(r['right']['cand_gate'])
                    rq.append(r['right']['qtuples'])
                if hyp:
                    ht = np.asarray(hyp['t'])
                    d = np.linalg.norm(ht - Tg[:3, 3], axis=1)
                    dy = np.abs((np.asarray(hyp['yaw']) - yaw_of(Tg[:3, :3]) + np.pi) % (2 * np.pi) - np.pi)
                    right = (d <= 2) & (dy <= np.radians(5))
                    wrong = d > 15
                    v, e = np.asarray(hyp['votes']), np.asarray(hyp['excess'])
                    vt.append(v[right].max() if right.any() else 0)
                    vw.append(v[wrong].max() if wrong.any() else 0)
                    et.append(e[right].max() if right.any() else np.nan)
                    ew.append(e[wrong].max() if wrong.any() else np.nan)
                else:
                    vt.append(0), vw.append(0), et.append(np.nan), ew.append(np.nan)
        elif hyp:
            best_wrong_votes.append(max(hyp['votes']))
            sc = r.get('lm_score')
            best_wrong_exc.append(max(sc) if sc else np.nan)
    cand = np.array([r['counts']['candidates'] for r in rows], float)
    probes = np.array([r['counts']['probes'] for r in rows], float)
    capped = int(sum(r['counts'].get('capped', 0) for r in rows))
    M = meta['map_tuples']
    per_probe = cand.sum() / max(probes.sum(), 1)
    wall = np.array([r['wall_s'] for r in rows]) * 1e3
    vt, vw = np.asarray(vt, float), np.asarray(vw, float)
    res = dict(qset=qs, variant=variant, step=step, **c, positives=int(pos.sum()) if not out_map else 0,
               map_tuples=M, table_mb=meta['table_bytes'] / 1e6, bytes_per_tuple=meta['bytes_per_tuple'],
               probes_med=float(np.median(probes)), cand_med=float(np.median(cand)), cand_mean=float(cand.mean()),
               cand_per_probe=float(per_probe), bits_per_lookup=float(np.log2(M / per_probe)) if per_probe > 0 else None,
               capped_queries=capped, ms_med=float(np.median(wall)), ms_p90=float(np.percentile(wall, 90)),
               gpu_peak_gb=meta.get('gpu_peak_gb'))
    if not out_map and len(rc):
        res.update(right_cand_med=float(np.median(rc)), right_cand_mean=float(np.mean(rc)),
                   right_cand_gate_med=float(np.median(rcg)), right_qtuples_med=float(np.median(rq)),
                   pos_with_right_cand=float(np.mean(np.asarray(rc) > 0)))
    if not out_map and len(vt):
        res.update(votes_true_med=float(np.median(vt)), votes_wrong_med=float(np.median(vw)),
                   votes_true_wins=float(np.mean(vt > vw)), pos_true_hyp=float(np.mean(vt > 0)),
                   excess_true_med=float(np.nanmedian(et)) if np.isfinite(et).any() else None,
                   excess_wrong_med=float(np.nanmedian(ew)) if np.isfinite(ew).any() else None,
                   excess_wrong_p99=float(np.nanpercentile(ew, 99)) if np.isfinite(ew).any() else None)
    if out_map and best_wrong_votes:
        res.update(votes_wrong_med=float(np.median(best_wrong_votes)),
                   votes_wrong_p99=float(np.percentile(best_wrong_votes, 99)),
                   excess_wrong_med=float(np.nanmedian(best_wrong_exc)),
                   excess_wrong_p99=float(np.nanpercentile(best_wrong_exc, 99)),
                   excess_wrong_max=float(np.nanmax(best_wrong_exc)))
    if lev is not None:
        res.update(theta=lev['theta'], delta=lev['delta'], null_views=lev['n'], null_s=lev['seconds'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qsets', default='k13,n0526,r03')
    a = ap.parse_args()
    out = []
    for qs in a.qsets.split(','):
        T, dist = C.truth(qs)
        variants = sorted({p.stem for p in (C.BIG / 'runs' / qs).glob('*/*.jsonl')})
        for v in variants:
            lev = levels(qs, v)
            for st in STEPS:
                r = evaluate(qs, v, st, lev, T, dist)
                if r:
                    out.append(r)
    ref = []
    for qs in a.qsets.split(','):
        T, dist = C.truth(qs)
        for st in (('own',) if qs == 'r03' else STEPS):
            r = stored(qs, st, T, dist)
            if r:
                ref.append(r)
    (C.SMALL / 'eval_stored.json').write_text(json.dumps(ref, indent=1, default=float))
    for r in ref:
        print('stored', json.dumps(r))
    (C.SMALL / 'eval.json').write_text(json.dumps(out, indent=1, default=float))
    print('| set | variant | step | found / near / wrong (answers) | theta / delta | cand med | bits | right cand med '
          '| votes true / wrong med | ms med | table MB |')
    print('|' + '---|' * 11)
    for r in out:
        fw = (f"{r['answers']} answers" if r['step'].startswith('x') else
              f"{r['found']} / {r['near']} / {r['wrong']} ({r['answers']})")
        th = f"{r.get('theta', float('nan')):.1f} / {r.get('delta', float('nan')):.1f}"
        vv = (f"{r.get('votes_true_med', float('nan')):.0f} / {r.get('votes_wrong_med', float('nan')):.0f}")
        print(f"| {r['qset']} | {r['variant']} | {r['step']} | {fw} | {th} | {r['cand_med']:.0f} | "
              f"{r['bits_per_lookup'] or 0:.1f} | {r.get('right_cand_med', float('nan')):.0f} | {vv} | "
              f"{r['ms_med']:.1f} | {r['table_mb']:.0f} |")


if __name__ == '__main__':
    main()
