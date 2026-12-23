"""Tables of docs/mulran_truth_check.md from truth_check.py run (samples.parquet).

Registered pose W of a sample = the GICP result of the start with the higher fitness; only samples where both starts
converge to the same pose (0.5 m, 1 deg) count. Offset = W minus the ground truth (world, m). Local offset of any
query = median offset of the counted samples whose truth lies within 150 m of the query's truth (no value when there
is none); it moves the truth by translation only. Leave-one-out check of this rule on the samples.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import truth_check as T  # noqa: E402

RADIUS = 150.0


def local_offsets(sxy, soff, qxy, exclude_self=False):
    from scipy.spatial import cKDTree
    tree = cKDTree(sxy)
    out = np.full((len(qxy), 2), np.nan)
    nb = tree.query_ball_point(qxy, RADIUS)
    for i, idx in enumerate(nb):
        if exclude_self:
            idx = [j for j in idx if j != i]
        if idx:
            out[i] = np.median(soff[idx], axis=0)
    return out


def main():
    D = T.Dm.dataset('mulran')
    s = pd.read_parquet(T.TC / 'samples.parquet')
    P = {q: D.poses(q) for q in T.MAPS}
    s['tx'] = [P[q][f, 0, 3] for q, f in zip(s['seq'], s['frame'])]
    s['ty'] = [P[q][f, 1, 3] for q, f in zip(s['seq'], s['frame'])]
    s['off'] = np.hypot(s['off_x'], s['off_y'])
    s['err'] = np.hypot(s['err_x'], s['err_y'])
    res, L = {}, []
    # per sequence and class
    L.append('| Sequence | Class | Samples | Both starts agree | Fitness at truth / at answer (median) | Fitness after '
             'registration (median) | Start (a) moved (median m) | Start (b) moved (median m) | Offset truth -> registration, median length (m) | Offset z (median m) / yaw (median deg) | Residual of our answer to the registration, median / 90% (m; deg) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for q in T.MAPS:
        for c in ('near', 'found'):
            x = s[(s['seq'] == q) & (s['cls'] == c)]
            y = x[x['same']]
            r = dict(n=len(x), same=int(len(y)), fit_truth=float(x['a_fit0'].median()),
                     fit_answer=float(x['b_fit0'].median()), fit_reg=float(y[['a_fit', 'b_fit']].max(axis=1).median()),
                     move_a=float(y['a_move'].median()), move_b=float(y['b_move'].median()),
                     off=float(y['off'].median()), off_z=float(y['off_z'].median()),
                     off_yaw=float(y['off_yaw'].median()), res_t50=float(y['res_t'].median()),
                     res_t90=float(y['res_t'].quantile(0.9)), res_r50=float(y['res_r'].median()),
                     res_r90=float(y['res_r'].quantile(0.9)),
                     reg_found=int(((y['res_t'] <= 2) & (y['res_r'] <= 5)).sum()))
            res[f'{q}/{c}'] = r
            L.append(f"| {q} | {c} | {r['n']} | {r['same']} ({100 * r['same'] / max(r['n'], 1):.0f}%) | "
                     f"{r['fit_truth']:.2f} / {r['fit_answer']:.2f} | {r['fit_reg']:.2f} | {r['move_a']:.2f} | "
                     f"{r['move_b']:.2f} | {r['off']:.2f} | {r['off_z']:.2f} / {r['off_yaw']:.2f} | "
                     f"{r['res_t50']:.2f} / {r['res_t90']:.2f}; {r['res_r50']:.2f} / {r['res_r90']:.2f} |")
    # samples where the starts disagree
    dis = s[~s['same']]
    res['disagree'] = dis[['seq', 'frame', 'cls', 'te', 'a_fit0', 'b_fit0', 'a_fit', 'b_fit', 'a_move', 'b_move',
                           'ab_dt', 'ab_dr']].round(3).to_dict('records')
    # per area (200 m cell of the truth), counted samples of both classes
    A = ['\n| Sequence | Cell (200 m) | Counted samples (near / found) | Agree share | Offset truth -> registration, mean x / y (m) | Length (m) | Spread (RMS, m) | Our error (answer - truth), mean x / y (m) | Residual of our answer, median (m) |',
         '|---|---|---|---|---|---|---|---|---|']
    for (q, c), g in s.groupby(['seq', 'cell']):
        y = g[g['same']]
        if len(y) < 3:
            continue
        m = y[['off_x', 'off_y']].mean().to_numpy()
        spread = float(np.sqrt(((y[['off_x', 'off_y']].to_numpy() - m) ** 2).sum(1).mean()))
        e = y[['err_x', 'err_y']].mean().to_numpy()
        res.setdefault('cells', []).append(dict(seq=q, cell=c, n=len(y), near=int((y['cls'] == 'near').sum()),
                                                agree=len(y) / len(g), off=m.tolist(), spread=spread, err=e.tolist(),
                                                res=float(y['res_t'].median())))
        A.append(f"| {q} | {c} | {len(y)} ({int((y['cls'] == 'near').sum())} / {int((y['cls'] == 'found').sum())}) | "
                 f"{100 * len(y) / len(g):.0f}% | {m[0]:.2f} / {m[1]:.2f} | {np.hypot(*m):.2f} | {spread:.2f} | "
                 f"{e[0]:.2f} / {e[1]:.2f} | {y['res_t'].median():.2f} |")
    # per sequence summary of the area offsets
    S = ['\n| Sequence | Areas with 3+ counted samples | Offset length per area, min - max (m) | Spread within an area, median / max (m) |',
         '|---|---|---|---|']
    for q in T.MAPS:
        cs = [c for c in res.get('cells', []) if c['seq'] == q]
        if cs:
            ln = [np.hypot(*c['off']) for c in cs]
            sp = [c['spread'] for c in cs]
            S.append(f'| {q} | {len(cs)} | {min(ln):.1f} - {max(ln):.1f} | {np.median(sp):.2f} / {max(sp):.2f} |')
    # leave-one-out check of the local offset rule
    y = s[s['same']].reset_index(drop=True)
    loo = {}
    for q in T.MAPS:
        z = y[y['seq'] == q]
        pr = local_offsets(z[['tx', 'ty']].to_numpy(), z[['off_x', 'off_y']].to_numpy(), z[['tx', 'ty']].to_numpy(),
                           exclude_self=True)
        e = np.hypot(*(pr - z[['off_x', 'off_y']].to_numpy()).T)
        ok = np.isfinite(e)
        loo[q] = dict(n=int(ok.sum()), med=float(np.median(e[ok])), p90=float(np.percentile(e[ok], 90)))
    res['loo'] = loo
    # reclassification of all answers of ours and BEVPlace++ on the three sequences with the local offset
    R = ['\n| Method | Sequence | Answers (found / near / wrong, stored truth) | Answers with a local offset | With the registered truth: found / near / wrong | Near -> found | Found -> near |',
         '|---|---|---|---|---|---|---|']
    direct = ['\n| Method | Sequence | Sampled queries with a counted registration and an answer of the method | Class against the stored truth (found / near / wrong) | Class against the registered pose (found / near / wrong) |',
              '|---|---|---|---|---|']
    for m in ('ours_uf', 'bevplace', 'ours_ufa'):
        d = T.load_rows(m)
        for q in T.MAPS:
            x = d[d['seq'] == q].copy()
            z = y[y['seq'] == q]
            Pq = P[q][x['frame'].to_numpy(int)]
            qxy = Pq[:, :2, 3]
            off = local_offsets(z[['tx', 'ty']].to_numpy(), z[['off_x', 'off_y']].to_numpy(), qxy)
            has = np.isfinite(off[:, 0])
            est = np.stack(x['est'].to_numpy())
            tru = Pq[:, :3, 3].copy()
            tru[:, :2] += np.nan_to_num(off)
            te2 = np.linalg.norm(est[:, :3, 3] - tru, axis=1)
            re = x['re'].to_numpy(float)                 # rotation is not moved by the local offset
            c2 = np.where((te2 <= 2) & (re <= 5), 'found', np.where(te2 > 15, 'wrong', 'near'))
            c1 = x['cls'].to_numpy()
            k = {cl: int((c1 == cl).sum()) for cl in ('found', 'near', 'wrong')}
            k2 = {cl: int(((c2 == cl) & has).sum()) for cl in ('found', 'near', 'wrong')}
            r = dict(stored=k, covered=int(has.sum()), registered=k2,
                     near_to_found=int(((c1 == 'near') & (c2 == 'found') & has).sum()),
                     found_to_near=int(((c1 == 'found') & (c2 != 'found') & has).sum()),
                     near_covered=int(((c1 == 'near') & has).sum()))
            res[f'reclass/{m}/{q}'] = r
            R.append(f"| {m} | {q} | {k['found']:,} / {k['near']:,} / {k['wrong']:,} | {r['covered']:,} | "
                     f"{k2['found']:,} / {k2['near']:,} / {k2['wrong']:,} | {r['near_to_found']:,} of "
                     f"{r['near_covered']:,} | {r['found_to_near']:,} |")
            # direct: sampled queries (counted) where the method answered; class against W
            W = {(a, b): np.asarray(w).reshape(4, 4) for a, b, w in zip(z['seq'], z['frame'], z['W'])}
            xs = x[[(q, f) in W for f in x['frame']]]
            if len(xs):
                cs1, cs2 = [], []
                for f, e, c in zip(xs['frame'], xs['est'], xs['cls']):
                    Wq = W[(q, f)]
                    t = np.linalg.norm(e[:3, 3] - Wq[:3, 3])
                    rr = T.rot_deg(Wq[:3, :3].T @ e[:3, :3])
                    cs2.append('found' if t <= 2 and rr <= 5 else ('wrong' if t > 15 else 'near'))
                    cs1.append(c)
                cs1, cs2 = np.array(cs1), np.array(cs2)
                f1 = ' / '.join(str(int((cs1 == c).sum())) for c in ('found', 'near', 'wrong'))
                f2 = ' / '.join(str(int((cs2 == c).sum())) for c in ('found', 'near', 'wrong'))
                res[f'direct/{m}/{q}'] = dict(n=len(xs), stored=f1, registered=f2)
                direct.append(f'| {m} | {q} | {len(xs)} | {f1} | {f2} |')
    # which pose does the registration support: truth or answer (counted samples)
    sup = ['\n| Sequence | Class | Counted samples | Registration nearer to the answer than to the truth | Registration within 1 m of the answer | Registration within 1 m of the truth |',
           '|---|---|---|---|---|---|']
    for q in T.MAPS:
        for c in ('near', 'found'):
            z = y[(y['seq'] == q) & (y['cls'] == c)]
            na = int((z['res_t'] < z['off']).sum()) if 'off' in z else 0
            sup.append(f"| {q} | {c} | {len(z)} | {na} | {int((z['res_t'] <= 1).sum())} | {int((z['off'] <= 1).sum())} |")
    # every query with a near answer of ours or BEVPlace++ (truth_check.py all)
    full = []
    fa = T.TC / 'all.parquet'
    if fa.exists():
        F = pd.read_parquet(fa)
        F['off'] = np.hypot(F['off_x'], F['off_y'])
        Wd = {(a, b): (np.asarray(w).reshape(4, 4), ok) for a, b, w, ok in zip(F['seq'], F['frame'], F['W'], F['same'])}
        full.append('\n| Sequence | Queries registered | Both starts agree | Fitness at truth / after registration (median) | Offset truth -> registration, median / 90% (m) | Registration nearer to the answer of start (b) than to the truth | Residual of that answer, median / 90% (m) |')
        full.append('|---|---|---|---|---|---|---|')
        for q in T.MAPS:
            z = F[F['seq'] == q]
            g = z[z['same']]
            fr = g[['a_fit', 'b_fit']].max(axis=1)
            res[f'all/{q}'] = dict(n=len(z), same=int(len(g)))
            full.append(f"| {q} | {len(z):,} | {len(g):,} ({100 * len(g) / max(len(z), 1):.1f}%) | "
                        f"{g['a_fit0'].median():.2f} / {fr.median():.2f} | {g['off'].median():.2f} / "
                        f"{g['off'].quantile(0.9):.2f} | {int((g['res_t'] < g['off']).sum()):,} | "
                        f"{g['res_t'].median():.2f} / {g['res_t'].quantile(0.9):.2f} |")
        from scipy.spatial import cKDTree
        full.append('\n| Sequence | Counted queries | True position to the nearest map pose, median (m) | Registered position to the nearest map pose, median (m) |')
        full.append('|---|---|---|---|')
        for q in T.MAPS:
            g = F[(F['seq'] == q) & F['same']]
            tr = cKDTree(D.poses(T.MAPS[q])[:, :2, 3])
            dt = tr.query(P[q][g['frame'].to_numpy(int), :2, 3])[0]
            dw = tr.query(np.array([np.asarray(w)[[3, 7]] for w in g['W']]))[0]
            res[f'track/{q}'] = dict(truth=float(np.median(dt)), reg=float(np.median(dw)))
            full.append(f'| {q} | {len(g):,} | {np.median(dt):.2f} | {np.median(dw):.2f} |')
        full.append('\n| Method | Sequence | Near answers (stored truth) | With an agreeing registration | Against the registered pose: found / near / wrong | No agreeing registration |')
        full.append('|---|---|---|---|---|---|')
        for m in ('ours_uf', 'bevplace', 'ours_ufa'):
            d = T.load_rows(m)
            for q in T.MAPS:
                x = d[(d['seq'] == q) & (d['cls'] == 'near')]
                cnt = dict(found=0, near=0, wrong=0)
                ok_n, miss = 0, 0
                for f, e in zip(x['frame'], x['est']):
                    w = Wd.get((q, int(f)))
                    if w is None or not w[1]:
                        miss += 1
                        continue
                    ok_n += 1
                    Wq = w[0]
                    t = np.linalg.norm(e[:3, 3] - Wq[:3, 3])
                    rr = T.rot_deg(Wq[:3, :3].T @ e[:3, :3])
                    cnt['found' if t <= 2 and rr <= 5 else ('wrong' if t > 15 else 'near')] += 1
                res[f'all_reclass/{m}/{q}'] = dict(near_answers=len(x), counted=ok_n, missing=miss, **cnt)
                full.append(f"| {m} | {q} | {len(x):,} | {ok_n:,} | {cnt['found']:,} / {cnt['near']:,} / "
                            f"{cnt['wrong']:,} | {miss:,} |")
    md = '\n'.join(L + A + S + R + direct + sup + full)
    md += '\n\nLeave-one-out of the local offset (median / 90% error of the predicted offset, m): ' + ', '.join(
        f"{q} {v['med']:.2f} / {v['p90']:.2f} (n {v['n']})" for q, v in loo.items())
    md += f'\n\nSamples where the two starts do not agree: {len(dis)}\n'
    for r in res['disagree']:
        md += f"\n- {r['seq']} {r['frame']} ({r['cls']}, te {r['te']:.1f} m): fitness at truth {r['a_fit0']:.2f}, " \
              f"at answer {r['b_fit0']:.2f}; after (a) {r['a_fit']:.2f}, (b) {r['b_fit']:.2f}; moved (a) " \
              f"{r['a_move']:.2f} m, (b) {r['b_move']:.2f} m; apart {r['ab_dt']:.2f} m / {r['ab_dr']:.2f} deg"
    (T.TC / 'truth_check.md').write_text(md + '\n')
    (T.TC / 'truth_check.json').write_text(json.dumps(res, indent=1, default=float))
    print(md)


if __name__ == '__main__':
    main()
