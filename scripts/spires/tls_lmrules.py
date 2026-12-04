"""Round 10 of the TLS bench (tuning only, offline): decision rules from the landmark map and the engine's hypothesis
list only, no TLS points (docs/spires_tls_bench.md, section 19).

Variants (single view unless noted; lists of tls_dense.py hyps, forms B, Bc, Bc2):
  A  objects, list of 8                         C  objects + top-view corners, list of 50
  B  top-view corners alone (96), list of 50    D  growing horizon, objects + 64 top-view corners per view, list of 50

Test 1 (vote margin): v = the group's count (unique matched landmarks at the group's pose, engine count radius: the
quantity of the present ratio rule). Other place: a group more than 5 m from the first (P) or also turned by more
than 30 deg (PT). Rules: v >= theta and v - v_other >= delta; v >= theta and v / v_other >= rho.
Test 2 (landmark count at a tight radius): at each of the top 5 hypothesis poses, c_r = number of map landmarks
(merged site map, same landmark type) that are the nearest neighbour within r of a query landmark (each map
landmark counted once), r = 0.3, 0.5, 1.0 m. Scores: c, c / n, excess = c - chance, chance = mean c_r at 8 moved
copies of the pose (shifts of 6 m in 4 directions, turns of 90, 180, 270 deg about the pose, a diagonal shift).
Rules: a = vote order, b = the score re-ranks the top 5; s >= theta and s - s_other >= delta.
Calibration: the grid value (delta / rho) with the most found; theta = largest negative that passes it + margin
(counts +2, shares +0.05). Negatives: own-site hypotheses beyond 15 m, control queries against both other sites.

  score  --variant C        test-2 counts of the top 5 (stored in e2e/dense/r10_<variant>.pkl)
  table                     all variants: tests, references, leave-one-sequence-out (e2e/r10report_tune.md)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402

E, B = D.E, D.B
VARIANTS = {'A': ('objects', 8, False, ''), 'B': ('topview@r03#96', 50, False, '_k50'),
            'C': ('objects+topview@r03', 50, False, '_k50'), 'D': ('objects+topview@r03#64', 50, True, '_k50'),
            'C8': ('objects+topview@r03', 8, False, ''), 'Cs': ('objects+topview@r03', 50, False, '')}
CLOUD = {'Cs': 'scan'}          # Cs: single scans (v5scan maps of the candidate study; docs/unified_method.md)
NAMES = {'A': 'A objects, 8', 'B': 'B top-view alone, 50', 'C': 'C objects + top-view, 50',
         'D': 'D growing horizon, 50'}
FORMS = ('B', 'Bc', 'Bc2')
RADII = (0.3, 0.5, 1.0)
PERTURB = [(6, 0, 0), (-6, 0, 0), (0, 6, 0), (0, -6, 0), (4.2, 4.2, 0), (0, 0, 90), (0, 0, 180), (0, 0, 270)]
GRID_D1 = (0, 2, 4, 6, 8, 10, 15, 20, 30)
GRID_RHO = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0)
GRID_DC = (0, 1, 2, 3, 5, 8, 12)
GRID_DS = (0, 0.02, 0.05, 0.1, 0.15, 0.2)
MARGIN_COUNT, MARGIN_SHARE = 2.0, 0.05
RLAB = {'03': '0.3', '05': '0.5', '10': '1.0'}


def _yaw(R):
    return np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))


def lists(var: str, forms=FORMS) -> pd.DataFrame:
    """One row per query and form: the full list (count, votes, position, heading), labels of the top 5."""
    from ellipse_recog.geometry import pose_errors
    spec, groups, grow, suf = VARIANTS[var]
    st = D.stem('tune', spec, groups, CLOUD.get(var, 'sub'))
    tag = '_grow' if grow else ''
    T = B.truth()
    Q = E.queries('tune').set_index('uid')
    rows = []
    for form in forms:
        H = pd.read_pickle(D.DENSE / f'{st}_{form}_hyps{tag}{suf}.pkl')
        for r in H.to_dict('records'):
            q = dict(uid=r['uid'], form=form, site=r['site'], map_site=r['map_site'], env=r['env'],
                     sequence=Q.loc[r['uid'], 'sequence'], ref=bool(r['accepted']), n=int(r['n']), k=0)
            if isinstance(r.get('t'), np.ndarray):
                k = len(r['t'])
                lab, re_ = [], []
                for i in range(min(5, k)):
                    if form != 'B':
                        lab.append('control')
                        re_.append(np.nan)
                        continue
                    P = E._pose_scan(dict(R=r['R'][i].tolist(), t=r['t'][i].tolist(), Rlev=np.asarray(r['Rlev'])))
                    te, re = pose_errors(P, T[r['uid']])
                    lab.append('true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near')
                    re_.append(re)
                q.update(k=k, R=r['R'], t=r['t'], count=r['count'].astype(float), votes=r['votes'].astype(float),
                         yaw=_yaw(r['R']), lab=lab, re=re_, Rlev=np.asarray(r['Rlev']),
                         ratio_ok=r.get('ratio_ok'), bound_ok=r.get('bound_ok'), count_far=r.get('count_far'))
            rows.append(q)
    return pd.DataFrame(rows)


def other_mask(q, i, turn: bool):
    d = np.hypot(*(q['t'][:, :2] - q['t'][i, :2]).T)
    m = d > 5.0
    if turn:
        m |= np.abs((q['yaw'] - q['yaw'][i] + 180) % 360 - 180) > 30.0
    m[i] = False
    return m


# ---- test 2: landmark counts --------------------------------------------------------------------------------------
def _map(spec, site, cloud='sub'):
    import cand_cover as CC
    from scipy.spatial import cKDTree
    z = np.load(CC.build_map(spec, site, f'v5{cloud}') / 'landmarks.npz')
    tag = z['tag'] if 'tag' in z.files else np.zeros(len(z['xyz']), np.int8)
    return {int(t): cKDTree(z['xyz'][tag == t]) for t in np.unique(tag)}


def _query(spec, grow, r, cache, odo, hz, Q, cloud='sub'):
    """Levelled query landmarks and tags (growing horizon: the views moved by the walk odometry)."""
    import cand_cover as CC

    def raw(uid):
        if uid not in cache:
            cache[uid] = CC.lm_raw(spec, cloud, uid)
        return cache[uid]
    pts = [raw(r['uid'])]
    if grow:
        seq, scan = Q.loc[r['uid'], 'sequence'], int(Q.loc[r['uid'], 'scan'])
        Tq = odo[seq]['T'][scan]
        for vu, vs in hz[r['uid']][1]:
            Tqv = np.linalg.inv(Tq) @ odo[seq]['T'][vs]
            x, s_, sz, tg = raw(vu)
            pts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
    x = np.concatenate([p[0] for p in pts]) @ np.asarray(r['Rlev']).T
    return x, np.concatenate([p[3] for p in pts]).astype(int)


def _counts(trees, x, tg, R, t):
    """c_r for RADII: map landmarks that are the nearest neighbour (same tag) of a query landmark within r."""
    out = np.zeros(len(RADII))
    for tag, tree in trees.items():
        m = tg == tag if len(trees) > 1 else np.ones(len(x), bool)
        if not m.any() or tree.n == 0:
            continue
        d, j = tree.query(x[m] @ R.T + t, distance_upper_bound=max(RADII))
        for ri, rr in enumerate(RADII):
            out[ri] += len(np.unique(j[d <= rr]))
    return out


def cmd_score(a):
    spec, groups, grow, suf = VARIANTS[a.variant]
    L = lists(a.variant)
    out = D.DENSE / f'r10_{a.variant}.pkl'
    Q = E.queries('tune')
    odo = {s: B.odometry(s) for s in Q['sequence'].unique()} if grow else {}
    hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0) if grow else {}
    cache, rows, maps = {}, [], {}
    QI = Q.set_index('uid')
    for r in L.to_dict('records'):
        if not r['k']:
            continue
        if r['map_site'] not in maps:
            maps[r['map_site']] = _map(spec, r['map_site'], CLOUD.get(a.variant, 'sub'))
        trees = maps[r['map_site']]
        t0 = time.perf_counter()
        x, tg = _query(spec, grow, r, cache, odo, hz, QI, CLOUD.get(a.variant, 'sub'))
        for i in range(min(5, r['k'])):
            R, t = r['R'][i], r['t'][i]
            c = _counts(trees, x, tg, R, t)
            ch = []
            for dx, dy, da in PERTURB:
                cz, sz = np.cos(np.radians(da)), np.sin(np.radians(da))
                Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
                ch.append(_counts(trees, x, tg, Rz @ R, t + np.array([dx, dy, 0.0])))
            ch = np.mean(ch, axis=0)
            rows.append(dict(uid=r['uid'], form=r['form'], i=i, n=len(x),
                             **{f'c{int(rr * 10):02d}': c[ri] for ri, rr in enumerate(RADII)},
                             **{f'ch{int(rr * 10):02d}': ch[ri] for ri, rr in enumerate(RADII)}))
        rows[-1]['t_q'] = time.perf_counter() - t0
    pd.DataFrame(rows).to_pickle(out)
    print(f'{out.name}: {len(rows)} rows', flush=True)


# ---- rules -----------------------------------------------------------------------------------------------------
def candidates_t1(L, turn, form='diff'):
    """Per query: (score v of the first, gap or ratio to the best other place, label of the first)."""
    s, g, lab = [], [], []
    for q in L.to_dict('records'):
        if not q['k']:
            s.append(-np.inf), g.append(-np.inf), lab.append('none')
            continue
        m = other_mask(q, 0, turn)
        vo = q['count'][m].max() if m.any() else 0.0
        v = q['count'][0]
        s.append(v)
        g.append(v - vo if form == 'diff' else v / max(vo, 1.0))
        lab.append(q['lab'][0])
    return np.array(s), np.array(g), np.array(lab, dtype=object)


def candidates_t2(L, S, key, rule):
    """Per query: score and gap of the answer (rule a: the first; b: the best of the top 5) and its label."""
    S = S.set_index(['form', 'uid', 'i'])
    s, g, lab, pick = [], [], [], []
    for q in L.to_dict('records'):
        k = min(5, q['k'])
        if not k:
            s.append(-np.inf), g.append(-np.inf), lab.append('none'), pick.append(-1)
            continue
        sc = np.array([score_of(S.loc[(q['form'], q['uid'], i)], key) for i in range(k)])
        i = 0 if rule == 'a' else int(np.argmax(sc))
        d = np.hypot(*(q['t'][:k, :2] - q['t'][i, :2]).T)
        m = d > 5.0
        m[i] = False
        s.append(sc[i])
        g.append(sc[i] - (sc[m].max() if m.any() else 0.0))
        lab.append(q['lab'][i])
        pick.append(i)
    return np.array(s), np.array(g), np.array(lab, dtype=object), np.array(pick)


def score_of(row, key):
    kind, r = key
    c, ch, n = row[f'c{r}'], row[f'ch{r}'], max(row['n'], 1)
    return {'c': c, 'share': c / n, 'excess': c - ch}[kind]


def calibrate(s, g, lab, grid, margin, keep):
    best = None
    neg = np.isin(lab, ['wrong', 'control'])
    for x in grid:
        ok = keep & (g >= x)
        th = (s[ok & neg].max() + margin) if (ok & neg).any() else margin
        f = int((ok & (s >= th) & (lab == 'true')).sum())
        if best is None or f > best[2] or (f == best[2] and x > best[1]):
            best = (th, x, f, float(s[ok & neg].max()) if (ok & neg).any() else np.nan)
    return best


def evaluate(s, g, lab, env, th, x, keep):
    acc = keep & (s >= th) & (g >= x)
    o = {k: int((acc & (lab == k)).sum()) for k in ('true', 'near', 'wrong', 'control')}
    o['in'] = int((acc & (lab == 'true') & (env == 'indoor')).sum())
    o['out'] = int((acc & (lab == 'true') & (env == 'outdoor')).sum())
    return o


def run_rule(L, s, g, lab, grid, margin):
    seq, env = L['sequence'].to_numpy(), L['env'].to_numpy()
    allk = np.ones(len(L), bool)
    th, x, _, nm = calibrate(s, g, lab, grid, margin, allk)
    o = evaluate(s, g, lab, env, th, x, allk)
    tot = dict(true=0, near=0, wrong=0, control=0)
    per = []
    for sq in sorted(set(seq)):
        thf, xf, _, nmf = calibrate(s, g, lab, grid, margin, seq != sq)
        of = evaluate(s, g, lab, env, thf, xf, seq == sq)
        for k in tot:
            tot[k] += of[k]
        per.append(f"{of['wrong']}/{of['control']}")
    return dict(theta=th, x=x, neg=nm, o=o, loso=tot, per=per)


def neg_types(L, s, g, lab, th_x, top=3):
    """The strongest negatives that pass the margin: own-site turn at Christ Church, Keble look-alike, other."""
    x = th_x
    idx = np.flatnonzero((g >= x) & np.isin(lab, ['wrong', 'control']))
    idx = idx[np.argsort(-s[idx])][:top]
    out = []
    for i in idx:
        q = L.iloc[i]
        if lab[i] == 'wrong':
            t = 'own-site turn, Christ Church' if q['site'] == B.CC else f"own site {q['site']}"
        else:
            t = 'Keble look-alike' if (q['site'] == B.CC and q['map_site'] == B.KC) else \
                f"control {q['site'][:6]} on {q['map_site'][:6]}"
        out.append(f'{s[i]:.3g} {t}')
    return '; '.join(out)


def med(s, lab, k):
    v = s[lab == k]
    v = v[np.isfinite(v)]
    return f'{np.median(v):.3g}' if len(v) else '-'


def cmd_table(a):
    out = ['# Round 10: rules from the landmark map and the hypothesis list (tuning, 1,294 queries)', '']
    # the fall from 456 to 164 (objects + top-view corners, list of 8 against list of 50)
    L8, L50 = lists('C8', ('B',)), lists('C', ('B',))
    b8 = L8[L8['form'] == 'B'].set_index('uid')
    b50 = L50[L50['form'] == 'B'].set_index('uid')
    lost = [u for u in b8.index if b8.at[u, 'ref'] and not b50.at[u, 'ref']]
    same_first = sum(1 for u in lost if b50.at[u, 'k'] and np.hypot(*(b50.at[u, 't'][0, :2] - b8.at[u, 't'][0, :2])) < 2)
    why_ratio = sum(1 for u in lost if b50.at[u, 'bound_ok'] and not b50.at[u, 'ratio_ok'])
    rank_far, d_far, sec_same = [], [], 0
    for u in lost:
        q = b50.loc[u].to_dict()
        if not q['k']:
            continue
        m = other_mask(q, 0, False)
        if m.any():
            j = int(np.flatnonzero(m)[np.argmax(q['count'][m])])
            rank_far.append(j)
            d_far.append(float(np.hypot(*(q['t'][j, :2] - q['t'][0, :2]))))
        sec_same += int(np.hypot(*(q['t'][1, :2] - q['t'][0, :2])) <= 5.0) if q['k'] > 1 else 0
    allsec = [np.hypot(*(q['t'][1, :2] - q['t'][0, :2])) <= 5.0 for q in b50.to_dict('records') if q['k'] > 1]
    out += ['## The fall from 456 to 164 (C: list of 8 against list of 50; present rule)', '',
            f"Present rule found: list of 8 {sum(1 for u in b8.index if b8.at[u, 'ref'] and b8.at[u, 'lab'][0] == 'true')}, "
            f"list of 50 {sum(1 for u in b50.index if b50.at[u, 'ref'] and b50.at[u, 'lab'][0] == 'true')}. "
            f"Accepted with 8 and refused with 50: {len(lost)}; first hypothesis at the same place (< 2 m) in "
            f"{same_first}; refused by the ratio (bound holds) in {why_ratio}. The best group at another place "
            f"(> 5 m) is outside the first 8 groups (rank >= 8) in {sum(1 for j in rank_far if j >= 8)} of "
            f"{len(rank_far)} (median distance {np.median(d_far):.0f} m). Second group within 5 m of the first "
            f"(same place): {sec_same} of {len(lost)} refused queries; {int(np.sum(allsec))} of {len(allsec)} "
            f"queries in all.", '']
    rows = ['| variant | test | rule | value | largest negative | theta | found / near / wrong | indoor / outdoor '
            '| control | leave-one-out: found / near / wrong, control | wrong/control per fold | oracle median: '
            'true / wrong / control | strongest negatives |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for var in ('A', 'B', 'C', 'D'):
        L = lists(var)
        lab0 = np.array([q['lab'][0] if q['k'] else 'none' for q in L.to_dict('records')], dtype=object)
        ref = (L['ref'].to_numpy()) & (L['k'].to_numpy() > 0)
        o = {k: int((ref & (lab0 == k)).sum()) for k in ('true', 'near', 'wrong', 'control')}
        rows.append(f"| {NAMES[var]} | reference | present vote rule | - | - | - | {o['true']} / {o['near']} / "
                    f"{o['wrong']} | | {o['control']} | - | - | - | - |")

        def add(test, rule, s, g, lab, grid, margin, fmt='{:g}'):
            r = run_rule(L, s, g, lab, grid, margin)
            o, t = r['o'], r['loso']
            rows.append(f"| {NAMES[var]} | {test} | {rule} | {fmt.format(r['x'])} | {r['neg']:.3g} | {r['theta']:.3g} | "
                        f"{o['true']} / {o['near']} / {o['wrong']} | {o['in']} / {o['out']} | {o['control']} | "
                        f"{t['true']} / {t['near']} / {t['wrong']}, {t['control']} | {' '.join(r['per'])} | "
                        f"{med(s, lab, 'true')} / {med(s, lab, 'wrong')} / {med(s, lab, 'control')} | "
                        f"{neg_types(L, s, g, lab, r['x'])} |")
            return r
        for turn in (False, True):
            s, g, lab = candidates_t1(L, turn, 'diff')
            add('1 vote margin', f"v - v_other ({'5 m or 30 deg' if turn else '5 m'})", s, g, lab, GRID_D1, MARGIN_COUNT)
        s, g, lab = candidates_t1(L, False, 'ratio')
        add('1 vote margin', 'v / v_other (5 m)', s, g, lab, GRID_RHO, MARGIN_COUNT)
        f2 = D.DENSE / f'r10_{var}.pkl'
        if not f2.exists():
            continue
        S = pd.read_pickle(f2)
        best = None
        for kind in ('c', 'share', 'excess'):
            for rr in ('03', '05', '10'):
                for rule in ('a', 'b'):
                    s, g, lab, _ = candidates_t2(L, S, (kind, rr), rule)
                    grid, mg = (GRID_DS, MARGIN_SHARE) if kind == 'share' else (GRID_DC, MARGIN_COUNT)
                    r = add('2 landmark count', f"{rule}: {kind}, r {RLAB[rr]} m", s, g, lab, grid, mg)
                    if rule == 'a' and (best is None or r['o']['true'] > best[0]):
                        best = (r['o']['true'], kind, rr)
        # combined: test-1 difference and test-2 rule a with the best test-2 score
        if best is not None:
            s1, g1, lab1 = candidates_t1(L, False, 'diff')
            s2, g2, lab2, _ = candidates_t2(L, S, (best[1], best[2]), 'a')
            grid2, mg = (GRID_DS, MARGIN_SHARE) if best[1] == 'share' else (GRID_DC, MARGIN_COUNT)
            seq, env = L['sequence'].to_numpy(), L['env'].to_numpy()

            def comb(keep):
                bb = None
                for x1 in GRID_D1:
                    for x2 in grid2:
                        ok = keep & (g1 >= x1) & (g2 >= x2)
                        neg = ok & np.isin(lab2, ['wrong', 'control'])
                        th = (s2[neg].max() + mg) if neg.any() else mg
                        f = int((ok & (s2 >= th) & (lab2 == 'true')).sum())
                        if bb is None or f > bb[3]:
                            bb = (th, x1, x2, f, float(s2[neg].max()) if neg.any() else np.nan)
                return bb
            th, x1, x2, _, nm = comb(np.ones(len(L), bool))
            acc = (s2 >= th) & (g1 >= x1) & (g2 >= x2)
            o = {k: int((acc & (lab2 == k)).sum()) for k in ('true', 'near', 'wrong', 'control')}
            tot, per = dict(true=0, near=0, wrong=0, control=0), []
            for sq in sorted(set(seq)):
                thf, x1f, x2f, _, _ = comb(seq != sq)
                accf = (seq == sq) & (s2 >= thf) & (g1 >= x1f) & (g2 >= x2f)
                for k in tot:
                    tot[k] += int((accf & (lab2 == k)).sum())
                per.append(f"{int((accf & (lab2 == 'wrong')).sum())}/{int((accf & (lab2 == 'control')).sum())}")
            rows.append(f"| {NAMES[var]} | 1 + 2 combined | a: {best[1]}, r {int(best[2]) / 10:g}, and v - v_other | "
                        f"{x1:g}, {x2:g} | {nm:.3g} | {th:.3g} | {o['true']} / {o['near']} / {o['wrong']} | "
                        f"{int((acc & (lab2 == 'true') & (env == 'indoor')).sum())} / "
                        f"{int((acc & (lab2 == 'true') & (env == 'outdoor')).sum())} | {o['control']} | "
                        f"{tot['true']} / {tot['near']} / {tot['wrong']}, {tot['control']} | {' '.join(per)} | - | - |")
        if 't_q' in S:
            rows.append(f"| {NAMES[var]} | time of test 2 | - | - | - | - | median {1000 * S['t_q'].median():.1f} ms "
                        f"per query (5 poses + 40 moved copies, processor) | | | | | | |")
    out += rows + ['', 'Folds: ' + ', '.join(s[11:] for s in sorted(set(lists('A')['sequence']))) + '.', '']
    txt = '\n'.join(out)
    (E.E2E / 'r10report_tune.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['score', 'table'])
    ap.add_argument('--variant', default='C')
    a = ap.parse_args()
    {'score': cmd_score, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
