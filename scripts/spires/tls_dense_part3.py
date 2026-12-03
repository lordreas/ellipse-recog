"""Round 9, part 3 (tuning only, offline): symmetry partners from the map alone, then checked with the query points
(docs/spires_tls_bench.md, section 18.9).

  partners --spec objects+topview@r03     per site: the virtual 1 s submaps of the TLS viewpoints (5 m grid) as
                                          queries against their own map (50 groups, top 10); a hypothesis more
                                          than 5 m or 30 deg from the viewpoint pose with s1 >= 0.5 (virtual-scan
                                          points against the TLS cloud) gives a partner transform
                                          S = T_partner T_viewpoint^-1; no query, no ground truth of a query
  score3   --split tune                   candidates of every query: its top 5 hypotheses and S T for the partners
                                          of the viewpoints within 10 m of each hypothesis; s1 at 0.3 and 0.15 m,
                                          with and without the 27 pose offsets (forms B, Bc, Bc2)
  table3   --split tune                   rule with partners as rivals (refuse-only) or as answers; calibration
                                          theta = largest remaining negative + 0.05; leave-one-sequence-out
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402

E, B = D.E, D.B
SITES = (B.CC, B.KC, B.OQ)
PART_S1 = 0.5                 # partners kept with s1 >= 0.5 (0.6 is a stricter variant of the table)
SAFETY = 0.05
DELTAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
KEYS = ('s1_30', 's1_15', 's1tol_30', 's1tol_15')


def _yaw(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def s1_pair(sm, pts, R, t, zg, sel, sel_tol, workers):
    """s1 at 0.3 and 0.15 m (points above the ground within 60 m), and both with the 27 offsets."""
    p = pts[sel]
    r = np.linalg.norm(p, axis=1)
    ab = (p[:, 2] > zg + 0.5) & (r <= 60.0)
    d, _ = sm.tree.query(p[ab] @ R.T + t, distance_upper_bound=1.0, workers=workers)
    out = dict(s1_30=float((d <= 0.3).mean()) if len(d) else 0.0, s1_15=float((d <= 0.15).mean()) if len(d) else 0.0)
    if sel_tol is not None:
        p = pts[sel_tol]
        r = np.linalg.norm(p, axis=1)
        qs = p[(p[:, 2] > zg + 0.5) & (r <= 60.0)] @ R.T
        allq = []
        for dx, dy, da in D.OFFS:
            c, s_ = np.cos(np.radians(da)), np.sin(np.radians(da))
            allq.append(qs @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T + t + np.array([dx, dy, 0.0]))
        dd, _ = sm.tree.query(np.concatenate(allq), distance_upper_bound=1.0, workers=workers)
        dd = dd.reshape(len(D.OFFS), -1)
        out.update(s1tol_30=float((dd <= 0.3).mean(1).max()) if dd.size else 0.0,
                   s1tol_15=float((dd <= 0.15).mean(1).max()) if dd.size else 0.0)
    return out


def cmd_partners(a):
    """Map-only partner transforms per site."""
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.spires_tls import virtual_submap
    import cand_cover as CC
    CC.register(a.spec)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods']
    p0 = E._deep_merge(cfg[E.TRI], {'engine': {'groups': 50}})
    for site in SITES:
        out = D.DENSE / f'partners_{a.spec}_{site}.pkl'
        if out.exists():
            continue
        t0 = time.perf_counter()
        eyes = np.load(CC.grid_file(site, 'v5sub'))
        parts = [(CC.tls_map(part, site, 'v5sub'), 0 if tag is None else tag) for part, tag in CC.parts(a.spec)]
        P = torch.as_tensor(np.load(B.OUT / 'tls' / f'{site}_005.npz')['xyz'].astype(np.float32), device='cuda')
        p = dict(p0)
        m = make_method(p.pop('method'), p)
        m.load_map(CC.build_map(a.spec, site, 'v5sub'))
        sm = D.SiteMap(site)
        rows = []
        for i, eye in enumerate(eyes):
            xs, ss, zs, tg = [], [], [], []
            for z, tag in parts:
                k = z['view'] == i
                xs.append(z['xyz'][k] - eye)
                ss.append(np.abs(z['score'][k]))
                zs.append(z['size'][k])
                tg.append(np.full(int(k.sum()), tag, np.int8))
            lm = CC.to_landmarks(a.spec, np.concatenate(xs), np.concatenate(ss), np.concatenate(zs), np.concatenate(tg))
            m._set_query_tag(lm)
            rec = D._hyp_record(m, lm.xyz.astype(np.float64), dict(view=i), k=10)
            if not isinstance(rec.get('t'), np.ndarray):
                continue
            pts = D._thin(virtual_submap(P, eye, max_range=60.0))
            near = np.linalg.norm(pts, axis=1) < 15.0
            zg = np.percentile(pts[near, 2], 5) if near.any() else pts[:, 2].min()
            rng = np.random.default_rng(0)
            sel = rng.choice(len(pts), min(D.N_S1, len(pts)), replace=False)
            for j in range(len(rec['t'])):
                R, t = rec['R'][j], rec['t'][j]
                dpos = float(np.hypot(*(t[:2] - eye[:2])))
                dyaw = abs((_yaw(R) + 180.0) % 360.0 - 180.0)
                if dpos <= 5.0 and dyaw <= 30.0:
                    continue                                        # the viewpoint pose itself
                s = s1_pair(sm, pts, R, t, zg, sel, None, a.threads)
                if s['s1_30'] < PART_S1:
                    continue
                S = np.eye(4)
                S[:3, :3] = R
                S[:3, 3] = t - R @ eye
                rows.append(dict(site=site, view=i, eye=eye, rank=j, S=S, dpos=dpos, dyaw=dyaw, count=int(rec['count'][j]),
                                 **s))
        info = dict(site=site, viewpoints=len(eyes), build_s=time.perf_counter() - t0)
        pd.to_pickle(dict(rows=pd.DataFrame(rows), info=info), out)
        print(f"{site}: {len(eyes)} viewpoints, {len(rows)} partners, {info['build_s']:.0f} s", flush=True)
        del m, P, sm
        gc.collect()
        torch.cuda.empty_cache()


def load_partners(spec):
    out = {}
    for site in SITES:
        z = pd.read_pickle(D.DENSE / f'partners_{spec}_{site}.pkl')
        out[site] = z
    return out


def cmd_score3(a):
    """Candidates (top 5 + partner poses) of every query, scored with the query points."""
    PA = load_partners(a.partners_spec)
    st = D.stem(a.split, a.spec, a.groups, a.clouds[0])
    tag = '_grow' if a.grow else ''
    for form in a.forms:
        out = D.DENSE / f'{st}_{form}_part3{tag}.pkl'
        if out.exists():
            continue
        H = pd.read_pickle(D.DENSE / f'{st}_{form}_hyps{tag}.pkl')
        rows = []
        t_all = time.perf_counter()
        for ms, g in H.groupby('map_site'):
            sm = D.SiteMap(ms)
            pr = PA[ms]['rows']
            eyes = np.stack(pr['eye'].to_numpy()) if len(pr) else np.zeros((0, 3))
            for r in g.to_dict('records'):
                if not isinstance(r.get('t'), np.ndarray):
                    continue
                z = np.load(D.QPTS / f"{r['uid']}.npz")
                pts = z[a.clouds[0]].astype(np.float64)
                Rlev = np.asarray(r['Rlev'])
                pl = pts @ Rlev.T                                   # levelled query points
                near = np.linalg.norm(pl, axis=1) < 15.0
                zg = np.percentile(pl[near, 2], 5) if near.any() else pl[:, 2].min()
                rng = np.random.default_rng(0)
                sel = rng.choice(len(pl), min(D.N_S1, len(pl)), replace=False)
                sel_tol = rng.choice(len(pl), min(D.N_TOL, len(pl)), replace=False)
                cands = [dict(orig=True, src=j, R=r['R'][j], t=r['t'][j], radius=0.0, part_s1=np.nan,
                              bound=float(r['bound'][j])) for j in range(min(5, len(r['t'])))]
                for j in range(min(5, len(r['t']))):
                    if not len(eyes):
                        break
                    dv = np.hypot(*(eyes[:, :2] - r['t'][j][:2]).T)
                    for q in np.flatnonzero(dv <= 10.0):
                        S = pr['S'].iloc[q]
                        Rn, tn = S[:3, :3] @ r['R'][j], S[:3, :3] @ r['t'][j] + S[:3, 3]
                        dup = any(np.hypot(*(tn[:2] - c['t'][:2])) < 2.0 and
                                  abs((_yaw(Rn) - _yaw(c['R']) + 180) % 360 - 180) < 10.0 for c in cands)
                        if dup:
                            continue
                        cands.append(dict(orig=False, src=j, R=Rn, t=tn, radius=float(dv[q]),
                                          part_s1=float(pr['s1_30'].iloc[q]), bound=float(r['bound'][j])))
                t0 = time.perf_counter()
                for ci, c in enumerate(cands):
                    s = s1_pair(sm, pl, c['R'], c['t'], zg, sel, sel_tol, a.threads)
                    rows.append(dict(uid=r['uid'], form=form, ci=ci, orig=c['orig'], src=c['src'], radius=c['radius'],
                                     part_s1=c['part_s1'], bound=c['bound'], R=c['R'], t=c['t'], Rlev=Rlev,
                                     n_cand=len(cands), t_q=0.0, **s))
                rows[-1]['t_q'] = time.perf_counter() - t0
            del sm
            gc.collect()
        pd.DataFrame(rows).to_pickle(out)
        print(f'{out.name}: {len(rows)} candidates, {time.perf_counter() - t_all:.0f} s', flush=True)


def load3(split, spec, groups, cloud='sub', grow=False):
    from ellipse_recog.geometry import pose_errors
    T = B.truth()
    Q = E.queries(split).set_index('uid')
    st = D.stem(split, spec, groups, cloud)
    tag = '_grow' if grow else ''
    d = pd.concat([pd.read_pickle(D.DENSE / f'{st}_{f}_part3{tag}.pkl') for f in ('B', 'Bc', 'Bc2')],
                  ignore_index=True)
    lab, te_, re_ = [], [], []
    for r in d.itertuples():
        P = E._pose_scan(dict(R=np.asarray(r.R).tolist(), t=np.asarray(r.t).tolist(), Rlev=r.Rlev))
        te, re = pose_errors(P, T[r.uid])
        te_.append(te)
        re_.append(re)
        lab.append('control' if r.form != 'B' else ('true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'))
    d['label'], d['te'], d['re'] = lab, te_, re_
    d['sequence'] = Q.loc[d['uid'], 'sequence'].to_numpy()
    d['env'] = Q.loc[d['uid'], 'env'].to_numpy()
    d['x'] = [float(np.asarray(t)[0]) for t in d['t']]
    d['y'] = [float(np.asarray(t)[1]) for t in d['t']]
    return d


def best_and_gap(d, key, variant, radius, pmin):
    """Per (form, uid): the best candidate (refuse-only: originals only; answer: all), its score and the gap to the
    best candidate more than 5 m away (partners included)."""
    use = d['orig'] | ((d['radius'] <= radius) & (d['part_s1'] >= pmin))
    dd = d[use]
    out = []
    for (form, uid), g in dd.groupby(['form', 'uid'], sort=False):
        cand = g if variant == 'answer' else g[g['orig']]
        j = cand[key].idxmax()
        s = g.loc[j, key]
        far = np.hypot(g['x'] - g.loc[j, 'x'], g['y'] - g.loc[j, 'y']) > 5.0
        rival = g.loc[far, key].max() if far.any() else 0.0
        out.append((form, uid, j, s, s - rival, g.loc[j, 'bound'] < -2))
    return pd.DataFrame(out, columns=['form', 'uid', 'j', 's', 'gap', 'bound_ok'])


def evaluate(d, bg, theta, delta, keep=None):
    o = dict(found=0, near=0, wrong=0, control=0, partner_answers=0, found_in=0, found_out=0)
    for r in bg.itertuples():
        if keep is not None and not keep(r.uid):
            continue
        if not (r.bound_ok and r.s >= theta and r.gap >= delta):
            continue
        lab = d.at[r.j, 'label']
        o['partner_answers'] += int(not d.at[r.j, 'orig'])
        if lab == 'control':
            o['control'] += 1
        else:
            o[{'true': 'found', 'near': 'near', 'wrong': 'wrong'}[lab]] += 1
            if lab == 'true':
                o['found_in' if d.at[r.j, 'env'] == 'indoor' else 'found_out'] += 1
    return o


def calibrate(d, bg, keep=None):
    """delta from the grid (most found), theta = largest negative that passes the margin + SAFETY."""
    best = None
    for de in DELTAS:
        m = bg['bound_ok'] & (bg['gap'] >= de)
        if keep is not None:
            m &= bg['uid'].map(keep)
        neg = m & d.loc[bg['j'], 'label'].isin(['wrong', 'control']).to_numpy()
        th = float(bg.loc[neg, 's'].max()) + SAFETY if neg.any() else SAFETY
        f = evaluate(d, bg, th, de, keep)['found']
        if best is None or f > best[2]:
            best = (th, de, f, float(bg.loc[neg, 's'].max()) if neg.any() else 0.0)
    return best


def cmd_table3(a):
    d = load3(a.split, a.spec, a.groups, a.clouds[0], a.grow)
    seq_of = dict(zip(d['uid'], d['sequence']))
    seqs = sorted(set(seq_of.values()))
    n_part = d[~d['orig']].groupby(['form', 'uid']).size()
    L = [f"# Round 9 part 3 ({a.split}): {a.spec}, {a.groups} groups, {a.clouds[0]}, "
         f"{'growing horizon' if a.grow else 'single view'}; partners from the map ({a.partners_spec})", '',
         f"Candidates: {len(d)} ({int((~d['orig']).sum())} partner poses); partner poses per query: median "
         f"{n_part.median() if len(n_part) else 0:.0f}, p90 {n_part.quantile(0.9) if len(n_part) else 0:.0f}, "
         f"queries with partners {len(n_part)} of {d.groupby(['form', 'uid']).ngroups}.", '']
    pl = d[~d['orig']]
    L += ['Partner poses by label: ' + ', '.join(f'{k} {v}' for k, v in pl['label'].value_counts().items()), '',
          '| score | variant | partners (radius, s1 >=) | delta | largest remaining negative | theta | found / near / '
          'wrong | indoor / outdoor found | control | partner answers | leave-one-out: found / near / wrong, control | '
          'per fold: wrong, control, largest negative |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for key in KEYS:
        for variant in ('refuse', 'answer'):
            for radius, pmin in ((0.0, 9.0), (5.0, 0.5), (10.0, 0.5), (10.0, 0.6)):
                if radius == 0.0 and variant == 'answer':
                    continue
                bg = best_and_gap(d, key, variant, radius, pmin)
                th, de, f, nm = calibrate(d, bg)
                o = evaluate(d, bg, th, de)
                tot = dict(found=0, near=0, wrong=0, control=0)
                per = []
                for s in seqs:
                    th_f, de_f, _, nm_f = calibrate(d, bg, keep=lambda u, s=s: seq_of[u] != s)
                    ob = evaluate(d, bg, th_f, de_f, keep=lambda u, s=s: seq_of[u] == s)
                    for k2 in tot:
                        tot[k2] += ob[k2]
                    per.append(f"{ob['wrong']}, {ob['control']}, {nm_f:.2f}")
                pname = 'none' if radius == 0.0 else f'{radius:g} m, {pmin:g}'
                L.append(f"| {key} | {variant} | {pname} | {de:g} | {nm:.3f} | {th:.3f} | {o['found']} / {o['near']} / "
                         f"{o['wrong']} | {o['found_in']} / {o['found_out']} | {o['control']} | {o['partner_answers']} | "
                         f"{tot['found']} / {tot['near']} / {tot['wrong']}, {tot['control']} | {'; '.join(per)} |")
    L += ['', f'Folds: {", ".join(s[11:] for s in seqs)}.', '']
    txt = '\n'.join(L)
    (E.E2E / f"r9p3_{D.stem(a.split, a.spec, a.groups, a.clouds[0])}{'_grow' if a.grow else ''}.md").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['partners', 'score3', 'table3'])
    ap.add_argument('--split', default='tune')
    ap.add_argument('--spec', default='objects+topview@r03')
    ap.add_argument('--groups', type=int, default=50)
    ap.add_argument('--forms', nargs='+', default=['B', 'Bc', 'Bc2'])
    ap.add_argument('--clouds', nargs='+', default=['sub'])
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--grow', action='store_true')
    ap.add_argument('--partners-spec', default='objects+topview@r03', help='spec whose map gave the partners')
    a = ap.parse_args()
    {'partners': cmd_partners, 'score3': cmd_score3, 'table3': cmd_table3}[a.cmd](a)


if __name__ == '__main__':
    main()
