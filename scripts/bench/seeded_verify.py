"""Can the object count of the vote-first decision verify a BEVPlace++ pose?

The pose that BEVPlace++ (``bevplace_top50``) returned for a query (column ``est`` of its recorded
rows; a method output, no ground truth) is treated as one more group of the vote-first engine: the
query objects are associated with map objects at that pose in fixed passes (nearest map object within
4 m, then 0.8 m twice; one-to-one, closest query object per map object; one rigid fit per pass), the
objects are counted once at the fitted pose (0.8 m), the frozen line ``count >= 20 + 0.16 N`` decides,
and the output pose is the fit on the counted matches plus one refit within 0.4 m (as ``ours_vote``).
Processor prototype (numpy, k-d tree); the GPU engine would treat it as one more group.

Then the combination "answer of ``ours_vote`` if it has one, else the verified BEVPlace++ pose" is
scored per set from the recorded runs, next to ``ours_vote``, ``ours_vote_dense`` and ``bevplace_top50``
at its threshold of 27 inliers; and the mean / median time with BEVPlace++ run only for queries
without an ``ours_vote`` answer. Ground truth is used only to score.

Usage (repeats the whole study; the second command compares the registered ``ours_two_stage`` runs):
  env -u PYTHONPATH uv run python scripts/bench/seeded_verify.py
  env -u PYTHONPATH uv run python scripts/bench/seeded_verify.py --splits validation test --runs twostage-val-c twostage-val-abd twostage-val-e twostage-test-ab twostage-test-c twostage-test-de
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, load_results, map_workdir
from ellipse_recog.geometry import pose_errors
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.landmarks.map import LandmarkMap
from ellipse_recog.tuplehash.index import fit_rigid

REPO = Path(__file__).resolve().parents[2]
OUT = work_root() / 'bench' / 'seeded'
RUNS = work_root() / 'runs'
SPLITS = {
    'validation': dict(bev=['bevplace-val'], vote=['vote-val'], dense=['vote-dense-val']),
    'test': dict(bev=['bevplace-test-abb2', 'bevplace-test-c', 'bevplace-test-de', 'bevplace-test-e'],
                 vote=['vote-test-ab', 'vote-test-c', 'vote-test-de'],
                 dense=['vote-dense-test-ab', 'vote-dense-test-c', 'vote-dense-test-de']),
}
SETS = ['A', 'B', 'B2', 'C', 'D', 'E']
BEV_THRESHOLD = 27          # inliers; the operating threshold of bevplace_top50 (results document)
T_KERNEL_S, T_BEV_S = 0.0024, 0.042   # ours_vote kernel version and BEVPlace++ (idle machine; from the lead)


def matches(tree, xy, p, radius):
    """Unique pairs (query, map) within ``radius`` at the moved query points ``p``; closest query per map object."""
    d, nn = tree.query(p, distance_upper_bound=radius)
    ok = np.flatnonzero(np.isfinite(d))
    ok = ok[np.argsort(d[ok], kind='stable')]
    _, first = np.unique(nn[ok], return_index=True)
    q = ok[first]
    return q, nn[q]


def verify(x, T, tree, xy, radii=(4.0, 0.8, 0.8), radius=0.8, final_radius=0.4):
    """Seeded group: passes from the seed pose, one count, output pose. Returns count, pose, pairs per pass."""
    R, t = T[:3, :3], T[:3, 3]
    npairs = []
    for r in radii:
        q, m = matches(tree, xy, x @ R.T + t, r)
        npairs.append(len(q))
        if len(q) < 3:
            return 0, None, npairs
        R, t, _ = fit_rigid(x[q], xy[m])
    q, m = matches(tree, xy, x @ R.T + t, radius)
    count = len(q)
    if count >= 3:
        R, t, _ = fit_rigid(x[q], xy[m])
        res = np.linalg.norm(x[q] @ R.T + t - xy[m], axis=1)
        keep = res <= final_radius
        if keep.sum() >= 6:
            R, t, _ = fit_rigid(x[q][keep], xy[m][keep])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return count, out, npairs


def load_runs(names, method=None):
    df = pd.concat([load_results(RUNS / n) for n in names])
    if method:
        df = df[df.method == method]
    return df.drop_duplicates('uid', keep='last').set_index('uid')


def seeded_table(split, radii_list, extract, tree, xy):
    bev = load_runs(SPLITS[split]['bev'], 'bevplace_top50')
    bev = bev[bev.split == split]
    rows = []
    for uid, r in bev.iterrows():
        row = dict(uid=uid, set=r['set'], label=r['label'], bev_ok=r.status == 'ok', bev_score=r.score, bev_te=r.te, bev_re=r.re)
        if r.status != 'ok' or r['est'] is None:
            rows.append(row)
            continue
        lm = Landmarks.load(extract.path(uid))
        x = lm.xyz.astype(np.float64)
        gt = np.asarray(r['gt']).reshape(4, 4)
        T = np.asarray(r['est'], float).reshape(4, 4)
        row['n'] = len(x)
        for tag, radii in radii_list:
            t0 = time.perf_counter()
            c, Tv, npairs = verify(x, T, tree, xy, radii)
            dt = time.perf_counter() - t0
            te, re = pose_errors(Tv, gt) if Tv is not None else (np.inf, np.inf)
            row.update({f'{tag}_count': c, f'{tag}_pairs0': npairs[0], f'{tag}_te': te, f'{tag}_re': re,
                        f'{tag}_s': dt, f'{tag}_est': None if Tv is None else Tv.ravel().tolist()})
        rows.append(row)
    return pd.DataFrame(rows)


def pct(v):
    return f'{100 * v:.0f}' if np.isfinite(v) else '-'


def report_seeded(df, tag, a=20.0, b=0.16, out=print):
    d = df[df.bev_ok].copy()
    d['line'] = a + b * d.n
    d['ratio'] = d[f'{tag}_count'] / d.line
    inmap = d.label.isin(M.IN_MAP)
    d['cls'] = np.where(~inmap, 'not in map', np.where(d.bev_te <= 15, 'correct (<= 15 m)', 'wrong (> 15 m)'))
    d['pass'] = d.ratio >= 1
    out(f'\n### passes {tag}: count / line ratio of the seeded group, by class of the BEVPlace++ pose')
    out('| class | n | ratio median | ratio 90th pct | ratio max | passes the line |')
    out('|---|---:|---:|---:|---:|---:|')
    for cls, g in d.groupby('cls'):
        out(f'| {cls} | {len(g)} | {g.ratio.median():.2f} | {g.ratio.quantile(.9):.2f} | {g.ratio.max():.2f} | {int(g["pass"].sum())} |')
    corr = d[d.cls.str.startswith('correct')]
    fine_bev = (corr.bev_te <= 0.25) & (corr.bev_re <= 2)
    acc = corr[corr['pass']]
    fine_v = (acc[f'{tag}_te'] <= 0.25) & (acc[f'{tag}_re'] <= 2)
    fine_b = (acc.bev_te <= 0.25) & (acc.bev_re <= 2)
    out(f'correct BEVPlace++ poses accepted: {len(acc)} of {len(corr)}; of the accepted, within (0.25 m, 2 deg) before ICP: '
        f'verified pose {int(fine_v.sum())}, BEVPlace++ pose {int(fine_b.sum())} (all correct BEVPlace++ poses: '
        f'{int(fine_bev.sum())} of {len(corr)}); accepted with error > 2 m after verification: '
        f'{int((acc[f"{tag}_te"] > 2).sum())}')
    false_max = d[~d.cls.str.startswith('correct')].ratio.max()
    true_r = corr.ratio
    out(f'largest ratio of a wrong or not-in-map pose: {false_max:.2f}; correct poses with ratio >= 1.5 x that: '
        f'{int((true_r >= 1.5 * false_max).sum())} of {len(corr)}')
    return d


def combine(split, df, tag, out=print):
    """Answer of ours_vote if any, else the verified BEVPlace++ pose; also with ours_vote_dense first."""
    vote = load_runs(SPLITS[split]['vote'], 'ours_vote')
    dense = load_runs(SPLITS[split]['dense'], 'ours_vote_dense')
    bev = df.set_index('uid')
    bev['verified'] = bev.bev_ok & (bev[f'{tag}_count'] >= 20 + 0.16 * bev.n)
    vote, dense = vote[vote.split == split], dense[dense.split == split]
    uids = bev.index
    lab = bev.label
    res = {}

    def place(ok, te):
        return ok & (te <= 15)

    v_ok = (vote.status == 'ok').reindex(uids, fill_value=False)
    v_te = pd.to_numeric(vote.te, errors='coerce').reindex(uids)
    v_re = pd.to_numeric(vote.re, errors='coerce').reindex(uids)
    d_ok = (dense.status == 'ok').reindex(uids, fill_value=False)
    d_te = pd.to_numeric(dense.te, errors='coerce').reindex(uids)
    d_re = pd.to_numeric(dense.re, errors='coerce').reindex(uids)
    b_ok = bev.bev_ok & (bev.bev_score >= BEV_THRESHOLD)
    b_te = bev.bev_te
    s_ok, s_te = bev.verified, bev[f'{tag}_te']
    b_re, s_re = bev.bev_re, bev[f'{tag}_re']
    res['ours_vote'] = (v_ok, v_te, v_re)
    res['ours_vote_dense'] = (d_ok, d_te, d_re)
    res[f'bevplace_top50 (>= {BEV_THRESHOLD} inliers)'] = (b_ok, b_te, b_re)
    res['BEVPlace++ verified alone'] = (s_ok, s_te, s_re)
    res['ours_vote, else verified BEVPlace++'] = (v_ok | s_ok, v_te.where(v_ok, s_te), v_re.where(v_ok, s_re))
    res['ours_vote_dense, else verified BEVPlace++'] = (d_ok | s_ok, d_te.where(d_ok, s_te), d_re.where(d_ok, s_re))
    out(f'\n### {split}: found place (%) per set; wrong = in-map answers farther than 15 m; E = not-in-map answered (passes {tag})')
    out('| method | ' + ' | '.join(SETS[:5]) + ' | in-map found | wrong | E answered | (0.25 m, 2 deg) before ICP, A/B/B2/C/D |')
    out('|---|' + '---:|' * 8 + '---|')
    rows = []
    for name, (ok, te, re) in res.items():
        inm = lab.isin(M.IN_MAP)
        p = place(ok, te)
        fine = ok & (te <= 0.25) & (re <= 2)
        cells = ' | '.join(pct(p[(bev.set == s)].mean()) for s in SETS[:5])
        wrong = int((ok & inm & ~(te <= 15)).sum())
        absent = int((ok & ~inm).sum())
        out(f'| {name} | {cells} | {int(p[inm].sum())} of {int(inm.sum())} | {wrong} | {absent} of {int((~inm).sum())} | '
            + '/'.join(pct(fine[bev.set == s].mean()) for s in SETS[:5]) + ' |')
        rows.append(dict(method=name, found=int(p[inm].sum()), wrong=wrong, absent=absent))
    inm = lab.isin(M.IN_MAP)
    only = inm & ~place(v_ok, v_te) & (b_te <= 15)
    only_thr = inm & ~place(v_ok, v_te) & place(b_ok, b_te)
    miss = inm & ~place(v_ok, v_te) & (b_te <= 15) & ~s_ok
    for u in (miss.index[miss] if split == 'validation' else []):     # single queries: validation only
        out(f'  correct BEVPlace++ pose not verified: {u} set {bev.set[u]} N {bev.n[u]:.0f} count {bev[f"{tag}_count"][u]} '
            f'line {20 + 0.16 * bev.n[u]:.0f} BEVPlace++ error {b_te[u]:.2f} m {b_re[u]:.2f} deg, {bev.bev_score[u]:.0f} inliers')
    out(f'in-map queries not found by ours_vote whose BEVPlace++ pose is correct (<= 15 m): {int(only.sum())}; of them '
        f'verified: {int((only & s_ok).sum())}; found by bevplace_top50 at its threshold and not by ours_vote: '
        f'{int(only_thr.sum())}, of them verified: {int((only_thr & s_ok).sum())}; neither ours_vote nor a correct '
        f'BEVPlace++ pose: {int((inm & ~place(v_ok, v_te) & ~(b_te <= 15)).sum())}')
    # time: ours_vote kernel for every query, BEVPlace++ and the seeded group only without an ours_vote answer
    need = ~v_ok
    t_seed = bev[f'{tag}_s'].fillna(0)
    per = T_KERNEL_S + need * (T_BEV_S + t_seed)
    out(f'\ntime ({split}): BEVPlace++ needed for {int(need.sum())} of {len(need)} queries ({100 * need.mean():.1f}%; '
        f'in map {100 * need[lab.isin(M.IN_MAP)].mean():.1f}%, not in map {100 * need[~lab.isin(M.IN_MAP)].mean():.1f}%); '
        f'per query with {1000 * T_KERNEL_S:.1f} ms for ours_vote, {1000 * T_BEV_S:.0f} ms for BEVPlace++ and the '
        f'measured seeded group (processor prototype, median {1000 * t_seed[need].median():.2f} ms): mean '
        f'{1000 * per.mean():.1f} ms, median {1000 * per.median():.1f} ms, 90th percentile {1000 * per.quantile(.9):.1f} ms')
    return pd.DataFrame(rows)


def offline_answers(split, first):
    """Per query of the offline study: answered (bool), and from which stage, for 'vote' or 'dense' first."""
    df = pd.read_json(OUT / f'seeded_{split}.jsonl', lines=True).set_index('uid')
    first_runs = load_runs(SPLITS[split][first], 'ours_vote' if first == 'vote' else 'ours_vote_dense')
    first_runs = first_runs[first_runs.split == split]
    s1 = (first_runs.status == 'ok').reindex(df.index, fill_value=False)
    s2 = df.bev_ok & (df.p4_count >= 20 + 0.16 * df.n)
    return pd.DataFrame({'s1': s1, 's2': ~s1 & s2, 'set': df.set})


def report_runs(split, run_ids, out=print):
    """Standard-runner rows of the two-stage methods against the offline study, per set and per stage."""
    df = pd.concat([load_results(RUNS / r) for r in run_ids])
    df = df[df.split == split]
    for method, first in (('ours_two_stage', 'vote'), ('ours_two_stage_dense', 'dense')):
        g = df[df.method == method].drop_duplicates('uid', keep='last').set_index('uid')
        if g.empty:
            continue
        stage = g.apply(lambda r: 1 if r.status == 'ok' and r.t_stage2_s == 0 else (2 if r.status == 'ok' else 0), axis=1)
        off = offline_answers(split, first).reindex(g.index)
        out(f'\n## {method}, {split} ({len(g)} queries; runs {", ".join(run_ids)})')
        out('| set | n | place before / after ICP | (0.25 m, 2 deg) before / after | wrong | not-in-map answered | '
            'answered by stage 1 / stage 2 | offline: stage 1 / stage 2 |')
        out('|---|---:|---|---|---:|---:|---|---|')
        for s in SETS:
            q = g[g.set == s]
            if q.empty:
                continue
            inm = q.label.isin(M.IN_MAP)
            cell = lambda lv: (f'{100 * M.correct(q, lv).mean():.1f} / {100 * M.correct(q, lv, True).mean():.1f}' if inm.any() else '-')
            ok = q.status == 'ok'
            te = pd.to_numeric(q.te, errors='coerce')
            o = off.loc[q.index]
            out(f'| {s} | {len(q)} | {cell("place")} | {cell("0.25m2d")} | {int((ok & inm & ~(te <= 15)).sum())} | '
                f'{int((ok & ~inm).sum())} | {int((stage[q.index] == 1).sum())} / {int((stage[q.index] == 2).sum())} | '
                f'{int(o.s1.sum())} / {int(o.s2.sum())} |')
        inm = g.label.isin(M.IN_MAP)
        found = (g.status == 'ok') & (pd.to_numeric(g.te, errors='coerce') <= 15)
        off_found = off.s1 | off.s2
        out(f'in-map found {int(found[inm].sum())} of {int(inm.sum())} (offline {int(off_found[inm].sum())}); wrong '
            f'{int(((g.status == "ok") & inm & ~found).sum())}; not-in-map answered {int(((g.status == "ok") & ~inm).sum())} of '
            f'{int((~inm).sum())}')
        diff = (g.status == 'ok') != off_found
        st = (stage == 1) != off.s1
        out(f'queries whose answer / no answer differs from the offline study: {int(diff.sum())}; whose answering stage '
            f'differs: {int(st.sum())}')
        if split == 'validation':
            for u in g.index[diff | st]:
                r = g.loc[u]
                out(f'  {u} set {r.set}: online stage {stage[u]} status {r.status}; offline stage 1 {bool(off.s1[u])} '
                    f'stage 2 {bool(off.s2[u])}')
        bt = 1000 * g.backend_s.astype(float)
        out('back-end ms (median / 99th percentile / maximum):')
        for name, sel in (('answered by stage 1', stage == 1), ('answered by stage 2', stage == 2),
                          ('no answer, in map', (stage == 0) & inm), ('no answer, not in map', (stage == 0) & ~inm),
                          ('all', stage >= 0)):
            if sel.any():
                v = bt[sel]
                out(f'  {name} (n = {int(sel.sum())}): {v.median():.1f} / {v.quantile(.99):.1f} / {v.max():.1f}')
        for col in ('t_frontend_s', 't_stage1_s', 't_bevplace_s', 't_verify_s', 't_stage2_s'):
            v = 1000 * g[col].astype(float)
            ran = v[stage != 1] if col in ('t_bevplace_s', 't_verify_s', 't_stage2_s') else v
            out(f'  {col} (where run, n = {len(ran)}): {ran.median():.2f} / {ran.quantile(.99):.2f} / {ran.max():.2f}')
        out(f'  mean back-end over all queries: {bt.mean():.1f} ms; share that ran stage 2: {100 * (stage != 1).mean():.1f}%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='*', default=['validation', 'test'])
    ap.add_argument('--runs', nargs='*', help='standard-runner runs of the two-stage methods: compare only')
    a = ap.parse_args()
    if a.runs:
        for split in a.splits:
            report_runs(split, a.runs)
        return
    cfg = RunConfig.load(REPO / 'configs/boreas/vote.toml')
    params = dict(cfg.methods['ours_vote'])
    params.pop('method')
    m = make_method('ours_vote', params)                     # map folder and object cache only; no GPU
    lm = LandmarkMap.load(map_workdir(m, cfg.map_split, work_root()) / 'landmarks.npz')
    xy = lm.xyz.astype(np.float64)
    tree = cKDTree(xy)
    OUT.mkdir(parents=True, exist_ok=True)
    radii_list = [('p4', (4.0, 0.8, 0.8)), ('p8', (8.0, 0.8, 0.8))]
    for split in a.splits:
        df = seeded_table(split, radii_list, m.extract, tree, xy)
        df.to_json(OUT / f'seeded_{split}.jsonl', orient='records', lines=True)
        print(f'\n## {split}: {len(df)} BEVPlace++ rows, {int(df.bev_ok.sum())} answered')
        for tag, _ in radii_list:
            report_seeded(df, tag)
        for tag, _ in radii_list:
            combine(split, df, tag)


if __name__ == '__main__':
    main()
