"""Evaluation of the held-out run (agent "fwopp", docs/lidar_fw_opposite.md section 13; one run, frozen values).

The declared variant per scan, in this order:
1. reference: the answer of `ours_gpu_tri_comb` with the object check (its own `localize`, pass `horef`);
2. check: else the hypothesis with the highest score2 among the best 64 (tail order) of the lists with query cap 4,096
   (pass `hod1`, check c1 of `fo_check.py`), if score2 > 161.64 (frozen on the tuning part);
3. two scans: else the check's best hypothesis, if the check's best hypothesis of the latest earlier scan of the same
   drive at least 200 m back by the wheel odometry (at most 300 m) agrees with it after the odometry motion (2 m + 2%
   of the distance, 5 deg). Partners: all scans of the drive (for the opposite drive also the 1,000 tuning scans,
   with the same variant's hypotheses).
Labels (truth; evaluation only): found within 2 m and 5 deg, near within 15 m, wrong place beyond 15 m. Set E is not in
the map: every answer there is a wrong place.

Control (opposite held-out and same direction): the same scans against the map without the objects within 300 m of
their truth. Step 1 is replaced by the engine's decision with the object check on the first 8 groups of the control
lists with the reference values (`horef8-<set>-ctl`; stable choose order, no candidate cap: the reference's own
`localize` cannot run on a reduced map); steps 2 and 3 as above on the control lists. Every acceptance is false.

    env -u PYTHONPATH uv run python scripts/limits/fo_ho_eval.py
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_check_eval as E  # noqa: E402
import fo_lib as L  # noqa: E402

THR = 161.64                 # frozen: threshold of all 1,000 tuning scans and their control (d1, N = 64)
N = 64
D_M, EXTRA_M, TOL_M, TOL_REL, TOL_DEG = 200.0, 100.0, 2.0, 0.02, 5.0
BANDS = [(0, 15), (15, 30), (30, 50), (50, np.inf)]
CLS = ('found', 'near', 'wrong', 'none')


def band(v) -> str:
    for a, b in BANDS:
        if a <= v < b:
            return f'{a}-{b:g} m' if np.isfinite(b) else f'over {a} m'
    return 'n/a'


def best_hyp(tag: str, lists: str, kind: str, in_map: bool, from_N: int = 0):
    """Per scan of a list run: the check's best hypothesis among the first N (score2, pose, planar pose, class)."""
    import pandas as pd
    d = pd.read_csv(L.OUT / 'runs' / f'{lists}.csv')
    Q = {q['uid']: q for q in L.queries(kind)}
    h = E.labelled(E.load_check(tag, lists, N, 'tail', from_N), d, Q, in_map)
    a = E.choose(h, 'score2')
    out = pd.DataFrame(dict(uid=d.uid.values))
    out['score2'] = -np.inf
    out['hyp_cls'] = 'none'
    for c in ('hx', 'hy', 'hz', 'hyaw', 'te', 're'):
        out[c] = np.nan
    idx = a.index.values
    out.loc[idx, 'score2'] = a.score2.values
    out.loc[idx, 'hyp_cls'] = a.cls.values
    out.loc[idx, 'hx'], out.loc[idx, 'hy'], out.loc[idx, 'hz'] = a.tx.values, a.ty.values, a.tz.values
    out.loc[idx, 'hyaw'] = np.arctan2(a.R3.values, a.R0.values)
    out.loc[idx, 'te'], out.loc[idx, 're'] = a.te.values, a.re.values
    return out


def two_scan(df, partners_df, odo, hcols=('hx', 'hy', 'hyaw'), answered_col='answered'):
    """New acceptances of the two-scan rule. ``df``: the reported scans (uid, sequence, lidar_stamp, answered, the
    hypothesis); ``partners_df``: every scan that may be a partner (the same columns; includes df's scans)."""
    from ellipse_recog.limits import scanpair as SP
    allp = partners_df.reset_index(drop=True)
    P = odo.loc[allp.uid, ['x', 'y', 'yaw']].to_numpy()
    part = np.full(len(allp), -1, np.int64)
    for _, g in allp.groupby('sequence'):
        idx = g.index.to_numpy()
        p = SP.partners(g.lidar_stamp.to_numpy(), P[idx, :2], D_M, EXTRA_M, 'past')
        part[idx[p >= 0]] = idx[p[p >= 0]]
    H = allp[list(hcols)].to_numpy(np.float64)
    pos = {u: i for i, u in enumerate(allp.uid)}
    agree = np.zeros(len(df), bool)
    partner = np.full(len(df), '', dtype=object)
    gap = np.full(len(df), np.nan)
    for k, u in enumerate(df.uid):
        i = pos[u]
        j = part[i]
        if j < 0:
            continue
        partner[k] = allp.uid[j]
        phi, d = SP.motion(P[j], P[i])
        gap[k] = float(np.hypot(*d))
        if not df[answered_col].iloc[k]:
            agree[k] = SP.agree(H[j], H[i], phi, d, TOL_M, TOL_REL, TOL_DEG)
    return agree, partner, gap


def check_seconds(tag: str, lists: str) -> tuple[int, float]:
    """(checked hypotheses, seconds) from the logs of fo_check.py."""
    import glob
    h = s = 0
    for f in glob.glob(str(L.OUT / 'logs' / 'check-ho-*.log')):
        for line in open(f):
            m = re.search(r'(\d+) hypotheses -> .*\((\d+) s\)', line)
            if m and line.startswith(f'{lists}:'):
                h += int(m.group(1))
                s += float(m.group(2))
    return h, s


def counts(s) -> str:
    v = s.value_counts()
    return ' / '.join(str(int(v.get(c, 0))) for c in CLS)


def main():
    import pandas as pd
    import fo_decide
    from fo_twoscan import gse_odometry
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['ho', 'sameall', 'gse', 'fn'])
    ap.add_argument('--tags', nargs=3, default=['horef', 'hod1', 'horef8'],
                    help='run tags of the reference, the lists and the reference-value control (a dry test on the '
                         'tuning part uses other tags and --sets tune)')
    ap.add_argument('--out-tag', default='ho')
    a = ap.parse_args()
    odo_fw = pd.read_csv(L.work_root() / 'demos' / 'limits' / 'ls' / 'ls-odo-fw.csv').set_index('uid')
    chance = fo_decide.chance_table()
    lines = ['# Held-out run of the declared variant (docs/lidar_fw_opposite.md, section 13)', '',
             f'Threshold {THR} (frozen), N = {N}. Classes: found / near / wrong place / no answer.', '']
    for kind in a.sets:
        in_map = kind != 'gse'
        tr, tl, t8 = a.tags
        ref = pd.read_csv(L.OUT / 'runs' / f'{tr}-{kind}.csv')
        lst = pd.read_csv(L.OUT / 'runs' / f'{tl}-{kind}.csv')
        assert (ref.uid.values == lst.uid.values).all()
        if kind == 'gse':
            go = gse_odometry()
            meta = go[['uid', 'sequence', 'lidar_stamp']]
            odo = go.set_index('uid')
        else:
            meta = (L.tune_table() if kind == 'tune' else L.ho_table(kind))[['uid', 'sequence', 'lidar_stamp', 's',
                                                                              'near_map_m', 'set']]
            meta = meta[meta.uid.isin(set(ref.uid))]
            odo = odo_fw
        df = meta.merge(ref[['uid', 'ref_cls', 'ref_backend_ms', 'n']], on='uid', how='left')
        assert len(df) == len(ref)
        df = df.merge(lst[['uid', 'ms', 'candidates']].rename(columns={'ms': 'lists_ms'}), on='uid', how='left')
        bh = best_hyp('c1', f'{tl}-{kind}', kind, in_map)
        df = df.merge(bh, on='uid', how='left')
        df['chk_acc'] = df.score2 > THR
        df['single'] = np.where(df.ref_cls != 'none', df.ref_cls, np.where(df.chk_acc, df.hyp_cls, 'none'))
        df['answered'] = df.single != 'none'
        # partners: every scan of the drive (opposite drive: with the tuning scans and their hypotheses)
        part_df = df[['uid', 'sequence', 'lidar_stamp', 'hx', 'hy', 'hyaw']]
        if kind == 'ho':
            tb = best_hyp('c1', 'd1q4k-tune', 'tune', True, from_N=128)
            tt = L.tune_table()[['uid', 'sequence', 'lidar_stamp']].merge(tb, on='uid')
            part_df = pd.concat([part_df, tt[['uid', 'sequence', 'lidar_stamp', 'hx', 'hy', 'hyaw']]],
                                ignore_index=True)
        agree, partner, gap = two_scan(df, part_df, odo)
        df['partner'], df['partner_gap_m'] = partner, gap
        df['two_new'] = agree
        df['full'] = np.where(df.answered, df.single, np.where(agree, df.hyp_cls, 'none'))
        df['step'] = np.where(df.ref_cls != 'none', 'reference',
                              np.where(df.chk_acc, 'check', np.where(agree, 'two scans', 'none')))
        # control
        has_ctl = kind in ('ho', 'sameall', 'tune')
        if has_ctl:
            r8 = fo_decide.evaluate(f'{t8}-{kind}-ctl', f'{kind}-ctl', chance)[['uid', 'count8']]
            df = df.merge(r8.rename(columns={'count8': 'ctl_ref'}), on='uid', how='left')
            bc = best_hyp('c1', f'{tl}-{kind}-ctl', kind, False).rename(
                columns={'score2': 'ctl_score2', 'hx': 'ctl_hx', 'hy': 'ctl_hy', 'hyaw': 'ctl_hyaw'})
            df = df.merge(bc[['uid', 'ctl_score2', 'ctl_hx', 'ctl_hy', 'ctl_hyaw']], on='uid', how='left')
            df['ctl_chk'] = df.ctl_score2 > THR
            df['ctl_answered'] = (df.ctl_ref != 'none') | df.ctl_chk
            cp = df[['uid', 'sequence', 'lidar_stamp', 'ctl_hx', 'ctl_hy', 'ctl_hyaw']]
            if kind == 'ho':
                tc = best_hyp('c1', 'd1q4k-tune-ctl', 'tune', False, from_N=128)
                tc = L.tune_table()[['uid', 'sequence', 'lidar_stamp']].merge(tc, on='uid').rename(
                    columns={'hx': 'ctl_hx', 'hy': 'ctl_hy', 'hyaw': 'ctl_hyaw'})
                cp = pd.concat([cp, tc[['uid', 'sequence', 'lidar_stamp', 'ctl_hx', 'ctl_hy', 'ctl_hyaw']]],
                               ignore_index=True)
            ctl_two, _, _ = two_scan(df, cp, odo, ('ctl_hx', 'ctl_hy', 'ctl_hyaw'), 'ctl_answered')
            df['ctl_two'] = ctl_two
            df['ctl_any'] = df.ctl_answered | df.ctl_two
        if kind != 'gse':
            df['band'] = [band(v) for v in df.near_map_m]
            df['km5'] = (df.s // 5000 * 5).astype(int)
        out = L.TABLES / f'fo-{a.out_tag}-{kind}.csv'
        df.to_csv(out, index=False)
        # ---- summary
        h, sec = check_seconds('c1', f'{tl}-{kind}')
        lines += [f'## {kind} ({len(df)} scans)', '',
                  f'GPU part per scan, median: reference {df.ref_backend_ms.median():.1f} ms + lists '
                  f'{df.lists_ms.median():.1f} ms (p95 {np.nanpercentile(df.lists_ms, 95):.1f}); check '
                  f'{1e3 * sec / max(h, 1):.2f} ms per hypothesis on one CPU thread ({h} hypotheses, {sec:.0f} s), '
                  f'{N * sec / max(h, 1):.2f} s per scan.', '',
                  '| Group | scans | reference | single scan (reference, else check) | full (then two scans) | '
                  'answers from reference / check / two scans | control answers (reference step / check / two scans) |',
                  '|---|---|---|---|---|---|---|']

        def row(name, m):
            g = df[m]
            st = g.step.value_counts()
            ctl = (f"{int((g.ctl_ref != 'none').sum())} / {int(g.ctl_chk.sum())} / {int(g.ctl_two.sum())}"
                   if has_ctl else '-')
            return (f"| {name} | {len(g)} | {counts(g.ref_cls)} | {counts(g.single)} | {counts(g.full)} | "
                    f"{int(st.get('reference', 0))} / {int(st.get('check', 0))} / {int(st.get('two scans', 0))} | {ctl} |")
        lines.append(row('all', np.ones(len(df), bool)))
        if kind != 'gse':
            for a_, b_ in BANDS:
                m = (df.near_map_m >= a_) & (df.near_map_m < b_)
                if m.any():
                    lines.append(row(band(a_), m.values))
            if kind in ('ho', 'sameall'):
                lines += ['', '| per 5 km (s) | scans | reference | single scan | full | from reference / check / two '
                          'scans | control answers |', '|---|---|---|---|---|---|---|']
                for k in sorted(df.km5.unique()):
                    lines.append(row(f'{k}-{k + 5} km', (df.km5 == k).values))
        lines.append('')
        print(f'-> {out}', flush=True)
    (L.OUT / f'fo-{a.out_tag}-summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
