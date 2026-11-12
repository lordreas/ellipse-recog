"""Analysis of the prob_vote.py runs (items L3, L4): vote margins, decisions, thresholds (validation split).

Group classes as in ``scripts/bench/vote_first.py``: true = in-map query and final pose within 2 m and
5 deg; near = in-map within 15 m; false = in-map farther than 15 m, and every group of a not-in-map query
(set E). Found = answered within 15 m (place level); wrong = in-map answer farther than 15 m;
E answered = not-in-map query answered.

Decisions:
- line: highest count, accepted if count >= a + b N (frozen a = 20, b = 0.16; and recalibrated: the line
  with the most best groups at the true pose accepted while it lies at least ``--margin`` times above every
  false group);
- line_cov: the same with the count of per-landmark covariance gates (chi-square 3 dof, 0.99);
- llr: core/decision.py (summed log-likelihood ratio, misses not penalised) for several p_f; threshold
  constant (margin x largest false-group llr) or linear in N (same calibration as the line).

Usage: env -u PYTHONPATH uv run python scripts/core/prob_analyze.py p_count p_cov_lik [--out analysis]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prob_common import IN_MAP, OUT, VF
from ellipse_recog.core import decision as DEC
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.eval import metrics as M

RUNS = OUT / 'runs'


def load(name):
    df = pd.read_json(RUNS / f'{name}.jsonl', lines=True)
    z = np.load(RUNS / f'{name}_matches.npz')
    meta = json.loads((RUNS / f'{name}.meta.json').read_text())
    return df, {k: z[k] for k in z.files}, meta


def classes(df):
    """Per query: arrays of group class codes (2 true, 1 near, 0 false) or None."""
    out = []
    for r in df.itertuples():
        if not isinstance(getattr(r, 'count', None), list) or not len(r.count):
            out.append(None)
            continue
        inmap = r.label in M.IN_MAP
        te, re = np.asarray(r.te), np.asarray(r.re)
        c = np.where(inmap & (te <= 2) & (re <= 5), 2, np.where(inmap & (te <= 15), 1, 0))
        out.append(c)
    return out


def per_group(df, Mt, key_fn):
    """Per query: per-group values from the match arrays (key_fn(d2, ld, lr) -> per-match value)."""
    out = [None] * len(df)
    order = np.argsort(Mt['q'], kind='stable')
    q = Mt['q'][order]
    bounds = np.searchsorted(q, np.arange(len(df) + 1))
    vals = key_fn(Mt['d2'][order].astype(float), Mt['ld'][order].astype(float), Mt['lr'][order].astype(float))
    g = Mt['g'][order]
    for i, r in enumerate(df.itertuples()):
        if not isinstance(getattr(r, 'count', None), list) or not len(r.count):
            continue
        a, b = bounds[i], bounds[i + 1]
        out[i] = np.bincount(g[a:b], weights=vals[a:b], minlength=len(r.count))[:len(r.count)]
    return out


def decide_scores(df, score, cls, thr_fn):
    """Best group by score (ties: votes), accepted if score >= thr_fn(N). Returns a frame of outcomes."""
    rows = []
    for i, r in enumerate(df.itertuples()):
        inmap = r.label in M.IN_MAP
        if score[i] is None:
            rows.append(dict(uid=r.uid, set=r.set, inmap=inmap, ans=False, place=False, true=False, wrong=False,
                             best_cls=-1, s=np.nan, ratio=np.nan, te=np.nan, re=np.nan, n=r.objects, count=0,
                             thr=thr_fn(r.objects), time_ms=1000 * getattr(r, 'backend_s', np.nan)))
            continue
        s = np.asarray(score[i], float)
        v = np.asarray(r.votes, float)
        b = int(np.lexsort((-v, -s))[0])
        ans = bool(s[b] >= thr_fn(r.objects))
        te = r.te[b]
        tg = getattr(r, 'tg', None)
        rows.append(dict(set=r.set, inmap=inmap, ans=ans, place=ans and inmap and te <= 15, true=ans and cls[i][b] == 2,
                         wrong=ans and (not inmap or te > 15), best_cls=int(cls[i][b]), s=s[b],
                         ratio=DEC.second_ratio(s, tg if isinstance(tg, list) else None), uid=r.uid, te=te,
                         re=r.re[b], n=r.objects, count=r.count[b], thr=thr_fn(r.objects),
                         time_ms=1000 * getattr(r, 'backend_s', np.nan)))
    return pd.DataFrame(rows)


def export(out, name, label):
    """One row per query in the common results format (validation = tune part)."""
    d = OUT / 'results'
    d.mkdir(parents=True, exist_ok=True)
    tag = label.replace(' ', '').replace(',', '_').replace('(', '').replace(')', '').replace('.', '')
    pd.DataFrame(dict(query=out.uid, part='tune', set=out.set, in_map=out.inmap, answered=out.ans,
                      found=out.place, at_true_pose=out.true, wrong=out.wrong, te=out.te.where(out.ans), re=out.re.where(out.ans), n=out.n,
                      count=out['count'], score=out.s - out.thr, time_ms=out.time_ms)).to_csv(d / f'{name}__{tag}.csv',
                                                                                             index=False)


def calibrate(df, score, cls, margin):
    """Line a + b N lying at least ``margin`` times above every false group's score, with the most best
    groups at the true pose accepted (exact: for each slope b the smallest admissible a)."""
    fs, fn, bs, bn, btrue = [], [], [], [], []
    for i, r in enumerate(df.itertuples()):
        if score[i] is None:
            continue
        s = np.asarray(score[i], float)
        f = cls[i] == 0
        fs += list(s[f]); fn += [r.objects] * int(f.sum())
        v = np.asarray(r.votes, float)
        b = int(np.lexsort((-v, -s))[0])
        bs.append(s[b]); bn.append(r.objects); btrue.append(cls[i][b] == 2)
    fs, fn, bs, bn, btrue = (np.asarray(v, float) for v in (fs, fn, bs, bn, btrue))
    best = None
    smax = max(bs.max() if len(bs) else 1, 1)
    for slope in np.linspace(0, 2 * smax / max(bn.max(), 1), 401):
        a = float(np.max(margin * fs - slope * fn)) if len(fs) else 0.0
        a = max(a, 0.0)
        acc = int(((bs >= a + slope * bn) & (btrue > 0)).sum())
        if best is None or acc > best[2]:
            best = (a, slope, acc)
    return best


def false_margin(df, score, cls, thr_fn):
    m = np.inf
    for i, r in enumerate(df.itertuples()):
        if score[i] is None:
            continue
        s = np.asarray(score[i], float)[cls[i] == 0]
        if len(s):
            m = min(m, float(np.min(thr_fn(r.objects) / np.maximum(s, 1e-9))))
    return m


def summarise(name, rule, out, thr_desc, margin):
    cells = ' | '.join(f"{int(out[(out.set == s)].place.sum())}/{int((out.set == s).sum())}" for s in IN_MAP)
    n_in = int(out.inmap.sum())
    e = out[~out.inmap]
    return (f'| {name} | {rule} | {thr_desc} | {cells} | {int(out.place.sum())}/{n_in} | {int(out.true.sum())} | '
            f'{int((out.wrong & out.inmap).sum())} | {int(e.ans.sum())}/{len(e)} | {margin:.2f} |')


def vote_margins(df, cls):
    rows = []
    for i, r in enumerate(df.itertuples()):
        if cls[i] is None or r.label not in M.IN_MAP:
            continue
        v, c = np.asarray(r.votes, float), np.asarray(r.count, float)
        t, o = cls[i] == 2, cls[i] == 0
        if not t.any():
            rows.append(dict(set=r.set, has=False))
            continue
        vo = v[o].max() if o.any() else 0.0
        co = c[o].max() if o.any() else 0.0
        rows.append(dict(set=r.set, has=True, vr=v[t].max() / max(vo, 1e-9), cr=c[t].max() / max(co, 1),
                         top=bool(v[t].max() >= v.max())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--margin', type=float, default=1.5)
    ap.add_argument('--pf', type=float, nargs='*', default=[0.4, 0.55, 0.7])
    ap.add_argument('--out', default='analysis')
    ap.add_argument('--csv', action='store_true', help='write one results csv per run and decision')
    ap.add_argument('--fixed', default=None, help='thresholds_<run>.json: apply these instead of calibrating')
    a = ap.parse_args()
    lines = []
    say = lambda s='': (print(s), lines.append(s))
    head = ('| run | decision | threshold | A | B | B2 | C | D | found (place) | at true pose | wrong | E answered | '
            'min ratio threshold / false score |')
    sep = '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    vm_rows, dec_rows, ratios = [], [], []
    for name in a.names:
        df, Mt, meta = load(name)
        cls = classes(df)
        cnt = [None if c is None else np.asarray(r.count, float) for c, r in zip(cls, df.itertuples())]
        # M3: margins of the group at the true pose
        vm = vote_margins(df, cls)
        h = vm[vm.has]
        vm_rows.append(f"| {name} | {meta['gate']} x{meta['inflate'] if meta['gate'] == 'covariance' else ''} | {meta['weight']} | "
                       f"{int(df.candidates.median())} | {len(vm)} | {len(h)} | {int(h.top.sum())} | {h.vr.median():.2f} | "
                       f"{h.vr.quantile(0.1):.2f} | {h.cr.median():.2f} | {h.cr.quantile(0.1):.2f} | "
                       f"{1000 * df.backend_s.median():.0f} |")
        # decisions: (label, scores, threshold rule); rule = (a, b) or None (calibrate on this run)
        fixed = json.loads(Path(a.fixed).read_text()) if a.fixed else {}
        cfg = EngineConfig(dim=3, extra={'count_quantile': 0.99})
        gate = DEC._chi2(0.99, 3)
        ccov = per_group(df, Mt, lambda d2, ld, lr: (d2 <= gate).astype(float))
        rules = [('line, count 0.8 m (frozen)', cnt, (20.0, 0.16)),
                 ('line, count 0.8 m', cnt, fixed.get('line'))]
        has_matches = len(Mt['q']) > 0                    # prob_scale.py runs store no per-match terms
        if has_matches:
            rules.append(('line, count cov. gate 0.99', ccov, fixed.get('line_cov')))
        for pf in (a.pf if has_matches else []):
            cfg.extra['p_found'] = pf
            llr = per_group(df, Mt, lambda d2, ld, lr, cfg=cfg: DEC.match_llr(d2, ld, lr, cfg))
            rules.append((f'llr p_f {pf}, constant', llr, fixed.get(f'llr_{pf}_const', 'const')))
            rules.append((f'llr p_f {pf}', llr, fixed.get(f'llr_{pf}')))
        cal = {}
        for label, sc, rule in rules:
            if rule == 'const':
                fmax = max(float(np.max(v[c == 0])) for v, c in zip(sc, cls) if v is not None and (c == 0).any())
                rule = (a.margin * fmax, 0.0)
            elif rule is None:
                rule = calibrate(df, sc, cls, a.margin)[:2]
            ca, cb = rule
            key = {'line, count 0.8 m': 'line', 'line, count cov. gate 0.99': 'line_cov'}.get(label)
            if key is None and label.startswith('llr'):
                pf = label.split()[2].rstrip(',')
                key = f'llr_{pf}_const' if 'constant' in label else f'llr_{pf}'
            if key:
                cal[key] = [float(ca), float(cb)]
            thr = lambda n, ca=ca, cb=cb: ca + cb * n
            out = decide_scores(df, sc, cls, thr)
            if a.csv:
                export(out, name, label)
            src = 'fixed' if (a.fixed and key in fixed) or 'frozen' in label else 'calibrated'
            dec_rows.append(summarise(name, label, out, f'{ca:.1f} + {cb:.3f} N ({src})', false_margin(df, sc, cls, thr)))
            if label.startswith('llr') and 'constant' not in label:
                r_true = out[out.true].ratio.replace(np.inf, np.nan).median()
                r_tmin = out[out.true].ratio.min()
                r_e = out[~out.inmap].ratio.replace(np.inf, np.nan).median()
                r_emax = out[~out.inmap].ratio.replace(np.inf, np.nan).max()
                ratios.append(f'| {name} | {label} | {r_true:.2f} | {r_tmin:.2f} | {r_e:.2f} | {r_emax:.2f} |')
        (OUT / f'thresholds_{name}.json').write_text(json.dumps(cal, indent=1))
    say('## M3: group at the true pose against the best false group (in-map validation queries)')
    say('| run | lookup | vote weight | candidates median | in-map queries | with a group at the true pose | '
        'that group has the most votes | votes ratio true / best false, median | 10% | count ratio, median | 10% | '
        'back-end ms median (under load) |')
    say('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in vm_rows:
        say(r)
    say(f'\n## Decisions (thresholds with margin {a.margin} over every false group of the same run; validation = tune part)')
    say(head)
    say(sep)
    for r in dec_rows:
        say(r)
    say('\n## Ratio of the best group score to the best group farther than 15 m (diagnostic, not a gate)')
    say('| run | decision | answered at the true pose: median | min | not in map (E): median | max |')
    say('|---|---|---:|---:|---:|---:|')
    for r in ratios:
        say(r)
    scale_rows = []
    for name in a.names:
        df, _, meta = load(name)
        if 's_q' not in df:
            continue
        cls = classes(df)
        cnt = [None if c is None else np.asarray(r.count, float) for c, r in zip(cls, df.itertuples())]
        out = decide_scores(df, cnt, cls, lambda n: 20 + 0.16 * n)
        df = df.assign(ans=out.ans.values, place=out.place.values)
        serr = [abs(r.s_err[int(np.lexsort((-np.asarray(r.votes, float), -np.asarray(r.count, float)))[0])])
                if isinstance(getattr(r, 's_err', None), list) and r.ans else np.nan for r in df.itertuples()]
        ls = np.abs(np.log(df.s_q))
        cells = []
        for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.25)):
            g = df[(ls >= lo) & (ls < hi) & df.label.isin(M.IN_MAP)]
            cells.append(f'{int(g.place.sum())}/{len(g)}')
        scale_rows.append(f"| {name} | {meta.get('mode')} | {meta.get('scale_sigma') if meta.get('mode') == 'term' else '-'} | "
                          f"{int(df.place.sum())}/{int(df.label.isin(M.IN_MAP).sum())} | {' | '.join(cells)} | "
                          f"{np.nanmedian(serr):.4f} | {int(df.candidates.median())} | {int((df.candidates >= 400_000).sum())} | "
                          f"{1000 * df.backend_s.median():.0f} |")
    if scale_rows:
        say('\n## Unknown query scale (frozen line 20 + 0.16 N)')
        say('| run | mode | scale_sigma | found | |log s| < 0.05 | 0.05-0.1 | 0.1-0.15 | 0.15-0.25 | median abs. scale error (answered) | '
            'candidates median | queries at the 400k cap | back-end ms median (under load) |')
        say('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in scale_rows:
            say(r)
    (OUT / f'{a.out}.md').write_text('\n'.join(lines) + '\n')
    print('wrote', OUT / f'{a.out}.md')


if __name__ == '__main__':
    main()
