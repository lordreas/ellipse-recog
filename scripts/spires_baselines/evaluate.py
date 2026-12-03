"""Evaluation of the baselines (docs/spires_baselines.md, sections 2.3 and 3). The only reader of ground truth.

  evaluate.py thresholds                 accept threshold per method and cloud from the tuning runs (own + control)
  evaluate.py tables [--splits tune val] tables (RUNS/tables_<split>.md) and the precision-recall figure
  evaluate.py ours                       precision-recall inputs of our rows from the stored result files

Place: a view is correct if its viewpoint is within 5 m (3D) of the true sensor position. Pose: found = within 2 m
and 5 deg; wrong place = beyond 15 m; near = between. Threshold: an answer is accepted if its score is above the
highest score of a wrong place on the tuning queries and of an answer on the tuning control queries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from common import B

PLACE_M, FOUND_M, FOUND_DEG, WRONG_M = 5.0, 2.0, 5.0, 15.0
METHODS = ('sc', 'std', 'btc', 'bevplace', 'egonn', 'kiss')
NAMES = {'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC', 'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'kiss': 'KISS-Matcher',
         'ours': 'ours (single view)', 'ours_win': 'ours (rolling window, 4 submaps)',
         'ours_grow': 'ours (growing horizon, 60 m)'}
OURS = B.OUT / 'e2e'
OURS_DET = 'objects'          # lead decision of 2026-12-02 evening (the scale space ss_tsdf@D030 is dropped)
THR = C.RUNS / 'thresholds.json'


def name(row: str) -> str:
    """Display name of a row: 'm' or 'm:acc' (accumulated query); suffixes _cpp, _ft, _gpu, @tag."""
    m, _, acc = row.partition(':')
    base, _, tag = m.partition('@')
    b = base.replace('_cpp', '').replace('_ft', '').replace('_gpu', '')
    s = NAMES.get(b, b)
    s += ' (C++, stored map features)' if '_cpp' in base else ''
    s += ' (fine-tuned)' if base.endswith('_ft') else ''
    s += ' (graphics processor)' if base.endswith('_gpu') else ''
    s += f' [{tag}]' if tag else ''
    return s + (f', accumulated {acc}' if acc else '')


def load(split, method, cloud, form) -> pd.DataFrame | None:
    """Result rows of a run; ``method`` may be 'm:acc'. Fine-tuned rows (_ft) on tuning: the held-out part only."""
    m, _, acc = method.partition(':')
    p = C.RUNS / split / f'{m}_{cloud}_{form}{"_" + acc if acc else ""}.jsonl'
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])
    if split == 'tune' and m.split('@')[0].endswith('_ft'):
        hold = set(C.ft_split().query("part == 'hold'")['uid'])
        d = d[d['uid'].isin(hold)].reset_index(drop=True)
    return d


_T = None


def truth():
    global _T
    if _T is None:
        _T = B.truth()
        f = C.BENCH / 'fair' / 'truth.npz'                  # fair test (Bodleian Library 02)
        if f.exists():
            z = np.load(f)
            _T.update(dict(zip(z['uid'].tolist(), z['T'])))
    return _T


def score_rows(d: pd.DataFrame) -> pd.DataFrame:
    """Per query: pose errors of the answer, distance of the ranked views to the truth (own site only)."""
    from ellipse_recog.geometry import pose_errors
    T = truth()
    eyes = {s: C.eyes(s) for s in (*C.SITES, C.FAIR_SITE)}
    te, re, dv = [], [], []
    for r in d.itertuples():
        Tg = T[r.uid]
        e = None if r.est is None or (isinstance(r.est, float) and np.isnan(r.est)) else np.asarray(r.est).reshape(4, 4)
        a, b = pose_errors(e, Tg)
        te.append(a)
        re.append(b)
        cand = r.cand if isinstance(r.cand, list) else []
        dv.append(np.linalg.norm(eyes[r.map_site][cand] - Tg[:3, 3], axis=1) if (cand and r.form == 'own')
                  else np.zeros(0))
    d = d.copy()
    d['te'], d['re'], d['dv'] = te, re, dv
    d['score'] = pd.to_numeric(d['score'], errors='coerce')
    d['has'] = np.isfinite(d['te']) & d['score'].notna()
    return d


def classes(d: pd.DataFrame, thr: float) -> pd.Series:
    acc = d['has'] & (d['score'] > thr)
    if (d['form'] == 'control').all():
        return pd.Series(np.where(acc, 'wrong', 'none'), index=d.index)
    found = acc & (d['te'] <= FOUND_M) & (d['re'] <= FOUND_DEG)
    wrong = acc & (d['te'] > WRONG_M)
    return pd.Series(np.select([found, wrong, acc], ['found', 'wrong', 'near'], 'none'), index=d.index)


def fnw(c: pd.Series) -> str:
    return f"{(c == 'found').sum()} / {(c == 'near').sum()} / {(c == 'wrong').sum()}"


def cmd_thresholds(a):
    out = {}
    for m in (a.rows or METHODS):
        for cloud in ('scan', 'sub'):
            own, ctl = load('tune', m, cloud, 'own'), load('tune', m, cloud, 'control')
            if own is None or ctl is None:
                continue
            own, ctl = score_rows(own), score_rows(ctl)
            bad = pd.concat([own.loc[own['has'] & (own['te'] > WRONG_M), 'score'], ctl.loc[ctl['has'], 'score']])
            thr = float(bad.max()) if len(bad) else -np.inf
            c = classes(own, thr)
            out[f'{m}_{cloud}'] = dict(threshold=thr, tune=fnw(c), wrong_own=int((own['has'] & (own['te'] > WRONG_M)).sum()),
                                       control_answers=int(ctl['has'].sum()))
            print(f'{m} {cloud}: threshold {thr:.4g}; tuning at the threshold {fnw(c)} ({len(own)} queries)', flush=True)
    old = json.loads(THR.read_text()) if THR.exists() else {}
    old.update(out)
    THR.write_text(json.dumps(old, indent=1))


# ---- ours (stored result files of docs/spires_tls_bench.md) ----------------------------------------------------------
def ours_frame(split: str, cloud: str = 'sub', det: str = OURS_DET) -> pd.DataFrame:
    """Score = count / max(count far, 1) of the first hypothesis where log10 NFA < -2 (else none); correct place =
    first hypothesis within 5 m (horizontal, as stored); control: every answer is false."""
    rows = []
    for form in ('B', 'Bc'):
        p = OURS / split / f'{det}_{cloud}_{form}_ours_gpu_tri_comb.jsonl'
        d = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])
        cnt = pd.to_numeric(d['count'], errors='coerce')
        far = pd.to_numeric(d['count_far'], errors='coerce').fillna(0)
        nfa = pd.to_numeric(d['log10_nfa'], errors='coerce')
        sc = np.where(cnt.notna() & (cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan)
        top = pd.to_numeric(d['top_dist'], errors='coerce') if 'top_dist' in d else pd.Series(np.nan, index=d.index)
        rows.append(pd.DataFrame(dict(uid=d['uid'], env=d['env'], form='own' if form == 'B' else 'control',
                                      score=sc, correct=(top <= PLACE_M).to_numpy() if form == 'B' else False,
                                      accepted=d['est'].notna())))
    return pd.concat(rows, ignore_index=True)


# ---- precision-recall --------------------------------------------------------------------------------------------------
def pr_curve(score: np.ndarray, correct: np.ndarray, n_pos: int):
    """Precision and recall over thresholds (answered = score >= t); ties form one step."""
    ok = np.isfinite(score)
    s, c = score[ok], correct[ok].astype(bool)
    if not len(s):
        e = np.zeros(0)
        return e, e, e, e
    order = np.argsort(-s, kind='stable')
    s, c = s[order], c[order]
    tp, fp = np.cumsum(c), np.cumsum(~c)
    last = np.r_[s[1:] != s[:-1], True]                 # end of each group of equal scores
    tp, fp, ts = tp[last], fp[last], s[last]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    return ts, prec, rec, fp


def pr_metrics(prec, rec, fp) -> dict:
    if not len(prec):
        return dict(f1=0.0, ap=0.0, r100=0.0)
    f1 = np.max(np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0))
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    r100 = float(rec[fp == 0].max()) if (fp == 0).any() else 0.0
    return dict(f1=float(f1), ap=ap, r100=r100)


def baseline_pr(split, m, cloud):
    own, ctl = load(split, m, cloud, 'own'), load(split, m, cloud, 'control')
    if own is None or ctl is None:
        return None
    own, ctl = score_rows(own), score_rows(ctl)
    s = np.r_[np.where(own['has'], own['score'], np.nan), np.where(ctl['has'], ctl['score'], np.nan)]
    c = np.r_[(own['te'] <= PLACE_M).to_numpy(), np.zeros(len(ctl), bool)]
    return pr_curve(s.astype(float), c, len(own))


def ours_grow_frame(split: str, cloud: str = 'sub', det: str = OURS_DET) -> pd.DataFrame:
    """Our growing horizon (spires_tls_bench.md section 16; L_max 60 m, d 10 m): first hypothesis of every query from
    e2e/seq/<split>_<det>_<cloud>_<B|Bc>_win_r7grow.pkl; score as ours_frame; correct = within 5 m (3D)."""
    T = truth()
    rows = []
    for form in ('B', 'Bc'):
        d = pd.read_pickle(OURS / 'seq' / f'{split}_{det}_{cloud}_{form}_win_r7grow.pkl')
        d = d[(d['L'] == 60.0) & (d['d'] == 10.0)]
        cnt = pd.to_numeric(d['count'], errors='coerce')
        far = pd.to_numeric(d['count_far'], errors='coerce').fillna(0)
        nfa = pd.to_numeric(d['log10_nfa'], errors='coerce')
        sc = np.where(cnt.notna() & (cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan)
        ok = []
        for r in d.itertuples():
            if form == 'Bc' or not isinstance(r.t, list):
                ok.append(False)
                continue
            ok.append(np.linalg.norm(np.asarray(r.t) - T[r.uid][:3, 3]) <= PLACE_M)
        rows.append(pd.DataFrame(dict(uid=d['uid'].to_numpy(), form='own' if form == 'B' else 'control', score=sc,
                                      correct=np.asarray(ok), accepted=d['accepted'].to_numpy())))
    return pd.concat(rows, ignore_index=True)


def ours_pr(split, cloud='sub', grow=False):
    f = ours_grow_frame(split, cloud) if grow else ours_frame(split, cloud)
    own = f['form'] == 'own'
    return pr_curve(f['score'].to_numpy(float), (f['correct'] & own).to_numpy(), int(own.sum()))


# ---- tables -------------------------------------------------------------------------------------------------------------
def map_memory(m: str, cloud: str, site: str) -> str:
    """Size of what the method keeps of the map for localisation (MB); STD / BTC: descriptors built by the runner
    from the stored clouds (count only, plus the clouds on disk)."""
    m = m.split(':')[0]
    kind = m.split('@')[0]
    wd = C.BASE / 'maps' / m / f'{site}_{cloud}'
    if not wd.exists():
        return '-'
    if kind.startswith('bevplace'):
        z = np.load(wd / 'bevplace.npz')
        return f"{sum(z[k].nbytes for k in ('G', 'kp', 'desc', 'off', 'poses')) / 1e6:.1f}"
    if kind in ('std', 'btc'):
        n = wd / 'native_info.json'
        cl = sum(f.stat().st_size for f in (wd / 'clouds').glob('*.bin')) / 1e6
        return f"{json.loads(n.read_text())['descriptors']:,} desc. ({cl:.0f} MB clouds)" if n.exists() else '-'
    f = 'sc.npy' if kind == 'sc' else 'egonn.npz' if kind.startswith('egonn') else 'map.npy'
    return f'{(wd / f).stat().st_size / 1e6:.1f}'


def _med(x):
    x = pd.to_numeric(pd.Series(x), errors='coerce').dropna()
    return f'{1e3 * x.median():.1f}' if len(x) else '-'


def cmd_tables(a):
    thr = json.loads(THR.read_text())
    for split in a.splits:
        out = [f'# Baselines, split {split}', '']
        hdr = ('| method | cloud | recall@1 / @5 (5 m) | at the threshold: all | indoor | outdoor | control answers '
               '| every answer: all | found: median error (m, deg) |')
        out += ['## Place and pose (found / near / wrong place)', '', hdr, '|---|---|---|---|---|---|---|---|---|']
        bound = None
        prs = {}
        times = ['', '## Time per query (median, ms) and map', '',
                 '| method | cloud | descriptor | retrieval | pose | whole call | map build, CC / KC / OQ (s) | '
                 'map kept for localisation, CC / KC / OQ (MB) |', '|---|---|---|---|---|---|---|---|']
        for m in (a.rows or METHODS):
            for cloud in ('scan', 'sub'):
                own, ctl = load(split, m, cloud, 'own'), load(split, m, cloud, 'control')
                if own is None:
                    continue
                own = score_rows(own)
                t = thr.get(f'{m}_{cloud}', {}).get('threshold', np.nan)
                c = classes(own, t)
                call = classes(own, -np.inf)
                r1 = np.mean([len(x) > 0 and x[0] <= PLACE_M for x in own['dv']])
                r5 = np.mean([len(x) > 0 and (x[:5] <= PLACE_M).any() for x in own['dv']])
                has5 = own['dv'].map(len).max() >= 5
                ind, outd = own['env'] == 'indoor', own['env'] == 'outdoor'
                ctl_n = '-' if ctl is None else f"{(classes(score_rows(ctl), t) == 'wrong').sum()} of {len(ctl)}"
                f = own[call == 'found']
                err = f"{f['te'].median():.2f}, {f['re'].median():.2f} ({len(f)})" if len(f) else '-'
                out.append(f"| {name(m)} | {cloud} | {('-' if m.startswith('kiss') else f'{100 * r1:.1f}')} / {(f'{100 * r5:.1f}' if has5 else '-')} | "
                           f"{fnw(c)} ({len(own)}) | {fnw(c[ind])} | {fnw(c[outd])} | {ctl_n} | {fnw(call)} | {err} |")
                if bound is None:
                    T = truth()
                    d = [np.linalg.norm(C.eyes(r.site) - T[r.uid][:3, 3], axis=1).min() for r in own.itertuples()]
                    bound = 100 * np.mean(np.asarray(d) <= PLACE_M)
                cost = [json.loads(p.read_text()) if p.exists() else None
                        for p in (C.RUNS / 'maps' / f'{m.split(":")[0]}_{cloud}_{s}.json' for s in C.SITES)]
                nat = [C.BASE / 'maps' / m.split(':')[0] / f'{s}_{cloud}' / 'native_info.json' for s in C.SITES]
                bld = ' / '.join('-' if x is None else (f"{x['build_s']:.1f}" + (
                    f" + {json.loads(n.read_text())['native_build_s']:.1f}" if n.exists() else '')) for x, n in zip(cost, nat))
                mem = ' / '.join(map_memory(m, cloud, s) for s in C.SITES)
                tot = own['t_native'] if m.split('@')[0] in ('std', 'btc') else own['wall_s']
                desc = None if m == 'kiss' else own.get('t_desc')     # kiss: features of both clouds in one call
                times.append(f"| {name(m)} | {cloud} | {_med(desc)} | {_med(own.get('t_retr'))} | "
                             f"{_med(own.get('t_pose'))} | {_med(tot)} | {bld} | {mem} |")
                if ctl is not None:
                    prs[(m, cloud)] = baseline_pr(split, m, cloud)
        out.insert(2, f'Queries with a viewpoint within 5 m: {bound:.1f}% (upper bound of recall@N).')
        out.insert(3, '')
        # ours
        out += ['', '## Precision-recall (place within 5 m; own and control queries)', '',
                '| method | cloud | maximum F1 | average precision | recall at 100% precision |', '|---|---|---|---|---|']
        for cloud in ('scan', 'sub'):
            key = 'ours_grow' if a.ours == 'grow' else 'ours'
            prs[(key, cloud)] = ours_pr(split, cloud, grow=a.ours == 'grow')
        for (m, cloud), v in prs.items():
            if v is None:
                continue
            k = pr_metrics(*v[1:])
            out.append(f"| {name(m)} | {cloud} | {k['f1']:.3f} | {k['ap']:.3f} | {100 * k['r100']:.1f}% |")
        out += times
        out += falloff(split, thr)
        txt = '\n'.join(out) + '\n'
        (C.RUNS / f'tables_{split}{a.out}.md').write_text(txt)
        print(txt)
        plot_pr(prs, split, out=a.out)


BINS = ((0.0, 2.0), (2.0, 5.0), (5.0, np.inf))


def falloff(split: str, thr: dict) -> list[str]:
    """Found share at the threshold by the distance of the query to the nearest viewpoint of the grid."""
    T = truth()
    out = ['', '## Found at the threshold by distance to the nearest viewpoint (% of the queries in the bin)', '',
           '| method | cloud | ' + ' | '.join(f'{a:g}-{b:g} m' for a, b in BINS) + ' |', '|---|---|---|---|---|']
    Q = C.queries(split)
    near = {r.uid: np.linalg.norm(C.eyes(r.site) - T[r.uid][:3, 3], axis=1).min() for r in Q.itertuples()}
    counts = [sum(a <= v < b for v in near.values()) for a, b in BINS]
    out.append('| queries | | ' + ' | '.join(str(n) for n in counts) + ' |')
    rows = []
    for cloud in ('scan', 'sub'):
        p = OURS / split / f'{OURS_DET}_{cloud}_B_ours_gpu_tri_comb.jsonl'
        d = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])
        f = d['est'].notna() & (pd.to_numeric(d['te']) <= FOUND_M) & (pd.to_numeric(d['re']) <= FOUND_DEG)
        rows.append(('ours', cloud, dict(zip(d['uid'], f))))
    for m in (ROWS or METHODS):
        for cloud in ('scan', 'sub'):
            own = load(split, m, cloud, 'own')
            if own is None or f'{m}_{cloud}' not in thr:
                continue
            own = score_rows(own)
            rows.append((m, cloud, dict(zip(own['uid'], classes(own, thr[f'{m}_{cloud}']['threshold']) == 'found'))))
    for m, cloud, f in rows:
        cells = []
        for a, b in BINS:
            us = [u for u, v in near.items() if a <= v < b]
            cells.append(f'{100 * np.mean([bool(f.get(u, False)) for u in us]):.1f}' if us else '-')
        out.append(f'| {name(m)} | {cloud} | ' + ' | '.join(cells) + ' |')
    return out


def plot_pr(prs, split, cloud='sub', out=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for (m, c), v in prs.items():
        if c != cloud or v is None or not len(v[1]):
            continue
        _, prec, rec, _ = v
        label = name(m).replace(' (C++, stored map features)', ' (C++)').replace('ours (', 'ours, objects (')
        ax.plot(np.r_[0, rec], np.r_[prec[0] if len(prec) else 1, prec], label=label, lw=1.6,
                color='black' if m.startswith('ours') else None)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.set_title(f'Precision-recall, {"sequence rows" if "seq" in out else "single view"}, 1 s submaps, {"validation" if split == "val" else "tuning"}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    f = C.RUNS / f'pr_{split}_{cloud}{out}.png'
    fig.savefig(f, dpi=150, bbox_inches='tight')
    print(f'figure {f}')


def cmd_ours(a):
    for split in ('tune', 'val'):
        for cloud in ('scan', 'sub'):
            f = ours_frame(split, cloud)
            own = f[f['form'] == 'own']
            ctl = f[f['form'] == 'control']
            acc = own['score'] >= 3
            print(f"{split} {cloud}: accepted at ratio 3: {int(acc.sum())} (stored decision {int(own['accepted'].sum())}), "
                  f"correct among them {int((acc & own['correct']).sum())}; control accepted {int((ctl['score'] >= 3).sum())} "
                  f"(stored {int(ctl['accepted'].sum())})")


def cmd_search(a):
    """Round 2, item 3: per STD / BTC configuration on the tuning submaps, found / near / wrong at its own zero-wrong
    threshold, every answer, control answers."""
    out = ['| configuration | threshold | at the threshold | every answer | control answers (every answer) |',
           '|---|---|---|---|---|']
    res = []
    for f in sorted((C.RUNS / 'tune').glob('*@*_sub_own.jsonl')):
        m = f.name[:-len('_sub_own.jsonl')]
        own, ctl = load('tune', m, 'sub', 'own'), load('tune', m, 'sub', 'control')
        if ctl is None:
            continue
        own, ctl = score_rows(own), score_rows(ctl)
        bad = pd.concat([own.loc[own['has'] & (own['te'] > WRONG_M), 'score'], ctl.loc[ctl['has'], 'score']])
        thr = float(bad.max()) if len(bad) else -np.inf
        c = classes(own, thr)
        res.append(((c == 'found').sum(), m, thr, fnw(c), fnw(classes(own, -np.inf)), int(ctl['has'].sum())))
    for n, m, thr, f1, f2, k in sorted(res, key=lambda x: (x[1].split('@')[0], -x[0])):
        out.append(f'| {m} | {thr:.4g} | {f1} | {f2} | {k} |')
    txt = '\n'.join(out) + '\n'
    (C.RUNS / 'search_tune.md').write_text(txt)
    print(txt)


ROWS: list = []


def main():
    global ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['thresholds', 'tables', 'ours', 'search'])
    ap.add_argument('--splits', nargs='+', default=['tune', 'val'])
    ap.add_argument('--rows', nargs='+', default=[], help="row names, e.g. kiss_cpp sc:acc60 bevplace_ft")
    ap.add_argument('--out', default='', help='suffix of the table and figure files')
    ap.add_argument('--ours', default='single', choices=['single', 'grow'], help='our row in the precision-recall')
    a = ap.parse_args()
    ROWS = a.rows
    {'thresholds': cmd_thresholds, 'tables': cmd_tables, 'ours': cmd_ours, 'search': cmd_search}[a.cmd](a)


if __name__ == '__main__':
    main()
