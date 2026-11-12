"""Prototype, calibration and diagnosis of the vote-first decision (``methods/ours_vote.py``).

``run``: every validation query goes through the stages of ``ours_vote`` (candidates, distinct-pair
votes, B groups, pooled fits, one count per group, final fits); all groups are stored with their
votes, pooled pairs, count and, for scoring only, the errors of their poses against ground truth.
With ``--top8`` the count-top-8 decision of ``scripts/bench/exhaustive_gpu.py`` (counts of every
candidate, then the unchanged acceptance test of ``ours`` on the eight highest) runs on the same
candidates for comparison.

``analyze``: separation of the counts of true groups (final pose within 2 m, 5 deg of the truth),
near groups (in-map, within 15 m but not true) and false groups (in-map farther than 15 m, every
group of the not-in-map set E); the decision with a given acceptance rule; the calibration of the
rule ``count >= a + b N`` with a required margin over every false group, and the likelihood form of
``ExtraVerifier`` for comparison; the queries found by ``ours`` and lost by the vote decision.

``sweep``: one line per stored run under the same decision rule. ``compare``: standard-runner runs
(before and after the common ICP) next to the recorded ``ours`` runs.

Options of ``run``: ``--vote k=v`` (parameters of ``ours_vote``), ``--cap`` (query tuple cap),
``--take k`` (map tuples: 3 of the k nearest per keyframe; the map must be built with
``scripts/bench/tuple_rules.py build``), ``--vote query_take=k`` (query rule, default = map rule),
``--keep f`` (random share f of the query objects, as for camera queries with few objects).

Ground truth is read only to score; the decision never sees it. Only validation queries are loaded.
Times are wall times of this process; on a shared machine record the load (the meta file does).

Usage (repeatable on an idle machine with the same commands):
  env -u PYTHONPATH uv run python scripts/bench/vote_first.py run --name v8_unw --top8     # frozen configuration
  env -u PYTHONPATH uv run python scripts/bench/vote_first.py run --name b16 --vote groups=16
  env -u PYTHONPATH uv run python scripts/bench/vote_first.py analyze --name v8_unw --plot
  env -u PYTHONPATH uv run python scripts/bench/vote_first.py sweep v8_unw b16
  env -u PYTHONPATH uv run python scripts/bench/vote_first.py compare vote-val
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, load_results, map_workdir
from ellipse_recog.geometry import rotation_angle_deg
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS, decide

REPO = Path(__file__).resolve().parents[2]
OUT = work_root() / 'bench' / 'vote'
REF_RUNS = [f'imp17-ours_refit_p06_polish-{s}' for s in ('ab', 'c', 'de')]
REF_METHOD = 'ours_refit_p06_polish'
SETS = ['A', 'B', 'B2', 'C', 'D', 'E']


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        out[k] = json.loads(v) if v not in ('true', 'false') else v == 'true'
    return out


def load_refs(sets, split='validation'):
    ref = pd.concat([load_results(work_root() / 'runs' / r) for r in REF_RUNS]).drop_duplicates(['method', 'uid'], keep='last')
    ref = ref[(ref.method == REF_METHOD) & ref.set.isin(sets) & (ref.split == split)]
    return ref.reset_index(drop=True)


def errors(R, t, gt):
    te = np.linalg.norm(t - gt[:3, 3], axis=-1)
    re = np.array([rotation_angle_deg(r.T @ gt[:3, :3]) for r in R.reshape(-1, 3, 3)]).reshape(te.shape)
    return te, re


def load_method(config: Path, name: str, vote: dict, spatial: dict, extra: dict):
    cfg = RunConfig.load(config)
    params = dict(cfg.methods[name])
    params.pop('method', None)
    params['vote'] = {**params.get('vote', {}), **vote}
    params['spatial'] = {**params.get('spatial', {}), **spatial}
    params.update(extra)
    m = make_method('ours_vote', params)
    wd = map_workdir(m, cfg.map_split, work_root())
    if not (wd / '.built').exists():
        raise SystemExit(f'map {wd} is not built')
    t0 = time.perf_counter()
    m.load_map(wd)
    print(f'map {wd.name}: {len(m.index.xy)} objects, {len(m.index.tuples)} tuples; loaded in {time.perf_counter() - t0:.1f} s',
          flush=True)
    return m


def top8_decision(m, x, cand, objects):
    """The count-top-8 decision of the exhaustive benchmark on the same candidates."""
    from ellipse_recog.methods.ours import _RecordingVerifier
    from ellipse_recog.tuplehash.budget import ComputeBudget
    import torch
    R, t, qv, mv = cand
    sc = m.cfg
    P = RunConfig.load(REPO / 'configs/boreas/main.toml').methods['ours']     # acceptance test of `ours`
    xq = torch.as_tensor(x, device='cuda')
    counts = objects.counts(R, t, xq, qv, mv)
    trials = len(x) - 4
    gate = max(sc.min_extra, math.ceil(sc.min_fraction * trials))
    order = torch.argsort(counts, descending=True, stable=True)[:8]
    order = order[counts[order] >= gate].cpu().numpy()
    Rn, tn, qn, mn = (v.cpu().numpy() for v in (R, t, qv, mv))
    ver = _RecordingVerifier(m.index, x, sc, density=P.get('density', 0.05), p_hit=P['p_hit'], refit=P['refit'],
                             polish=P['polish'])
    for i in order:
        pred = ver.check(Rn[i:i + 1], tn[i:i + 1], qn[i:i + 1], mn[i:i + 1], ComputeBudget(None))
        if pred is not None:
            return pred
    return None


def load_state():
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = '?'
    return f"load {open('/proc/loadavg').read().split()[0]}, GPU {gpu}"


def cmd_run(a):
    import torch
    from ellipse_recog.gpu.torch_ops import sync
    vote = parse_kv(a.vote)
    extra = {}
    if a.cap:
        extra['query_cap'] = a.cap
    if a.take:
        extra['tuple_take'] = a.take
        extra['record_bytes_per_point'] = a.record_bytes
    m = load_method(a.config, a.method, vote, parse_kv(a.spatial), extra)
    eng = m.engine
    ref = load_refs(a.sets)
    if a.limit:
        ref = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(a.limit, len(g))).astype(int)] for _, g in ref.groupby('set')])
    rng = np.random.default_rng(a.seed)
    rows = []
    todo = list(ref.itertuples())
    print(f'{len(todo)} queries; {load_state()}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for k, r in enumerate([todo[0]] + todo):                       # first query twice: warm-up
        path = m.extract.path(r.uid)
        if not path.exists():
            continue
        lm = Landmarks.load(path)
        x = lm.xyz.astype(np.float64)
        if a.keep < 1:                                             # thinned query objects (camera-like)
            x = x[np.sort(rng.choice(len(x), max(int(round(a.keep * len(x))), 0), replace=False))]
        gt = np.asarray(r.gt).reshape(4, 4)
        row = dict(uid=r.uid, set=r.set, label=r.label, objects=len(x), gt=gt.ravel().tolist(), ref_ok=r.status == 'ok',
                   ref_te=r.te, ref_re=r.re, ref_backend_s=r.backend_s)
        if len(x) < m.desc.points + m.cfg.min_extra:
            if k:
                rows.append(row)
            continue
        t0 = sync()
        pool = m.pool(x, None, m.desc, m.cfg, 'geometry')
        t1 = time.perf_counter()
        res = eng.run(x, pool, timed=True, keep_candidates=a.top8)
        best, score = decide(res, m.params['vote'])
        t2 = time.perf_counter()
        row.update({k2: res[k2] for k2 in ('tuples', 'probes', 'candidates', 'fits', 'groups')},
                   pool_s=t1 - t0, backend_s=t2 - t0, **res.get('timing', {}))
        if res.get('groups'):
            te, re = errors(res['R'], res['t'], gt)
            tp, rp = errors(res['R_pool'], res['t_pool'], gt)
            row.update(votes=res['votes'].tolist(), pairs=res['pairs'].tolist(), count=res['count'].tolist(),
                       te=te.tolist(), re=re.tolist(), te_pool=tp.tolist(), re_pool=rp.tolist(),
                       best=-1 if best is None else best, score=score)
        if a.top8 and 'cand' in res:
            t3 = sync()
            pred = top8_decision(m, x, res['cand'], eng.objects)
            row['top8_s'] = time.perf_counter() - t3 + res['timing']['candidates_s'] + (t1 - t0)
            row['top8_ok'] = pred is not None
            if pred is not None:
                te8, re8 = errors(pred['rotation'][None], pred['translation'][None], gt)
                row.update(top8_te=float(te8[0]), top8_re=float(re8[0]))
        if k:
            rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(todo)}; {load_state()}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.attrs = {}
    meta = dict(name=a.name, vote=m.params['vote'], cap=m.params['query_cap'], take=m.params['tuple_take'],
                hash_radius=eng.hash_radius, keep=a.keep, map_tuples=int(len(m.index.tuples)),
                peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                peak_gpu_reserved_mb=torch.cuda.max_memory_reserved() / 2 ** 20, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                machine=load_state())
    df.to_json(OUT / f'{a.name}.jsonl', orient='records', lines=True)
    (OUT / f'{a.name}.meta.json').write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, default=str))
    summary(df, m.params['vote'])


# ---- analysis ------------------------------------------------------------------------------------
IN_TRUE = dict(te=2.0, re=5.0)        # a group "at the true pose": final pose within 2 m and 5 deg


def groups_table(df):
    """One row per group: count, n, votes, pairs, errors and class: true (at the true pose), near
    (in-map, within 15 m but not true), false (in-map farther than 15 m, and every group of set E)."""
    rows = []
    for r in df.itertuples():
        if not isinstance(getattr(r, 'count', None), list):
            continue
        for g, (c, v, p, te, re) in enumerate(zip(r.count, r.votes, r.pairs, r.te, r.re)):
            inmap = r.label in M.IN_MAP
            cls = 'true' if inmap and te <= IN_TRUE['te'] and re <= IN_TRUE['re'] else ('near' if inmap and te <= 15 else 'false')
            rows.append(dict(uid=r.uid, set=r.set, group=g, count=c, n=r.objects, votes=v, pairs=p, te=te, re=re, cls=cls))
    return pd.DataFrame(rows)


def best_groups(df):
    """The group the decision would take in every query (highest count, ties by votes) and its class."""
    d = df[df['count'].apply(lambda v: isinstance(v, list) and len(v) > 0)].copy()
    inmap = d.label.isin(M.IN_MAP)
    d['bi'] = [int(np.lexsort((-np.asarray(v), -np.asarray(c)))[0]) for c, v in zip(d['count'], d.votes)]
    d['bc'] = [c[b] for c, b in zip(d['count'], d.bi)]
    d['bte'] = [t[b] for t, b in zip(d.te, d.bi)]
    d['bre'] = [r[b] for r, b in zip(d.re, d.bi)]
    d['btrue'] = inmap & (d.bte <= IN_TRUE['te']) & (d.bre <= IN_TRUE['re'])
    d['bfalse'] = ~inmap | (d.bte > 15)
    return d


def decide_all(df, params):
    """Apply the decision of the method to stored groups."""
    out = []
    for r in df.itertuples():
        if not isinstance(getattr(r, 'count', None), list) or not len(r.count):
            out.append((None, np.nan, np.nan))
            continue
        res = dict(groups=len(r.count), count=np.asarray(r.count), votes=np.asarray(r.votes), n=r.objects)
        best, _ = decide(res, params)
        out.append((best, r.te[best] if best is not None else np.nan, r.re[best] if best is not None else np.nan))
    d = df.copy()
    d['ans'] = [o[0] is not None for o in out]
    d['ans_te'] = [o[1] for o in out]
    d['ans_re'] = [o[2] for o in out]
    return d


def rates(d, col_ok, col_te, col_re):
    ok = d[col_ok].fillna(False).astype(bool) if col_ok in d else pd.Series(False, index=d.index)
    te, re = d[col_te].astype(float), d[col_re].astype(float)
    inmap = d.label.isin(M.IN_MAP)
    place = ok & (te <= 15)
    fine = ok & (te <= 0.25) & (re <= 2)
    wrong = ok & inmap & ~(te <= 15)
    absent = ok & ~inmap
    return place, fine, wrong, absent


def summary(df, params, out=print):
    d = decide_all(df, params)
    rows = []
    out('| set | n | found place (%): ours / top-8 / vote | (0.25 m, 2 deg) before ICP (%): ours / top-8 / vote | '
        'wrong or not-in-map accepted: ours / top-8 / vote | back-end ms median (max): ours / top-8 / vote |')
    out('|---|---:|---|---|---|---|')
    for s in SETS:
        g = d[d.set == s]
        if g.empty:
            continue
        cells = []
        for ok, te, re, ts in (('ref_ok', 'ref_te', 'ref_re', 'ref_backend_s'), ('top8_ok', 'top8_te', 'top8_re', 'top8_s'),
                               ('ans', 'ans_te', 'ans_re', 'backend_s')):
            if ok not in g:
                cells.append(None)
                continue
            place, fine, wrong, absent = rates(g, ok, te, re)
            t = 1000 * g[ts].astype(float)
            cells.append((place.mean(), fine.mean(), int(wrong.sum() + absent.sum()), t.median(), t.max(), int(place.sum())))
        f = lambda i, fmt: ' / '.join('-' if c is None else fmt(c[i], c) for c in cells)
        out(f'| {s} | {len(g)} | {f(0, lambda v, c: f"{100 * v:.0f}")} | {f(1, lambda v, c: f"{100 * v:.0f}")} | '
            f'{f(2, lambda v, c: str(v))} | {f(3, lambda v, c: f"{v:.0f} ({c[4]:.0f})")} |')
        rows.append(dict(set=s, n=len(g), **{f'{k}_{i}': (c[j] if c else None) for i, c in zip(('ours', 'top8', 'vote'), cells)
                                                for j, k in enumerate(('place', 'fine', 'wrong', 'med_ms', 'max_ms', 'found'))}))
    return d, pd.DataFrame(rows)


def margin(G, params):
    """Smallest ratio threshold / count over the false groups (> 1: every false group is below)."""
    F = G[G.cls == 'false']
    thr = params['accept_count'] + params['accept_slope'] * F.n.to_numpy()
    return float((thr / np.maximum(F['count'].to_numpy(), 1)).min()) if len(F) else np.inf


def calibrate(G, B, margins=(1.0, 1.3, 1.5), out=print):
    """Linear rule count >= a + b N: for every required margin over the false groups, the (a, b)
    that accepts the most best groups at the true pose; and the log-likelihood form for comparison."""
    F = G[G.cls == 'false']
    rows = []
    for a in np.arange(0, 41, 1.0):
        for b in np.arange(0, 0.301, 0.01):
            m = float(((a + b * F.n.to_numpy()) / np.maximum(F['count'].to_numpy(), 1)).min())
            acc = B.bc >= a + b * B.objects
            rows.append(dict(a=a, b=round(b, 2), margin=round(m, 3), true=int((acc & B.btrue).sum()),
                             near=int((acc & ~B.btrue & ~B.bfalse).sum()), false=int((acc & B.bfalse).sum()),
                             **{s: int((acc & B.btrue & (B.set == s)).sum()) for s in SETS[:5]}))
    R = pd.DataFrame(rows)
    out(f'best group at the true pose in {int(B.btrue.sum())} of {int(B.label.isin(M.IN_MAP).sum())} in-map queries')
    out('| margin over every false group | a | b | accepted at the true pose | A | B | B2 | C | D | near | false |')
    out('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for mm in margins:
        r = R[R.margin >= mm].sort_values(['true', 'margin'], ascending=False).iloc[0]
        out(f'| {mm} ({r.margin:.2f}) | {r.a:.0f} | {r.b:.2f} | {r.true} | {r.A} | {r.B} | {r.B2} | {r.C} | {r.D} | {r.near} | {r.false} |')
    p0 = -math.expm1(-0.05 * 4 / 3 * math.pi * 0.8 ** 3)
    out(f'\nlog-likelihood form of ExtraVerifier (density 0.05, radius 0.8 m, p0 = {p0:.3f}); threshold set from the false groups')
    out('| p_hit | margin | log threshold | accepted at the true pose | false accepted |')
    out('|---:|---:|---:|---:|---:|')
    for p in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        lh, lm = math.log(p / p0), math.log((1 - p) / (1 - p0))
        for mm in margins[1:2]:
            T = float(((mm * F['count']) * (lh - lm) + F.n * lm).max())
            acc = B.bc * lh + (B.objects - B.bc) * lm >= T
            out(f'| {p} | {mm} | {T:.1f} | {int((acc & B.btrue).sum())} | {int((acc & B.bfalse).sum())} |')
    lh, lm = math.log(0.6 / p0), math.log(0.4 / (1 - p0))
    acc = (B.bc * lh + (B.objects - B.bc) * lm >= math.log(1e9)) & (B.bc >= np.maximum(4, np.ceil(0.15 * B.objects)))
    out(f'| 0.6 | (as ours: log 1e9, 15%) | 20.7 | {int((acc & B.btrue).sum())} | {int((acc & B.bfalse).sum())} |')
    return R


def cmd_analyze(a):
    df = pd.read_json(OUT / f'{a.name}.jsonl', lines=True)
    meta = json.loads((OUT / f'{a.name}.meta.json').read_text())
    params = {**VOTE_DEFAULTS, **{k: v for k, v in meta['vote'].items() if k in VOTE_DEFAULTS}, **parse_kv(a.vote)}
    print(f"# {a.name}: {json.dumps(meta, default=str)}\n# decision: count >= {params['accept_count']} + "
          f"{params['accept_slope']} N\n")
    d, _ = summary(df, params)
    G = groups_table(df)
    G.to_csv(OUT / f'{a.name}_groups.csv', index=False)
    B = best_groups(df)
    print(f'\nseparation (count of matched objects at the pooled pose); margin of the rule over every false group: '
          f'{margin(G, params):.2f}')
    for cls in ('true', 'near', 'false'):
        g = G[G.cls == cls]
        print(f'  {cls:5s} groups {len(g):5d}: count median {g["count"].median():.0f}, 99th pct {g["count"].quantile(.99):.0f}, '
              f'max {g["count"].max():.0f}; votes median {g.votes.median():.0f}, max {g.votes.max():.0f}')
    bt = B[B.btrue]
    print(f'  best group at the true pose ({len(bt)} queries): count min {bt.bc.min()}, 5th pct {bt.bc.quantile(.05):.0f}, '
          f'median {bt.bc.median():.0f}')
    G['nb'] = pd.cut(G.n, [0, 50, 100, 150, 200, 250, 300, 400])
    tab = G.groupby(['nb', 'cls'], observed=False)['count'].max().unstack()
    print('\nlargest count per class and number of query objects:\n' + tab.to_string())
    print('\nhighest false groups:\n' + G[G.cls == 'false'].sort_values('count', ascending=False).head(6)[
        ['uid', 'set', 'group', 'count', 'n', 'votes', 'pairs', 'te', 're']].to_string())
    print()
    calibrate(G, B)
    lost = d[d.ref_ok & (d.ref_te <= 15) & ~(d.ans & (d.ans_te <= 15))]
    print(f'\nqueries found by ours and lost by the vote decision: {len(lost)}')
    for r in lost.itertuples():
        if isinstance(r.count, list) and len(r.count):
            gi = int(np.lexsort((-np.asarray(r.votes), -np.asarray(r.count)))[0])
            tr = [i for i, (te, re) in enumerate(zip(r.te, r.re)) if te <= 2 and re <= 5]
            thr = params['accept_count'] + params['accept_slope'] * r.objects
            print(f'  {r.set} {r.uid} N={r.objects} candidates={r.candidates} votes={r.votes[:4]} counts={r.count[:8]} '
                  f'threshold={thr:.0f} groups at the true pose={tr} best={gi} (te {r.te[gi]:.1f} m) ours inliers? te={r.ref_te:.2f}')
        else:
            print(f'  {r.set} {r.uid} N={r.objects} no groups')
    if a.plot:
        plot_separation(G, params, OUT / f'{a.name}_separation.png')


def cmd_sweep(a):
    """One line per stored run under the same decision rule."""
    print('| run | A | B | B2 | C | D | wrong | E accepted | (0.25 m, 2 deg) A/B/B2/C/D | margin | back-end ms median / max | '
          'candidates median | peak GPU MB allocated / reserved |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|')
    for name in a.names:
        df = pd.read_json(OUT / f'{name}.jsonl', lines=True)
        meta = json.loads((OUT / f'{name}.meta.json').read_text())
        params = {**VOTE_DEFAULTS, **{k: v for k, v in meta['vote'].items() if k in VOTE_DEFAULTS}, **parse_kv(a.vote)}
        d = decide_all(df, params)
        place, fine, wrong, absent = rates(d, 'ans', 'ans_te', 'ans_re')
        cell = lambda v: ' | '.join(f'{100 * v[d.set == s].mean():.0f}' for s in SETS[:5])
        t = 1000 * d.backend_s.astype(float)
        print(f'| {name} | {cell(place)} | {int(wrong.sum())} | {int(absent.sum())} | '
              f'{"/".join(f"{100 * fine[d.set == s].mean():.0f}" for s in SETS[:5])} | {margin(groups_table(df), params):.2f} | '
              f'{t.median():.0f} / {t.max():.0f} | {d.candidates.median():.0f} | {meta.get("peak_gpu_mb", 0):.0f} / {meta.get("peak_gpu_reserved_mb", 0):.0f} |')


def cmd_compare(a):
    """Standard-runner results (before and after the common ICP) next to the recorded ``ours`` runs."""
    runs = pd.concat([load_results(work_root() / 'runs' / r) for r in a.runs])
    ref = pd.concat([load_results(work_root() / 'runs' / r) for r in REF_RUNS])
    ref = ref[ref.method == REF_METHOD]
    df = pd.concat([runs, ref]).drop_duplicates(['method', 'uid'], keep='first')
    df = df[df.split == a.split]
    print(f'split {a.split}; cells before / after ICP; wrong = in-map answers farther than 15 m; '
          'E = not-in-map queries answered; back-end ms: answered / in map without answer / not in map (median, max)')
    print('| method | set | n | place | (0.5 m, 5 deg) | (0.25 m, 2 deg) | wrong | E answered | back-end ms |')
    print('|---|---|---:|---|---|---|---:|---:|---|')
    for meth, g0 in df.groupby('method', sort=False):
        for s in SETS:
            g = g0[g0.set == s]
            if g.empty:
                continue
            cell = lambda lv: f'{100 * M.correct(g, lv).mean():.0f} / {100 * M.correct(g, lv, True).mean():.0f}'
            ok = g.status == 'ok'
            te = pd.to_numeric(g.te, errors='coerce')
            wrong = int((ok & g.label.isin(M.IN_MAP) & ~(te <= 15)).sum())
            absent = int((ok & ~g.label.isin(M.IN_MAP)).sum())
            t = 1000 * g.backend_s.astype(float)
            parts = []
            for sel in (ok, ~ok & g.label.isin(M.IN_MAP), ~ok & ~g.label.isin(M.IN_MAP)):
                parts.append(f'{t[sel].median():.0f} ({t[sel].max():.0f})' if sel.any() else '-')
            n_in = int(g.label.isin(M.IN_MAP).sum())
            place = cell('place') if n_in else '-'
            print(f'| {meth} | {s} | {len(g)} | {place} | {cell("0.5m5d") if n_in else "-"} | '
                  f'{cell("0.25m2d") if n_in else "-"} | {wrong} | {absent} | {" / ".join(parts)} |')


def plot_separation(G, params, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for cls, col, mk in (('false', '#888888', '.'), ('near', '#e69f00', 'x'), ('true', '#0072b2', 'o')):
        g = G[G.cls == cls]
        ax.scatter(g.n, g['count'], s=8, c=col, marker=mk, label=f'{cls} ({len(g)})', alpha=.6)
    n = np.arange(0, G.n.max() + 1)
    ax.plot(n, params['accept_count'] + params['accept_slope'] * n, 'k-', lw=1,
            label=f"accept: count >= {params['accept_count']:.0f} + {params['accept_slope']:.2f} N")
    ax.set_xlabel('query objects N')
    ax.set_ylabel('matched objects at the pooled pose')
    ax.set_title('groups of the validation queries (A B B2 C D E)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--name', required=True)
    r.add_argument('--config', type=Path, default=REPO / 'configs/boreas/vote.toml')
    r.add_argument('--method', default='ours_vote')
    r.add_argument('--vote', nargs='*', help='vote parameters, k=v')
    r.add_argument('--spatial', nargs='*', help='spatial parameters, k=v (hash_radius has its own vote key)')
    r.add_argument('--sets', nargs='*', default=SETS)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--cap', type=int, default=0, help='query tuple cap (default: the method value)')
    r.add_argument('--take', type=int, default=0, help='tuple rule: 3 of the `take` nearest (map and query)')
    r.add_argument('--record-bytes', type=int, default=200000)
    r.add_argument('--keep', type=float, default=1.0, help='random share of query objects kept')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--top8', action='store_true')
    z = sub.add_parser('analyze')
    z.add_argument('--name', required=True)
    z.add_argument('--vote', nargs='*', help='decision parameters to try, k=v')
    z.add_argument('--plot', action='store_true')
    c = sub.add_parser('compare')
    c.add_argument('runs', nargs='+', help='run directories under WORK_ROOT/runs')
    c.add_argument('--split', default='validation')
    w = sub.add_parser('sweep')
    w.add_argument('names', nargs='+')
    w.add_argument('--vote', nargs='*', help='decision parameters, k=v')
    a = ap.parse_args()
    {'run': cmd_run, 'analyze': cmd_analyze, 'sweep': cmd_sweep, 'compare': cmd_compare}[a.cmd](a)


if __name__ == '__main__':
    main()
