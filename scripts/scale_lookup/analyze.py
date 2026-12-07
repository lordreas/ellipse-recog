"""Tables of the size bench (docs/scale_lookup.md) from the runs of bench.py (ground truth: the evaluation files only).

  analyze.py table [--qset Q] [--variants a,b] [--steps own,10,...]   found / time / counts per step and variant
  analyze.py stages [--qset Q] [--variant V]                         median ms per stage and the counts per step
  analyze.py laws [--qset Q] [--variant V]                           log-log slope against the map km per quantity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402

STAGES = ('pool_s', 'desc_s', 'select_s', 'lookup_s', 'fit_vote_s', 'vote_s', 'pool_pairs_s', 'pooled_fit_s',
          'regroup_s', 'group_s', 'transfer_s', 'lmrule_s')


def own_km(qs):
    import mapsize as Ms
    q = B.QSETS[qs]
    D = B.source(qs)
    import data as Dm
    kf = Dm.keyframes(D.poses(q['mseq']), B.map_frames(qs), 2.0)
    return Ms.path_km(D.poses(q['mseq'])[kf])


def step_km(qs, step, okm):
    s = step[2:] if step.startswith('o_') else step
    if s == 'own':
        return okm
    if s.startswith('x'):
        return float(s.lstrip('xm'))
    return okm + float(s.lstrip('m'))


def load(qs, step, v):
    f = B.OUT / 'runs' / qs / step / f'{B.fname(v)}.jsonl'
    if not f.exists():
        return None, None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return rows, json.loads(f.with_suffix('.meta.json').read_text())


def true_rank(qs, rows):
    """Oracle (ground truth): rank of the first stored group within 5 m of the truth (position), -1 if none in the
    stored 10; for the positives only."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    out = []
    for r in rows:
        k = idx[r['frame']]
        if z['dist'][k] >= 5 or not r.get('g_t'):
            continue
        d = np.linalg.norm(np.asarray(r['g_t'])[:, :3] - z['T'][k][:3, 3], axis=1)
        hit = np.flatnonzero(d <= 5)
        out.append(int(hit[0]) if len(hit) else -1)
    return np.asarray(out)


def summary(qs, step, v):
    rows, meta = load(qs, step, v)
    if rows is None:
        return None
    c = B.classify(qs, rows, step.lstrip('o_').startswith('x'))
    tb = np.array([r['timing'].get('backend_s', r['wall_s']) for r in rows]) * 1e3
    tw = np.array([r['wall_s'] for r in rows]) * 1e3
    cnt = lambda k: np.array([r['counts'].get(k, 0) for r in rows], float)  # noqa: E731
    tr = true_rank(qs, rows)
    return dict(c, n=len(rows), ms=float(np.median(tw)), ms_p90=float(np.percentile(tw, 90)), ms_mean=float(tw.mean()),
                eng=float(np.median(tb)), cand=float(np.median(cnt('candidates'))),
                exam=float(np.median(cnt('examined'))), exam_all=float(np.median(cnt('examined_all'))),
                rank0=int((tr == 0).sum()), rank_any=int((tr >= 0).sum()), npos_rank=len(tr),
                gpu=meta.get('gpu_peak_gb', 0.0), host=meta.get('host_peak_gb', 0.0), triples=meta['map']['triples'],
                repeats=meta.get('repeats', 0),
                steps=float(np.mean([r.get('anytime_steps', 1) for r in rows])))


def steps_of(qs, given):
    if given:
        return given.split(',')
    d = B.OUT / 'runs' / qs
    return sorted([p.name for p in d.iterdir() if p.is_dir()], key=lambda s: (s.startswith('o_'), s.startswith('x'),
                                                                              B._km(s.replace('o_', ''))))


def cmd_table(a):
    for qs in ([a.qset] if a.qset else B.QSETS):
        okm = own_km(qs)
        print(f'\n### {qs} (own map {okm:.1f} km)\n')
        print('| step | km | variant | found | near | wrong | distractor | out-of-map | form 1: place / pose (W) | '
              'ms median | ms p90 | candidates | map tuples read | true group first / in list (oracle) |')
        print('|' + '---|' * 14)
        for st in steps_of(qs, a.steps):
            vs = a.variants.split(',') if a.variants else sorted(
                p.stem for p in (B.OUT / 'runs' / qs / st).glob('*.jsonl') if not p.stem.endswith('_t'))
            for v in vs:
                s = summary(qs, st, v)
                if s is None:
                    continue
                xo = st.lstrip('o_').startswith('x')
                print(f"| {st} | {step_km(qs, st, okm):.0f} | {v} | {'' if xo else s['found']} | {'' if xo else s['near']}"
                      f" | {'' if xo else s['wrong']} | {'' if xo else s['distractor']} | {s['answers'] if xo else ''} | "
                      f"{'' if xo else str(s['pos_place']) + ' / ' + str(s['pos_pose']) + ' (' + str(s['pos_wrong']) + ')'}"
                      f" | {s['ms']:.1f} | {s['ms_p90']:.1f} | {s['cand']:.3g} | {s['exam']:.3g} | "
                      f"{'' if xo else str(s['rank0']) + ' / ' + str(s['rank_any'])} |")


def cmd_stages(a):
    for qs in ([a.qset] if a.qset else B.QSETS):
        okm = own_km(qs)
        print(f'\n### {qs}, {a.variant}: median ms per stage (CUDA events) and median counts\n')
        cols = list(STAGES) + ['backend_s']
        print('| step | km | ' + ' | '.join(c.replace('_s', '') for c in cols) + ' | query triples | probes | '
              'map tuples read | candidates | bins | members | repeated runs |')
        print('|' + '---|' * (len(cols) + 9))
        for st in steps_of(qs, a.steps):
            rows, meta = load(qs, st, a.variant)
            if rows is None:
                continue
            med = lambda k: 1e3 * float(np.median([r['timing'].get(k, 0.0) for r in rows]))  # noqa: E731
            mc = lambda k: float(np.median([r['counts'].get(k, 0) for r in rows]))  # noqa: E731
            rep = sum(r['counts'].get('repeated', 0) for r in rows)
            print(f'| {st} | {step_km(qs, st, okm):.0f} | ' + ' | '.join(f'{med(c):.2f}' for c in cols) +
                  f" | {mc('tuples'):.0f} | {mc('probes'):.0f} | {mc('examined'):.3g} | {mc('candidates'):.3g} | "
                  f"{mc('bins'):.3g} | {mc('members'):.0f} | {rep} |")
        print('\nShare of map tuples read and of candidates by query triple type (objects / corners / mixed), medians '
              'of the per-query shares:\n')
        print('| step | triples obj / cor / mix | read obj / cor / mix | candidates obj / cor / mix | GPU peak GB | '
              'host peak GB | map triples | load s |')
        print('|---|---|---|---|---|---|---|---|')
        for st in steps_of(qs, a.steps):
            rows, meta = load(qs, st, a.variant)
            if rows is None or 'examined_obj' not in rows[0]['counts']:
                continue

            def share(pre):
                v = np.array([[r['counts'].get(f'{pre}_{t}', 0) for t in ('obj', 'cor', 'mix')] for r in rows], float)
                s = v.sum(1, keepdims=True)
                return ' / '.join(f'{x:.2f}' for x in np.median(v / np.maximum(s, 1), 0))
            print(f"| {st} | {share('tuples')} | {share('examined')} | {share('cand')} | {meta['gpu_peak_gb']:.2f} | "
                  f"{meta['host_peak_gb']:.2f} | {meta['map']['triples']:,} | {meta['map']['load_s']:.0f} |")


def cmd_laws(a):
    for qs in ([a.qset] if a.qset else B.QSETS):
        okm = own_km(qs)
        pts = []
        for st in steps_of(qs, a.steps):
            if st.startswith('x') or st.startswith('o_') != a.variant.startswith('o:'):
                continue
            rows, meta = load(qs, st, a.variant.replace('o:', ''))
            if rows is None:
                continue
            med = {k: float(np.median([r['timing'].get(k, 0.0) for r in rows])) for k in STAGES + ('backend_s',)}
            med.update({k: float(np.median([r['counts'].get(k, 0) for r in rows])) for k in
                        ('examined', 'candidates', 'bins', 'members')})
            med['triples'] = meta['map']['triples']
            pts.append((step_km(qs, st, okm), med))
        if len(pts) < 3:
            continue
        x = np.log([p[0] for p in pts])
        print(f'\n{qs} {a.variant}: slope of log(median) against log(km) over {[round(p[0]) for p in pts]}')
        for k in list(STAGES) + ['backend_s', 'examined', 'candidates', 'bins', 'members', 'triples']:
            y = np.array([p[1][k] for p in pts])
            if (y <= 0).any():
                continue
            print(f'  {k}: {np.polyfit(x, np.log(y), 1)[0]:+.2f}  ({", ".join(f"{v:.3g}" for v in y)})')


def cmd_votes(a):
    """Oracle (ground truth): votes of the true group (first stored group within 5 m) and of the best stored group
    beyond 15 m, for the positives, per step: medians and the 90th percentile of the false one."""
    for qs in ([a.qset] if a.qset else B.QSETS):
        z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
        f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
        idx = {int(i): k for k, i in enumerate(f)}
        okm = own_km(qs)
        print(f'\n{qs} {a.variant}: true-group votes, best false-group votes (median, p90), true count, false count')
        for st in steps_of(qs, a.steps):
            rows, meta = load(qs, st, a.variant)
            if rows is None:
                continue
            tv, fv, tc, fc = [], [], [], []
            for r in rows:
                k = idx[r['frame']]
                if not r.get('g_t'):
                    continue
                d = np.linalg.norm(np.asarray(r['g_t'])[:, :3] - z['T'][k][:3, 3], axis=1)
                v, c = np.asarray(r['g_votes']), np.asarray(r['g_count'])
                far = d > 15
                if far.any():
                    fv.append(v[far].max())
                    fc.append(c[far].max())
                if z['dist'][k] < 5 and (d <= 5).any():
                    tv.append(v[d <= 5][0])
                    tc.append(c[d <= 5][0])
            print(f'  {st} ({step_km(qs, st, okm):.0f} km): true {np.median(tv):.0f}, false {np.median(fv):.0f} / '
                  f'{np.percentile(fv, 90):.0f}; count true {np.median(tc):.0f}, false {np.median(fc):.0f} / '
                  f'{np.percentile(fc, 90):.0f}')


def cmd_size(a):
    """One table per variant and query set: time and found against the map size (steps own, 10, 30, 100, m300, x100)."""
    for v in a.variants.split(','):
        for qs in ([a.qset] if a.qset else B.QSETS):
            okm = own_km(qs)
            rows = []
            for st in (a.steps or 'own,10,30,100,m300,x100').split(','):
                vv = v
                if st.startswith('o_') is False and v.startswith('o:'):
                    continue
                s_ = summary(qs, st, vv)
                if s_ is None:
                    continue
                rows.append((st, s_))
            if not rows:
                continue
            print(f'\n**{v}, {qs}**\n')
            print('| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map '
                  'answers | ms median / p90 | map tuples read | candidates |')
            print('|---|---|---|---|---|---|---|---|---|')
            for st, s_ in rows:
                xo = st.lstrip('o_').startswith('x')
                print(f"| {st} | {step_km(qs, st, okm):.0f} | {s_['triples'] / 1e6:.1f} M | "
                      f"{'' if xo else f'''{s_['found']} / {s_['near']} / {s_['wrong']} / {s_['distractor']}'''} | "
                      f"{'' if xo else f'''{s_['pos_place']} / {s_['pos_pose']} ({s_['pos_wrong']})'''} | "
                      f"{s_['answers'] if xo else ''} | {s_['ms']:.1f} / {s_['ms_p90']:.1f} | {s_['exam']:.2g} | "
                      f"{s_['cand']:.2g} |")


def cmd_levers(a):
    """One row per variant: own map and 100 km (found / near / wrong / distractor, median ms, map tuples read) and the
    out-of-map answers at x100."""
    for qs in ([a.qset] if a.qset else B.QSETS):
        sts = (a.steps or 'own,100,x100').split(',')
        names = a.variants.split(',')
        print(f'\n### {qs}\n')
        head = ' | '.join(f'{st}: found / near / wrong / distractor, ms, read' if not st.startswith('x') else
                          f'{st}: answers, ms' for st in sts)
        print(f'| variant | {head} |')
        print('|' + '---|' * (len(sts) + 1))
        for v in names:
            cells = []
            for st in sts:
                s_ = summary(qs, st, v)
                if s_ is None:
                    cells.append('-')
                elif st.startswith('x'):
                    cells.append(f"{s_['answers']}, {s_['ms']:.1f}")
                else:
                    cells.append(f"{s_['found']} / {s_['near']} / {s_['wrong']} / {s_['distractor']}, {s_['ms']:.1f}, "
                                 f"{s_['exam']:.2g}")
            print(f'| {v} | ' + ' | '.join(cells) + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['table', 'stages', 'laws', 'votes', 'levers', 'size'])
    ap.add_argument('--qset', default='')
    ap.add_argument('--variants', default='')
    ap.add_argument('--variant', default='Us')
    ap.add_argument('--steps', default='')
    a = ap.parse_args()
    if a.variants.startswith('@'):                 # a file with the variant list
        a.variants = Path(a.variants[1:]).read_text().strip()
    {'table': cmd_table, 'stages': cmd_stages, 'laws': cmd_laws, 'votes': cmd_votes, 'levers': cmd_levers, 'size': cmd_size}[a.cmd](a)


if __name__ == '__main__':
    main()
