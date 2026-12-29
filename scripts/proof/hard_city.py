"""Hard out-of-map queries on the Road Trip city route (Glen Shields 2020 map), experiment M30
(docs/proof/hard_city_route.md). The protocol of docs/calibration.md section 2 (scripts/calibration/hard.py): the
1,000 city-route queries of the stored plan (BIG/hard/plan.json, key rt_glen, fixed seed 0, map route within 5 m of
the truth), run once on the full map with the list widened from 5 to 50 hypotheses; the evaluator drops every
hypothesis within 30 m of the true position and applies the deployed rule to the first 5 of the rest.

  hard_city.py single [--drives a,b]   single scan (ours_uf), rows to OUT/single/<drive>.jsonl
  hard_city.py acc [--drives a,b]      accumulated query (ours_ufa), odometry A (odo_fix/A), OUT/acc/<drive>.jsonl
  hard_city.py drives                  the query drives of the plan (one per line)
  hard_city.py table                   decisions, per direction, intervals by places, comparison lines (JSON)
  --all (single, acc, drives): every city-route query with the map route within 5 m (24,311; the same construction
  without the sample of 1,000), rows to OUT/single_all, OUT/acc_all; the table reports both sets

Method side: sees the uid and the scan (and the odometry guess) only; the truth enters at the evaluation.
Final design frozen: engine, thresholds and statistics as stored; only the list width (top 50) as in hard.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
LEVEL_F_HANDSET = 3.7   # hand-set level of F of 2026-12-24 (decision until 2026-12-29); only to reproduce old rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path('/media/leonard/T9/ellipse-recog/hard_city')
PLAN = Path('/media/leonard/T9/ellipse-recog/calibration/hard/plan.json')
ODO_A = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')
TABLE = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'hard_city' / 'table.json'
DROP, TOP, NEAR_OTHER = 30.0, 5, 5.0


ALL = False
RTRUNS = ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'runs'


def plan_queries():
    if not ALL:
        return json.loads(PLAN.read_text())['rt_glen'][0]['queries']
    rows = []                                   # the rows of hard.py _rt_jobs, without the sample
    for f in sorted(RTRUNS.glob('rt_glen_map__*.jsonl')):
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            if r['d_map'] <= 5.0:
                rows.append(dict(seq=r['seq'], frame=int(r['i']), uid=f"rt_{r['seq']}_{int(r['stamp'])}",
                                 T=r['truth'], dmin=float(r['d_map']), direction=r['direction']))
    return rows


def sub(mode):
    return f'{mode}_all' if ALL else mode


def by_drive(drives):
    q = plan_queries()
    out = {}
    for x in q:
        out.setdefault(x['seq'], []).append(x)
    keep = [d for d in (drives.split(',') if drives else sorted(out)) if d]
    return {d: out[d] for d in keep}


def night():
    sys.path.insert(0, str(ROOT / 'scripts' / 'final_f'))
    import ff_rt  # noqa: F401  (the module order of ff_rt: engine of this checkout, then rt_night)
    return ff_rt.N


def capture(lcm):
    """Keep the engine's debug of the last localize call (the hypothesis list), without changing the call."""
    m = lcm.m
    f = m.localize
    box = {}

    def loc(*a, **k):
        est = f(*a, **k)
        box['d'] = est.debug
        return est
    m.localize = loc
    return box


def hyps(d):
    sys.path.insert(0, str(ROOT / 'scripts' / 'calibration'))
    import hard as HD
    h = HD.hyps(d)
    if h is not None:
        h['obj'] = np.asarray(d['lm_obj'], float).tolist() if 'lm_obj' in d else None
    return h


def write(out, rows):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r, default=float) + '\n' for r in rows))
    tmp.replace(out)


def cmd_single(a):
    N = night()
    import lc as L
    R = N.routes()['glen']
    lcm = N.method()
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    m = lcm.m
    m.lmrule['top'] = 50
    box = capture(lcm)
    for q, qs in by_drive(a.drives).items():
        out = OUT / sub('single') / f'{q}.jsonl'
        if out.exists():
            continue
        t0 = time.perf_counter()
        rows = []
        for x in qs:
            stamp = int(x['uid'].rsplit('_', 1)[1])
            p = N.EMPTY if m.extract.path(x['uid']).exists() else N.ListedDrive(q, [stamp]).scan(None, 0)
            est = m.localize(L._frame(x['uid'], p), None)
            rows.append(dict(x, mode='single', est=None if est.T_map_lidar is None else
                             np.asarray(est.T_map_lidar).ravel().tolist(), h=hyps(box['d'])))
        write(out, rows)
        print(f'single {q}: {len(rows)} queries, {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_acc(a):
    N = night()
    import lc as L
    RT = N.RT
    R = N.routes()['glen']
    lcm = N.method()
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    m = lcm.m
    m.lmrule['top'] = 50
    box = capture(lcm)
    for q, qs in by_drive(a.drives).items():
        out = OUT / sub('acc') / f'{q}.jsonl'
        if out.exists():
            continue
        if not (ODO_A / f'rel_{q}.npy.DONE').exists():
            print('SKIP', q, 'no A odometry', flush=True)
            continue
        t0 = time.perf_counter()
        D = N.FullDrive(q)
        rel = np.load(ODO_A / f'rel_{q}.npy')
        acc = L.Accum(lcm, N.CachedViews(D, m.extract), None, rel)
        rows = []
        for x in qs:
            stamp = int(x['uid'].rsplit('_', 1)[1])
            i = D.pos.get(stamp)
            if i is None or i >= len(rel) or D.uid(None, i) != x['uid']:
                rows.append(dict(x, mode='acc', skip='no scan or odometry step', h=None))
                continue
            box.clear()
            p = N.EMPTY if m.extract.path(x['uid']).exists() else D.scan(None, i)
            r = acc.query(int(i), p, x['uid'])
            rows.append(dict(x, mode='acc', i_full=int(i), views=r.get('views'),
                             est=None if r.get('T') is None else np.asarray(r['T']).ravel().tolist(),
                             h=hyps(box['d']) if 'd' in box else None))
        write(out, rows)
        print(f'acc {q}: {len(rows)} queries, {time.perf_counter() - t0:.0f} s', flush=True)


# ---- evaluation (reads the truth) -----------------------------------------------------------------------------------
def rule(h, pos, drop=DROP):
    """First TOP hypotheses after the drop of those within `drop` of pos: count b, lead l, index of the pick."""
    sc = np.asarray(h['score'], float)
    t = np.asarray(h['t'], float).reshape(-1, 3)
    ok = np.isfinite(sc) & (np.hypot(t[:, 0] - pos[0], t[:, 1] - pos[1]) > drop)
    idx = np.flatnonzero(ok)[:TOP]
    if not len(idx):
        return np.nan, np.nan, -1
    j = idx[int(np.argmax(sc[idx]))]
    oth = idx[np.hypot(t[idx, 0] - t[j, 0], t[idx, 1] - t[j, 1]) > NEAR_OTHER]
    return float(sc[j]), float(sc[j] - (sc[oth].max() if len(oth) else 0.0)), int(j)


def load(mode, full=False):
    rows = []
    for f in sorted((OUT / (f'{mode}_all' if full else mode)).glob('*.jsonl')):
        rows += [json.loads(x) for x in f.read_text().splitlines()]
    return rows


def evaluate(mode, full=False):
    sys.path.insert(0, str(ROOT / 'src'))
    from ellipse_recog.core import map_statistics as MS
    if mode == 'single':
        sys.path.insert(0, str(HERE))
        import tail_proof as TP
        vb, vl = TP.views('rt_final_20', 'boreas', 'rt_glen_map')
        tb, tl = TP.tail(vb), TP.tail(vl)
        z = dict(np.load(ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj' / 'rt_glen_map_views.npz'))
        v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
        ok = np.isfinite(v['best'])
        to = MS.tail_model(v['obj'][ok])

        def sg(b, l):
            with np.errstate(all='ignore'):
                return (float(-np.log10(TP.tp(np.array([b]), tb)[0])), float(-np.log10(TP.tp(np.array([l]), tl)[0])))
        V, minv = len(vb), 20
    else:
        st = night_tails()
        tb, tl, to, V, minv = st['tb'], st['tl'], st['to'], st['V'], MS.MIN_VIEWS_ACC

        def sg(b, l):
            S, G, _ = MS.decide(np.array([b]), np.array([l]), tb, tl)
            return float(S[0]), float(G[0])
    out = []
    for r in load(mode, full):
        pos = np.asarray(r['T']).reshape(4, 4)[:3, 3]
        rec = dict(seq=r['seq'], frame=r['frame'], uid=r['uid'], direction=r['direction'], dmin=r['dmin'],
                   x=float(pos[0]), y=float(pos[1]), has=False, S=0.0, G=0.0, O=np.nan, F=np.nan, two=False, three=False)
        if r.get('h') is None or V < minv:
            rec['skip'] = r.get('skip', 'no list')
            out.append(rec)
            continue
        h = r['h']
        b0, l0, p0 = rule(h, pos, drop=-1)                  # deployed answer (nothing dropped), for the check
        b, l, pk = rule(h, pos)
        rec.update(b0=b0, l0=l0, p0=p0, b=b, l=l, pick=pk)
        if pk < 0:
            out.append(rec)
            continue
        S, G = sg(b, l)
        o = float(h['obj'][pk]) if h.get('obj') is not None else np.nan
        with np.errstate(all='ignore'):
            O = float(-np.log10(MS.tail_p(np.array([o if np.isfinite(o) else -np.inf]), to)[0]))
        F = float(MS.fisher(S, O))
        t = np.asarray(h['t'], float).reshape(-1, 3)[pk]
        two = bool(S >= 3 - 1e-12 and G >= 3 - 1e-12)
        if two and not np.isfinite(o):
            raise ValueError(f'{r["uid"]}: passes S and G without an object count')
        rec.update(has=True, S=S, G=G, o=o, O=O, F=F, two=two, three=bool(two and F >= LEVEL_F_HANDSET - 1e-12),
                   te=float(np.hypot(t[0] - pos[0], t[1] - pos[1])))
        out.append(rec)
    return out


def night_tails():
    sys.path.insert(0, str(ROOT / 'scripts' / 'final_f'))
    import ff_rt
    return ff_rt.tails(ff_rt.N.routes()['glen'])


def check_deployed(rows, mode):
    """Deployed answer of the 50-list (first 5, nothing dropped) against the stored deployed rows."""
    import pandas as pd
    if mode == 'single':
        d = pd.read_parquet(Path('/media/leonard/T9/ellipse-recog/calibration/rows/rt.parquet'))
        d = d[d['mkey'] == 'rt_glen_map']
        ref = {(str(r.seq), int(r.frame)): (r.s, r.g) for r in d.itertuples()}
        key = lambda r: (str(r['seq']), int(r['frame']))  # noqa: E731
    else:
        ref = {}
        for f in (ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rt_acc').glob('rt_glen_map__*.jsonl'):
            for x in f.read_text().splitlines():
                y = json.loads(x)
                ref[(y['seq'], int(y['stamp']))] = (y['s'], y['g'])
        key = lambda r: (r['seq'], int(r['uid'].rsplit('_', 1)[1]))  # noqa: E731
    same = diff = miss = 0
    ex = []
    for r in rows:
        w = ref.get(key(r))
        if w is None or 'b0' not in r:
            miss += 1
            continue
        a_, b_ = (np.nan_to_num(r['b0'], nan=0.0), np.nan_to_num(r['l0'], nan=0.0))
        w0, w1 = (np.nan_to_num(float(w[0]) if w[0] is not None else np.nan, nan=0.0),
                  np.nan_to_num(float(w[1]) if w[1] is not None else np.nan, nan=0.0))
        if abs(a_ - w0) < 1e-6 and abs(b_ - w1) < 1e-6:
            same += 1
        else:
            diff += 1
            ex.append((r['uid'], a_, b_, w0, w1))
    return dict(same=same, different=diff, no_reference=miss, examples=ex[:5])


def cmd_table(a):
    import pandas as pd
    sys.path.insert(0, str(HERE))
    import crit_rate as CR
    import tail_proof as TP
    res = dict(lines=[], false=[], checks={})
    for mode, full in (('single', False), ('acc', False), ('single', True), ('acc', True)):
        if full and not (OUT / f'{mode}_all').exists():
            continue
        rows = evaluate(mode, full)
        sample = 'all' if full else 'plan'
        mode_ = mode
        mode = f'{mode_}_{sample}'
        res['checks'][mode] = check_deployed(rows, mode_)
        d = pd.DataFrame(rows)
        d['grp'] = 'rt_glen'
        res['checks'][mode].update(n=len(d), no_list=int(d.get('skip', pd.Series(dtype=object)).notna().sum()))
        for dr in ('same', 'opposite', 'all'):
            g = d if dr == 'all' else d[d['direction'] == dr]
            g = g.reset_index(drop=True)
            n = len(g)
            rec = dict(mode=mode, direction=dr, n=n, places=len(TP.places(g[['x', 'y']].to_numpy(float))))
            for rname, col in (('two', 'two'), ('three', 'three')):
                acc = g[col].to_numpy(bool)
                sz = TP.place_sizes(g, acc)
                de, ci = TP.cluster_ci(sz, n) if n else (np.nan, (np.nan, np.nan))
                rec[rname] = dict(k=int(acc.sum()), places=len(sz), per1000=1e3 * acc.sum() / max(n, 1),
                                  lo=1e3 * ci[0], hi=1e3 * ci[1], deff=de)
            res['lines'].append(rec)
        f = d[d['two']].sort_values('F', ascending=False)
        for r in f.itertuples():
            res['false'].append(dict(mode=mode, seq=r.seq, frame=int(r.frame), uid=r.uid, direction=r.direction,
                                     te=r.te, S=r.S, G=r.G, O=r.O, F=r.F, three=bool(r.three)))
        res[f'S_G_ge2_{mode}'] = int(((d['S'] >= 2) & (d['G'] >= 2)).sum())
        m = np.minimum(d['S'], d['G']).to_numpy(float)
        top = d.assign(m=m).sort_values('m', ascending=False).head(5)
        res.setdefault('closest', []).extend(dict(mode=mode, uid=r.uid, direction=r.direction, S=r.S, G=r.G, F=r.F,
                                                  te=getattr(r, 'te', np.nan)) for r in top.itertuples())
    res['stored_hard'] = CR.hard_lines()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['single', 'acc', 'drives', 'table'])
    ap.add_argument('--drives', default='')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    global ALL
    ALL = a.all
    if a.cmd == 'drives':
        print('\n'.join(sorted(by_drive(''))))
        return
    {'single': cmd_single, 'acc': cmd_acc, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
