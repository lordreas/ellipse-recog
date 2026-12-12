"""Identity check and tables of the full-chain bench on the Jetson (docs/jetson_chain.md). Workstation only, after the
board's results were copied to WORK_ROOT/demos/jetson/chain/jetson/.

    chain_compare.py [--tag jetson]        writes chain/summary.json and chain/tables.md

Identity (rows of ours): every board row against the workstation run of the same script on the same inputs (tag ws;
options rows of block 3 against the all-options row; rows without a workstation run against the stored rows of
docs/scale_lookup.md 14.4 / 14.6): queries with all answer fields equal (pose, test-2 scores, pick, lead, top groups),
the largest pose difference of the others; live landmarks of the board against those of the workstation (and the
board's count of landmarks equal to the stored cache). Found or wrong counts are not computed here (no ground truth).
Times: median / 90% value over the queries of the per-query medians; the stored workstation values from the stored
rows of docs/runtime_cuda.md table 10.5a (round _final2, Scan Context _t1) and docs/scale_lookup.md 14.4 / 14.6.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CB = _load('chain_bench', HERE / 'chain_bench.py')
WORK, CH = CB.WORK, CB.CH
RT = WORK / 'demos' / 'runtime' / 'runs'
C16 = WORK / 'demos' / 'scale_lookup' / 'chain16'
OPT = 'ofast_nms+lmrule_only+lm_counts+regroup_f32+fit_once+overlap+views_one_wait'
SETS = {'b1_kitti': 'kitti', 'b1_nclt': 'nclt', 'b1_mulran': 'mulran'}
LABEL = {'b1_kitti': 'KITTI 13', 'b1_nclt': 'NCLT 2012-05-26', 'b1_mulran': 'MulRan Riverside03'}


def rows(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def stat(rs, k):
    v = [r['t'][k] for r in rs if k in r.get('t', {})]
    return (1e3 * float(np.median(v)), 1e3 * float(np.quantile(v, .9))) if v else None


def stored_ws(set_, kind, fe='gpuh', acc=False):
    """Stored workstation rows of table 10.5a (round _final2; Scan Context _t1)."""
    s = SETS[set_]
    if kind == 'bev':
        return RT / s / 'bev_final2.jsonl'
    if kind == 'sc':
        return RT / s / 'sc_t1.jsonl'
    return RT / s / f'ours_{fe}_subf{"_acc" if acc else ""}_{OPT}_final2.jsonl'


def pose_diff(a, b):
    A, B = np.asarray(a).reshape(4, 4), np.asarray(b).reshape(4, 4)
    dt = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    c = np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)
    return dt, float(np.degrees(np.arccos(c)))


FLOAT_FIELDS = ('est', 'top_t')                     # poses: equal within 1e-6 (GPU fits round differently)


def _eq(r, o, f):
    a, b = r.get(f), o.get(f)
    if f in FLOAT_FIELDS and a is not None and b is not None:
        return bool(np.allclose(a, b, rtol=0, atol=1e-6))
    return a == b


def same_answers(x, y, fields):
    """Queries with every field equal (poses within 1e-6 m, the rest exact), the largest pose difference of the others;
    and the decision of rule A: queries with the same acceptance, and the largest pose difference of the queries
    accepted on both machines."""
    yd = {r['frame']: r for r in y}
    eq, n, worst, state = 0, 0, (0.0, 0.0), 0
    acc_same = acc_both = acc_n = 0
    worst_acc = (0.0, 0.0)
    for r in x:
        o = yd.get(r['frame'])
        if o is None:
            continue
        n += 1
        if 'rule_a' in r and 'rule_a' in o and r['rule_a'] is not None and o['rule_a'] is not None:
            acc_n += 1
            acc_same += bool(r['rule_a']) == bool(o['rule_a'])
            if r['rule_a'] and o['rule_a']:
                acc_both += 1
                d = pose_diff(r['est'], o['est'])
                worst_acc = (max(worst_acc[0], d[0]), max(worst_acc[1], d[1]))
        if all(_eq(r, o, f) for f in fields if f in o):
            eq += 1
            continue
        if (r['est'] is None) != (o['est'] is None):
            state += 1
        elif r['est'] is not None:
            d = pose_diff(r['est'], o['est'])
            worst = (max(worst[0], d[0]), max(worst[1], d[1]))
    out = dict(compared=n, equal=eq, other_state=state, max_dt_m=worst[0], max_drot_deg=worst[1])
    if acc_n:
        out.update(rule_a_compared=acc_n, rule_a_same=acc_same, accepted_both=acc_both, max_dt_m_accepted=worst_acc[0],
                   max_drot_deg_accepted=worst_acc[1])
    return out


def same_landmarks(a: Path, b: Path):
    if not (a.exists() and b.exists()):
        return None
    za, zb = np.load(a), np.load(b)
    oa, ob = za['off'], zb['off']
    n = min(len(oa), len(ob)) - 1
    eq, worst, cnt = 0, 0.0, 0
    from scipy.spatial import cKDTree
    for k in range(n):
        xa, xb = za['xyz'][oa[k]:oa[k + 1]], zb['xyz'][ob[k]:ob[k + 1]]
        ta, tb = za['tag'][oa[k]:oa[k + 1]], zb['tag'][ob[k]:ob[k + 1]]
        if np.array_equal(xa, xb) and np.array_equal(ta, tb):
            eq += 1
            continue
        cnt += len(xa) != len(xb)
        if len(xa) and len(xb):
            worst = max(worst, float(cKDTree(xb).query(xa)[0].max()), float(cKDTree(xa).query(xb)[0].max()))
    return dict(scans=n, equal=eq, other_count=cnt, max_dist_m=worst)


def same_given_landmarks(x, y, la: Path, lb: Path, fields):
    """Answers equal among the queries whose live landmarks are equal on both machines (the engine alone), and among the
    others; the largest pose difference of the queries with equal landmarks and other answers."""
    if not (la.exists() and lb.exists()):
        return None
    za, zb = np.load(la), np.load(lb)
    oa, ob = za['off'], zb['off']
    yd = {r['frame']: r for r in y}
    eq_lm = eq_lm_ans = ne_lm = ne_lm_ans = 0
    worst = (0.0, 0.0)
    for k, r in enumerate(x):
        o = yd.get(r['frame'])
        if o is None or k + 1 >= len(oa) or k + 1 >= len(ob):
            continue
        same_lm = np.array_equal(za['xyz'][oa[k]:oa[k + 1]], zb['xyz'][ob[k]:ob[k + 1]]) and \
            np.array_equal(za['tag'][oa[k]:oa[k + 1]], zb['tag'][ob[k]:ob[k + 1]])
        same = all(_eq(r, o, f) for f in fields if f in o)
        if same_lm:
            eq_lm += 1
            eq_lm_ans += same
            if not same and r['est'] is not None and o['est'] is not None:
                d = pose_diff(r['est'], o['est'])
                worst = (max(worst[0], d[0]), max(worst[1], d[1]))
        else:
            ne_lm += 1
            ne_lm_ans += same
    return dict(landmarks_equal=eq_lm, answers_equal_there=eq_lm_ans, landmarks_other=ne_lm,
                answers_equal_other=ne_lm_ans, max_dt_m_equal_landmarks=worst[0], max_drot_deg_equal_landmarks=worst[1])


def reference(name, meta):
    """Reference rows of a board row: the workstation row of the same name, the all-options row (block 3), or the
    stored row of chain16 (block 2 without a workstation run). The workstation timing rows of 2026-12-11 (acc8: the code
    of the board, rule A of accumulated views) come first; the 100 km accumulation rows run on the joint map, whose
    workstation rows are in ws (acc8 ran on the union map with the same table)."""
    a8 = CH / 'acc8' / f'{name}.jsonl'
    if a8.exists() and not name.startswith('b5_n0526a_100_'):
        return a8, 'ws (acc8)'
    ws = CH / 'ws' / f'{name}.jsonl'
    if ws.exists():
        return ws, 'ws'
    if meta.get('off') or meta.get('sched') is not None:
        a = CB.row_name(argparse.Namespace(cmd='ours', set=meta['set'], fe=meta['fe'], form=meta['form'],
                                           step=meta.get('step', ''), acc=meta['acc'], off='', sched=None))
        if (CH / 'ws' / f'{a}.jsonl').exists():
            return CH / 'ws' / f'{a}.jsonl', 'ws all options'
    if meta.get('block') == 2:
        st = '100' if meta['step'] == 'j100' else meta['step']
        f = C16 / meta['set'].split('_')[1] / st / f'{meta["form"]}.jsonl'
        if f.exists():
            return f, 'stored (scale_lookup chain16)'
    return None, None


# ---- power: tegrastats log and marks ---------------------------------------------------------------------------------
TS_RE = re.compile(r'^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)')


def tegra(out: Path):
    """(time, VDD_IN mW, GR3D %) of every tegrastats line (the line's own time stamp)."""
    pts = []
    for f in sorted(out.glob('tegrastats_*.log')):
        for ln in f.read_text(errors='replace').splitlines():
            m = TS_RE.match(ln)
            p = re.search(r'VDD_IN (\d+)mW', ln)
            g = re.search(r'GR3D_FREQ (\d+)%', ln)
            if m and p:
                t = datetime.strptime(m.group(1), '%m-%d-%Y %H:%M:%S').timestamp()
                pts.append((t, float(p.group(1)), float(g.group(1)) if g else np.nan))
    return np.asarray(pts) if pts else np.zeros((0, 3))


def marks(out: Path):
    ev = {}
    f = out / 'marks.txt'
    if not f.exists():
        return ev
    for ln in f.read_text().splitlines():
        t, kind, *rest = ln.split()
        if kind in ('idle', 'start', 'end', 'nofit', 'skip', 'wait') and rest:
            ev.setdefault(rest[0], []).append((kind, float(t), rest[1:]))
    return ev


def row_power(ev, ts, name):
    e = ev.get(name, [])
    st = [t for k, t, _ in e if k == 'start']
    en = [t for k, t, _ in e if k == 'end']
    idle = [r for k, _, r in e if k == 'idle']
    out = {}
    if idle:
        r = idle[-1]
        kv = dict(zip(r[0::2], r[1::2]))
        out.update(idle_power_w=float(kv.get('power', -1)) / 1e3, gpu_before=float(kv.get('gpu', -1)),
                   load_before=float(kv.get('load', -1)), mem_before=float(kv.get('mem', -1)),
                   under_load='under_load' in r)
    if st and en and len(ts):
        sel = (ts[:, 0] >= st[-1]) & (ts[:, 0] <= en[-1])
        if sel.any():
            out.update(run_power_w=float(ts[sel, 1].mean()) / 1e3, gpu_during=float(np.nanmean(ts[sel, 2])))
    return out


def fmt(v):
    return '-' if v is None else f'{v[0]:.1f} / {v[1]:.1f}'


def ws_check():
    """The workstation reference rows against the stored workstation rows: block 1 ours against the rows of table 10.5a
    (finer index with the read cap of 256 instead of the quota table; the same candidates, docs/scale_lookup.md 12.1),
    BEVPlace++ and Scan Context against their stored rows, block 2 against the stored rows of 14.4 / 14.6 (chain16)."""
    out = {}
    for f in sorted((CH / 'ws').glob('*.jsonl')):
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        x = rows(f)
        name = f.stem
        if name.startswith('b1_'):
            s = name.split('_')[1]
            kind = 'bev' if name.endswith('_bev') else 'sc' if name.endswith('_sc') else 'ours'
            ref = stored_ws(f'b1_{s}', kind, meta.get('fe', 'gpuh'), bool(meta.get('acc')))
            if kind == 'ours':
                r = same_answers(x, rows(ref), ('est', 'lm_score', 'lm_pick', 'lm_margin', 'top_t'))
            else:
                y = {o['frame']: o for o in rows(ref)}
                eq = sum(1 for o in x if o['frame'] in y and (o['est'] is None) == (y[o['frame']]['est'] is None) and
                         (o['est'] is None or np.allclose(o['est'], y[o['frame']]['est'], rtol=0, atol=1e-6)))
                r = dict(compared=sum(o['frame'] in y for o in x), equal=eq)
            r['reference'] = str(ref.relative_to(WORK))
        else:
            st = '100' if meta['step'] == 'j100' else meta['step']
            ref = C16 / meta['set'].split('_', 1)[1] / st / f'{meta["form"]}.jsonl'
            r = dict(same_answers(x, rows(ref), CB.FIELDS), reference=str(ref.relative_to(WORK)))
            r['rule_a_equal'] = sum(o['rule_a'] == y['rule_a'] for o, y in zip(
                x, (dict((q['frame'], q) for q in rows(ref))[o['frame']] for o in x)))
        r.update(landmarks_equal_stored=meta.get('landmarks_equal_stored'), landmarks_stored=meta.get('landmarks_stored'),
                 rule_a_answers=meta.get('rule_a_answers'))
        out[name] = r
        print(name, json.dumps(r), flush=True)
    (CH / 'ws_check.json').write_text(json.dumps(out, indent=1))


XS = WORK / 'demos' / 'lidar_benchmarks' / 'mulran_xs' / 'runs'
ROBUST = WORK / 'demos' / 'selectivity' / 'robust'
STG = ('extraction', 'assemble', 'triples', 'lookup', 'vote', 'fit', 'transfer', 'engine_host', 'count_decision',
       'rule_a', 'total')


def idle(check: Path) -> dict:
    """vmstat 1 5 before the row: mean user / system / idle % and the largest run queue of the 4 one-second samples."""
    if not check.exists():
        return {}
    lines = check.read_text().splitlines()
    head = next((i for i, x in enumerate(lines) if x.split()[:2] == ['r', 'b']), None)
    if head is None:
        return {}
    cols = lines[head].split()
    vals = [list(map(int, x.split())) for x in lines[head + 2:head + 6] if x.split() and x.split()[0].isdigit()]
    if not vals:
        return {}
    v = np.asarray(vals)
    gpu = lines[lines.index('-- GPU') + 1] if '-- GPU' in lines else ''
    others = [x for x in lines[lines.index('-- GPU') + 2:lines.index('-- busiest processes')]] if '-- GPU' in lines else []
    return dict(us=float(v[:, cols.index('us')].mean()), sy=float(v[:, cols.index('sy')].mean()),
                id=float(v[:, cols.index('id')].mean()), r_max=int(v[:, cols.index('r')].max()), gpu=gpu,
                gpu_processes=others)


def idle_during(path: Path):
    """Mean idle share (%) and largest run queue of the vmstat samples taken during the row (first sample dropped)."""
    if not path.exists():
        return None
    v = [list(map(int, x.split())) for x in path.read_text().splitlines()[3:] if x.split() and x.split()[0].isdigit()]
    if not v:
        return None
    v = np.asarray(v)
    return dict(id=float(v[:, 14].mean()), id_min=int(v[:, 14].min()), r_max=int(v[:, 0].max()), samples=len(v))


def acc8_reference(name):
    """(stored rows, fields) of a row of the x8 accumulation timing."""
    f5 = ('est', 'lm_score', 'lm_pick', 'lm_margin')
    if name.startswith('b1_'):
        s = '_'.join(name.split('_')[:2])
        if name.endswith('_bev'):
            return stored_ws(s, 'bev'), None
        fe = 'gpu' if '_gpu_' in name else 'gpuh'
        return stored_ws(s, 'ours', fe, name.endswith('_acc')), f5 + ('top_t',)
    if name.startswith('b4_'):
        return (XS / 'ours_ufa' / 'Sejong02_own.jsonl' if name.endswith('_acc') else
                XS / 'ours_uf' / 'Sejong02_own.jsonl'), f5 + ('top_t',)
    if name.startswith('b5_'):
        return ROBUST / f'acc_{name.split("_")[2]}.jsonl', f5 + ('views',)
    return None, None


def acc8(tag='acc8'):
    out, d = {}, CH / tag
    for f in sorted(d.glob('*.jsonl')):
        name = f.stem
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        x = rows(f)
        ref, fields = acc8_reference(name)
        y = [r for r in rows(ref) if 'frame' in r] if ref is not None else []
        if fields is None:                                     # BEVPlace++: pose within 1e-6
            yd = {r['frame']: r for r in y}
            eq = sum(1 for r in x if r['frame'] in yd and (r['est'] is None) == (yd[r['frame']]['est'] is None) and
                     (r['est'] is None or np.allclose(r['est'], yd[r['frame']]['est'], rtol=0, atol=1e-6)))
            same = dict(compared=sum(r['frame'] in yd for r in x), equal=eq)
        else:
            same = same_answers(x, y, fields)
        g = meta.get('gpu_after_load') or {}
        e = dict(ms=meta.get('ms'), same=same, reference=str(ref.relative_to(WORK)) if ref else None,
                 map_gpu_gb=meta.get('map_gpu_gb'), gpu_after_load_gb=g.get('torch_alloc_gb', 0) + g.get('cupy_total_gb', 0),
                 torch_after_load_gb=g.get('torch_alloc_gb'), cupy_pool_gb=g.get('cupy_total_gb'),
                 load_s=meta.get('load_s'), repeats=meta.get('repeats'), landmarks_equal_stored=meta.get('landmarks_equal_stored'),
                 rule_a=meta.get('rule_a'), idle=idle(f.with_suffix('.check.txt')), start=meta.get('start'),
                 idle_during=idle_during(f.with_suffix('.vmstat.txt')), gpu_after_load=g,
                 gpu_after_run=meta.get('gpu_after_run'),
                 views=float(np.median([r.get('views', 1) for r in x])) if x and 'views' in x[0] else None,
                 n_lm=float(np.median([r['n_lm'] for r in x])) if x and 'n_lm' in x[0] else None)
        if name.startswith(('b4_', 'b5_')) and y:              # the stored time of the same queries (whole call)
            yd = {r['frame']: r for r in y}
            w = [1e3 * yd[r['frame']]['wall_s'] for r in x if r['frame'] in yd and 'wall_s' in yd[r['frame']]]
            b = [1e3 * yd[r['frame']]['timing']['backend_s'] for r in x if r['frame'] in yd and 'timing' in yd[r['frame']]
                 and 'backend_s' in yd[r['frame']]['timing']]
            e['stored_wall_ms'] = (float(np.median(w)), float(np.quantile(w, .9))) if w else None
            e['stored_backend_ms'] = (float(np.median(b)), float(np.quantile(b, .9))) if b else None
        if name.startswith('b1_'):
            e['stored_total_ms'] = stat(y, 'total')
        out[name] = e
    (CH / f'{tag}_summary.json').write_text(json.dumps(out, indent=1, default=str))
    L = ['| row | ms median / 90% | equal of compared | map GPU GB | GPU after load GB | load s | idle % before (vmstat) | idle % during | stored ms |',
         '|---|---|---|---|---|---|---|---|---|']
    for n, e in out.items():
        t = (e['ms'] or {}).get('total')
        st = e.get('stored_total_ms') or e.get('stored_wall_ms')
        L.append(f'| {n} | {fmt(t)} | {e["same"].get("equal")} of {e["same"].get("compared")} | '
                 f'{e["map_gpu_gb"] or 0:.2f} | {e["gpu_after_load_gb"]:.2f} | {e["load_s"] or 0:.1f} | '
                 f'{e["idle"].get("id", float("nan")):.0f} (r {e["idle"].get("r_max", "-")}) | '
                 f'{(e["idle_during"] or {}).get("id", float("nan")):.0f} (min {(e["idle_during"] or {}).get("id_min", "-")}) | {fmt(st)} |')
    L += ['', '| row | ' + ' | '.join(STG) + ' |', '|---|' + '---|' * len(STG)]
    for n, e in out.items():
        m = e['ms'] or {}
        if '_bev' not in n:
            L.append(f'| {n} | ' + ' | '.join(f'{m[k][0]:.2f}' if k in m else '-' for k in STG) + ' |')
    (CH / f'tables_{tag}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def quota_rows():
    """Timing rows of the quota ablation (tag quota): answers against the answer rows of the same (set, step, quota) in
    data/work/demos/quota/eval.json (1,000 queries; stored or this study), stages, memory, idle checks."""
    ev = json.loads((WORK / 'demos' / 'quota' / 'eval.json').read_text())
    ref = {(e['qset'], e['step'], e['quota']): WORK.parent.parent / e['file'] for e in ev}
    out, d = {}, CH / 'quota'
    for f in sorted(d.glob('*.jsonl')):
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        qs = meta['set'].split('_')[1].rstrip('q')
        q = int(meta.get('quota') or 256)
        y = rows(ref[(qs, meta['step'], q)]) if (qs, meta['step'], q) in ref else []
        same = same_answers(rows(f), y, CB.FIELDS) if y else {}
        g = meta.get('gpu_after_load') or {}
        out[f.stem] = dict(qset=qs, step=meta['step'], quota=q, form=meta['form'], ms=meta.get('ms'), same=same,
                           reference=str(ref.get((qs, meta['step'], q), '')), map_gpu_gb=meta.get('map_gpu_gb'),
                           cupy_gb=g.get('cupy_total_gb'), load_s=meta.get('load_s'), repeats=meta.get('repeats'),
                           landmarks_equal_stored=meta.get('landmarks_equal_stored'),
                           idle=idle(f.with_suffix('.check.txt')), idle_during=idle_during(f.with_suffix('.vmstat.txt')))
    (CH / 'quota_summary.json').write_text(json.dumps(out, indent=1, default=str))
    L = ['| set | step | quota | form | front-end | lookup | engine | total | map GPU GB (+ CuPy) | load s | equal | idle % before / during |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, e in sorted(out.items(), key=lambda kv: (kv[1]['qset'], STEP_ORDER.get(kv[1]['step'], 9), kv[1]['form'],
                                                      kv[1]['quota'])):
        m = e['ms'] or {}
        L.append(f'| {e["qset"]} | {e["step"]} | {e["quota"]} | {e["form"]} | {fmt(m.get("extraction"))} | '
                 f'{fmt(m.get("lookup"))} | {fmt(m.get("engine_total"))} | {fmt(m.get("total"))} | '
                 f'{e["map_gpu_gb"] or 0:.2f} (+{e["cupy_gb"] or 0:.2f}) | {e["load_s"] or 0:.1f} | '
                 f'{e["same"].get("equal", "-")} of {e["same"].get("compared", "-")} | '
                 f'{e["idle"].get("id", float("nan")):.0f} / {(e["idle_during"] or {}).get("id", float("nan")):.0f} |')
    (CH / 'tables_quota.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


STEP_ORDER = {'own': 0, '100': 1, '300': 2, '1000': 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acc8', action='store_true', help='the x8 accumulation timing (tag acc8)')
    ap.add_argument('--quota', action='store_true', help='the timing rows of the quota ablation (tag quota)')
    ap.add_argument('--tag', default='jetson')
    ap.add_argument('--ws-check', action='store_true', help='the workstation reference rows against the stored rows')
    a = ap.parse_args()
    if a.quota:
        quota_rows()
        return
    if a.acc8:
        acc8(a.tag if a.tag != 'jetson' else 'acc8')
        return
    if a.ws_check:
        ws_check()
        return
    out = CH / a.tag
    ts, ev = tegra(out), marks(out)
    summ = {}
    for f in sorted(out.glob('*.jsonl')):
        name = f.stem
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        rs = rows(f)
        e = dict(meta={k: meta.get(k) for k in ('set', 'fe', 'form', 'step', 'acc', 'off', 'sched', 'queries', 'load_s',
                                                'map_gpu_gb', 'map_load_mem_drop_gb', 'process_mem_drop_gb',
                                                'mem_low_run', 'landmarks_equal_stored', 'landmarks_stored',
                                                'repeats', 'load_before', 'load_after')},
                 ms=meta.get('ms'), power=row_power(ev, ts, name))
        if 'ours' not in name and ('_bev' in name or '_sc' in name):
            ref = CH / 'ws' / f'{name}.jsonl'
            if ref.exists():
                y = {r['frame']: r for r in rows(ref)}
                eq, worst = 0, (0.0, 0.0)
                for r in rs:
                    o = y.get(r['frame'])
                    if o is None:
                        continue
                    if (r['est'] is None) == (o['est'] is None) and (r['est'] is None or np.allclose(r['est'], o['est'],
                                                                                                    rtol=0, atol=1e-6)):
                        eq += 1
                    elif r['est'] is not None and o['est'] is not None:
                        d = pose_diff(r['est'], o['est'])
                        worst = (max(worst[0], d[0]), max(worst[1], d[1]))
                e['identity'] = dict(reference='ws', compared=len(rs), equal_1e6=eq, max_dt_m=worst[0],
                                     max_drot_deg=worst[1])
        else:
            ref, kind = reference(name, meta)
            if ref is not None:
                e['identity'] = dict(reference=kind, **same_answers(rs, rows(ref), CB.FIELDS))
                if kind.startswith('ws'):
                    e['landmarks_vs_ws'] = same_landmarks(f.with_suffix('.lm.npz'), ref.with_suffix('.lm.npz'))
                    e['identity_split'] = same_given_landmarks(rs, rows(ref), f.with_suffix('.lm.npz'),
                                                               ref.with_suffix('.lm.npz'), CB.FIELDS)
        tot = (e['ms'] or {}).get('total')
        if tot and 'run_power_w' in e['power']:
            e['power']['energy_per_query_j'] = e['power']['run_power_w'] * tot[0] / 1e3
        summ[name] = e
    (CH / f'summary_{a.tag}.json').write_text(json.dumps(summ, indent=1, default=str))
    tables(summ, a.tag)


def tables(summ, tag):
    L = []
    # block 1
    L += ['## Block 1 (table 10.5a on the board): ms per query, median / 90% value', '',
          '| set | row | Jetson | workstation (stored 10.5a) | ratio of medians | identity: equal of compared | landmarks equal to the workstation |',
          '|---|---|---|---|---|---|---|']
    for s in SETS:
        for name, label, kind, fe, acc in (
                (f'{s}_gpuh_x8', 'ours single scan (A), x8', 'ours', 'gpuh', False),
                (f'{s}_gpuh_f32', 'ours single scan (A), f32', 'ours', 'gpuh', False),
                (f'{s}_gpu_x8', 'ours single scan (B), x8', 'ours', 'gpu', False),
                (f'{s}_gpu_f32', 'ours single scan (B), f32', 'ours', 'gpu', False),
                (f'{s}_gpuh_x8_acc', 'ours accumulation (A), x8', 'ours', 'gpuh', True),
                (f'{s}_gpuh_f32_acc', 'ours accumulation (A), f32', 'ours', 'gpuh', True),
                (f'{s}_gpu_x8_acc', 'ours accumulation (B), x8', 'ours', 'gpu', True),
                (f'{s}_gpu_f32_acc', 'ours accumulation (B), f32', 'ours', 'gpu', True),
                (f'{s}_bev', 'BEVPlace++', 'bev', '', False), (f'{s}_sc', 'Scan Context', 'sc', '', False)):
            e = summ.get(name)
            w = stat(rows(stored_ws(s, kind, fe, acc)), 'total')
            j = (e or {}).get('ms', {}).get('total') if e else None
            idn = (e or {}).get('identity', {})
            lmk = (e or {}).get('landmarks_vs_ws') or {}
            L.append(f'| {LABEL[s]} | {label} | {fmt(j)} | {fmt(w)} | {j[0] / w[0]:.1f} |' if j and w else
                     f'| {LABEL[s]} | {label} | {fmt(j)} | {fmt(w)} | - |')
            L[-1] += (f' {idn.get("equal", idn.get("equal_1e6", "-"))} of {idn.get("compared", "-")} |'
                      f' {lmk.get("equal", "-")} of {lmk.get("scans", "-")} |')
    # stages
    L += ['', '## Block 1 stages of ours (median ms; each stage its own median)', '',
          '| row | extraction | assembly | triples | lookup | fits and vote | groups | result copy | host | count check | rule A | total |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, e in summ.items():
        if name.startswith('b1_') and ('_gpuh_' in name or '_gpu_' in name) and '_off-' not in name and '_s4' not in name:
            m = e['ms'] or {}
            L.append(f'| {name} | ' + ' | '.join(f'{m[k][0]:.2f}' if k in m else '-' for k in (
                'extraction', 'assemble', 'triples', 'lookup', 'vote', 'fit', 'transfer', 'engine_host',
                'count_decision', 'rule_a', 'total')) + ' |')
    L += ['', '## BEVPlace++ stages (median ms)', '', '| row | image | network | retrieval | check | total |',
          '|---|---|---|---|---|---|']
    for name, e in summ.items():
        if name.endswith('_bev'):
            m = e['ms'] or {}
            L.append(f'| {name} | ' + ' | '.join(f'{m[k][0]:.2f}' if k in m else '-' for k in (
                'image', 'network', 'retrieval', 'check', 'total')) + ' |')
    # block 2
    L += ['', '## Block 2 (tables 14.4 / 14.6 on the board): ms per query, median / 90% value; memory', '',
          '| set | step | form | front-end | engine | total | workstation total (stored) | ratio | map load: MemAvailable drop GB | map GPU GB (torch) | load s | identity |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, e in summ.items():
        if not name.startswith('b2_'):
            continue
        mt, m = e['meta'], e['ms'] or {}
        st = '100' if mt['step'] == 'j100' else mt['step']
        sm = C16 / mt['set'].split('_', 1)[1] / st / f'{mt["form"]}.meta.json'
        w = json.loads(sm.read_text())['ms']['total'] if sm.exists() else None
        j = m.get('total')
        idn = e.get('identity', {})
        L.append(f'| {mt["set"]} | {mt["step"]} | {mt["form"]} | {fmt(m.get("extraction"))} | {fmt(m.get("engine_total"))} '
                 f'| {fmt(j)} | {fmt(w)} | {j[0] / w[0]:.1f} |' if j and w else
                 f'| {mt["set"]} | {mt["step"]} | {mt["form"]} | {fmt(m.get("extraction"))} | {fmt(m.get("engine_total"))} '
                 f'| {fmt(j)} | {fmt(w)} | - |')
        L[-1] += (f' {mt.get("map_load_mem_drop_gb") or 0:.2f} | {mt.get("map_gpu_gb") or 0:.2f} | {mt.get("load_s") or 0:.1f} |'
                  f' {idn.get("equal", "-")} of {idn.get("compared", "-")} ({idn.get("reference", "-")}) |')
    # accumulation with x8 beside f32 (docs/runtime_cuda.md section 12): Sejong and NCLT 0526 at map size
    L += ['', '## Accumulation with x8 and f32 (runtime_cuda.md section 12 rows): ms per query, median / 90% value', '',
          '| row | Jetson | workstation (acc8, same window per set) | ratio | identity: equal of compared | rule A same; '
          'largest pose difference of answers accepted on both | map GPU GB | map load: MemAvailable drop GB | load s |',
          '|---|---|---|---|---|---|---|---|---|']
    for name, e in summ.items():
        if not name.startswith(('b4_', 'b5_')):
            continue
        mt, m = e['meta'], e['ms'] or {}
        w = stat(rows(CH / 'acc8' / f'{name}.jsonl'), 'total')
        j = m.get('total')
        idn = e.get('identity', {})
        L.append(f'| {name} | {fmt(j)} | {fmt(w)} | ' + (f'{j[0] / w[0]:.1f}' if j and w else '-') +
                 f' | {idn.get("equal", "-")} of {idn.get("compared", "-")} | {idn.get("rule_a_same", "-")}; '
                 f'{idn.get("max_dt_m_accepted", float("nan")):.3f} m / {idn.get("max_drot_deg_accepted", float("nan")):.2f} deg'
                 f' | {mt.get("map_gpu_gb") or 0:.2f} | {mt.get("map_load_mem_drop_gb") or 0:.2f} | {mt.get("load_s") or 0:.1f} |')
    # block 3
    L += ['', '## Block 3 (speed options, NCLT, own map, x8): ms per query, median / 90% value', '',
          '| row | single scan | difference to all options (median) |', '|---|---|---|']
    for acc in (False, True):
        base = summ.get(f'b1_nclt_gpuh_x8{"_acc" if acc else ""}')
        for name, e in summ.items():
            if name.startswith('b1_nclt_gpuh_x8') and (('_acc' in name) == acc) and (
                    name.endswith(('_acc', '_x8')) or '_off-' in name or '_s4' in name):
                j = (e['ms'] or {}).get('total')
                b = (base or {}).get('ms', {}).get('total') if base else None
                L.append(f'| {name} | {fmt(j)} | {j[0] - b[0]:+.2f} |' if j and b else f'| {name} | {fmt(j)} | - |')
    # power
    L += ['', '## Power (board input VDD_IN, tegrastats)', '',
          '| row | GPU use before % | load before | idle W | run W | GPU use during % | energy per query J | under load |',
          '|---|---|---|---|---|---|---|---|']
    for name, e in summ.items():
        p = e['power']
        L.append(f'| {name} | {p.get("gpu_before", "-")} | {p.get("load_before", "-")} | '
                 f'{p.get("idle_power_w", float("nan")):.2f} | {p.get("run_power_w", float("nan")):.2f} | '
                 f'{p.get("gpu_during", float("nan")):.0f} | {p.get("energy_per_query_j", float("nan")):.3f} | '
                 f'{"yes" if p.get("under_load") else "no"} |')
    (CH / f'tables_{tag}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
