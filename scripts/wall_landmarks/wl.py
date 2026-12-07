"""Wall landmarks end to end (docs/wall_landmarks.md): method U (objects + top-view corners) against W (objects + wall
landmarks) and W+ (objects + corners + wall landmarks) on the development query sets of the size bench
(scripts/scale_lookup/bench.py: k13, n0526). Development data only.

  wl.py prep  --qset Q --m W            landmark caches of the queries and of the control queries
  wl.py maps  --qset Q --m W            own map of the method (U: the size bench's own map)
  wl.py run   --qset Q --m W --step own|ctl|x10 [--variants member=65536]
  wl.py score                            calibration (policy of U's freeze), both forms, oracle diagnosis, tables

Control queries (every answer is false; negatives of the calibration as in U's freeze): k13 = 500 frames of KITTI 15
(development; U's control sequence of KITTI 13) against the k13 map; n0526 = 500 of the n0526 queries against the k13
map (a map without NCLT; U used the KITTI 00 map, a test sequence, which this study must not use).
Ground truth: only the map builder and ``eval`` (labels, ORACLE diagnosis) read it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'scale_lookup'))
import bench as B  # noqa: E402

Dm, Pa = B.Dm, B.Pa
WL = Dm.MAIN / 'data' / 'work' / 'demos' / 'wall_landmarks'
WCONF = REPO / 'configs' / 'wall_landmarks' / 'w.toml'
N_CTL = 500
CTL = {'k13': dict(data='kitti', seq='15'), 'n0526': dict(data='nclt', seq='2012-05-26')}
_orig_method, _orig_own = B.method, B.own_dir


def method_of(m, qs):
    import lc as L
    data = B.QSETS[qs]['data']
    if m == 'U':
        return _orig_method(qs)
    name = {'W': 'ours_w', 'Wp': 'ours_wp', 'W2': 'ours_w2'}[m] + ('_nclt' if data == 'nclt' else '_car')
    return L.OursLC('cpu', WCONF, name)


def own_of(m, qs):
    if m == 'U':
        return _orig_own(qs)
    q = B.QSETS[qs]
    return WL / 'parts' / f'ours_{m.lower()}_{q["data"]}' / f'ours_{m.lower()}_{q["data"]}_own_{qs}' / 'map'


def ctl_frames(qs):
    c = CTL[qs]
    if qs == 'n0526':
        f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    else:
        f = np.arange(Pa.source(c['data']).n(c['seq']))
    return f[np.linspace(0, len(f) - 1, N_CTL).round().astype(int)]


def _cache(m, qs, seq, frames):
    from lc import _frame
    mm = method_of(m, qs)
    D = Pa.source(B.QSETS[qs]['data'])
    ex = mm.m.extract
    miss, t0 = 0, time.perf_counter()
    for k, i in enumerate(frames):
        uid = D.uid(seq, int(i))
        if not ex.path(uid).exists():
            miss += 1
            ex(_frame(uid, D.scan(seq, int(i))))
        if k % 250 == 0:
            print(f'  {seq}: {k}/{len(frames)} {time.perf_counter() - t0:.0f} s', flush=True)
    return miss


def cmd_prep(a):
    qs = a.qset
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    n1 = _cache(a.m, qs, B.QSETS[qs]['qseq'], f)
    n2 = _cache(a.m, qs, CTL[qs]['seq'], ctl_frames(qs))
    print(f'{qs} {a.m}: {n1} query and {n2} control landmark sets computed', flush=True)


def cmd_maps(a):
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    qs = a.qset
    q = B.QSETS[qs]
    D = B.source(qs)
    m = method_of(a.m, qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    own = own_of(a.m, qs)
    if not (own / '.built').exists():
        kf = Dm.keyframes(D.poses(q['mseq']), B.map_frames(qs), 2.0)
        print(f'own map {qs} {a.m}: {len(kf)} keyframes', flush=True)
        t = m.build(D, q['mseq'], kf, own)
        print(f'built in {t:.0f} s', flush=True)
    if not engine_cache_path(own, ecfg, sel).exists():
        build_engine(own, ecfg, sel, gpu=False)
    print(engine_cache_path(own, ecfg, sel), flush=True)


def joint_dir(m, qs, step):
    return WL / 'maps' / f'ours_{m.lower()}' / f'ours_{m.lower()}_{qs}_all_{step}' / 'map'


def cmd_parts(a):
    """Task 3: the distractor parts of a step of the size bench built again with the method (its own landmarks of the
    same keyframes; the size bench's parts are U maps), then the joint map (own map + parts) as bench.union2."""
    import mapsize as Ms
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    qs, mname = a.qset, a.m
    q = B.QSETS[qs]
    m = method_of(mname, qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    pre = f'ours_{mname.lower()}_{q["data"]}'
    own = own_of(mname, qs)
    for st in a.steps.split(','):
        sw = joint_dir(mname, qs, st)
        if (sw / '.built').exists():
            print(f'{st}: exists', flush=True)
            continue
        blocks = [] if st.startswith('x') else [(own, np.eye(4), False)]
        for p in B.plan(qs)['steps'][st.lstrip('x')]:
            if p['mirror']:
                raise SystemExit('mirrored parts are not supported here')
            Dp = Pa.source(p['data'])
            kf = Ms.part_frames(p)
            wd = WL / 'parts' / pre / Ms.uname(pre, Ms.part_name(p, kf)) / 'map'
            t0 = time.perf_counter()
            if not (wd / '.built').exists():
                print(f'part {wd.parent.name}: {len(kf)} keyframes', flush=True)
                m.build(Dp, p['seq'], kf, wd)
            if not engine_cache_path(wd, ecfg, sel).exists():
                build_engine(wd, ecfg, sel, gpu=False)
            print(f'  {wd.parent.name}: {time.perf_counter() - t0:.0f} s', flush=True)
            blocks.append((wd, Ms._place(dict(G=Ms.G_of(p), mirror=False)), False))
        sw.mkdir(parents=True, exist_ok=True)
        B.union2(blocks, sw, ecfg, sel)
        (sw / '.built').write_text('ok')
        print(f'{st}: {len(blocks)} blocks', flush=True)


def cmd_run(a):
    qs, m = a.qset, a.m
    B.method = lambda q: method_of(m, q)
    B.own_dir = lambda q: own_of(m, q)
    if a.step == 'ctl':
        from lc import _frame
        c = CTL[qs]
        D = Pa.source(c['data'])
        k13_map = own_of(m, 'k13')

        def load_ctl(q, limit=0):
            f = ctl_frames(q)
            mm = method_of(m, q)
            lms = []
            for i in f:
                uid = D.uid(c['seq'], int(i))
                if not mm.m.extract.path(uid).exists():
                    raise SystemExit(f'{uid}: no landmark cache (run prep)')
                lms.append(mm.m.extract(_frame(uid, np.zeros((0, 3), np.float32))))
            return f, lms
        B.load_queries = load_ctl
        B.step_dir = lambda q, s: k13_map
    elif a.step != 'own' and m != 'U':
        B.step_dir = lambda q, s: joint_dir(m, q, s)   # joint maps of task 3 (U: the size bench's joint maps)
    a.runs = str(WL / 'runs' / m)
    a.tag = ''
    a.limit = 0
    a.gpu_gb = 0.0
    a.lookup = ''
    a.codes = ''
    B.cmd_run(a)


# ---- evaluation (ground truth here only) ----------------------------------------------------------------------------
GRID = (0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80)      # delta grid of U's freeze (u_freeze.py)
MARGIN = 2.0                                                        # theta = largest negative + 2 (MARGIN_COUNT)


def calibrate(s, g, lab):
    """Policy of docs/spires_tls_bench.md 19.0 as in U's freeze (tls_lmrules.calibrate): for each delta of the grid
    theta = largest negative score with lead >= delta, + 2; the delta with the most found (ties: larger delta)."""
    best = None
    neg = np.isin(lab, ['wrong', 'control'])
    for x in GRID:
        ok = g >= x
        th = (s[ok & neg].max() + MARGIN) if (ok & neg).any() else MARGIN
        f = int((ok & (s >= th) & (lab == 'true')).sum())
        if best is None or f > best[2] or (f == best[2] and x > best[1]):
            best = (float(th), float(x), f)
    return best[0], best[1]


def rows_of(m, qs, step):
    f = WL / 'runs' / m / qs / step
    out = {}
    for p in sorted(f.glob('*.jsonl')):
        out[p.stem] = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return out


def label(qs, rows, ctl=False):
    """Per query: score s, lead g, label (true / near / wrong / control / none), place error, positive flag, oracle
    rank of the true place among the stored groups, votes of the true group and of the best false group."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    T_true = {int(i): (z['T'][k], z['dist'][k]) for k, i in enumerate(f)}
    out = []
    for r in rows:
        sc, pk, gm = r.get('lm_score'), r.get('lm_pick'), r.get('lm_margin')
        s = float(sc[int(pk)]) if isinstance(sc, list) and pk is not None else -np.inf
        g = float(gm) if gm is not None else -np.inf
        d = dict(s=s, g=g, has=r['est'] is not None, n=r['n_lm'], cand=r['counts'].get('candidates', 0),
                 examined=r['counts'].get('examined', -1), ms=1e3 * r['wall_s'], pos=False, te=np.nan,
                 rank=None, v_true=0, v_false=0, c_true=0, c_false=0)
        if ctl:
            d['lab'] = 'control' if r['est'] is not None else 'none'
            gv = r.get('g_votes') or []
            d['v_false'] = max(gv) if gv else 0
            out.append(d)
            continue
        Tg, dist = T_true[r['frame']]
        d['pos'] = bool(dist < 5.0)
        if r['est'] is not None:
            T = np.asarray(r['est']).reshape(4, 4)
            te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
            re = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1))))
            d['te'] = te
            d['lab'] = 'true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
        else:
            d['lab'] = 'none'
        gt, gv, gc = r.get('g_t') or [], r.get('g_votes') or [], r.get('g_count') or []
        de = [float(np.linalg.norm(np.asarray(t[:2]) - Tg[:2, 3])) for t in gt]
        tr = [k for k, x in enumerate(de) if x <= 5.0]
        fa = [k for k, x in enumerate(de) if x > 15.0]
        d['rank'] = tr[0] + 1 if tr else None
        d['v_true'] = gv[tr[0]] if tr else 0
        d['v_false'] = max(gv[k] for k in fa) if fa else 0
        d['c_true'] = gc[tr[0]] if tr and gc else 0
        d['c_false'] = max(gc[k] for k in fa) if fa and gc else 0
        out.append(d)
    return out


def decide(L, th, de):
    return [d['has'] and d['s'] >= th and d['g'] >= de for d in L]


def forms(L, C, th, de):
    acc, cacc = decide(L, th, de), decide(C, th, de)
    o = dict(found=0, near=0, wrong=0, control=int(sum(cacc)), pos=0, pos_place=0, pos_pose=0, pos_wrong=0,
             pos_answers=0)
    for d, a in zip(L, acc):
        o['pos'] += int(d['pos'])
        if not a:
            continue
        o[{'true': 'found', 'near': 'near', 'wrong': 'wrong'}[d['lab']]] += 1
        if d['pos']:
            o['pos_answers'] += 1
            o['pos_place'] += int(d['te'] <= 5)
            o['pos_pose'] += int(d['lab'] == 'true')
            o['pos_wrong'] += int(d['te'] > 5)
    return o


def recall100(L, C, de):
    """Recall at 100% precision, the test2 score swept over the queries whose lead reaches delta. (a) right = within
    5 m, false = beyond it, over the positives; (b) right = 2 m and 5 deg, false = beyond 15 m or a control answer,
    over all queries (and the control queries)."""
    out = {}
    for form in ('a', 'b'):
        items = []
        for d in L:
            if not (d['has'] and d['g'] >= de):
                continue
            if form == 'a':
                if not d['pos']:
                    continue
                items.append((d['s'], d['te'] <= 5, d['te'] > 5))
            else:
                items.append((d['s'], d['lab'] == 'true', d['lab'] == 'wrong'))
        if form == 'b':
            items += [(d['s'], False, True) for d in C if d['has'] and d['g'] >= de]
        items.sort(key=lambda t: -t[0])
        best, right = 0, 0
        for s_, r_, f_ in items:
            if f_:
                break
            right += int(r_)
            best = right
        den = sum(d['pos'] for d in L) if form == 'a' else len(L)
        out[form] = 100.0 * best / max(den, 1)
    return out


def map_info(m, qs):
    from ellipse_recog.landmarks.map import LandmarkMap
    wd = own_of(m, qs)
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag)
    nobs = int((np.asarray(lm.obs_owner) >= 0).sum())
    return dict(landmarks=int(len(lm.xyz)), by_tag={int(t): int((tag == t).sum()) for t in np.unique(tag)},
                keyframes=int(len(lm.keyframes)), observations=nobs,
                bytes_lm=int(13 * len(lm.xyz)), bytes_views=int(4 * nobs),
                file_bytes=int((wd / 'landmarks.npz').stat().st_size))


def cmd_eval(a):
    frozen = json.loads((Dm.OUT / 'unified_frozen.json').read_text())
    res = []
    for qs in ('k13', 'n0526'):
        for m in ('U', 'W', 'Wp', 'W2'):
            R, Rc = rows_of(m, qs, 'own'), rows_of(m, qs, 'ctl')
            for v, rows in R.items():
                if v not in Rc:
                    continue
                L, C = label(qs, rows), label(qs, Rc[v], ctl=True)
                s = np.array([d['s'] for d in L + C])
                g = np.array([d['g'] for d in L + C])
                lab = np.array([d['lab'] if d['has'] else 'none' for d in L + C], object)
                th, de = calibrate(s, g, lab)
                fz = frozen[B.QSETS[qs]['pair']]
                tr = [d for d in L if d['pos']]
                meta = json.loads((WL / 'runs' / m / qs / 'own' / f'{v}.meta.json').read_text())
                e = dict(qset=qs, m=m, variant=v, queries=len(L), control=len(C), theta=th, delta=de,
                         cal=forms(L, C, th, de), rec=recall100(L, C, de),
                         frozen_u=dict(theta=fz['theta'], delta=fz['delta'], **forms(L, C, fz['theta'], fz['delta'])),
                         rec_frozen_u=recall100(L, C, fz['delta']),
                         lm_med=float(np.median([d['n'] for d in L])),
                         cand_med=float(np.median([d['cand'] for d in L])),
                         examined_med=float(np.median([d['examined'] for d in L])),
                         ms_med=float(np.median([d['ms'] for d in L])),
                         ms_ctl_med=float(np.median([d['ms'] for d in C])),
                         oracle_first=float(np.mean([d['rank'] == 1 for d in tr])) if tr else np.nan,
                         oracle_top10=float(np.mean([d['rank'] is not None for d in tr])) if tr else np.nan,
                         v_true_med=float(np.median([d['v_true'] for d in tr])) if tr else np.nan,
                         v_false_med=float(np.median([d['v_false'] for d in tr])) if tr else np.nan,
                         c_true_med=float(np.median([d['c_true'] for d in tr])) if tr else np.nan,
                         c_false_med=float(np.median([d['c_false'] for d in tr])) if tr else np.nan,
                         s_true_med=float(np.median([d['s'] for d in L if d['lab'] == 'true'])) if any(
                             d['lab'] == 'true' for d in L) else np.nan,
                         s_neg_max=float(max([d['s'] for d in L + C if d['lab'] in ('wrong', 'control')],
                                             default=np.nan)),
                         pos=len(tr), map=meta['map']['triples'], mapinfo=map_info(m, qs))
                res.append(e)
                print(json.dumps(e), flush=True)
    # task 3: joint maps (the pair calibrated on the own map and its control; U's frozen pair)
    for e0 in list(res):
        qs, m, v = e0['qset'], e0['m'], e0['variant']
        for sd in sorted((WL / 'runs' / m / qs).iterdir()):
            if sd.name in ('own', 'ctl') or not (sd / f'{v}.jsonl').exists():
                continue
            L = label(qs, rows_of(m, qs, sd.name)[v])
            tr = [d for d in L if d['pos']]
            meta = json.loads((sd / f'{v}.meta.json').read_text())
            e = dict(qset=qs, m=m, variant=v, step=sd.name, queries=len(L), theta=e0['theta'], delta=e0['delta'],
                     cal=forms(L, [], e0['theta'], e0['delta']),
                     frozen_u=forms(L, [], e0['frozen_u']['theta'], e0['frozen_u']['delta']),
                     cand_med=float(np.median([d['cand'] for d in L])),
                     examined_med=float(np.median([d['examined'] for d in L])),
                     ms_med=float(np.median([d['ms'] for d in L])),
                     oracle_first=float(np.mean([d['rank'] == 1 for d in tr])),
                     oracle_top10=float(np.mean([d['rank'] is not None for d in tr])),
                     v_true_med=float(np.median([d['v_true'] for d in tr])),
                     v_false_med=float(np.median([d['v_false'] for d in tr])),
                     map=meta['map']['triples'], map_objects=meta['map']['objects'], pos=len(tr))
            res.append(e)
            print(json.dumps(e), flush=True)
    (WL / 'eval.json').write_text(json.dumps(res, indent=1))


def cmd_tables(a):
    """Markdown tables of docs/wall_landmarks.md from eval.json, spires/score.json and keypoints/*.json."""
    E = json.loads((WL / 'eval.json').read_text())
    own = [e for e in E if 'step' not in e]
    print('| Set | Variant | landmarks per query (median) | map landmarks | landmark map bytes (13 B each) | + views (4 B per '
          'observation) | map triples | candidates per query (median) | map tuples read per query (median) | ORACLE: '
          'true place first / in top 10 | ORACLE: votes true / best false group (median) | engine + decision ms '
          '(median, indicative) |')
    print('|' + '---|' * 12)
    for e in own:
        mi = e['mapinfo']
        print(f"| {e['qset']} | {e['m']} | {e['lm_med']:.0f} | {mi['landmarks']:,} | {mi['bytes_lm'] / 1e6:.2f} MB | "
              f"{mi['bytes_views'] / 1e6:.2f} MB | {e['map'] / 1e6:.2f} M | {e['cand_med']:,.0f} | "
              f"{e['examined_med'] / 1e6:.1f} M | {100 * e['oracle_first']:.1f}% / {100 * e['oracle_top10']:.1f}% | "
              f"{e['v_true_med']:.0f} / {e['v_false_med']:.0f} | {e['ms_med']:.0f} |")
    print()
    print('| Set | Variant | pair (theta, delta) | (a) place / pose of positives (wrong) | (b) found / near / wrong, c '
          '| recall at 100% precision (a) / (b) | U frozen pair: (b) found / near / wrong, c |')
    print('|' + '---|' * 7)
    for e in own:
        c, f = e['cal'], e['frozen_u']
        print(f"| {e['qset']} | {e['m']} | ({e['theta']:g}, {e['delta']:g}) | {c['pos_place']} / {c['pos_pose']} of "
              f"{c['pos']} ({c['pos_wrong']}) | {c['found']} / {c['near']} / {c['wrong']}, c {c['control']} | "
              f"{e['rec']['a']:.1f} / {e['rec']['b']:.1f} | ({f['theta']:g}, {f['delta']:g}): {f['found']} / "
              f"{f['near']} / {f['wrong']}, c {f['control']} |")
    print()
    print('| Variant | map | map triples | map objects | candidates per query | map tuples read per query | ORACLE first / '
          'top 10 | votes true / false | (b) own pair: found / near / wrong | ms (indicative) |')
    print('|' + '---|' * 10)
    for e in [e for e in E if 'step' in e]:
        c = e['cal']
        print(f"| {e['m']} | k13 + {e['step']} km | {e['map'] / 1e6:.2f} M | {e['map_objects']:,} | "
              f"{e['cand_med']:,.0f} | {e['examined_med'] / 1e6:.1f} M | {100 * e['oracle_first']:.1f}% / "
              f"{100 * e['oracle_top10']:.1f}% | {e['v_true_med']:.0f} / {e['v_false_med']:.0f} | {c['found']} / "
              f"{c['near']} / {c['wrong']} | {e['ms_med']:.0f} |")
    S = json.loads((WL / 'spires' / 'score.json').read_text())
    print()
    for m, s in S.items():
        mp = s['maps']
        o, f = s['res']['own'], s['res']['frozen_u']
        print(f"Spires {m}: lm {s['lm_med']:.0f} (type 1/2: {s['wall_med']:.0f}); map landmarks "
              f"{sum(v['landmarks'] for v in mp.values()):,}; bytes {sum(v['bytes_lm'] for v in mp.values()) / 1e6:.2f} MB; "
              f"views {sum(4 * v['observations'] for v in mp.values()) / 1e6:.2f} MB; triples "
              f"{sum(v['triples'] for v in mp.values()) / 1e6:.2f} M; cand {s['cand_med']:,.0f}; examined "
              f"{s['examined_med']:,.0f}; oracle {100 * s['oracle_first']:.1f} / {100 * s['oracle_top10']:.1f}; votes "
              f"{s['v_true_med']:.0f} / {s['v_false_med']:.0f}; ms {s['ms_med']:.0f}; own ({o['theta']:g}, {o['delta']:g}) "
              f"{o['true']} / {o['near']} / {o['wrong']}, c {o['control']}; frozen (18.8, 5) {f['true']} / {f['near']} / "
              f"{f['wrong']}, c {f['control']}; recall100 (b) {s['recall100_b']:.1f}")
    print()
    print('| Set | Detector | landmarks per scan (median / mean) | 0.3 m: found % / chance % / ratio | 0.5 m | 1.0 m | '
          'error (m) |')
    print('|' + '---|' * 7)
    for name in ('nclt', 'kitti13', 'spires_keble', 'spires_cc'):
        p = WL / 'keypoints' / f'{name}.json'
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        for d, v in s.items():
            if isinstance(v, dict) and 'found_0.3' in v:
                print(f"| {name} | {d} | {v['per_scan_median']:.0f} / {v['per_scan_mean']:.1f} | " + ' | '.join(
                    f"{100 * v[f'found_{r}']:.1f} / {100 * v[f'chance_{r}']:.2f} / {v[f'ratio_{r}']:.1f}"
                    for r in (0.3, 0.5, 1.0)) + f" | {v['err_median']:.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'maps', 'parts', 'run', 'score', 'tables'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--m', default='W')
    ap.add_argument('--step', default='own')
    ap.add_argument('--steps', default='')
    ap.add_argument('--variants', default='member=65536')
    a = ap.parse_args()
    {'prep': cmd_prep, 'maps': cmd_maps, 'parts': cmd_parts, 'run': cmd_run, 'score': cmd_eval, 'tables': cmd_tables}[a.cmd](a)


if __name__ == '__main__':
    main()
