"""Map-size study with statistics a robot can have (docs/proof/scale_statistics.md; open item M23).

The final design reads its accept thresholds from the view statistics of a map (map-only step, map_null.md 13, 17).
In the map-size study (docs/proof/f_forests_scale.md) the stored rows use the statistics of the query's home map
(rule 3 here, the stored rule). Two rules a robot can apply, fixed before any result was seen:

  rule 1 (joint map)     the map-only step on a uniform random sample of the views of the whole joint map
                         (n1 = min(all, max(home views, 2000)) views, seed 20261226); thresholds from it
  rule 2 (answered part) the map-only step on a random sample of min(views of the part, 300) views of every part of the
                         joint map (seed [20261226, part]); the answer is decided with the statistics of the part that
                         holds the keyframe nearest to the answered pose (known after the vote, without the truth)
  rule 3 (home map)      the stored rule: statistics of the own map alone (f_forests_scale files); the check

Every sampled view runs against the whole joint map with the lookup of the stored runs (final_run.sh:
inplace:fmt=none,sub=1,quota=256, cell cap 256, member room 65,536, list of 50; map_null.run_views unchanged).
Views with fewer than 10 landmarks are not sampled (run_views skips them). Out-of-map steps (xj<km>, x<km>): the
stored runs without the own map, decided with the samples of the joint map of the same size without the own part
(rule 1) and the part of the answer (rule 2); these runs hold no object count, so only the two tests are decided.

  scale_stats.py plan  --qset Q --steps ...         blocks of every joint map, eligible views, the samples
  scale_stats.py null  --qset Q --step S --chunk i/n map-only step of chunk i of the sampled views
  scale_stats.py table                               three rules, two and three tests; checks; OUT/scale_stats.json

Ground truth: table only (test_eval.classify). No change under src/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'proof'))
import f_scale as FS  # noqa: E402  (patches bench.joint_dir: the joint maps rebuilt on T9)

B, TE = FS.B, FS.TE
OUT = ROOT / 'data' / 'work' / 'demos' / 'scale_stats'
T9S = Path('/media/leonard/T9/ellipse-recog/scale_stats')
SEED, K_PART, N1_MIN, MIN_LM = 20261226, 300, 2000, 10
STEPS = {'t_kitti00': ('j10', 'j30', 'j100', 'j316', 'j1000'), 't_dcc02': ('j10', 'j30', 'j100', 'j316', 'j1000'),
         't_nclt0204': ('j10', 'j30', 'j100', 'j316', 'j1000'), 'k13': ('10', '30', '100'),
         'n0526': ('10', '30', '100', 'tj1000')}
XSTEPS = {'t_kitti00': ('xj10', 'xj30', 'xj100', 'xj316', 'xj1000'),
          't_dcc02': ('xj10', 'xj30', 'xj100', 'xj316', 'xj1000'),
          't_nclt0204': ('xj10', 'xj30', 'xj100', 'xj316', 'xj1000'), 'k13': ('x10', 'x30', 'x100'),
          'n0526': ('x10', 'x30', 'x100')}


def map_dir(qs, step):
    return B.step_dir(qs, step)


def key_of(qs, step):
    return map_dir(qs, step).parent.name


def block_list(qs, step):
    """[(name, landmark folder, mirror, G)] of the map of a step, in the order of the union (own map first)."""
    import mapsize as Ms
    if qs == 'n0526' and step == 'tj1000':
        return block_list('t_nclt0204', 'j1000')
    q = B.QSETS[qs]
    pre = f'ours_u_{q["data"]}'
    if step == 'own':                              # the check of the map-only step (own map alone)
        return [('own', B.own_dir(qs), False, np.eye(4))]
    parts = json.loads(FS.PLAN.read_text())[q['plan']]['steps'][step[1:]] if step.startswith('j') else \
        B.plan(qs)['steps'][step]
    out = [('own', B.own_dir(qs), False, np.eye(4))]
    for p in parts:
        kf = Ms.part_frames(p)
        name = Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf))
        base = B.MS / 'parts' / pre / name / 'map'
        if not (base / 'landmarks.npz').exists():
            base = FS.T9_OUT / 'parts' / pre / name / 'map'
        out.append((name + ('_m' if p['mirror'] else ''), base, bool(p['mirror']),
                    Ms._place(dict(G=Ms.G_of(p), mirror=p['mirror']))))
    return out


def cmd_plan(a):
    """Blocks of each joint map (checked against the joint keyframes), the views with at least 10 landmarks, the two
    samples and the landmark indices of every sampled view (so the map-only step needs no observation arrays)."""
    from ellipse_recog.gpu.mapload import npz_mmap
    MIR = np.diag([1.0, -1.0, 1.0, 1.0])
    for st in a.steps.split(','):
        key = key_of(a.qset, st)
        f = T9S / 'samples' / f'{key}.npz'
        if f.exists():
            print(f'{key}: samples exist', flush=True)
            continue
        wd = map_dir(a.qset, st)
        z = npz_mmap(wd / 'landmarks.npz', ('keyframes', 'obs_kf', 'obs_owner'))
        K = np.asarray(z['keyframes'])
        bl = block_list(a.qset, st)
        nk, first = [], []
        for name, base, mir, G in bl:
            kb = np.load(base / 'landmarks.npz')['keyframes']
            nk.append(len(kb))
            k0 = MIR @ kb[0] @ MIR if mir else kb[0]
            first.append((G @ k0)[:3, 3])
        start = np.r_[0, np.cumsum(nk)]
        if start[-1] != len(K):
            raise SystemExit(f'{key}: blocks hold {start[-1]} keyframes, the joint map {len(K)}')
        err = max(float(np.linalg.norm(K[s, :3, 3] - p)) for s, p in zip(start[:-1], first))
        if err > 1e-3:
            raise SystemExit(f'{key}: first keyframe of a block off by {err} m')
        ok = np.asarray(z['obs_kf']).astype(np.int64)
        ow = np.asarray(z['obs_owner']).astype(np.int64)
        o = np.argsort(ok, kind='stable')
        oks, ows = ok[o], ow[o]
        del ok, ow, o
        ends = np.searchsorted(oks, np.arange(len(K) + 1))
        # distinct landmarks per keyframe (place_bg.views: np.unique of the owners of its observations)
        w = int(ows.max()) + 2
        srt = np.sort(oks * w + (ows + 1))
        newp = np.r_[True, srt[1:] != srt[:-1]]
        nlm = np.bincount(srt[newp] // w, minlength=len(K))
        del srt, newp
        elig = nlm >= MIN_LM
        part = np.repeat(np.arange(len(bl)), nk)
        ev = np.flatnonzero(elig)
        n_home = int(elig[:nk[0]].sum())
        n1 = min(len(ev), max(n_home, N1_MIN))
        s1 = np.sort(np.random.default_rng(SEED).choice(ev, n1, replace=False))
        s2 = []
        for b in range(len(bl)):
            e = ev[part[ev] == b]
            s2.append(np.sort(np.random.default_rng([SEED, b]).choice(e, min(len(e), K_PART), replace=False)))
        s2 = np.concatenate(s2)
        run = np.union1d(s1, s2)
        idx = [np.unique(ows[ends[j]:ends[j + 1]]) for j in run]
        T9S.joinpath('samples').mkdir(parents=True, exist_ok=True)
        np.savez(f, run=run, s1=s1, s2=s2, idx_flat=np.concatenate(idx).astype(np.int64),
                 idx_len=np.array([len(x) for x in idx], np.int64), start=start, n_lm=nlm,
                 names=np.array([b[0] for b in bl]), mirror=np.array([b[2] for b in bl]))
        print(json.dumps(dict(map=key, blocks=len(bl), keyframes=int(len(K)), eligible=int(len(ev)), home=n_home,
                              s1=int(len(s1)), s2=int(len(s2)), run=int(len(run)), first_kf_err_m=err)), flush=True)


class _Views:
    """place_bg.views for the sampled views only (landmark indices from the sample file)."""

    def __init__(self, smp, K):
        self.K = K
        off = np.r_[0, np.cumsum(smp['idx_len'])]
        flat = smp['idx_flat']
        self.d = {int(j): flat[off[i]:off[i + 1]] for i, j in enumerate(smp['run'])}

    def __len__(self):
        return len(self.K)

    def __getitem__(self, j):
        return self.d[int(j)], self.K[j]


class _Z(dict):
    @property
    def files(self):
        return list(self.keys())


def cmd_null(a):
    import place_bg as PB
    from ellipse_recog.gpu.mapload import npz_mmap
    sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
    import map_null as MN
    qs, st = a.qset, a.step
    i, n = (int(x) for x in a.chunk.split('/'))
    key = key_of(qs, st)
    out = T9S / 'null' / f'{key}_c{i:02d}of{n:02d}.npz'
    if out.exists():
        print(f'{out.name} exists', flush=True)
        return
    smp = np.load(T9S / 'samples' / f'{key}.npz')
    sel = np.array_split(smp['run'], n)[i]
    lay = FS.layout_of('t_nclt0204' if st == 'tj1000' else qs, 'j1000' if st == 'tj1000' else st)
    if not lay.exists():
        raise SystemExit(f'{key}: no layout file {lay}')
    wd0 = map_dir(qs, st)
    zz = npz_mmap(wd0 / 'landmarks.npz', ('xyz', 'saliency', 'size', 'tag', 'keyframes'))
    Z = _Z(zz)
    V = _Views(smp, np.asarray(zz['keyframes']))
    PB.views = lambda wd: (Z, V)
    m = B.method(qs)
    m.m.lmrule['top'] = 50
    m.m.params['gpu']['lookup'] = FS.FORM
    m.m.params['gpu']['gpu_memory_gb'] = 10.0
    wd = wd0
    if B.MS in wd.parents:
        wd = B.link_dir(wd, m.m.ecfg, m.m._map_select())
    m.load(wd)
    be = m.m.backend
    be.member_cap = 65536
    be.opt.update(cell_cap=256)
    nrun, dt = MN.run_views(m.m, wd, out, sel=sel, tag='ss')
    print(f'{key} chunk {i}/{n}: {nrun} of {len(sel)} views in {dt:.0f} s ({1e3 * dt / max(nrun, 1):.0f} ms per view)',
          flush=True)


# ---- table (ground truth here only) ---------------------------------------------------------------------------------
def load_null(key):
    fs = sorted((T9S / 'null').glob(f'{key}_c*.npz'))
    if not fs:
        return None
    n = int(fs[0].stem.rsplit('of', 1)[1])
    if len(fs) != n:
        return None
    zs = [dict(np.load(f)) for f in fs]
    return {k: np.concatenate([z[k] for z in zs]) for k in ('view', 'n', 'pos', 'score', 'obj', 't')}


def sub(z, views):
    k = np.isin(z['view'], views)
    return {a: b[k] for a, b in z.items()}


def tails(z):
    import ellipse_recog.core.map_statistics as MS
    v = MS.view_statistics(z)
    nb = int(np.isfinite(v['best']).sum())
    if nb < MS.MIN_VIEWS:
        return None
    return dict(b=MS.tail_model(v['best']), l=MS.tail_model(v['lead']), o=MS.object_tail(v), views=nb)


def levels(t):
    import ellipse_recog.core.map_statistics as MS
    return None if t is None else dict(theta=round(float(MS.level(t['b'])), 2), delta=round(float(MS.level(t['l'])), 2),
                                       obj=round(float(MS.level(t['o'])), 2), views=t['views'])


def decide(s, g, o, t, three):
    """Two or three tests with tails t; (answer, no-object flag). No tails (fewer than 20 views): no answer."""
    import ellipse_recog.core.map_statistics as MS
    if t is None:
        z = np.zeros(len(s), bool)
        return z, z
    S, G, ok = MS.decide(s, g, t['b'], t['l'])
    if not three:
        return ok, np.zeros(len(s), bool)
    miss = ok & ~np.isfinite(o)
    oo = np.where(np.isfinite(o), o, 0.0)
    _, _, _, _, _, ok3 = MS.decide_f(s, g, np.where(ok & ~np.isfinite(o), 0.0, oo), t['b'], t['l'], t['o'])
    return ok3 & ~miss, miss


def cmd_table(a):
    import ellipse_recog.core.map_statistics as MS
    from scipy.spatial import cKDTree
    recs, thr = [], {}
    for qs in ('t_kitti00', 't_dcc02', 't_nclt0204', 'k13', 'n0526'):
        vh = MS.view_statistics(np.load(FS.OUT / 'null' / f'{qs}_q256.npz'))
        t3 = dict(b=MS.tail_model(vh['best']), l=MS.tail_model(vh['lead']), o=MS.object_tail(vh),
                  views=int(np.isfinite(vh['best']).sum()))
        thr[f'{qs}/home'] = levels(t3)
        for st in ('own',) + STEPS[qs] + XSTEPS[qs]:
            out_map = st.startswith('x')
            jst = st[1:] if out_map else st
            if out_map:
                f = B.OUT / 'runs' / qs / st / f'{FS.V}_fin.jsonl'
                rows = FS.rows_of(f) if f.exists() else None
                obj = None
            else:
                f = FS.OUT / 'runs' / qs / st / f'{FS.V}_f3.jsonl'
                rows = FS.rows_of(f) if f.exists() else None
                obj = json.loads((f.parent / 'obj_f3.json').read_text()) if rows else None
            if rows is None:
                print(f'{qs} {st}: no run', flush=True)
                continue
            s, g, has = TE.MN.sg(rows)
            o = np.full(len(rows), np.nan) if obj is None else \
                np.array([MS.pick_value(obj.get(str(r['frame'])), r.get('lm_pick')) for r in rows])
            o = np.where(has, o, 0.0)
            rule_t = {'3': t3}
            part_of = None
            if st != 'own':
                key = key_of(qs, jst)
                z = load_null(key)
                if z is None:
                    print(f'{qs} {st}: map-only step of {key} not complete', flush=True)
                    continue
                smp = np.load(T9S / 'samples' / f'{key}.npz')
                start = smp['start']
                vpart = np.searchsorted(start, z['view'], 'right') - 1
                s1 = smp['s1'] if not out_map else smp['s1'][smp['s1'] >= start[1]]
                rule_t['1'] = tails(sub(z, s1))
                ptails = {}
                for b in range(len(start) - 1):
                    vb = smp['s2'][(smp['s2'] >= start[b]) & (smp['s2'] < start[b + 1])]
                    ptails[b] = tails(sub(z, vb)) if len(vb) else None
                from ellipse_recog.gpu.mapload import npz_mmap
                K = np.asarray(npz_mmap(map_dir(qs, jst) / 'landmarks.npz', ('keyframes',))['keyframes'])[:, :2, 3]
                lo = start[1] if out_map else 0
                tree = cKDTree(K[lo:])
                est = np.array([np.asarray(r['est']).reshape(4, 4)[:2, 3] if r['est'] is not None else [np.nan] * 2
                                for r in rows])
                part_of = np.full(len(rows), -1)
                okm = np.isfinite(est).all(1)
                part_of[okm] = np.searchsorted(start, tree.query(est[okm])[1] + lo, 'right') - 1
                rule_t['2'] = ptails
                if not out_map:
                    thr[f'{qs}/{st}/rule1'] = levels(rule_t['1'])
                    lv = {b: levels(t) for b, t in ptails.items()}
                    th = np.array([v['theta'] for v in lv.values() if v])
                    de = np.array([v['delta'] for v in lv.values() if v])
                    ob = np.array([v['obj'] for v in lv.values() if v])
                    thr[f'{qs}/{st}/rule2'] = dict(
                        home=lv[0], parts=len(lv), parts_without=int(sum(v is None for v in lv.values())),
                        theta_min_med_max=[float(th.min()), float(np.median(th)), float(th.max())],
                        delta_min_med_max=[float(de.min()), float(np.median(de)), float(de.max())],
                        obj_min_med_max=[float(ob.min()), float(np.median(ob)), float(ob.max())],
                        views_per_part_min=int(min(v['views'] for v in lv.values() if v)))
            rec = dict(set=qs, step=st, out_map=out_map, n=len(rows))
            for r in ('3', '1', '2'):
                if r not in rule_t:
                    continue
                for three in ((False,) if out_map else (False, True)):
                    if r == '2':
                        ok = np.zeros(len(rows), bool)
                        miss = np.zeros(len(rows), bool)
                        for b, t in rule_t['2'].items():
                            m_ = part_of == b
                            if m_.any():
                                ok_b, mi_b = decide(s[m_], g[m_], o[m_], t, three)
                                ok[m_], miss[m_] = ok_b, mi_b
                    else:
                        ok, miss = decide(s, g, o, rule_t[r], three)
                    ok &= has
                    c = TE.classify(qs, rows, ok, out_map)
                    tag = f'r{r}_{"three" if three else "two"}'
                    rec[tag] = [c['answers']] if out_map else [c['found'], c['near'], c['wrong'], c['distractor']]
                    rec[tag + '_noobj'] = int(miss.sum())
                    if r == '2' and part_of is not None:
                        rec[tag + '_home_part'] = int((ok & (part_of == 0)).sum())
                    if r != '3' and not out_map:
                        lost = has & ~ok & decide(s, g, o, t3, three)[0]
                        rec[tag + '_lost_vs_r3'] = int(lost.sum())
            recs.append(rec)
            print(json.dumps(rec), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'scale_stats.json').write_text(json.dumps(dict(rows=recs, thresholds=thr), indent=1))
    check(recs)


def check(recs):
    """Rule 3 must give the tables of f_forests_scale.md (scale_f.json of that study) row for row."""
    old = {(r['set'], r['step']): r for r in json.loads((FS.OUT / 'scale_f.json').read_text())}
    bad = 0
    for r in recs:
        o = old.get((r['set'], r['step']))
        if o is None or r['out_map']:
            continue
        if r['r3_two'] != o['two'] or r['r3_three'] != o['three']:
            bad += 1
            print('MISMATCH', r['set'], r['step'], r['r3_two'], o['two'], r['r3_three'], o['three'])
    n = sum(1 for r in recs if not r['out_map'] and (r['set'], r['step']) in old)
    print(f'check of rule 3 against scale_f.json: {n - bad} of {n} rows equal', flush=True)


def cmd_nchunk(a):
    """Number of chunks of the map-only step of a map (at most 15,000 views per chunk: GPU jobs under 30 minutes)."""
    n = len(np.load(T9S / 'samples' / f'{key_of(a.qset, a.step)}.npz')['run'])
    print(-(-n // 15000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'null', 'table', 'nchunk'])
    ap.add_argument('--qset', default='')
    ap.add_argument('--steps', default='')
    ap.add_argument('--step', default='')
    ap.add_argument('--chunk', default='0/1')
    a = ap.parse_args()
    {'plan': cmd_plan, 'null': cmd_null, 'table': cmd_table, 'nchunk': cmd_nchunk}[a.cmd](a)


if __name__ == '__main__':
    main()
