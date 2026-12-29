"""Map-size study (own map to 1,000 km) of the final design with the third test F (docs/proof/f_forests_scale.md).

The stored runs (data/work/demos/scale_lookup/runs/<set>/<step>/member=65536+ccap=256_fin.jsonl, scripts/scale_lookup/
bench.py, final_run.sh, final_eval.py) hold the count s, the pick and the lead g, but not the object count o, and the
rule-A files (scale_lookup/null/<set>_q256.npz) hold no object count. So, with the original code and unchanged design:

  f_scale.py null  --qset Q                  map-only step of the own map again (bench.py nullstat --design q256;
                                             map_null.run_views now keeps the object count): OUT/null/<Q>_q256.npz
  f_scale.py joint --qset Q --steps j10,...  joint maps that are no longer on disk, built again from the plan's parts
                                             (bench.py joint, plan_1000.json); parts, their engine caches and the
                                             joint maps on T9_OUT (the root disk has no room)
  f_scale.py run   --qset Q --steps own+j10  every query of the step again (bench.py run, variant and lookup of
                                             final_run.sh); the engine's lm_obj of every query is kept beside the run
                                             file (obj_f3.json)
  f_scale.py table                           two tests beside three tests per set and step; checks against the stored
                                             runs; OUT/scale_f.json, plot OUT/scale_f.png

The only additions to the original scripts are the output folders and the capture of lm_obj (a wrapper around
OursGpu._localize_vote that stores debug['lm_obj']; the estimate is returned unchanged). Ground truth: table only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'scale_lookup'))
import bench as B  # noqa: E402
import test_eval as TE  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'demos' / 'f_forests_scale' / 'scale'
FIG = ROOT / 'docs' / 'proof' / 'figs'
T9_OUT = Path('/media/leonard/T9/ellipse-recog/f_forests_scale')
PLAN = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'plan_1000.json'
V = 'member=65536+ccap=256'
FORM = 'inplace:fmt=none,sub=1,quota=256'
TEST = ('t_kitti00', 't_dcc02', 't_nclt0204')
STEPS_TEST = ('own', 'j10', 'j30', 'j100', 'j316', 'j1000')
STEPS_DEV = {'k13': ('own', '10', '30', '100'), 'n0526': ('own', '10', '30', '100', 'm300', 'tj1000')}

_orig_joint_dir = B.joint_dir


def joint_dir(qs, step):
    """The stored joint map if it is still on disk, else the one built again on T9."""
    d = _orig_joint_dir(qs, step)
    if (d / '.built').exists():
        return d
    return T9_OUT / 'maps' / 'joint' / f'ours_u_{qs}_{step}' / 'map'


B.joint_dir = joint_dir


def capture_obj():
    """lm_obj of every query, keyed by the frame uid that bench.cmd_run sets before each call."""
    import ellipse_recog.methods.ours_gpu as og
    store = {}
    orig = og.OursGpu._localize_vote

    def wrapped(self, x, lm, timing):
        est = orig(self, x, lm, timing)
        d = est.debug
        store[str(getattr(self, '_frame_uid', ''))] = None if 'lm_obj' not in d else \
            np.asarray(d['lm_obj'], float).tolist()
        return est
    og.OursGpu._localize_vote = wrapped
    return store


def cmd_null(a):
    ns = SimpleNamespace(qset=a.qset, design='q256', null_variant='', null_out=str(OUT / 'null'))
    B.cmd_nullstat(ns)


def t9_plan(qs):
    """plan_1000.json with every part of the set pointing (ours_dir) to a copy of its landmark map on T9, so that the
    part's engine cache (built from it by bench.cmd_joint, unchanged) is written to T9."""
    import mapsize as Ms
    q = B.QSETS[qs]
    pre = f'ours_u_{q["data"]}'
    plan = json.loads(PLAN.read_text())
    for st, parts in plan[q['plan']]['steps'].items():
        for p in parts:
            if p.get('ours_dir'):
                raise SystemExit('part with ours_dir in the plan: not expected')
            kf = Ms.part_frames(p)
            name = Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf))
            src = B.MS / 'parts' / pre / name / 'map'
            dst = T9_OUT / 'parts' / pre / name / 'map'
            if not (dst / 'landmarks.npz').exists():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / 'landmarks.npz', dst / 'landmarks.npz')
            p['ours_dir'] = str(dst)
    f = T9_OUT / 'plans' / f'plan_1000_{qs}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan))
    return f


def cmd_parts(a):
    """The engine caches of the parts (the call bench.cmd_joint makes for a part without a cache: build_engine on the
    processor), apart from the joint build so that no GPU lock is held meanwhile."""
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    f = t9_plan(a.qset)
    q = B.QSETS[a.qset]
    m = B.method(a.qset)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    seen = set()
    for st in a.steps.split(','):
        for p in json.loads(f.read_text())[q['plan']]['steps'][st.lstrip('xj')]:
            base = Path(p['ours_dir'])
            if base in seen or engine_cache_path(base, ecfg, sel).exists():
                continue
            seen.add(base)
            build_engine(base, ecfg, sel, gpu=False)
            print(f'{a.qset}: engine cache of {base.parent.name}', flush=True)


def cmd_joint(a):
    f = t9_plan(a.qset)
    ns = SimpleNamespace(qset=a.qset, steps=a.steps, plan=str(f), quota=256, extract=False, tmpdir=None)
    B.cmd_joint(ns)


def layout_of(qs, step):
    """The layout file that bench.cmd_run reads for this step (the run must not build one on the root disk)."""
    from ellipse_recog.gpu.layout_cache import layout_path
    from ellipse_recog.methods.ours_engine import engine_cache_path
    m = B.method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    wd = B.step_dir(qs, step)
    if B.MS in wd.parents:
        wd = B.LINK / wd.parent.name / wd.name
    return layout_path(engine_cache_path(wd, ecfg, sel), ecfg.hash_radius, 'subq256e')


def cmd_run(a):
    store = capture_obj()
    for st in a.steps.split('+'):
        lay = layout_of(a.qset, st)
        if not lay.exists():
            print(f'{a.qset} {st}: no layout file {lay}; not run', flush=True)
            continue
        out = OUT / 'runs' / a.qset / st
        if (out / 'obj_f3.json').exists():
            print(f'{a.qset} {st}: done', flush=True)
            continue
        store.clear()
        ns = SimpleNamespace(qset=a.qset, step=st, variants=V, tag='_f3', limit=0, gpu_gb=10.0, lookup=FORM,
                             runs=str(OUT / 'runs'), maps_link='', hash_radius=0.0, frontend=False, codes='')
        B.cmd_run(ns)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                                               # noqa: BLE001
            pass
        (out / 'obj_f3.json').write_text(json.dumps(store))
        print(f'{a.qset} {st}: {len(store)} object counts kept', flush=True)


# ---- table (ground truth here only) ---------------------------------------------------------------------------------
def rows_of(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def cmd_table(a):
    import ellipse_recog.core.map_statistics as MS
    plan = json.loads(PLAN.read_text())
    recs = []
    for qs in TEST + ('k13', 'n0526'):
        nf_new, nf_old = OUT / 'null' / f'{qs}_q256.npz', B.OUT / 'null' / f'{qs}_q256.npz'
        if not nf_new.exists():
            print(f'{qs}: no new map-only file')
            continue
        vn, vo = MS.view_statistics(np.load(nf_new)), MS.view_statistics(np.load(nf_old))
        fn, fo = np.isfinite(vn['best']), np.isfinite(vo['best'])
        null_eq = bool(np.array_equal(fn, fo) and np.array_equal(vn['best'][fn], vo['best'][fo])
                       and np.array_equal(vn['lead'][fn], vo['lead'][fo]))
        tb, tl, to = MS.tail_model(vn['best']), MS.tail_model(vn['lead']), MS.object_tail(vn)
        q = B.QSETS[qs]
        for st in (STEPS_TEST if qs in TEST else STEPS_DEV[qs]):
            fnew = OUT / 'runs' / qs / st / f'{V}_f3.jsonl'
            fold = B.OUT / 'runs' / qs / st / f'{V}_fin.jsonl'
            if not fnew.exists():
                continue
            rn, ro = rows_of(fnew), rows_of(fold)
            obj = json.loads((fnew.parent / 'obj_f3.json').read_text())
            assert [r['frame'] for r in rn] == [r['frame'] for r in ro]
            s, g, has = TE.MN.sg(rn)
            so, go, hao = TE.MN.sg(ro)
            o = np.array([MS.pick_value(obj.get(str(r['frame'])), r.get('lm_pick')) for r in rn])
            o = np.where(has, o, 0.0)
            S, G, ok2 = MS.decide(s, g, tb, tl)
            _, _, O, Fv, _, ok3 = MS.decide_f(s, g, o, tb, tl, to)
            ok2, ok3 = has & ok2, has & ok3
            # two tests on the stored rows with the stored rule-A file (the stored table)
            Sx, Gx, okx = MS.decide(so, go, MS.tail_model(vo['best']), MS.tail_model(vo['lead']))
            okx = hao & okx
            c2, c3 = TE.classify(qs, rn, ok2, False), TE.classify(qs, rn, ok3, False)
            cx = TE.classify(qs, ro, okx, False)
            core = st.lstrip('xjt')
            kinds = plan.get(q['plan'], {}).get('km_by_kind', {}).get(core) if st.startswith(('j', 'tj')) else None
            km = float(sum(kinds.values())) if kinds else {'own': 0.0, 'm300': 300.0}.get(core, None)
            if km is None:
                km = float(core)
            lost = np.flatnonzero(ok2 & ~ok3)
            rec = dict(set=qs, step=st, km_distractor=km, n=len(rn),
                       checks=dict(null_best_lead_equal=null_eq, views=int(fn.sum()),
                                   s_equal=bool(np.array_equal(s, so)), g_equal=bool(np.array_equal(g, go)),
                                   est_equal=bool(np.array_equal(has, hao)),
                                   stored_table=[cx['found'], cx['near'], cx['wrong'], cx['distractor']],
                                   no_obj=int(np.sum(has & ~np.isfinite(o)))),
                       two=[c2['found'], c2['near'], c2['wrong'], c2['distractor']], answers2=int(ok2.sum()),
                       three=[c3['found'], c3['near'], c3['wrong'], c3['distractor']], answers3=int(ok3.sum()),
                       lost=[dict(frame=rn[i]['frame'], S=round(float(S[i]), 2), G=round(float(G[i]), 2),
                                  O=round(float(O[i]), 2), F=round(float(Fv[i]), 2)) for i in lost],
                       F_min_answered2=float(Fv[ok2].min()) if ok2.any() else None)
            recs.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != 'lost'}), 'lost', len(lost), flush=True)
    (OUT / 'scale_f.json').write_text(json.dumps(recs, indent=1))
    plot(recs)


def plot(recs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    names = {'t_kitti00': 'KITTI 00', 't_dcc02': 'MulRan DCC02', 't_nclt0204': 'NCLT 2012-02-04'}
    colors = {'t_kitti00': 'C0', 't_dcc02': 'C1', 't_nclt0204': 'C2'}
    for qs in TEST:
        r = sorted([x for x in recs if x['set'] == qs], key=lambda x: x['km_distractor'])
        if not r:
            continue
        km = [max(x['km_distractor'], 1.0) for x in r]
        ax.plot(km, [x['two'][0] for x in r], '-o', color=colors[qs], label=f'{names[qs]}, two tests')
        ax.plot(km, [x['three'][0] for x in r], '--x', color=colors[qs], label=f'{names[qs]}, three tests (+ F)')
    ax.set_xscale('log')
    ax.set_ylim(0, 1000)
    ax.set_xlabel('distractor road added to the own map (km; own map plotted at 1 km)')
    ax.set_ylabel('found answers of 1,000 queries')
    ax.set_title('Found answers against map size, with and without F')
    ax.legend(fontsize=7, loc='center left')
    fig.tight_layout()
    fig.savefig(OUT / 'scale_f.png', dpi=150)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / 'f_scale.png', dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['null', 'parts', 'joint', 'run', 'table'])
    ap.add_argument('--qset', default='')
    ap.add_argument('--steps', default='own')
    a = ap.parse_args()
    {'null': cmd_null, 'parts': cmd_parts, 'joint': cmd_joint, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
