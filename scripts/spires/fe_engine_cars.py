"""Engine diagnostic on the car DEVELOPMENT sets (round 2 of the Spires front-end study, agent engine): the
regression runner of the code clean-up (data/work/cleanup/regress.py of the main checkout, imported unchanged) with
engine values of ours_uf_car / ours_uf_nclt overridden at method construction, and MulRan Riverside03 against the
Riverside01 map (same structure: 300 spread queries, map statistics of 120 spread views) with 100 control queries
against the DCC01 map. Without --eng every row of regress.py is reproduced.

  run   --tag T [--eng JSON] [--parts kitti,nclt,riverside]
  score --tag T [--eng JSON]       ORACLE: TP / FP / wrong place / control answers, time per query

--eng: dotted keys into the method's parameter dictionary (as scripts/spires/fe_engine_diag.py). lmrule.top also
sets the candidates of the map statistics (map_null.file_rule top). The map-only step of regress.py runs the count
check on the first 50 hypotheses (unchanged; with engine.groups 64 the last 14 are not scored there).

Outputs: data/work/cleanup/fe29_eng_<tag>/ (rows, statistics, mirrors of the stored maps); one landmark cache for
all tags (data/work/cleanup/fe29_eng_cache/work, the front-end is not varied). Development data only: KITTI 13,
NCLT 2012-05-26 on 2012-01-15, MulRan Riverside03 on Riverside01 (control: DCC01 map).
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

MAIN = Path('/home/leonard/git/ellipse-recog')
CL = MAIN / 'data' / 'work' / 'cleanup'
REPO = Path(__file__).resolve().parents[2]
MULRAN_MAPS = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks' / 'mulran_xs' / 'maps'
N_RQ, N_RC, N_RV = 300, 100, 120


def set_key(p: dict, key: str, v):
    d = p
    ks = key.split('.')
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


def load_regress():
    spec = importlib.util.spec_from_file_location('regress', CL / 'regress.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def patch(eng: dict):
    """make_method with the override (OursLC imports it at call time)."""
    import ellipse_recog.api as api
    if not hasattr(api, '_mm_orig'):
        api._mm_orig = api.make_method

    def mm(name, p):
        p = json.loads(json.dumps(p))
        for k, v in eng.items():
            set_key(p, k, v)
        return api._mm_orig(name, p)
    api.make_method = mm


def mirror_map(src_root: Path, grp: str, name: str, out: Path) -> Path:
    wd = out / 'mirror' / 'mulran' / grp / name / 'map'
    wd.mkdir(parents=True, exist_ok=True)
    for f in (src_root / grp / name / 'map').iterdir():
        (wd / f.name).unlink(missing_ok=True)
        (wd / f.name).symlink_to(f)
    eng = out / 'mirror' / 'mulran' / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for f in (src_root / 'demos' / 'boreas' / 'engine').glob(f'{name}-map-*'):
        (eng / f.name).unlink(missing_ok=True)
        (eng / f.name).symlink_to(f)
    return wd


def run_riverside(out, L, MN, Dm, RG, top):
    """Riverside03 (300 spread queries of D.sampled) on the Riverside01 map; 100 spread queries on DCC01 (control);
    map statistics of 120 spread views of each map (count check on 50), S >= 3 and G >= 3 as regress.py."""
    D = Dm.dataset('mulran')
    q = D.sampled('Riverside03')
    rows = []
    for kind, mseq, n in (('own', 'Riverside01', N_RQ), ('control', 'DCC01', N_RC)):
        wd = mirror_map(MULRAN_MAPS, 'ours_u', f'ours_u_{mseq}', out)
        m = L.unified('ours_uf', 'mulran')
        m.load(wd)
        qq = q[np.linspace(0, len(q) - 1, n).astype(int)]
        part = []
        for i in qq:
            r = m.query(D.scan('Riverside03', int(i)), D.uid('Riverside03', i))
            part.append(dict(kind=kind, data='riverside', map=mseq, frame=int(i), **RG.rec(r)))
        m.m.lmrule['top'] = 50
        z = np.load(wd / 'landmarks.npz')
        sel = np.linspace(0, len(z['keyframes']) - 1, N_RV).astype(int)
        f = out / f'stats_riverside_{mseq}.npz'
        MN.run_views(m.m, wd, f, sel=sel, tag='cl')
        s = np.load(f)
        rr = MN.file_rule(s, window=False)
        b, l_ = rr['best'][np.isfinite(rr['best'])], rr['lead'][np.isfinite(rr['lead'])]
        tb, tl = MN.tail_model(b), MN.tail_model(l_)
        for r in part:
            if r.get('lm_score') is None:
                continue
            sc = float(np.asarray(r['lm_score'])[int(r['lm_pick'])])
            S = float(-np.log10(MN.tail_p(sc, tb)))
            G = float(-np.log10(MN.tail_p(float(r['lm_margin']), tl)))
            r.update(S=S, G=G, answer=bool(S >= 3 and G >= 3))
        rows += part
        rows.append(dict(kind=f'stats_{kind}', data='riverside', map=mseq, view=RG.num(np.asarray(s['view'])),
                         best=RG.num(rr['best']), lead=RG.num(rr['lead'])))
        del m
    return rows


def setup(a):
    eng = json.loads(a.eng) if a.eng else {}
    out = CL / f'fe29_eng_{a.tag}'
    out.mkdir(parents=True, exist_ok=True)
    os.environ['WORK_ROOT'] = str(CL / 'fe29_eng_cache' / 'work')
    for p in ('scripts/kitti_baselines', 'scripts/spires_baselines', 'scripts/forest', 'scripts/lidar_benchmarks', 'src'):
        sys.path.insert(0, str(REPO / p))
    return eng, out


def cmd_run(a):
    eng, out = setup(a)
    (out / 'eng.json').write_text(json.dumps(eng))
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    RG = load_regress()
    import data as Dm
    import lc as L
    import map_null as MN
    import ellipse_recog
    print('package', Path(ellipse_recog.__file__).resolve(), 'code', Path(L.__file__).resolve(), flush=True)
    patch(eng)
    rec0 = RG.rec
    RG.rec = lambda r: {**rec0(r), 't_pose': r.get('t_pose')}      # time of the engine and count check per query
    top = int(eng.get('lmrule.top', 5))
    MN.file_rule = functools.partial(MN.file_rule, top=top)
    for part in a.parts.split(','):
        f = out / f'rows_{part}.jsonl'
        if f.exists():
            print('exists', f)
            continue
        rows = run_riverside(out, L, MN, Dm, RG, top) if part == 'riverside' else RG.run_lidar(part, out, L, MN, Dm)
        with open(f, 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        print(part, len(rows), 'rows', flush=True)


def cmd_score(a):
    eng, out = setup(a)
    import data as Dm
    from lc_eval import rot_deg
    res = {}
    for part, data, seq in (('kitti', 'kitti', '13'), ('nclt', 'nclt', '2012-05-26'),
                            ('riverside', 'mulran', 'Riverside03')):
        f = out / f'rows_{part}.jsonl'
        if not f.exists():
            continue
        D = Dm.dataset(data)
        P = D.poses(seq)
        R = [json.loads(x) for x in f.read_text().splitlines()]
        for kind in ('single', 'acc', 'own', 'control'):
            rs = [r for r in R if r.get('kind') == kind]
            if not rs:
                continue
            ans = tp = fp = wr = 0
            for r in rs:
                if not r.get('answer'):
                    continue
                ans += 1
                if kind == 'control':
                    fp += 1
                    continue
                T = np.asarray(r['T'], float).reshape(4, 4)
                Tg = P[r['frame']]
                te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                re_ = rot_deg(T[:3, :3].T @ Tg[:3, :3])
                if te <= 2.0 and re_ <= 5.0:
                    tp += 1
                else:
                    fp += 1
                    wr += te > 15.0
            res[f'{part}_{kind}'] = dict(n=len(rs), ans=ans, tp=tp, fp=fp, wrong=wr)
        tf = [r['t_pose'] for r in R if r.get('t_pose') is not None]
        if tf:
            res[f'{part}_t_pose_ms'] = round(1e3 * float(np.median(tf)), 2)
    print(json.dumps(dict(tag=a.tag, eng=eng, **res)))
    (out / 'score.json').write_text(json.dumps(dict(tag=a.tag, eng=eng, **res)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'score'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--eng', default='')
    ap.add_argument('--parts', default='kitti,nclt,riverside')
    a = ap.parse_args()
    {'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
