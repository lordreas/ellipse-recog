"""Group C of docs/proof/ablations_final.md: front-end and map-build values on car data (MulRan, development).

Set: MulRan Riverside03 against Riverside01 (control: against DCC01), the 1,000 own queries and the 531 control
queries of the sample of the sensitivity study (tilt test, seed 20261226); single scan. For each value one lower and one
higher setting; all other values at their defaults. Front-end values: the landmarks of every map keyframe and every
query are extracted again with the changed GPU front-end (FrontendCudaExtractor) from the scans; the maps are built
again with the unchanged map builder; map-only step and queries as in ablations_final.py. Map-build values: the default
landmarks (the same extraction), the map built again with the changed value.

  ablations_frontend.py cache                 raw scans of the map keyframes (2 m and 1 m) and of the queries from the
                                              NAS -> OUT/c/scans (float32, as D.scan returns them; deleted at the end)
  ablations_frontend.py extract --setting X   landmarks of every cached scan with setting X -> OUT/c/lm/X.npz
                                              (default: checked against the stored landmark cache, bit for bit)
  ablations_frontend.py build --setting X     maps Riverside01 and DCC01 -> OUT/c/X/m/<key>/map (default: checked
                                              against the stored maps)
  ablations_frontend.py run --setting X       map-only step on both maps, queries -> OUT/c/X/{views,res}
  ablations_frontend.py table                 decision, labels, tables -> OUT/c/summary.json, OUT/c/table.md

The ground truth is read by ``build`` (keyframe poses of the map, as every map build) and by ``table`` (labels).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit', 'proof'):
    sys.path.insert(0, str(ROOT / 'scripts' / p))
import ablations_final as AF  # noqa: E402

OUT = AF.OUT / 'c'
UNIFIED = AF.UNIFIED
ROW = 'ours_uf_car'
KEYS = {'own': 'ours_u_Riverside01', 'ctl': 'ours_u_DCC01'}
QSEQ = 'Riverside03'
EMPTY = np.zeros((0, 3), np.float32)

# setting: (kind, values). kind 'fe': object / topview values of the front-end; 'map': map build (merge_radius,
# min_obs, keyframe step in m). Audit rows F2, F4, F6b, F9, M1-M3.
SETTINGS = {
    'default': ('fe', {}),
    'min_height_0.15': ('fe', {'objects.min_height': 0.15}),
    'min_height_0.6': ('fe', {'objects.min_height': 0.6}),
    'max_height_3': ('fe', {'objects.max_height': 3.0}),
    'max_height_12': ('fe', {'objects.max_height': 12.0}),
    'voxel_0.1': ('fe', {'objects.voxel': 0.10}),
    'voxel_0.225': ('fe', {'objects.voxel': 0.225}),
    'footprint_2': ('fe', {'objects.max_footprint': 2.0}),
    'footprint_8': ('fe', {'objects.max_footprint': 8.0}),
    'extent_z_0.125': ('fe', {'objects.min_extent_z': 0.125}),
    'extent_z_0.5': ('fe', {'objects.min_extent_z': 0.5}),
    'corner_resp_0.05': ('fe', {'topview.min_response': 0.05}),
    'corner_resp_0.2': ('fe', {'topview.min_response': 0.2}),
    'merge_0.4': ('map', {'merge_radius': 0.4}),
    'merge_0.9': ('map', {'merge_radius': 0.9}),
    'min_obs_1': ('map', {'min_obs': 1}),
    'min_obs_3': ('map', {'min_obs': 3}),
    'kf_1m': ('map', {'kf_step': 1.0}),
    'kf_4m': ('map', {'kf_step': 4.0}),
}
AUDIT = {'min_height': 'F2', 'max_height': 'F2', 'voxel': 'F4', 'footprint': 'F6b', 'extent_z': 'F6b',
         'corner_resp': 'F9', 'merge': 'M2', 'min_obs': 'M3', 'kf': 'M1'}


def dataset():
    import data as Dm
    return Dm.dataset('mulran')


def frames_needed():
    """(seq, frame) of every scan the settings read: map keyframes (2 m; Riverside01 also 1 m and 4 m) of both maps and
    the sample's query frames."""
    import data as Dm
    import map_null as MN
    import tilt_test as TT
    D = dataset()
    out = {}
    for kind, key in KEYS.items():
        _, seq = MN.FIXED_SRC[('mulran', key)]
        P = D.poses(seq)
        fr = set()
        for step in (1.0, 2.0, 4.0):
            fr |= {int(i) for i in Dm.keyframes(P, np.arange(D.n(seq)), step)}
        out[seq] = sorted(fr)
    sm = TT.sample()['mulran']
    out[QSEQ] = sorted({int(i) for i, _ in sm['own']} | {int(i) for i, _ in sm['ctl']})
    return out


def scan_path(seq, i):
    return OUT / 'scans' / seq / f'{i:06d}.npy'


def cmd_cache(a):
    D = dataset()
    todo = [(s, i) for s, fr in frames_needed().items() for i in fr if not scan_path(s, i).exists()]
    print(len(todo), 'scans to copy', flush=True)
    for s in {s for s, _ in todo}:
        (OUT / 'scans' / s).mkdir(parents=True, exist_ok=True)

    def one(si):
        s, i = si
        p = np.asarray(D.scan(s, i), np.float32)
        f = scan_path(s, i)
        tmp = f.with_name(f.stem + '.tmp.npy')
        np.save(tmp, p)
        tmp.replace(f)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        for k, _ in enumerate(ex.map(one, todo)):
            if k % 500 == 0:
                print(k, f'{time.perf_counter() - t0:.0f} s', flush=True)
    print('done', time.perf_counter() - t0, flush=True)


def landmark_params(setting):
    p = copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][ROW]['landmark_params'])
    kind, ch = SETTINGS[setting]
    if kind == 'fe':
        for k, v in ch.items():
            det, _, name = k.partition('.')
            p.setdefault(det, {})[name] = v
    return p


def lm_file(setting):
    return OUT / 'lm' / f'{setting}.npz'


def cmd_extract(a):
    import lc as L
    from ellipse_recog.landmarks.base import make_extractor
    s = a.setting
    if SETTINGS[s][0] != 'fe':
        raise ValueError('map-build settings use the default landmarks')
    f = lm_file(s)
    if f.exists():
        print(f, 'exists')
        return
    D = dataset()
    ex = make_extractor('frontend_cuda', **landmark_params(s))
    stored = L.unified('ours_uf', 'mulran').m.extract if s == 'default' else None
    uids, xyz, sal, size, tag, off = [], [], [], [], [], [0]
    mism = 0
    t0 = time.perf_counter()
    for seq, fr in frames_needed().items():
        for i in fr:
            uid = D.uid(seq, i)
            lm = ex.extract(L._frame(uid, np.load(scan_path(seq, i))))
            if stored is not None and stored.path(uid).exists():
                q = stored(L._frame(uid, EMPTY))
                same = (len(q) == len(lm) and np.array_equal(np.asarray(q.xyz), np.asarray(lm.xyz))
                        and np.array_equal(np.asarray(q.tag), np.asarray(lm.tag)))
                mism += int(not same)
            uids.append(uid)
            xyz.append(np.asarray(lm.xyz, np.float32))
            sal.append(np.asarray(lm.saliency, np.float32))
            size.append(np.asarray(lm.size, np.float32))
            tag.append(np.asarray(lm.tag, np.int8))
            off.append(off[-1] + len(lm))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_name(f.stem + '.tmp.npz'), uid=np.array(uids), xyz=np.concatenate(xyz), saliency=np.concatenate(sal),
             size=np.concatenate(size), tag=np.concatenate(tag), off=np.array(off))
    f.with_name(f.stem + '.tmp.npz').replace(f)
    info = dict(setting=s, scans=len(uids), landmarks=int(off[-1]), s=time.perf_counter() - t0,
                mismatch_to_stored_cache=mism if stored is not None else None)
    (OUT / 'lm' / f'{s}.json').write_text(json.dumps(info))
    print(json.dumps(info), flush=True)


class Store:
    """Landmarks of one setting by uid, as the method's extractor returns them (``ex(frame)``)."""

    def __init__(self, setting, kind_name='frontend_cuda'):
        z = np.load(lm_file(setting))
        self.ix = {str(u): k for k, u in enumerate(z['uid'])}
        self.z = {k: z[k] for k in z.files}
        self.kind = kind_name
        self.setting = setting
        st = self

        class _E:
            kind = kind_name

            @staticmethod
            def config():
                return {'ablation_setting': st.setting}
        self.extractor = _E()

    def path(self, uid):
        return Path('/nonexistent')

    def __call__(self, frame):
        from ellipse_recog.landmarks.base import Landmarks
        k = self.ix[frame.uid]
        a, b = self.z['off'][k], self.z['off'][k + 1]
        return Landmarks(self.z['xyz'][a:b], self.z['saliency'][a:b], self.z['size'][a:b], {}, self.kind, 0.0,
                         self.z['tag'][a:b])


def lm_setting(setting):
    return setting if SETTINGS[setting][0] == 'fe' else 'default'


def map_wd(setting, kind):
    return OUT / setting / 'm' / KEYS[kind] / 'map'


def method(setting):
    import lc as L
    from ellipse_recog.api import make_method
    p = copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][ROW])
    p['landmark_params'] = landmark_params(setting)
    kind, ch = SETTINGS[setting]
    if kind == 'map':
        for k in ('merge_radius', 'min_obs'):
            if k in ch:
                p[k] = ch[k]
    lcm = L.OursLC.__new__(L.OursLC)
    lcm.m = make_method(p.pop('method'), p)
    return lcm


def cmd_build(a):
    import data as Dm
    import lc as L
    import map_null as MN
    from ellipse_recog.api import MapFrame
    s = a.setting
    D = dataset()
    store = Store(lm_setting(s))
    step = SETTINGS[s][1].get('kf_step', 2.0)
    for kind, key in KEYS.items():
        wd = map_wd(s, kind)
        if (wd / '.built').exists():
            print(wd, 'exists')
            continue
        _, seq = MN.FIXED_SRC[('mulran', key)]
        P = D.poses(seq)
        kf = Dm.keyframes(P, np.arange(D.n(seq)), step)
        lcm = method(s)
        lcm.m.extract = store

        def frames():
            for i in kf:
                yield MapFrame(L._frame(D.uid(seq, int(i)), EMPTY), P[i])
        wd.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        lcm.m.build_map(frames(), wd)
        info = dict(setting=s, key=key, keyframes=len(kf), build_s=time.perf_counter() - t0)
        z = np.load(wd / 'landmarks.npz')
        info['landmarks'] = len(z['xyz'])
        if s == 'default':                     # check: the same build gives the stored map
            st = np.load(MN.FIXED_MAPS[('mulran', key)] / 'landmarks.npz')
            info['equal_to_stored'] = {f: (str(st[f]) == str(z[f]) if f == 'kind' else
                                           bool(f in z.files and np.array_equal(st[f], z[f]))) for f in st.files}
        (wd.parent / 'build.json').write_text(json.dumps(info, indent=1))
        (wd / '.built').write_text('ok')
        print(json.dumps(info), flush=True)


def cmd_run(a):
    import map_null as MN
    import tilt_test as TT
    import torch
    import ellipse_recog.core.lmrules as LR
    LR.PERTURB = AF.PERTURB0
    s = a.setting
    D = dataset()
    store = Store(lm_setting(s))
    sm = TT.sample()['mulran']
    rd, vd = OUT / s / 'res', OUT / s / 'views'
    rd.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    for kind in ('own', 'ctl'):
        out, vout = rd / f'{kind}.jsonl', vd / f'{kind}.npz'
        if out.exists() and vout.exists():
            print(out, 'exists')
            continue
        lcm = method(s)
        wd = map_wd(s, kind)
        m0 = AF.gpu_mem()
        lcm.load(wd)
        info = dict(setting=s, kind=kind, map_gpu_bytes=AF.gpu_mem() - m0, map_triples=int(lcm.m.backend.T),
                    map_landmarks=int(len(lcm.m.lmap.xyz)))
        top = lcm.m.lmrule['top']
        lcm.m.lmrule['top'] = 50
        tmp = vout.with_name(vout.stem + '.tmp.npz')
        nrun, dt = MN.run_views(lcm.m, wd, tmp, tag=f'ablfe_{s}')
        tmp.replace(vout)
        lcm.m.lmrule['top'] = top
        info.update(views=nrun, views_s=dt)
        rows = []
        for i, _ in (sm['own'] if kind == 'own' else sm['ctl']):
            uid = D.uid(QSEQ, int(i))
            r = AF.query(lcm, store(L_frame(uid)), uid)
            r.update(set='mulran', kind=kind, frame=int(i))
            rows.append(r)
        out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (rd / f'{kind}.info.json').write_text(json.dumps(info))
        print(s, kind, nrun, 'views', len(rows), 'queries', flush=True)
        del lcm
        torch.cuda.empty_cache()
    for f in (OUT / s / 'demos').rglob('*.npz'):          # engine caches of this setting: not needed again
        f.unlink()


def L_frame(uid):
    import lc as L
    return L._frame(uid, EMPTY)


def cmd_table(a):
    import sensitivity as SE
    import tilt_test as TT
    P = {'mulran': TT.dataset('mulran').poses(QSEQ)}
    res = dict(cells=[], checks={})
    for s in SETTINGS:
        rr = {}
        ok = True
        for kind in ('own', 'ctl'):
            f = OUT / s / 'res' / f'{kind}.jsonl'
            vf = OUT / s / 'views' / f'{kind}.npz'
            if not (f.exists() and vf.exists()):
                ok = False
                break
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            st = SE.statistics(np.load(vf))
            d = SE.decide(rows, st)
            te, re = AF.errors(rows, P, 'mulran')
            acc = d['acc']
            tp = acc & (te <= 2.0) & (re <= 5.0)
            info = json.loads((OUT / s / 'res' / f'{kind}.info.json').read_text())
            rr[kind] = dict(tp=int(tp.sum()), fp=int((acc & ~tp).sum()), w=int((acc & (te > 15.0)).sum()),
                            answers=int(acc.sum()), views=st['views'], map_landmarks=info['map_landmarks'],
                            map_triples=info['map_triples'], n_lm_med=float(np.median([r['n_lm'] for r in rows])))
        if ok:
            res['cells'].append(dict(setting=s, tp=rr['own']['tp'], fp=rr['own']['fp'], w=rr['own']['w'],
                                     control_answers=rr['ctl']['answers'], map_landmarks=rr['own']['map_landmarks'],
                                     map_triples=rr['own']['map_triples'], views=rr['own']['views'],
                                     n_lm_med=rr['own']['n_lm_med']))
    for f in sorted((OUT / 'lm').glob('*.json')):
        res['checks'][f'lm/{f.stem}'] = json.loads(f.read_text())
    for f in sorted(OUT.glob('*/m/*/build.json')):
        res['checks'][f'build/{f.parent.parent.parent.name}/{f.parent.name}'] = json.loads(f.read_text())
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    by = {c['setting']: c for c in res['cells']}
    b = by.get('default')
    L = ['| Setting | audit row | MulRan TP / FP / W | control answers | TP change | map landmarks | map triples | '
         'query landmarks (median) | verdict |', '|---|---|---|---|---|---|---|---|---|']
    for s, c in by.items():
        rel = 100 * (c['tp'] - b['tp']) / b['tp'] if b else float('nan')
        eff = b is not None and (abs(rel) > 2.0 or c['w'] != b['w'] or c['control_answers'] != b['control_answers'])
        row = next((v for k, v in AUDIT.items() if s.startswith(k)), '-')
        L.append(f"| {s} | {row} | {c['tp']} / {c['fp']} / {c['w']} | {c['control_answers']} | {rel:+.1f} % | "
                 f"{c['map_landmarks']} | {c['map_triples']} | {c['n_lm_med']:.0f} | "
                 f"{'effect shown' if eff else 'no effect on this sample'} |")
    md = '\n'.join(L) + '\n'
    (OUT / 'table.md').write_text(md)
    print(json.dumps(res['checks'], indent=1, default=float))
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cache', 'extract', 'build', 'run', 'table'])
    ap.add_argument('--setting', default='default')
    a = ap.parse_args()
    {'cache': cmd_cache, 'extract': cmd_extract, 'build': cmd_build, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
