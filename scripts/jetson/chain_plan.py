"""Copy lists and row plans of the full-chain bench on the Jetson (docs/jetson_chain.md). Workstation only.

    chain_plan.py copy     copy lists per stage (paths relative to WORK_ROOT, for rsync -L --files-from) with sizes
    chain_plan.py plan     plan files of the board (rows in priority order, expected memory need, expected time)

Stages of the copy: ``base`` (inputs, block-1 maps, BEVPlace++ and Scan Context maps, own maps of block 2), then one
stage per large map (``k13_100``, ``n0526_j100``, ``n0526_jm300``, ``n0526_tj1000``), so that a large map can be copied
before its rows and deleted after them (rule J5).

Expected memory need of a row on the board (host and GPU share the memory): from the workstation reference run of the
same row (peak resident host memory + GPU memory of torch and CuPy after the run) plus 1.0 GB for the CUDA context and
libraries; rows without a workstation run (more than 4 GB of GPU memory, not allowed under the shared lock): the stored
GPU peak of the row (docs/scale_lookup.md 14.4 / 14.6 runs) plus the host memory of the same map's x8 row scaled by
the landmark map size.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CB = _load('chain_bench', HERE / 'chain_bench.py')
WORK, CH, IN = CB.WORK, CB.CH, CB.IN
B1 = ('b1_nclt', 'b1_kitti', 'b1_mulran')
BIG = {('b2_k13', '100'): 'k13_100', ('b2_n0526', 'j100'): 'n0526_j100', ('b2_n0526', 'jm300'): 'n0526_jm300',
       ('b2_n0526', 'tj1000'): 'n0526_tj1000', ('b5_n0526a', '100'): 'n0526_j100', ('b5_n0526a', '1000'): 'n0526_tj1000'}
ACC = ('b4_sejong', 'b5_n0526a')                         # accumulation with x8 beside f32 (docs/runtime_cuda.md section 12)
FORMS2 = ('none', 'x8', 'x16', 'f32')                  # block 2: small forms first (rule J4)
CODE = ('src', 'configs', 'scripts/jetson')


def map_files(meta, key):
    """Files of one map that the load reads: landmark map, engine cache, quota table, chance table."""
    from ellipse_recog.api import make_method
    from ellipse_recog.gpu.layout_cache import layout_path
    from ellipse_recog.methods.ours_engine import engine_cache_path
    fe = key if meta['block'] == 1 else 'gpuh'
    p = CB.ours_params(meta, fe, 'x8')
    m = make_method(p.pop('method'), p)
    wd = WORK / meta['maps'][key]
    cache = engine_cache_path(wd, m.ecfg, m._map_select())
    out = [wd / 'landmarks.npz', cache, layout_path(cache, m.ecfg.hash_radius, 'subq256e')]
    ch = WORK / 'demos' / 'scale' / 'kernels' / 'chance' / f'{wd.parent.name}-{wd.name}-r{float(m.ecfg.count_radius)}.npz'
    if ch.exists():
        out.append(ch)
    return out


def rel(p: Path) -> str:
    return str(Path(p).absolute().relative_to(WORK.absolute()))


def cmd_copy(a):
    stages = {'base': set()}
    for name in (*B1, 'b2_k13', 'b2_n0526', *ACC):
        meta = json.loads((IN / f'{name}.json').read_text())
        stages['base'] |= {f'demos/jetson/chain/in/{name}.npz', f'demos/jetson/chain/in/{name}.json'}
        for key in meta['maps']:
            st = BIG.get((name, key), 'base')
            stages.setdefault(st, set()).update(rel(f) for f in map_files(meta, key))
        for k, f in (('bev', 'bevplace.npz'), ('sc', 'sc.npy')):
            if k in meta:
                stages['base'].add(f'{meta[k]["wd"]}/{f}')
    tot = 0
    for st, fs in stages.items():
        size, miss = 0, []
        for f in sorted(fs):
            p = WORK / f
            if p.exists():
                size += os.path.getsize(p)
            else:
                miss.append(f)
        tot += size
        (CH / f'copy_{st}.txt').write_text('\n'.join(sorted(fs)) + '\n')
        print(f'{st}: {len(fs)} files, {size / 2 ** 30:.2f} GiB{"; MISSING " + str(miss) if miss else ""}')
        for f in sorted(fs):
            p = WORK / f
            print(f'    {os.path.getsize(p) / 2 ** 20 if p.exists() else -1:10.1f} MiB  {f}')
    print(f'total {tot / 2 ** 30:.2f} GiB (code: {", ".join(CODE)})')


def need_gb(row: str, fallback: dict) -> float:
    """Expected need on the board (GB): the workstation reference meta of the row, else ``fallback``."""
    f = CH / 'ws' / f'{row}.meta.json'
    if not f.exists():
        f = CH / 'acc8' / f'{row}.meta.json'              # the timed workstation rows of the accumulation with x8
    if f.exists():
        m = json.loads(f.read_text())
        g = m.get('gpu_after_run', m.get('gpu_after_load', {}))
        host = m.get('proc_after_run', {}).get('VmHWM', 2.0)
        return round(host + g.get('torch_reserved_gb', 0.0) + g.get('cupy_total_gb', 0.0) + 1.0, 2)
    return fallback.get(row, 6.0)


def ns(**kw):
    d = dict(cmd='ours', set='b1_nclt', fe='gpuh', form='x8', step='', acc=False, off='', sched=None)
    d.update(kw)
    return Namespace(**d)


def line(a: Namespace, est_s: float, extra: str = '', fallback: dict | None = None) -> str:
    name = CB.row_name(a)
    args = [a.cmd, '--set', a.set]
    if a.cmd == 'ours':
        args += ['--fe', a.fe, '--form', a.form]
        if a.step:
            args += ['--step', a.step]
        if a.acc:
            args.append('--acc')
        if a.off:
            args += ['--off', a.off]
        if a.sched is not None:
            args += ['--sched', str(a.sched)]
    if extra:
        args.append(extra)
    return f'{name}\t{need_gb(name, fallback or {})}\t{int(est_s)}\t{" ".join(args)}'


def npz_bytes(path: Path, keys=None) -> int:
    """Bytes of the arrays of an .npz file (from the array headers, nothing loaded)."""
    import zipfile

    import numpy as np
    from numpy.lib import format as F
    n = 0
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if keys and name[:-4] not in keys:
                continue
            with z.open(name) as f:
                v = F.read_magic(f)
                sh, _, dt = (F.read_array_header_1_0 if v == (1, 0) else F.read_array_header_2_0)(f)
                n += int(np.prod(sh)) * dt.itemsize
    return n


def host_arrays(meta, key) -> float:
    """GB of the map arrays the load keeps in host memory: the landmark map and the map objects of the engine cache."""
    lm, cache = map_files(meta, key)[:2]
    return (npz_bytes(lm) + npz_bytes(cache, ('x',))) / 2 ** 30


def fallback_needs():
    """Rows without a workstation run (n0526 at 300 km f32 and at 1,000 km): the stored GPU peak (scale_lookup chain16
    meta) + the host memory of the workstation run of the 300 km x8 row with the map arrays of the row's map in place of
    those of the 300 km map + 1.0 GB."""
    out = {}
    ref = CH / 'ws' / 'b2_n0526_jm300_gpuh_x8.meta.json'
    if not ref.exists():
        return out
    r = json.loads(ref.read_text())
    meta = json.loads((IN / 'b2_n0526.json').read_text())
    base = r['proc_after_run']['VmHWM'] - host_arrays(meta, 'jm300')
    for form in FORMS2:
        for step in ('tj1000', 'jm300'):
            st = WORK / 'demos/scale_lookup/chain16/n0526' / step / f'{form}.meta.json'
            g = json.loads(st.read_text())['gpu_peak_gb'] if st.exists() else 10.0
            out[CB.row_name(ns(set='b2_n0526', step=step, form=form))] = round(base + host_arrays(meta, step) + g + 1.0, 2)
    return out


def cmd_plan(a):
    fb = fallback_needs()
    n = 400
    w = []                                           # stage 'warm': kernel compiles and a smoke test (5 queries)
    for fe in ('gpuh', 'gpu'):
        for acc in (False, True):
            w.append(line(ns(fe=fe, acc=acc), 120, '--limit 5 --tag warm'))
    w.append(line(ns(form='f32'), 120, '--limit 5 --tag warm'))
    for form in ('none', 'x16'):
        w.append(line(ns(set='b2_n0526', step='own', form=form), 120, '--limit 5 --tag warm'))
    w.append(line(ns(cmd='bev'), 180, '--limit 5 --tag warm'))
    w.append(line(ns(cmd='sc'), 60, '--limit 5 --tag warm'))
    b1 = []                                          # block 1 in priority order
    for s in B1:
        b1 += [line(ns(set=s), n * 4 * 0.06 + 60), line(ns(set=s, acc=True), n * 4 * 0.12 + 60),
               line(ns(cmd='bev', set=s), n * 4 * 0.12 + 90)]
    for s in B1:
        b1 += [line(ns(set=s, form='f32'), n * 4 * 0.06 + 60), line(ns(set=s, form='f32', acc=True), n * 4 * 0.12 + 60)]
    for s in B1:
        for form in ('x8', 'f32'):
            b1 += [line(ns(set=s, fe='gpu', form=form), n * 4 * 0.06 + 60),
                   line(ns(set=s, fe='gpu', form=form, acc=True), n * 4 * 0.12 + 60)]
    for s in B1:
        b1.append(line(ns(cmd='sc', set=s), n * 4 * 0.05 + 30))
    plans = {'warm': w, 'b1': b1}
    for st, steps in (('b2', (('b2_n0526', 'own'), ('b2_k13', 'own'))), ('n0526_j100', (('b2_n0526', 'j100'),)),
                      ('k13_100', (('b2_k13', '100'),)), ('n0526_jm300', (('b2_n0526', 'jm300'),)),
                      ('n0526_tj1000', (('b2_n0526', 'tj1000'),))):
        load = {'own': 30, 'j100': 60, '100': 60, 'jm300': 120, 'tj1000': 400}
        plans[st] = [line(ns(set=s, step=step, form=form), n * 4 * 0.08 + load[step], fallback=fb)
                     for s, step in steps for form in FORMS2]
    b3 = []                                          # block 3: NCLT development set, own map, x8; leave one out
    for o in CB.OPTS:
        if o != 'views_one_wait':                    # no effect without earlier views
            b3.append(line(ns(off=o), n * 4 * 0.07 + 60))
    b3.append(line(ns(sched=4), n * 4 * 0.07 + 60))
    for o in CB.OPTS:
        b3.append(line(ns(off=o, acc=True), n * 4 * 0.15 + 60))
    b3.append(line(ns(sched=4, acc=True), n * 4 * 0.15 + 60))
    plans['b3'] = b3
    acc = [line(ns(set='b4_sejong', form=f, acc=True), n * 4 * 0.12 + 60) for f in ('x8', 'f32')]
    acc.append(line(ns(set='b4_sejong'), n * 4 * 0.06 + 60))
    acc += [line(ns(set='b5_n0526a', step=st, form=f, acc=True), n * 4 * 0.15 + 90) for st in ('own', '100')
            for f in ('x8', 'f32')]
    plans['acc8'] = acc
    plans['n0526_tj1000'] += [line(ns(set='b5_n0526a', step='1000', form=f, acc=True), n * 4 * 0.15 + 400)
                              for f in ('x8', 'f32')]
    # all stages in one plan (when the board's disk holds every copy stage at once): blocks in the order of the brief
    plans['all'] = [r for st in ('warm', 'b1', 'b2', 'n0526_j100', 'k13_100', 'n0526_jm300', 'b3', 'acc8',
                                 'n0526_tj1000') for r in plans[st]]
    for st, rows in plans.items():
        (CH / f'plan_{st}.tsv').write_text('\n'.join(rows) + '\n')
        est = sum(int(r.split('\t')[2]) for r in rows)
        print(f'plan_{st}.tsv: {len(rows)} rows, about {est / 60:.0f} min; needs GB '
              f'{sorted({float(r.split(chr(9))[1]) for r in rows})}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['copy', 'plan'])
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
