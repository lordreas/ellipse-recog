"""Stage checks of the CPU engine (docs/scale_cpu.md).

``variants``: the lookup variants of the CPU engine against the reference variant (plain C++, one pass, descriptors
recomputed, native build): the same candidate keys in the same order, the same twin masks, the same number of all pairs
and of tested map tuples, for every bench query. Variants: count then write; stored float32 descriptors; ISPC (AVX-512
build); ISPC with stored descriptors; the AVX2 builds (plain C++ and ISPC). No GPU.

``gpu`` (GPU lock): the CPU stages against the kernels of the GPU method on the same queries: query tuples (pool),
descriptors and good flags, candidates and twin masks (the in-place lookup, no cap), the candidate fits (triples: tq of
tri_fit_c, the heading of atan2 / sin / cos; quads: R, t of q2_fit_rt) bit by bit and the bin keys that follow from
them.

    CUDA_VISIBLE_DEVICES="" env -u PYTHONPATH uv run python scripts/study/cpu_check.py variants --split outbound
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu_check.py gpu --split outbound
Output: data/work/demos/scale/cpu/check_<mode>_<split>.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

BENCH = {'freeway': 'bench_freeway_FA-FB-FC-FE-FN_200.npz', 'outbound': 'bench_outbound_A-B-B2-C-D-E_1000.npz'}
CONFIG = {'freeway': 'configs/boreas/freeway_gpu.toml', 'outbound': 'configs/boreas/kernels_gs.toml'}
VARIANTS = {
    'countwrite': dict(lookup_mode='countwrite'),
    'store': dict(store=True),
    'ispc': dict(simd='ispc'),
    'ispc_store': dict(simd='ispc', store=True),
    'avx2': dict(arch='avx2'),
    'avx2_ispc': dict(arch='avx2', simd='ispc'),
    'avx2_ispc_store': dict(arch='avx2', simd='ispc', store=True),
    'no_prefetch': dict(prefetch=0),
    'ispc_no_prefetch': dict(simd='ispc', prefetch=0),
}


def queries(split: str, limit: int):
    from ellipse_recog.boreas.paths import work_root
    z = np.load(work_root() / 'demos' / 'scale' / 'kernels' / BENCH[split], allow_pickle=False)
    xs = np.split(z['x'], np.cumsum(z['n'])[:-1])
    uid = z['uid']
    if limit:
        k = np.unique(np.linspace(0, len(xs) - 1, limit).round().astype(int))
        xs, uid = [xs[i] for i in k], uid[k]
    return uid, xs


def cpu_method(split: str, name: str, store: bool):
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    run = RunConfig.load(ROOT / CONFIG[split])
    params = dict(run.methods[name])
    params['cpu'] = {**params.get('cpu', {}), 'store': store}
    m = make_method(params.pop('method'), params)
    m.load_map(map_workdir(m, run.map_split, work_root()))
    return m


def check_variants(split: str, limit: int) -> pd.DataFrame:
    from ellipse_recog.cpu.engine import CpuEngine
    uid, xs = queries(split, limit)
    rows = []
    for name in ('ours_cpu_tri_comb', 'ours_cpu_quad_comb'):
        m = cpu_method(split, name, True)                  # map with the stored descriptors: every variant can run
        be = m.backend
        ref = CpuEngine(be.map, be.kind, be.values, {**be.opt, 'store': False})   # plain C++, one pass, recomputed
        engines = {k: CpuEngine(be.map, be.kind, be.values, {**be.opt, 'store': False, **v})
                   for k, v in VARIANTS.items()}
        for u, x in zip(uid, xs):
            if ref.kind == 3 and len(x) < 8:
                continue
            k0, t0, n0, s0 = ref.candidates(x)
            for k, e in engines.items():
                k1, t1, n1, s1 = e.candidates(x)
                rows.append(dict(method=name, variant=k, uid=u, pairs=n0, kept=len(k0), tested=s0,
                                 same_keys=bool(np.array_equal(k0, k1)), same_twins=bool(np.array_equal(t0, t1)),
                                 same_pairs=n0 == n1, same_tested=s0 == s1))
        del m, be, engines, ref
    return pd.DataFrame(rows)


def check_gpu(split: str, limit: int) -> pd.DataFrame:
    """CPU stages against the kernels (needs the GPU)."""
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.gpu import kernels_scale as KS
    uid, xs = queries(split, limit)
    run = RunConfig.load(ROOT / CONFIG[split])
    rows = []
    for gname, cname in (('ours_gpu_tri_comb', 'ours_cpu_tri_comb'), ('ours_gpu_quad_comb', 'ours_cpu_quad_comb')):
        params = dict(run.methods[gname])
        g = make_method(params.pop('method'), params)
        g.load_map(map_workdir(g, run.map_split, work_root()))
        c = cpu_method(split, cname, False)
        be, ce = g.backend, c.backend
        tri = g.triple
        for u, x in zip(uid, xs):
            if tri and len(x) < 8:
                continue
            xt = be.upload(np.asarray(x, np.float64))
            pool, ntup = be.pool(xt)
            h, good = be.descriptors(xt, pool, ntup)
            cpool, cn, ch, cgood = ce.tuples(x)
            T = min(int(ntup.item()), len(cpool))
            P = (6 if tri else 24) * T                       # the GPU leaves the rows of the slots beyond the tuples unset
            r = dict(method=cname, uid=u, tuples=T, same_ntup=int(ntup.item()) == cn,
                     same_pool=bool(np.array_equal(pool.cpu().numpy()[:T], cpool[:T])),
                     same_h=bool(np.array_equal(h.cpu().numpy()[:P].view(np.int64), ch[:P].view(np.int64))),
                     same_good=bool(np.array_equal(good.cpu().numpy(), cgood)))
            grid = be.grid if tri else be.lookup
            if tri:
                gk, gn = grid.candidates(h, good, None, nper=6)
                gkeys, gtw = gk & 0xffffffffffff, (gk >> 48) & 63
            else:
                gkeys, gn, gtw = grid.candidates(h, good, None, nper=24, aux=True)
            gkeys, gtw = gkeys.cpu().numpy(), gtw.cpu().numpy().astype(np.uint32)
            ck, ctw, cn_all, tested = ce.candidates(x)
            # the GPU writes the pairs of a bucket in entry order, the buckets in any order: compare as sets of
            # (key, twin mask)
            og, oc = np.lexsort((gtw, gkeys)), np.lexsort((ctw, ck))
            r.update(pairs=int(gn), cpu_pairs=cn_all, tested=tested,
                     same_candidates=bool(np.array_equal(gkeys[og], ck[oc]) and np.array_equal(gtw[og], ctw[oc])))
            cand = torch.as_tensor(ck, device='cuda')
            if tri:
                gtq, gok = KS.tri_fit_c(cand, pool, xt, grid.tup, be.xm, float(be.cfg.fit_radius))
                gtq, gok = gtq.cpu().numpy(), gok.cpu().numpy()
                ctq, cok = ce.fits(x, ck)
                inv_cell, inv_ang, nang = 1.0 / float(be.cfg.vote_cell), 1.0 / be.ang_step, be.n_ang
                diff = (gtq != ctq).any(1)
                r.update(fits=len(ck), same_gate=int((gok == cok).sum()), fit_bits_differ=int(diff.sum()),
                         heading_bits_differ=int((gtq[:, 3] != ctq[:, 3]).sum()),
                         t_bits_differ=int((gtq[:, :3] != ctq[:, :3]).any(1).sum()),
                         max_t_diff=float(np.abs(gtq[:, :3] - ctq[:, :3]).max()) if len(ck) else 0.0,
                         max_heading_diff=float(np.abs(gtq[:, 3] - ctq[:, 3]).max()) if len(ck) else 0.0)
                ok = (gok == 0) & (cok == 0)
                bins_differ = 0
                for gshift in (0.0, 0.5):
                    def keys(tq):
                        kx = np.floor(tq[:, 0] * inv_cell + gshift)
                        ky = np.floor(tq[:, 1] * inv_cell + gshift)
                        kz = np.floor(tq[:, 2] * inv_cell + gshift)
                        ka = np.mod(np.floor(tq[:, 3] * inv_ang + gshift), nang)
                        return np.stack([kx, ky, kz, ka], 1)
                    bins_differ += int((keys(gtq[ok]) != keys(ctq[ok])).any(1).sum())
                r['bins_differ'] = bins_differ
            else:
                gRt, gok = K.q2_fit_rt(cand, pool, xt, be.tup, be.xm, float(be.cfg.fit_radius))
                gRt, gok = gRt.cpu().numpy(), gok.cpu().numpy()
                cRt, cok = ce.fits(x, ck)
                diff = (gRt != cRt).any(1)
                r.update(fits=len(ck), same_gate=int((gok == cok).sum()), fit_bits_differ=int(diff.sum()),
                         t_bits_differ=int((gRt[:, 9:] != cRt[:, 9:]).any(1).sum()),
                         max_t_diff=float(np.abs(gRt[:, 9:] - cRt[:, 9:]).max()) if len(ck) else 0.0,
                         max_R_diff=float(np.abs(gRt[:, :9] - cRt[:, :9]).max()) if len(ck) else 0.0)
                ok = (gok == 0) & (cok == 0)
                vote = c.params['vote']
                ny = int(round(2 * np.pi / np.radians(vote['yaw_step_deg'])))
                ystep, cell = 2 * np.pi / ny, float(vote['cell'])
                bins_differ = 0
                for gshift in (0.0, 0.5):
                    def keys(Rt):
                        yaw = np.arctan2(Rt[:, 3], Rt[:, 0])
                        return np.stack([np.floor(Rt[:, 9] / cell + gshift), np.floor(Rt[:, 10] / cell + gshift),
                                         np.mod(np.floor(yaw / ystep + gshift), ny)], 1)
                    bins_differ += int((keys(gRt[ok]) != keys(cRt[ok])).any(1).sum())
                r['bins_differ'] = bins_differ
            rows.append(r)
        del g, c, be, ce
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['variants', 'gpu'])
    ap.add_argument('--split', required=True, choices=sorted(BENCH))
    ap.add_argument('--limit', type=int, default=0, help='evenly spaced subset of the bench queries')
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    df = check_variants(a.split, a.limit) if a.mode == 'variants' else check_gpu(a.split, a.limit)
    out = work_root() / 'demos' / 'scale' / 'cpu' / f'check_{a.mode}_{a.split}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if a.mode == 'variants':
        for (mth, v), d in df.groupby(['method', 'variant'], sort=False):
            print(f'{mth} {v}: queries {len(d)}, same keys {int(d.same_keys.sum())}, same twins {int(d.same_twins.sum())}, '
                  f'same pairs {int(d.same_pairs.sum())}, same tested {int(d.same_tested.sum())}')
    else:
        for mth, d in df.groupby('method', sort=False):
            s = {k: int(d[k].sum()) for k in d.columns if k.startswith('same_') or k.endswith('_differ')}
            s.update(queries=len(d), fits=int(d['fits'].sum()))
            for k in ('max_t_diff', 'max_heading_diff', 'max_R_diff'):
                if k in d:
                    s[k] = float(d[k].max())
            print(mth, s)
    print(f'written {out}')


if __name__ == '__main__':
    main()
