"""Stage check of the upright-free bins on the CPU against the kernels (docs/scale_cpu3d.md), bench queries of
kernel_bench.py.

Per query: the CPU candidates and twin masks (equal as sets to the GPU's, scale_cpu.md section 3), then for the same
candidates the frame of the query (v3_frame) and the bin keys of every candidate before and after the twin rule
(v3_bins on the GPU, the engine's v3_fit_bins on the CPU), and the fits (R, t) of both; then the whole query on both
(run_vote_v3 and CpuEngine.run): number of bins, groups, votes, counts, poses. A key that differs is explained by the
fit or the frame that leads to it (bits of R, t, F), so the cause of every difference is in the table.

    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_check.py --split outbound
Output: data/work/demos/scale/cpu3d/check_v3_<split>.csv and check_v3_<split>_keys.csv (every differing key)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'study'))
from cpu_check import queries  # noqa: E402

CONFIG = {'freeway': 'configs/boreas/cpu3d_fw.toml', 'outbound': 'configs/boreas/cpu3d_gs.toml'}
SENT = np.iinfo(np.int64).max


def load(split: str, name: str):
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    run = RunConfig.load(ROOT / CONFIG[split])
    params = dict(run.methods[name])
    m = make_method(params.pop('method'), params)
    m.load_map(map_workdir(m, run.map_split, work_root()))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=sorted(CONFIG))
    ap.add_argument('--limit', type=int, default=0, help='evenly spaced subset of the bench queries')
    ap.add_argument('--fmad-false', action='store_true',
                    help='the keys, frames and fits from the same module text compiled with --fmad=false (a check of '
                         'the cause of differing keys; the GPU method keeps --fmad=true)')
    a = ap.parse_args()
    import torch
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.gpu import vote3d as V
    from ellipse_recog.gpu.kernels import _blocks, f64, i32
    if a.fmad_false:                # same source as vote3d._module, other contraction flag; launches through V.launch
        import cupy as cp
        mod = cp.RawModule(code=K._table('PERM', K.PERM) + K._table('COMBO', K.COMBO) + V._CODE,
                           options=('--std=c++17', '--fmad=false'))
        V.kernel = lambda name: mod.get_function(name)                    # noqa: E731

        def fit_rt(cand, pool, xq, tup, xm, fr):
            n = len(cand)
            Rt = torch.empty((n, 12), dtype=torch.float64, device='cuda')
            ok = torch.empty(n, dtype=torch.int32, device='cuda')
            V.launch('q2_fit_rt', _blocks(n, 128), 128, cand, i32(n), pool, xq, *tup, xm, f64(fr), Rt, ok)
            return Rt, ok
        K.q2_fit_rt = fit_rt
    uid, xs = queries(a.split, a.limit)
    g = load(a.split, 'v3_quat_nb_q')
    c = load(a.split, 'ours_cpu_v3')
    be, ce = g.backend, c.backend
    vote, opt = g.params['vote'], g.vote3d
    L = V._layout(be, vote, opt)
    lay0 = L.lay.cpu().numpy()
    clay = np.ctypeslib.as_array(ce.p.lay)
    assert np.array_equal(lay0[:16], clay[:16]) and np.array_equal(lay0[25:], clay[25:]), 'layouts differ'
    rows, keyrows = [], []
    fr = float(be.cfg.fit_radius)
    for u, x in zip(uid, xs):
        x = np.asarray(x, np.float64)
        ck, ctw, n_all, _ = ce.candidates(x)
        r = dict(uid=u, candidates=len(ck))
        xt = be.upload(x)
        pool, ntup = be.pool(xt)
        n = len(ck)
        if n:
            lay = L.lay.clone()
            if opt.rot_frame == 'query':
                V.launch('v3_frame', 1, 32, xt, pool, ntup, lay)
            cand = torch.as_tensor(ck, device='cuda')
            twin = torch.as_tensor(ctw.astype(np.int32), device='cuda')
            keys = torch.empty(n, dtype=torch.int64, device='cuda')
            nf = torch.zeros(1, dtype=torch.int64, device='cuda')
            V.launch('v3_bins', _blocks(n, 128), 128, cand, twin, i32(n), pool, xt, *be.tup, be.xm, f64(fr), lay, i32(0),
                     keys, nf)
            gvk = keys.cpu().numpy()
            gF = lay.cpu().numpy()[16:25].reshape(3, 3)
            gRt, gok = K.q2_fit_rt(cand, pool, xt, be.tup, be.xm, fr)
            gRt, gok = gRt.cpu().numpy(), gok.cpu().numpy()
            craw, cvk, cF = ce.v3_keys(x, ck, ctw)
            cRt, cok = ce.fits(x, ck)
            dk = np.flatnonzero(gvk != cvk)
            r.update(fits=int((cok == 0).sum()), same_gate=bool(np.array_equal(gok, cok)),
                     frame_bits_differ=int((gF != cF).sum()), max_frame_diff=float(np.abs(gF - cF).max()),
                     fit_bits_differ=int((gRt != cRt).any(1).sum()),
                     max_t_diff=float(np.abs(gRt[:, 9:] - cRt[:, 9:]).max()),
                     max_R_diff=float(np.abs(gRt[:, :9] - cRt[:, :9]).max()), keys_differ=len(dk))
            for i in dk:
                keyrows.append(dict(uid=u, cand=int(ck[i]), gpu_key=int(gvk[i]), cpu_key=int(cvk[i]),
                                    fit_same=bool(np.array_equal(gRt[i], cRt[i])), frame_same=bool(np.array_equal(gF, cF)),
                                    t_diff=float(np.abs(gRt[i, 9:] - cRt[i, 9:]).max()),
                                    R_diff=float(np.abs(gRt[i, :9] - cRt[i, :9]).max())))
        if not a.fmad_false:            # the whole query on both (the GPU method's own module)
            ga, cb = V.run_vote_v3(be, x, vote, opt), ce.run(x)
            same = ga.get('groups', 0) == cb.get('groups', 0) and ga.get('bins') == cb.get('bins')
            if same and ga.get('groups'):
                same = bool(np.array_equal(ga['votes'], cb['votes']) and np.array_equal(ga['count'], cb['count'])
                            and np.array_equal(ga['pairs'], cb['pairs']))
            r.update(bins=cb.get('bins', 0), groups=cb.get('groups', 0), same_groups=same,
                     pose_diff=float(np.abs(ga['t'] - cb['t']).max()) if same and ga.get('groups') else 0.0)
        else:
            r.update(same_groups=True, pose_diff=0.0)
        rows.append(r)
    out = work_root() / 'demos' / 'scale' / 'cpu3d'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    tag = '_nofma' if a.fmad_false else ''
    df.to_csv(out / f'check_v3_{a.split}{tag}.csv', index=False)
    pd.DataFrame(keyrows).to_csv(out / f'check_v3_{a.split}{tag}_keys.csv', index=False)
    s = dict(queries=len(df), candidates=int(df['candidates'].sum()), fits=int(df['fits'].fillna(0).sum()),
             same_gate=int(df['same_gate'].fillna(True).sum()), frames_with_other_bits=int((df['frame_bits_differ'] > 0).sum()),
             max_frame_diff=float(df['max_frame_diff'].max()), fits_with_other_bits=int(df['fit_bits_differ'].sum()),
             max_t_diff=float(df['max_t_diff'].max()), max_R_diff=float(df['max_R_diff'].max()),
             keys_differ=int(df['keys_differ'].sum()), queries_with_key_diff=int((df['keys_differ'] > 0).sum()),
             same_groups=int(df['same_groups'].sum()), max_pose_diff=float(df['pose_diff'].max()))
    print(s)
    print(f'written {out}/check_v3_{a.split}{tag}.csv')


if __name__ == '__main__':
    main()
