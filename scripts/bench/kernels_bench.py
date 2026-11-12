"""Benchmark of the batch back-end, stage by stage: processor code, PyTorch operations, custom CUDA kernels.

For every query (objects from the landmark cache of ``ours``) the six batch stages run three times:

- processor: the code of ``tuplehash`` and ``ours`` (``_map_rule_pool``, ``Descriptor.variants`` per tuple,
  ``cKDTree.query_ball_point``, ``fit_rigid``, the count rule of ``ExtraVerifier`` with ``cKDTree.query``,
  numpy bins). The count stage is slow (about 0.3 ms per candidate); it runs on ``--count-sample``
  candidates per query and its time for all candidates is extrapolated (marked in the table), unless
  ``--count-sample 0``;
- torch: ``gpu/torch_ops.py`` (tuple selection on the processor);
- kernels: ``gpu/kernels.py`` through ``gpu/backend.py``, fit and count as separate kernels (default of
  ``ours_gpu``) and fused (column ``fused``).

GPU stage times are wall times with a synchronisation after every stage; ``batch`` without the
intermediate synchronisations is reported as ``kernels, no stage syncs``. Agreement of every kernel
stage with the processor code is checked on every query. Then the acceptance test of ``ours`` runs on
the 8 candidates with the highest kernel counts (the decision of ``ours_gpu``); ground truth only scores it.

Usage (repeat on the idle machine with the same command):
  env -u PYTHONPATH uv run python scripts/bench/kernels_bench.py --split validation --sets A B B2 C D E \\
      --out data/work/bench/kernels_validation.jsonl
Another lookup in the kernel pipeline: ``--lookup grid_hash:cell=1`` or ``--lookup kdtree``.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, load_results, map_workdir
from ellipse_recog.gpu import backend as B
from ellipse_recog.gpu import kernels as K
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.methods.ours import _RecordingVerifier

REPO = Path(__file__).resolve().parents[2]
STAGES = [('pool_s', 'tuple selection'), ('desc_s', 'orderings and descriptors'), ('lookup_s', 'lookup (+ sort of the pairs)'),
          ('fit_s', 'fits'), ('count_s', 'match counts'), ('fit_count_s', 'fits + counts'),
          ('rank_s', 'ranking + transfer of the best 8'), ('vote_s', 'pose votes'), ('batch_s', 'whole batch back-end')]


def load_info() -> str:
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = '?'
    return f'GPU utilisation, memory: {gpu}; load average: {Path("/proc/loadavg").read_text().split()[:3]}'


def timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t


def processor_stages(index, cfg, desc, x, cap, sample, rng):
    """Processor code of every stage; times, results and the sampled counts."""
    out = {}
    pool, out['pool_s'] = timed(B.processor_pool, x, desc, cfg, cap)
    (h, slot), out['desc_s'] = timed(B.processor_descriptors, x, pool, desc, cfg.noise)
    keys, out['lookup_s'] = timed(B.processor_pairs, index.tree, h, slot, cfg.hash_radius)
    qv, mv = B.processor_vertices(keys, pool, index.tuples)
    (R, t, rms), out['fit_s'] = timed(B.processor_fit, x, index.xy, qv, mv)
    keep = np.flatnonzero(rms <= cfg.fit_radius)
    sub = keep if not sample or len(keep) <= sample else np.sort(rng.choice(keep, sample, replace=False))
    counts, ts = timed(B.processor_counts, index.map_tree, len(index.xy), x, R[sub], t[sub], qv[sub], mv[sub],
                       cfg.verification_radius)
    out['count_s'] = ts * len(keep) / max(len(sub), 1)
    out['count_extrapolated'] = len(sub) < len(keep)
    tv = time.perf_counter()
    vk = B.processor_vote_keys(t[keep], R[keep])
    np.unique(vk, return_inverse=True, return_counts=True)
    out['vote_s'] = time.perf_counter() - tv
    tr = time.perf_counter()
    order = None
    if len(sub) == len(keep):
        order = keep[np.lexsort((keep, -counts))][:8]
    out['rank_s'] = time.perf_counter() - tr
    out['batch_s'] = sum(out[k] for k in ('pool_s', 'desc_s', 'lookup_s', 'fit_s', 'count_s', 'rank_s', 'vote_s'))
    return out, dict(pool=pool, h=h, slot=slot, keys=keys, R=R, t=t, rms=rms, keep=keep, sub=sub, counts=counts,
                     vote_keys=vk, order=order)


def kernel_agreement(be, x_np, ref, cfg):
    """Every kernel stage against the processor results of the same query."""
    x = torch.as_tensor(x_np, device='cuda')
    pool, nt = be.pool(x)
    T = min(int(nt.item()), be.cap)
    gpool = pool[:T].cpu().numpy()
    a = {'same_tuples': gpool.shape == ref['pool'].shape and bool((gpool == ref['pool']).all())}
    h, good = be.descriptors(x, pool, nt)
    slot = torch.nonzero(good).squeeze(1).cpu().numpy()
    a['same_probes'] = len(slot) == len(ref['slot']) and bool((slot == ref['slot']).all())
    a['max_desc_diff'] = float(np.abs(h.cpu().numpy()[slot] - ref['h']).max()) if a['same_probes'] and len(slot) else np.nan
    keys = be.pairs(h, good)
    kn = keys.cpu().numpy()
    a['same_pairs'] = len(kn) == len(ref['keys']) and bool((kn == ref['keys']).all())
    rk = torch.as_tensor(ref['keys'], device='cuda')          # later stages on the processor's pairs
    Rt, rms, count = be.fit(x, pool, rk)
    Rt_n = Rt.cpu().numpy()
    a['same_gate'] = bool(((count.cpu().numpy() >= 0) == (ref['rms'] <= cfg.fit_radius)).all())
    a['max_rot_diff'] = float(np.abs(Rt_n[:, :9].reshape(-1, 3, 3) - ref['R']).max()) if len(rk) else 0.0
    a['max_trans_diff'] = float(np.abs(Rt_n[:, 9:] - ref['t']).max()) if len(rk) else 0.0
    be.counts(x, pool, rk, Rt, count)
    cn = count.cpu().numpy()
    sub = ref['sub']
    a['counts_checked'] = len(sub)
    a['counts_differ'] = int((cn[sub] != ref['counts']).sum())
    _, _, fused = be.fit_count(x, pool, rk)
    a['fused_counts_differ'] = int((fused.cpu().numpy()[sub] != ref['counts']).sum())
    vk = K.vote_keys(Rt, count, 3.0, math.radians(10), 0.0).cpu().numpy()
    a['same_vote_bins'] = bool((vk[ref['keep']] == ref['vote_keys']).all())
    if ref['order'] is not None:
        rank = np.where(cn >= 0, (cn.astype(np.int64) << 32) | (0xffffffff - np.arange(len(cn))), -1)
        a['same_top8'] = bool((np.argsort(-rank, kind='stable')[:len(ref['order'])] == ref['order']).all())
    return a


def summarize(df: pd.DataFrame):
    print('\nTime per query in ms: median / 90th percentile / maximum')
    cols = [('processor', 'cpu_'), ('torch', 'torch_'), ('kernels', 'k_'), ('kernels, fused fit + count', 'kf_')]
    print('| stage | ' + ' | '.join(c for c, _ in cols) + ' |')
    print('|---|' + '---:|' * len(cols))
    fmt = lambda v: f'{v.median():.2f} / {v.quantile(.9):.2f} / {v.max():.2f}'  # noqa: E731
    for key, label in STAGES:
        cells = []
        for name, p in cols:
            c = p + key
            if c not in df or df[c].isna().all():
                cells.append('–')
                continue
            cell = fmt(1000 * df[c].astype(float))
            if name == 'processor' and key in ('count_s', 'batch_s') and df.get('cpu_count_extrapolated', pd.Series([False])).any():
                cell += ' (extrapolated)'
            cells.append(cell)
        print(f'| {label} | ' + ' | '.join(cells) + ' |')
    if 'k_nosync_batch_s' in df:
        print(f"| whole batch back-end, kernels, no stage syncs | – | – | {fmt(1000 * df['k_nosync_batch_s'])} | – |")
    print('\nCandidates per second (candidates / whole batch back-end time, median over queries):')
    for name, p in cols + [('kernels, no stage syncs', 'k_nosync_')]:
        c = p + 'batch_s'
        if c in df and not df[c].isna().all():
            print(f'  {name}: {(df.pairs / df[c]).median():,.0f}')
    print(f"\ncandidates per query: median {df.pairs.median():.0f}, 90th percentile {df.pairs.quantile(.9):.0f}, "
          f"maximum {df.pairs.max():.0f}; fits passing the gate: median {df.fits.median():.0f}")
    if 'same_pairs' in df:
        n = len(df)
        print(f'\nAgreement of the kernels with the processor code ({n} queries):')
        print(f"  same tuples in the same order: {int(df.same_tuples.sum())} of {n}")
        print(f"  same orderings (probes): {int(df.same_probes.sum())} of {n}; largest descriptor difference "
              f"{df.max_desc_diff.max():.1e}")
        print(f"  same candidate pairs: {int(df.same_pairs.sum())} of {n} ({int(df.pairs.sum()):,} pairs)")
        print(f"  same residual gate: {int(df.same_gate.sum())} of {n}; largest rotation difference "
              f"{df.max_rot_diff.max():.1e}, translation {df.max_trans_diff.max():.1e} m")
        print(f"  counts: {int(df.counts_differ.sum())} differ of {int(df.counts_checked.sum()):,} checked "
              f"(fused kernel: {int(df.fused_counts_differ.sum())})")
        print(f"  same vote bins: {int(df.same_vote_bins.sum())} of {n}")
        if 'same_top8' in df and df.same_top8.notna().any():
            g = df[df.same_top8.notna()]
            print(f"  same 8 best candidates (all counted): {int(g.same_top8.sum())} of {len(g)}")
    if 'ok' in df:
        df = df.copy()
        df['place'] = df.ok.fillna(False) & (df.te <= 15)
        df['wrong'] = df.ok.fillna(False) & ~(df.te <= 15)
        print('\nDecision of ours_gpu (acceptance test on the 8 best kernel candidates), place level:')
        print('| set | n | found (%) | wrong | reference run found (%) |')
        print('|---|---:|---:|---:|---:|')
        for s, g in df.groupby('set', sort=True):
            print(f'| {s} | {len(g)} | {100 * g.place.mean():.0f} | {int(g.wrong.sum())} | {100 * g.ref_place.mean():.0f} |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=REPO / 'configs/boreas/main.toml')
    ap.add_argument('--method', default='ours')
    ap.add_argument('--ref-runs', type=Path, nargs='*')
    ap.add_argument('--ref-method', default='ours_refit_p06_polish')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--split', default='validation')
    ap.add_argument('--limit', type=int, default=0, help='queries per set, evenly spaced (0 = all)')
    ap.add_argument('--count-sample', type=int, default=2000, help='processor counts per query (0 = all candidates)')
    ap.add_argument('--no-processor', action='store_true')
    ap.add_argument('--no-torch', action='store_true')
    ap.add_argument('--lookup', default='grid', help="lookup of the kernel pipeline: grid (built-in) or e.g. "
                    "grid_hash:cell=1, kdtree (gpu/lookup_*.py, made exact by backend.ExactLookup)")
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    runs = a.ref_runs or [work_root() / 'runs' / f'imp17-ours_refit_p06_polish-{s}' for s in ('ab', 'c', 'de')]
    ref = pd.concat([load_results(r) for r in runs]).drop_duplicates(['method', 'uid'], keep='last')
    ref = ref[(ref.method == a.ref_method) & ref.set.isin(a.sets)]
    if a.split != 'all':
        ref = ref[ref.split == a.split]
    if a.limit:
        ref = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(a.limit, len(g))).astype(int)] for _, g in ref.groupby('set')])
    cfg = RunConfig.load(a.config)
    params = dict(cfg.methods[a.method])
    method = make_method(params.pop('method', a.method), params)
    method.load_map(map_workdir(method, cfg.map_split, work_root()))
    P, sc, index, desc = method.params, method.cfg, method.index, method.desc
    cap = P['query_cap']
    t0 = time.perf_counter()
    lookup = None if a.lookup == 'grid' else B.make_lookup(a.lookup, index.hashes, sc.hash_radius)
    bk = B.Backend(index, sc, cap=cap, lookup=lookup)
    bf = B.Backend(index, sc, cap=cap, fused=True, lookup=lookup)
    bt = None if a.no_torch else B.Backend(index, sc, cap=cap, impl='torch')
    print(f'map: {len(index.xy)} objects, {len(index.tuples)} tuples; GPU structures built in {time.perf_counter() - t0:.2f} s')
    start_load = load_info()
    print('start:', start_load, flush=True)
    rng = np.random.default_rng(0)
    rows = []
    todo = list(ref.itertuples())
    for k, r in enumerate([todo[0]] + todo):                       # first query twice: warm-up
        path = method.extract.path(r.uid)
        if not path.exists():
            continue
        x = Landmarks.load(path).xyz.astype(np.float64)
        row = {'uid': r.uid, 'set': r.set, 'label': r.label, 'objects': len(x), 'ref_place': r.status == 'ok' and r.te <= 15}
        if len(x) < 4 + sc.min_extra:
            if k:
                rows.append(row)
            continue
        out = bk.run(x, top=8, votes=True, timed=True)
        row.update({f'k_{n}': v for n, v in out.times.items()})
        row.update(pairs=out.n_pairs, fits=out.n_fits, tuples=out.n_tuples, probes=out.n_probes, max_count=out.max_count)
        row.update({f'k_nosync_{n}': v for n, v in bk.run(x, top=8, votes=False, timed=False).times.items()})
        row.update({f'kf_{n}': v for n, v in bf.run(x, top=8, votes=True, timed=True).times.items()})
        if bt is not None:
            try:            # the torch lookup expands every scanned entry; on a shared GPU it can run out of memory
                row.update({f'torch_{n}': v for n, v in bt.run(x, top=8, votes=True, timed=True).times.items()})
            except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                if 'out of memory' not in str(e):
                    raise
                row['torch_oom'] = True
                torch.cuda.empty_cache()
        if not a.no_processor:
            times, res = processor_stages(index, sc, desc, x, cap, a.count_sample, rng)
            row.update({f'cpu_{n}': v for n, v in times.items()})
            row.update(kernel_agreement(bk, x, res, sc))
        verifier = _RecordingVerifier(index, x, sc, density=P['density'], p_hit=P['p_hit'], refit=P['refit'],
                                      polish=P['polish'])
        ta = time.perf_counter()
        pred, tried = B.decide_top_count(out, verifier, sc, 8)
        row.update(accept_s=time.perf_counter() - ta, tried=tried, ok=pred is not None)
        if pred is not None:
            row['te'] = float(np.linalg.norm(pred['translation'] - np.asarray(r.gt).reshape(4, 4)[:3, 3]))
        if k:
            rows.append(row)
        if k % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(todo)}', flush=True)
    df = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(a.out, orient='records', lines=True)
    print('end:', load_info())
    if 'torch_oom' in df:
        print(f"torch path out of GPU memory on {int(df.torch_oom.fillna(False).sum())} queries (no torch times there)")
    summarize(df[df.pairs.notna()] if 'pairs' in df else df)
    if 'ok' in df:
        e = df[~df.label.isin(M.IN_MAP)]
        print(f'not-in-map queries answered: {int(e.ok.fillna(False).sum())} of {len(e)}')


if __name__ == '__main__':
    main()
