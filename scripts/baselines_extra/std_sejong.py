"""STD on MulRan Sejong01 -> Sejong02 (docs/baselines_extra.md section 2): the STD wrapper of xs.py (serve mode of
scripts/native/runner.cpp, key frames of 10 scans joined by scan-to-scan GICP odometry, the 1 m entries of the other
MulRan rows), with the map split into shards because the whole Sejong01 map does not fit the memory limit (killed at
10 GB with 17,536 and with 8,768 key frames, docs/baseline_scale.md section 5).

  std_sejong.py run --qseq Sejong02|DCC02 --shards 5 [--qstride 1|10] [--tag ...]

Each shard (consecutive map key frames) is loaded by one runner that answers every query; the runner is restarted
with the same shard when it holds more than RESTART_GB (the serve mode keeps about 0.6 MB per query). The answer of a
query is the shard answer with the highest STD score (the score of STD's own verification); its candidate index is
mapped to the map frame. Deviation from one runner over the whole map: STD verifies its top candidate_num vote
candidates in every shard instead of over the whole map (more candidates are verified; the score of each candidate is
the same). Output: OUT/mulran_xs/runs/std/<qseq>_own<tag>.jsonl (the layout of xs.py) and the shard answers under
SHARD_DIR. Ground truth: map poses only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402

SHARD_DIR = Path('/media/leonard/T9/ellipse-recog/baselines_extra/std_sejong')
RESTART_GB = float(os.environ.get('RESTART_GB', '6.5'))


def rss_gb(pid):
    for ln in Path(f'/proc/{pid}/status').read_text().splitlines():
        if ln.startswith('VmRSS:'):
            return int(ln.split()[1]) / 1e6
    return 0.0


def run_shard(k, paths, qframes, qpaths, out):
    lst = Path(tempfile.mkdtemp(prefix='std-shard-')) / 'map_list.txt'
    lst.write_text('\n'.join(paths) + '\n')
    done = {}
    if out.exists():
        for x in out.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                done[r['frame']] = r
    todo = [i for i in qframes if int(i) not in done]
    if not todo:
        return
    t0 = time.perf_counter()
    R = L.Runner('std', 'serve', {}, str(lst))
    info = dict(shard=k, keyframes=len(paths), ready_s=time.perf_counter() - t0, ready_gb=rss_gb(R.proc.pid))
    print('shard', info, flush=True)
    restarts = 0
    with open(out, 'a') as f:
        for n, i in enumerate(todo):
            if n and n % 100 == 0 and rss_gb(R.proc.pid) > RESTART_GB:
                R.close()
                R = L.Runner('std', 'serve', {}, str(lst))
                restarts += 1
            c, score, T, native_s, nd = R.ask(qpaths[int(i)])
            f.write(json.dumps(dict(frame=int(i), c=int(c), score=score,
                                    T=None if T is None else [float(v) for v in T.ravel()], native_s=native_s,
                                    descriptors=nd)) + '\n')
            f.flush()
    R.close()
    (out.with_suffix('.info.json')).write_text(json.dumps(dict(info, restarts=restarts,
                                                               s=time.perf_counter() - t0)))


def cmd_run(a):
    D = Dm.dataset('mulran')
    mseq = 'Sejong01'
    entries = D.sampled(mseq)                                   # 1 m entries, the rule of the other MulRan rows
    mpaths = X.kf_clouds_at(D, X.kf_root('mulran'), mseq, entries)
    q = D.sampled(a.qseq)[::a.qstride]
    qpaths = dict(zip(q.tolist(), X.kf_clouds_at(D, X.kf_root('mulran'), a.qseq, q)))
    bounds = np.linspace(0, len(entries), a.shards + 1).astype(int)
    sd = SHARD_DIR / f'{a.qseq}{a.tag}'
    sd.mkdir(parents=True, exist_ok=True)
    for k in range(a.shards):
        lo, hi = bounds[k], bounds[k + 1]
        run_shard(k, mpaths[lo:hi], q, qpaths, sd / f'shard{k}_of{a.shards}.jsonl')
    # merge: the highest score over the shards
    PM = D.poses(mseq)
    best = {int(i): None for i in q}
    tsum = {int(i): 0.0 for i in q}
    for k in range(a.shards):
        lo = bounds[k]
        for x in (sd / f'shard{k}_of{a.shards}.jsonl').read_text().splitlines():
            r = json.loads(x)
            i = r['frame']
            tsum[i] += r['native_s']
            if r['c'] >= 0 and r['score'] is not None and (best[i] is None or r['score'] > best[i][0]):
                best[i] = (r['score'], lo + r['c'], np.asarray(r['T']).reshape(4, 4), k)
    out = X.out_root('mulran') / 'runs' / 'std' / f'{a.qseq}_own{a.tag}.jsonl'
    with open(out, 'w') as f:
        for i in q:
            b = best[int(i)]
            row = dict(method='std', data='mulran', seq=a.qseq, map_data='mulran', map=mseq, kind='own',
                       frame=int(i), est=None, cand=[], score=None, wall_s=tsum[int(i)], t_native_sum=tsum[int(i)],
                       shards=a.shards, map_entries=len(entries))
            if b is not None:
                est = PM[entries[b[1]]] @ b[2]
                row.update(est=[float(v) for v in est.ravel()], cand=[int(entries[b[1]])], score=float(b[0]),
                           shard=b[3])
            f.write(json.dumps(row) + '\n')
    print('merged', out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--qseq', default='Sejong02')
    ap.add_argument('--shards', type=int, default=5)
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    cmd_run(a)


if __name__ == '__main__':
    main()
