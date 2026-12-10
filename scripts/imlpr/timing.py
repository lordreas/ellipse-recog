"""Full-chain run time of ImLPR per query (docs/baseline_imlpr.md section 7), in the ImLPR environment, under the
exclusive GPU lock (scripts/tools/gpu_lock.sh exclusive). The sets of docs/runtime_cuda.md section 10.5 (development
data): KITTI 13 in the stage-1 form, NCLT 2012-05-26 against the 2012-01-15 map, MulRan Riverside03 against the
Riverside01 map; 400 evenly spread queries (rows.py timeplan).

  timing.py --set kitti13|nclt0526|mulran_r03 [--threads 5] [--reps 3]

What the time includes: from the scan file's content in host memory (the file read is not counted) to the answer:
parse (points, intensity, ring), RIV image (k nearest neighbours on 5 processor threads, singular values in 5 slices on
threads, projection of the three channels), network input (padding, resize, scaling), upload and network (with the
wait), search (one matrix product with all map descriptors on the GPU, largest similarity, copy of index and score to
the host). Per query 1 warm-up run and --reps timed runs, the median per query; the output gives median and 90% value
over the queries, per stage and in total, the GPU memory (largest allocation of the process, map descriptors and
network) and a check that the descriptors equal the stored ones (describe.py).
Output: OUT/timing/<set>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import riv  # noqa: E402

OUT = riv.MAIN / 'data' / 'work' / 'demos' / 'imlpr'


def store(data, seq, variant):
    d = OUT / 'desc' / (data + (f'_{variant}' if variant else '')) / seq
    z = [np.load(p) for p in sorted(d.glob('part_*.npz'))]
    fr = np.concatenate([x['frames'] for x in z]).astype(int)
    G = np.concatenate([x['G'] for x in z])
    return {int(f): k for k, f in enumerate(fr)}, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    plan = np.load(OUT / 'plan' / f'time_{a.set}.npz')
    data, variant = str(plan['data']), str(plan['variant'])
    pos_m, Gm = store(data, str(plan['map_seq']), variant)
    pos_q, Gq = store(data, str(plan['query_seq']), variant)
    mrows = np.asarray([pos_m[int(f)] for f in plan['map_frames']])
    torch.cuda.reset_peak_memory_stats()
    G = torch.from_numpy(np.ascontiguousarray(Gm[mrows])).cuda()
    net = riv.load_model()
    raws = [riv.load_raw(data, str(p)) for p in plan['query_paths']]
    s, inten = riv.settings(data, variant)
    load0 = os.getloadavg()

    def chain(raw):
        t = [time.perf_counter()]
        pts, refl, ring = riv.parse(data, raw, inten)
        t.append(time.perf_counter())
        img = riv.riv(pts, refl, ring, workers=a.threads, **s)
        t.append(time.perf_counter())
        x = riv.net_input(img)
        t.append(time.perf_counter())
        g = riv.describe(x, net)[0]
        torch.cuda.synchronize()
        t.append(time.perf_counter())
        sims = G @ g
        k = torch.argmax(sims)
        idx, sc = int(k), float(sims[k])
        t.append(time.perf_counter())
        return np.diff(t), idx, sc, g

    per, ans, diff = [], [], []
    for qi, raw in enumerate(raws):
        chain(raw)                                             # warm-up
        runs = [chain(raw) for _ in range(a.reps)]
        per.append(np.median(np.stack([r[0] for r in runs]), axis=0))
        _, idx, sc, g = runs[-1]
        ans.append((int(plan['map_frames'][idx]), sc))
        diff.append(float(np.abs(g.cpu().numpy() - Gq[pos_q[int(plan['query_frames'][qi])]]).max()))
    per = np.asarray(per) * 1e3
    tot = per.sum(1)
    names = ['parse', 'image', 'input', 'network', 'search']
    res = dict(set=a.set, data=data, queries=len(raws), map_entries=int(len(mrows)), reps=a.reps, threads=a.threads,
               total_ms=dict(median=float(np.median(tot)), p90=float(np.percentile(tot, 90))),
               stages_ms={n: dict(median=float(np.median(per[:, i])), p90=float(np.percentile(per[:, i], 90)))
                          for i, n in enumerate(names)},
               gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, map_gb=G.numel() * 4 / 1e9,
               descriptor_max_diff_to_stored=float(max(diff)), load_start=load0, load_end=os.getloadavg(),
               gpu=torch.cuda.get_device_name(), answers=ans)
    (OUT / 'timing').mkdir(parents=True, exist_ok=True)
    (OUT / 'timing' / f'{a.set}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'answers'}, indent=1))


if __name__ == '__main__':
    main()
