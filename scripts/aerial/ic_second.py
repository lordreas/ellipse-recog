"""Image check, candidate rule for a later run (analysis on TUNE lists only; never on a report list): a second look
with the wider search of section 9 at the hypotheses whose first score is between 2.5 and the frozen threshold.

    # 1. second-look scores (GPU, gpu_lock shared): every hypothesis among the first --nmax with 2.5 <= mean z < threshold
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ic_second.py \
        score --scores ic-scores-h1000-tune-B12.5km-P5-dircd12k-g512-s0-gpu05.npz --nmax 300
    # 2. the rule: stage 1 = the frozen rule; if it accepts nothing, the best second-look score among the gated
    #    hypotheses, accepted above a threshold from the same tail rule (1e-3 per query) fitted to the second-look scores
    #    of the wrong gated hypotheses (halves, and all tune lists of the query form)
    env -u PYTHONPATH uv run python scripts/aerial/ic_second.py rule --s0 <second npz> ... --s3 <second npz> ...

Second-look score: mean z of the three fields, best over heading offsets -6..6 deg (step 1.5 deg) with peak radius 6 m
and ring 9-16 m (the same crop, correlation and fields as the frozen score). Output of step 1:
results/ic-second-<scores run>.npz (s2 (Q, nmax), NaN where no second look; time per second look).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic_eval as E  # noqa: E402

RES = E.RES
THR1 = {'s0': 5.057, 's3': 4.813}                  # the frozen thresholds (N = 100 values, kept at every N)
GATE = 2.5
ROT = np.arange(-6.0, 6.01, 1.5)


def strip_of(meta_hyp):
    return 's3' if '-s3' in os.path.basename(meta_hyp) else 's0'


def cmd_score(a):
    import torch
    from ellipse_recog.aerial import imgcheck as IC
    z = np.load(f'{RES}/{a.scores}')
    meta = json.loads(str(z['meta']))
    st = strip_of(meta['hyp'])
    thr1 = THR1[st]
    s1 = z['z'].astype(float).mean(2)
    valid = z['count'] >= 0
    Qn, N = s1.shape
    nmax = min(a.nmax, N)
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, 6.0 / total))
    sc = IC.GpuScorer(2, 1.0, 16.0, r_peak=6.0, r_ring=9.0, threads=2)
    s2 = np.full((Qn, nmax), np.nan, np.float32)
    rot2 = np.full((Qn, nmax), np.nan, np.float32)
    n_looks, t0 = 0, time.perf_counter()
    for k in range(Qn):
        g = np.flatnonzero(valid[k, :nmax] & (s1[k, :nmax] >= GATE) & (s1[k, :nmax] < thr1))
        if not len(g):
            continue
        gray, vmask, nad = IC.load_drone(int(z['frame'][k]))
        sc.set_query(gray, vmask, nad)
        best = np.full(len(g), -np.inf)
        brot = np.zeros(len(g))
        for dr in ROT:
            for s in range(0, len(g), 50):
                j = g[s:s + 50]
                _, zz, _, _ = sc.score(z['head'][k, j] + np.radians(dr), z['t'][k, j, :2])
                m = zz.mean(1)
                b = slice(s, s + len(j))
                upd = m > best[b]
                best[b] = np.where(upd, m, best[b])
                brot[b] = np.where(upd, dr, brot[b])
        s2[k, g], rot2[k, g] = best, brot
        n_looks += len(g)
        if k % 40 == 0:
            print(f'{k + 1}/{Qn}: {n_looks} second looks, {time.perf_counter() - t0:.0f} s', flush=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = f"{RES}/ic-second-{a.scores[len('ic-scores-'):]}"
    np.savez(out, frame=z['frame'], s2=s2, rot=rot2, nmax=nmax, gate=GATE, thr1=thr1,
             meta=json.dumps(dict(scores=a.scores, rot_deg=ROT.tolist(), r_peak=6.0, r_ring=9.0, seconds=dt,
                                  looks=n_looks, ms_per_look=1e3 * dt / max(n_looks, 1), timing='under load, GPU shared',
                                  gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)))
    print(f'wrote {out}: {n_looks} second looks ({n_looks / Qn:.1f} per query), {1e3 * dt / max(n_looks, 1):.1f} ms each, '
          f'{dt:.0f} s', flush=True)


def load_pair(second):
    """(labels and first scores of the scores file, second-look scores)."""
    z2 = np.load(f'{RES}/{second}')
    m2 = json.loads(str(z2['meta']))
    d = E.load(m2['scores'])
    s1 = E.score_of(d, 'mean', 'z')
    n = int(z2['nmax'])
    s2 = np.full(s1.shape, np.nan)
    s2[:, :n] = z2['s2']
    return d, s1, s2, m2, float(z2['thr1'])


def decide(d, s1, s2, N, thr1, thr2, keep):
    """Per query: (chosen hypothesis, stage, accepted)."""
    out = []
    for k in range(len(s1)):
        idx = np.flatnonzero(keep[k])[:N]
        if not len(idx):
            out.append((-1, 0, False))
            continue
        j = idx[int(np.argmax(s1[k, idx]))]
        if s1[k, j] > thr1:
            out.append((int(j), 1, True))
            continue
        g = idx[np.isfinite(s2[k, idx])]
        if len(g):
            j2 = g[int(np.argmax(s2[k, g]))]
            out.append((int(j2), 2, bool(s2[k, j2] > thr2)))
        else:
            out.append((int(j), 1, False))
    return out


def tail_fit(items, N, p=1e-3, q=0.99):
    """Threshold of the second look: exponential tail of the second-look scores of the wrong gated hypotheses among
    the first N of the given (d, s2, rows) items; M = mean number of such hypotheses per query."""
    v, cnt, nq = [], 0, 0
    for d, s1, s2, rows in items:
        for k in rows:
            idx = np.flatnonzero(d['valid'][k])[:N]
            w = idx[d['is_wrong'][k, idx] & np.isfinite(s2[k, idx])]
            v.append(s2[k, w])
            cnt += len(w)
            nq += 1
    v = np.concatenate(v)
    u = float(np.quantile(v, q))
    beta = float((v[v > u] - u).mean())
    M = cnt / max(nq, 1)
    return u + beta * math.log(max(M, 1e-9) * (1 - q) / p), dict(u=u, beta=beta, M=M, n=int(len(v)))


def counts(d, dec, in_map=True):
    f = w = nr = 0
    f2 = 0
    for k, (j, stage, acc) in enumerate(dec):
        if not acc:
            continue
        if not in_map or d['dist'][k, j] > E.WRONG_M:
            w += 1
        elif d['is_true'][k, j]:
            f += 1
            f2 += stage == 2
        else:
            nr += 1
    return f, nr, w, f2


def cmd_eval(a):
    rows = []
    for st, lst in (('s0', a.s0 or []), ('s3', a.s3 or [])):
        if not lst:
            continue
        items = [load_pair(x) for x in lst]
        ctrl = [load_pair(x) for x in (a.c0 if st == 's0' else a.c3) or []]
        for N in a.N:
            fit_all, info = tail_fit([(d, s1, s2, np.arange(len(s1))) for d, s1, s2, _, _ in items], N)
            for (d, s1, s2, m2, thr1), name in zip(items, lst):
                Qn = len(s1)
                ev, od = np.arange(0, Qn, 2), np.arange(1, Qn, 2)
                th_e, _ = tail_fit([(d, s1, s2, ev)], N)          # fitted on even rows, used on odd rows
                th_o, _ = tail_fit([(d, s1, s2, od)], N)
                keep = d['valid']
                keep_nim = keep & (d['dist'] > E.WRONG_M)
                res = {}
                for lab, thr2 in (('halves', None), ('all tune', fit_all)):
                    dec = []
                    decn = []
                    for k in range(Qn):
                        t2 = (th_o if k % 2 == 0 else th_e) if thr2 is None else thr2
                        dec.append(decide(d, s1[k:k + 1], s2[k:k + 1], N, thr1, t2, keep[k:k + 1])[0])
                        decn.append(decide(d, s1[k:k + 1], s2[k:k + 1], N, thr1, t2, keep_nim[k:k + 1])[0])
                    f, nr, w, f2 = counts(d, dec, d['in_map'])
                    nim = sum(1 for x in decn if x[2])
                    first = counts(d, [(j, s, acc and s == 1) for j, s, acc in dec], d['in_map'])
                    res[lab] = (f, nr, w, f2, nim, first[0])
                true_in = int(sum(d['is_true'][k, np.flatnonzero(d['valid'][k])[:N]].any() for k in range(Qn)))
                for lab, (f, nr, w, f2, nim, f1) in res.items():
                    rows.append(dict(form=st, list=name, N=N, thr_mode=lab,
                                     thr2=fit_all if lab == 'all tune' else f'{th_o:.2f} even rows / {th_e:.2f} odd rows',
                                     true_in_N=true_in, found_stage1=f1, found=f, found_by_second_look=f2, near=nr,
                                     wrong=w, own_control_accepted=nim,
                                     second_looks_per_query=float(np.mean([np.isfinite(s2[k, np.flatnonzero(d['valid'][k])[:N]]).sum() for k in range(Qn)])),
                                     ms_per_look=m2['ms_per_look']))
            # the pieces agent's controls (every hypothesis wrong), with the all-tune threshold
            for (d, s1, s2, m2, thr1), name in zip(ctrl, (a.c0 if st == 's0' else a.c3) or []):
                dec = decide(d, s1, s2, N, thr1, fit_all, d['valid'])
                rows.append(dict(form=st, list=name, N=N, thr_mode='all tune (control)', thr2=fit_all,
                                 control_accepted=sum(1 for x in dec if x[2]),
                                 control_accepted_second_look=sum(1 for x in dec if x[2] and x[1] == 2),
                                 fit=json.dumps(info)))
            print(f'{st} N={N}: all-tune second-look threshold {fit_all:.3f} ({info})', flush=True)
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(df.drop(columns=[c for c in ('fit',) if c in df]).to_string(index=False))
    df.to_csv(f'{E.OUT}/imgcheck/second_look.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('score')
    p.add_argument('--scores', required=True)
    p.add_argument('--nmax', type=int, default=300)
    p = sub.add_parser('rule')
    p.add_argument('--s0', nargs='*')
    p.add_argument('--s3', nargs='*')
    p.add_argument('--c0', nargs='*', help='second-look files of the pieces agent controls, single images')
    p.add_argument('--c3', nargs='*')
    p.add_argument('--N', type=int, nargs='+', default=[100, 300])
    a = ap.parse_args()
    cmd_score(a) if a.cmd == 'score' else cmd_eval(a)


if __name__ == '__main__':
    main()
