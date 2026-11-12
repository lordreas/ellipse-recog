"""Voting study (2026-11-13): (1) density modes of the vote cloud, (2) a decision without a tuned line.

Offline on stored runs of the frozen triples (`ours_engine_tri`); ground truth only for evaluation.

(1) Modes. Each stored vote is a pose (x, y, z, heading) of one candidate (debug files keep a sample of
    20,000 votes per query). Density of a vote = number of votes within an ellipsoid of radii (r_xy, r_z,
    r_yaw) around it (k-d tree on scaled coordinates, heading as a point on a circle). The mode is the vote
    with the highest density. Reported: share of queries whose mode is at the true pose, against the
    engine's top group; and the ratio of the mode density to the densest vote more than 5 m away.

(2) A-contrario decision. A group with k of N query landmarks on map landmarks is accepted if the expected
    number of chance groups as good is below eps:  NFA = H * P(Binomial(N, p) >= k) < eps,  H = number of
    candidate poses tested (votes), p = chance that one query landmark lands on a map landmark at a wrong
    pose. p is measured on the map itself: map landmarks around the pose are moved by random rigid motions
    (heading uniform, shift 3-20 m) and the share within the match radius of another map landmark is p.
    One eps for every data set; no tuning per data set.
"""
from __future__ import annotations

import argparse, glob, json, math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binom

from ellipse_recog.eval.runner import load_results
from ellipse_recog.eval import metrics as M


def chance_p(tree, xyz, centre, radius, rng, R=40.0, trials=8, dim=3):
    """Share of map landmarks near `centre` that fall within `radius` of a map landmark after a random
    rigid motion (heading uniform, horizontal shift 3-20 m)."""
    idx = tree.query_ball_point(centre, R)
    if len(idx) < 5:
        return 1e-3
    P = xyz[idx] - centre
    hits = tot = 0
    for _ in range(trials):
        a = rng.uniform(0, 2 * np.pi); s = rng.uniform(3, 20); b = rng.uniform(0, 2 * np.pi)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Q = P @ Rz.T + centre + np.array([s * np.cos(b), s * np.sin(b), 0])
        d, _ = tree.query(Q, distance_upper_bound=radius)
        hits += np.isfinite(d).sum(); tot += len(Q)
    return max(hits / tot, 1e-4)


def log10_nfa(k, n, p, H):
    return math.log10(max(H, 1)) + binom.logsf(k - 1, n, p) / math.log(10)


def modes(z, rxy=1.5, rz=1.5, ryaw_deg=5.0):
    t = z['vote_t_cm'].astype(float) / 100 if 'vote_t_cm' in z.files else z['vote_t'].astype(float)
    yaw = z['vote_yaw'].astype(float)
    if len(t) < 5:
        return None
    ry = math.radians(ryaw_deg)
    X = np.c_[t[:, 0] / rxy, t[:, 1] / rxy, t[:, 2] / rz, np.cos(yaw) / ry, np.sin(yaw) / ry]
    tree = cKDTree(X)
    dens = tree.query_ball_point(X, 1.0, return_length=True)
    i = int(np.argmax(dens))
    far = np.linalg.norm(t[:, :2] - t[i, :2], axis=1) > 5.0
    second = dens[far].max() if far.any() else 0
    # the mode estimate: mean of the votes within the kernel of the densest vote
    nb = tree.query_ball_point(X[i], 1.0)
    return t[nb].mean(0), math.atan2(np.sin(yaw[nb]).mean(), np.cos(yaw[nb]).mean()), int(dens[i]), int(second)


def boreas(runs, method, eps_list, rng):
    df = pd.concat([load_results(Path(r)) for r in runs], ignore_index=True)
    df = df[df.method == method].drop_duplicates('uid').reset_index(drop=True)
    lm = np.load('data/work/maps/outbound/ours-681279b46ff1/landmarks.npz')['xyz'].astype(float)
    tree = cKDTree(lm)
    rows = []
    for _, r in df.iterrows():
        f = None
        for run in runs:
            c = Path(run) / 'debug' / method / f"{r.uid}.npz"
            if c.exists():
                f = c
        if f is None:
            continue
        z = np.load(f, allow_pickle=True)
        gt = np.asarray(r["gt"], float).reshape(4, 4)
        gc = z['group_count'].astype(float)
        if not len(gc):
            continue
        b = int(np.argmax(gc)); gt_t = gt[:3, 3]; gt_yaw = math.atan2(gt[1, 0], gt[0, 0])
        gpos = z['group_t_cm'][b] / 100.0
        dyaw = abs((float(z['group_yaw'][b]) - gt_yaw + np.pi) % (2 * np.pi) - np.pi)
        at_truth = np.linalg.norm(gpos[:2] - gt_t[:2]) < 2.0 and dyaw < math.radians(5)
        p = chance_p(tree, lm, gpos, 0.8, rng)
        n, k, H = int(z['n']), int(gc[b]), int(z['vote_total'])
        far = np.linalg.norm(z['group_t_cm'][:, :2] / 100 - gpos[:2], axis=1) > 5
        k2 = int(gc[far].max()) if far.any() else 0
        md = modes(z)
        mode_truth = None
        if md is not None:
            mt, myaw, d1, d2 = md
            mode_truth = np.linalg.norm(mt[:2] - gt_t[:2]) < 2.0 and abs((myaw - gt_yaw + np.pi) % (2 * np.pi) - np.pi) < math.radians(5)
        rows.append(dict(data='boreas', set=r['set'], in_map=r['set'] != 'E', at_truth=at_truth, n=n, k=k, k2=k2, p=p, H=H,
                         lnfa=log10_nfa(k, n, p, H), lnfa2=log10_nfa(k2, n, p, H) if k2 else 0.0,
                         line_ok=r.status == 'ok', mode_truth=mode_truth,
                         mode_ratio=(md[2] / max(md[3], 1)) if md else np.nan))
    return pd.DataFrame(rows)


def report(d, eps_list, label):
    im = d[d.in_map]
    out = [f'{label}: {len(im)} in map, {len(d) - len(im)} not in map; top group at the truth {int(im.at_truth.sum())}; '
           f'line: found {int((im.line_ok & im.at_truth).sum())}, wrong {int((im.line_ok & ~im.at_truth).sum())}, not-in-map answered {int(d[~d.in_map].line_ok.sum())}']
    for e in eps_list:
        acc = d.lnfa < math.log10(e)
        out.append(f'   eps {e:g}: found {int((acc & d.in_map & d.at_truth).sum())}, wrong {int((acc & d.in_map & ~d.at_truth).sum())}, '
                   f'not-in-map answered {int((acc & ~d.in_map).sum())}')
    return '\n'.join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='val')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    eps = [1.0, 1e-2, 1e-4, 1e-6, 1e-8]
    runs = {'val': ['data/work/runs/engine-tri-val'],
            'test': ['data/work/runs/engine-tri-test-ab', 'data/work/runs/engine-tri-test-c', 'data/work/runs/engine-tri-test-de']}[a.part]
    d = boreas(runs, 'ours_engine_tri', eps, rng)
    out = Path('data/work/demos/vote_study'); out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f'boreas_{a.part}.csv', index=False)
    print(report(d, eps, f'Boreas {a.part}'))
    im = d[d.in_map & d.mode_truth.notna()]
    print(f'   modes: top group at truth {int(im.at_truth.sum())}, density mode at truth {int(im.mode_truth.astype(bool).sum())} of {len(im)}; '
          f'mode ratio (mode / densest vote > 5 m away) median {im.mode_ratio.median():.1f}, at truth 10% quantile {im[im.mode_truth.astype(bool)].mode_ratio.quantile(.1):.1f}; '
          f'not in map median {d[~d.in_map].mode_ratio.median():.1f}, max {d[~d.in_map].mode_ratio.max():.1f}')
    t = d[d.in_map & d.at_truth]; f = d[~d.in_map]
    print(f'   log10 NFA: top group at truth median {t.lnfa.median():.1f} (max {t.lnfa.max():.1f}); not-in-map top group median {f.lnfa.median():.1f} (min {f.lnfa.min():.1f}); '
          f'in-map best group elsewhere min {d[d.in_map].lnfa2.min():.1f}; p median {d.p.median():.3f}')


def ratio_rule(df, tau, k='count', k2='count_other'):
    """Accept the top group if its count is at least tau times the count of the best group elsewhere."""
    return (df[k] >= tau * df[k2].fillna(0).clip(lower=1)) & (df[k] > 0)
