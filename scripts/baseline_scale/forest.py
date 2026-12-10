"""Baseline scale, task 2 (docs/baseline_scale.md): BEVPlace++ (public weights, upstream values) and Scan Context on
the forest query sets of our stored rows.

  forest.py wp  --method M      Wild-Places Venman, the 12 TreeLoc++ session pairs (queries and in-map flags of
                                results/rel_tuned_<pair>.csv; map = the TreeLoc++ frames of the map session)
  forest.py df  --method M      DigiForests across sessions (map = the 2023-03 session, queries = every scan of the
                                other sessions of plots C1, D2, M2)
  forest.py table               thresholds from the development pairs, then the other pairs once: forest.md

Development pairs, named before the run: Wild-Places q04_m03 (query V-04, map V-03: the tune pair of our rows);
DigiForests C1 2023-10 -> 2023-03. Threshold: the lowest score with no wrong answer on the development pair.

Input. A query sees its cloud only: levelled from its own ground (forest/digiforests.level_transform: lowest point per
1 m cell, RANSAC plane), then the method's own front-end (BEVPlace++ top view, 40 m crop). Map entries are levelled
with the roll and pitch of their ground-truth pose (map builder). Estimate: T_world_body = T_map_levelled[c] @ T_rel @ L_q.
Truth (evaluation only): Wild-Places submap pose plus the constant session offset of the pair
(runs/venman/offset_<pair>.json, as our rows); DigiForests SLAM pose (the sessions of a plot share one frame).
Limits as our rows: found = within 1 m and 5 deg in 3D; also 2D (1 m, 5 deg yaw). Wild-Places: wrong = answered and
not found (our rows). DigiForests: in map = a map scan within 5 m.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mapsize'))
sys.path.insert(0, str(HERE.parent / 'forest'))
import mapsize as MS  # noqa: E402

Dm, Pa = MS.Dm, MS.Pa
OUT = MS.OUT.parent / 'baseline_scale' / 'forest'
FOREST = Dm.MAIN / 'data' / 'work' / 'demos' / 'forest'
TLPP = Dm.MAIN / 'data' / 'datasets' / 'forest_other' / 'wild_places_treelocpp' / 'roots'
WP_PAIRS = [f'q0{a}_m0{b}' for a in range(1, 5) for b in range(1, 5) if a != b]
WP_DEV = 'q04_m03'
DF_PLOTS = ('c1', 'd2', 'm2')
DF_DEV = ('c1', '2023-10')


def level_query(p):
    from digiforests import level_transform
    L, _ = level_transform(np.asarray(p, np.float64))
    return (np.asarray(p, np.float64) @ L[:3, :3].T).astype(np.float32), L


def rot_err(R, G):
    return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ G) - 1) / 2, -1, 1))))


def yaw_err(R, G):
    a = np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(G[1, 0], G[0, 0])
    return float(np.degrees(abs((a + np.pi) % (2 * np.pi) - np.pi)))


RT_METHODS = ('bevplace_rt', 'bevplace_map')        # BEVPlace++ trained on forest data (bev_forest_train.py)
FROZEN = Dm.MAIN / 'data' / 'work' / 'models' / 'bevplace_forest' / 'frozen.json'


def weights_of(method, data, ms):
    """Frozen forest weights: bevplace_rt = stage 1 of the data set (trained on other forest places), bevplace_map =
    trained on the map session ms. The checksum of the frozen commit is checked."""
    import hashlib
    e = json.loads(FROZEN.read_text())[f'rt_{data}' if method == 'bevplace_rt' else f'map_{ms}']
    assert hashlib.sha256(Path(e['weights']).read_bytes()).hexdigest() == e['sha256'], e['weights']
    return e['weights']


def table(method, data=None, ms=None):
    if method in RT_METHODS:
        return MS.TableBEV(weights=weights_of(method, data, ms))
    return MS.table_method(method)


def build_map(method, name, D, s, frames):
    tm = table(method, D.name, s)
    wd = OUT / 'parts' / method / name
    f = tm.part(wd, D, s, frames, False, D.name)
    tm.load([f], D.poses(s)[frames])
    return tm


def ask(tm, method, p):
    """One query against the loaded map: (T in the levelled map frame or None, score, first candidate)."""
    r = tm.query(p, 'wildplaces')
    return r['T'], r['score'], r['cand'][0], r


def record(T_lev, L, score, c, gt, mpos, t):
    """Pose of the body frame from the levelled estimate; errors against the truth gt (body -> world)."""
    out = dict(score=score, cand=int(c), t_ms=1e3 * t, cand_dist_xy=float(np.linalg.norm(mpos[c, :2] - gt[:2, 3])))
    if T_lev is not None:
        T = np.asarray(T_lev) @ L
        out.update(te=float(np.linalg.norm(T[:3, 3] - gt[:3, 3])), txy=float(np.linalg.norm(T[:2, 3] - gt[:2, 3])),
                   re=rot_err(T[:3, :3], gt[:3, :3]), yaw=yaw_err(T[:3, :3], gt[:3, :3]))
    return out


def cmd_wp(a):
    import pandas as pd
    D = Pa.source('wildplaces')
    OUT.mkdir(parents=True, exist_ok=True)
    maps = {}
    for pair in [p for p in WP_PAIRS if not a.only or p in a.only.split(',')]:
        f = OUT / f'wp_{pair}_{a.method}.jsonl'
        if f.exists():
            continue
        qs, ms = f'V-{pair[1:3]}', f'V-{pair[5:7]}'
        csv = pd.read_csv(FOREST / 'results' / f'rel_tuned_{pair}.csv')
        off = np.asarray(json.loads((FOREST / 'runs' / 'venman' / f'offset_{pair}.json').read_text())['offset'])
        if ms not in maps:
            idx = np.loadtxt(TLPP / f'Wild_V{pair[5:7]}' / 'trajectory.txt')[:, 0].astype(int)
            maps.clear()
            maps[ms] = (build_map(a.method, f'wp_{ms}_tlpp_{len(idx)}', D, ms, idx), idx)
        tm, idx = maps[ms]
        mpos = D.poses(ms)[idx, :3, 3]
        # truth of a query: the raw Wild-Places pose (body -> world) plus the pair's offset
        from scipy.spatial.transform import Rotation
        raw = np.loadtxt(D.ROOT / qs / 'submap_poses.csv', delimiter=',', skiprows=1, dtype=str)[:, 1:].astype(float)
        # a query id of our rows is the row of the TreeLoc++ frame list; its first column is the submap index
        qsub = np.loadtxt(TLPP / f'Wild_V{pair[1:3]}' / 'trajectory.txt')[:, 0].astype(int)
        rows = []
        for qid, im in zip(csv['query'].astype(int), csv['in_map'].astype(bool)):
            k = int(qsub[qid])
            p = np.fromfile(D.ROOT / qs / 'Clouds_downsampled' / f'{D.frames(qs)["names"][k]}.bin',
                            np.float32).reshape(-1, 4)[:, :3]
            gt = np.eye(4)
            gt[:3, :3] = Rotation.from_quat(raw[k, 3:7]).as_matrix()
            gt[:3, 3] = raw[k, :3] + off
            t0 = time.perf_counter()
            pl, L = level_query(p)
            T, s, c, _ = ask(tm, a.method, pl)
            rows.append(dict(query=int(qid), in_map=bool(im), **record(T, L, s, c, gt, mpos + 0.0,
                                                                         time.perf_counter() - t0)))
        with open(f, 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        print(pair, a.method, len(rows), flush=True)


def cmd_df(a):
    D = Pa.source('digiforests')
    OUT.mkdir(parents=True, exist_ok=True)
    for plot in DF_PLOTS:
        seqs = [s for s in D.SEQS if s.startswith(plot + '_')]
        ms = [s for s in seqs if '_2023-03_' in s][0]
        mfr = np.arange(D.n(ms))
        tm = None
        for qs in seqs:
            if qs == ms or (a.only and not any(qs.startswith(x) for x in a.only.split(','))):
                continue
            f = OUT / f'df_{qs}_{a.method}.jsonl'
            if f.exists():
                continue
            if tm is None:
                tm = build_map(a.method, f'df_{ms}_{len(mfr)}', D, ms, mfr)
            mpos = D.frames(ms)['T_raw'][:, :3, 3]
            rows = []
            for i in range(D.n(qs)):
                gt = D.frames(qs)['T_raw'][i]
                im = bool(np.min(np.linalg.norm(mpos - gt[:3, 3], axis=1)) <= 5.0)
                t0 = time.perf_counter()
                pl, L = level_query(D.raw(qs, i))
                T, s, c, _ = ask(tm, a.method, pl)
                rows.append(dict(query=D.frames(qs)['files'][i].name, in_map=im,
                                 **record(T, L, s, c, gt, mpos, time.perf_counter() - t0)))
            with open(f, 'w') as fh:
                for r in rows:
                    fh.write(json.dumps(r) + '\n')
            print(qs, a.method, len(rows), flush=True)


def load(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def found(r, lim_t=1.0, lim_r=5.0):
    return 'te' in r and r['te'] <= lim_t and r['re'] <= lim_r


def found2d(r):
    return 'te' in r and r['txy'] <= 1.0 and r['yaw'] <= 5.0


def dev_threshold(rows):
    """Lowest threshold t (answer if score > t) with no wrong answer (answered and not found in 3D)."""
    bad = [r['score'] for r in rows if r['score'] is not None and not found(r)]
    return max(bad) if bad else 0.0


def counts(rows, t):
    ans = [r for r in rows if r['score'] is not None and r['score'] > t and 'te' in r]
    im = [r for r in rows if r['in_map']]
    ans_im = [r for r in ans if r['in_map']]
    return dict(n=len(rows), in_map=len(im), answered=len(ans), found=sum(found(r) for r in ans),
                found_im=sum(found(r) for r in ans_im), wrong=sum(not found(r) for r in ans),
                wrong_im=sum(not found(r) for r in ans_im), found2d_im=sum(found2d(r) for r in ans_im),
                beyond5=sum(r['txy'] > 5 for r in ans),
                r1_im=sum(r['cand_dist_xy'] <= 5.0 for r in im), ms=float(np.median([r['t_ms'] for r in rows])))


def cmd_table(a):
    import pandas as pd
    L = ['# Forest bench of the baselines (written by scripts/baseline_scale/forest.py table)', '']
    for m in ('bevplace', 'sc') + RT_METHODS:
        fs = {p: OUT / f'wp_{p}_{m}.jsonl' for p in WP_PAIRS}
        if all(f.exists() for f in fs.values()):
            t = dev_threshold(load(fs[WP_DEV]))
            L += [f'## Wild-Places Venman, {m}: threshold {t} (development pair {WP_DEV})', '',
                  '| pair | queries | in map | answered | found in map | wrong (in map) | found 2D in map | R@1 5 m | '
                  'ours 3D fit found / wrong | TreeLoc++ top-1 found / wrong | ms |', '|' + '---|' * 11]
            vp = pd.read_csv(FOREST / 'results' / 'venman_pairs.csv')
            tot = None
            for p in WP_PAIRS:
                c = counts(load(fs[p]), t)
                e = vp[(vp.pair == p) & (vp.method == 'engine 3D fit')]
                tl = vp[(vp.pair == p) & (vp.method == 'TreeLoc++ top-1')]
                es = f'{int(e.correct.iloc[0])} / {int(e.wrong.iloc[0])}' if len(e) else ''
                ts = f'{int(tl.correct.iloc[0])} / {int(tl.wrong.iloc[0])}' if len(tl) else ''
                L.append(f"| {p}{' (dev)' if p == WP_DEV else ''} | {c['n']} | {c['in_map']} | {c['answered']} | "
                         f"{c['found_im']} | {c['wrong']} ({c['wrong_im']}) | {c['found2d_im']} | "
                         f"{100 * c['r1_im'] / max(c['in_map'], 1):.1f} | {es} | {ts} | {c['ms']:.0f} |")
                if p != WP_DEV:
                    tot = c if tot is None else {k: tot[k] + c[k] for k in c}
            L += [f"| report pairs (11) | {tot['n']} | {tot['in_map']} | {tot['answered']} | {tot['found_im']} | "
                  f"{tot['wrong']} ({tot['wrong_im']}) | {tot['found2d_im']} | "
                  f"{100 * tot['r1_im'] / max(tot['in_map'], 1):.1f} | 5,534 / 34 (all queries) | 5,278 / 305 | |", '']
        D = Pa.source('digiforests')
        dfs = {s: OUT / f'df_{s}_{m}.jsonl' for s in D.SEQS if s[:2] in DF_PLOTS and '_2023-03_' not in s}
        if dfs and all(f.exists() for f in dfs.values()):
            dev = [s for s in dfs if s.startswith(DF_DEV[0]) and DF_DEV[1] in s][0]
            t = dev_threshold(load(dfs[dev]))
            L += [f'## DigiForests across sessions, {m}: threshold {t} (development pair {dev} -> 2023-03)', '',
                  '| query session | queries | in map | answered | found in map (3D) | wrong (in map) | found 2D in map | '
                  'R@1 5 m | ours found in map / wrong in map | ms |', '|' + '---|' * 10]
            for s, f in dfs.items():
                c = counts(load(f), t)
                ours = ''
                rf = FOREST / 'results' / f'dfa_{s[:2]}_x_frozen.csv'
                if rf.exists():
                    d = pd.read_csv(rf)
                    d = d[d.session == s[3:]]
                    im = d[d.in_map]
                    ours = f'{int(im.found.sum())} / {int(im.wrong.sum())} (of {len(im)})'
                L.append(f"| {s}{' (dev)' if s == dev else ''} | {c['n']} | {c['in_map']} | {c['answered']} | "
                         f"{c['found_im']} | {c['wrong']} ({c['wrong_im']}) | {c['found2d_im']} | "
                         f"{100 * c['r1_im'] / max(c['in_map'], 1):.1f} | {ours} | {c['ms']:.0f} |")
            L.append('')
    (OUT / 'forest.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['wp', 'df', 'table'])
    ap.add_argument('--method', default='bevplace')       # also bevplace_rt, bevplace_map (RT_METHODS)
    ap.add_argument('--only', default='')                 # comma list: wp pairs (q04_m03) or df sessions (c1_2023-10)
    a = ap.parse_args()
    {'wp': cmd_wp, 'df': cmd_df, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
