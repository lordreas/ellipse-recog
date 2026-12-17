"""Full-SLAM study (docs/lamaria_slam.md): ATE and closures of every run of the grid (evaluation; reads the truth).

  slam_eval.py runs [--reps 1 2 3 4 5]     per run: ATE (causal, final; SE(3) and Sim(3)), applied closures
  slam_eval.py table                       tables (mean +- std over the repetitions, pooled) -> tables.md / .csv

Causal ATE: the position the system output for each frame at that time (causal_trajectory.csv, the first
publication of every state: the real-time estimate including the closures applied up to then) against the pseudo
ground truth (common.truth_imu: IMU poses; camera 0 converted on the control-point and city runs), interpolated at
the frame times (truth samples at most 1.1 s apart); one alignment of all positions (SE(3): rotation and translation;
Sim(3): also a scale), then the RMSE. Final ATE: the same with final_trajectory.csv (all closures, no final BA).
Closure check (cov_poseval rule with the closure's own old frame as the reference): applied closure (old frame t_o,
current frame t_c, relative pose T_So_Sc) against the truth T_GS(t_o)^-1 T_GS(t_c) with its translation times the
run scale of the odometry (chord ratio over 10 s, common.chord_scale); right when the position error is at most
0.5 m (on the runs with the 20 Hz reference, R_05_medium, R_01_easy, R_10_hard, also at most 2 deg); else wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

SLAM = C.MAIN / 'data' / 'work' / 'demos' / 'lamaria_slam'
SET_A = ['sequence_2_11', 'R_05_medium', 'R_11_5cp', 'R_12_10cp', 'sequence_1_19']
SET_B = ['R_01_easy', 'R_10_hard', 'R_13_15cp', 'sequence_1_20']
ROT20 = {'R_05_medium', 'R_01_easy', 'R_10_hard'}
ROWS = ['log', 'lc', 'ours', 'merge']
NAMES = {'log': 'VIO', 'lc': 'OKVIS2-X', 'ours': 'ours (tvote-b)', 'merge': 'ours + OKVIS (merge rule)'}


def run_dir(rep: int, seq: str, row: str) -> Path:
    root = SLAM / f'r{rep}'
    return (root / 'lamaria' / 'okvis' / seq / 'log' / 'raw') if row == 'log' else (root / 'runs' / seq / row / 'raw')


def align(P: np.ndarray, G: np.ndarray, scale: bool):
    """Umeyama: s, R, t with G ~ s R P + t."""
    mp, mg = P.mean(0), G.mean(0)
    X, Y = P - mp, G - mg
    U_, S, Vt = np.linalg.svd(Y.T @ X / len(P))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U_ @ Vt))
    R = U_ @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (X ** 2).sum(1).mean()) if scale else 1.0
    return s, R, mg - s * R @ mp


def ate(t: np.ndarray, P: np.ndarray, tg: np.ndarray, Tg: np.ndarray) -> dict:
    Tt, ok = C.interp_poses(tg, Tg, t)
    j = np.searchsorted(tg, t).clip(1, len(tg) - 1)
    ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
    G = Tt[ok, :3, 3]
    Pk = P[ok]
    out = dict(n=int(ok.sum()), n_all=int(len(t)))
    for tag, sc in (('se3', False), ('sim3', True)):
        s, R, tt = align(Pk, G, sc)
        e = np.linalg.norm((s * (R @ Pk.T)).T + tt - G, axis=1)
        out[tag] = float(np.sqrt((e ** 2).mean()))
        if sc:
            out['sim3_scale'] = s
    return out


def trajectories(d: Path):
    c = pd.read_csv(d / 'causal_trajectory.csv')
    sid = c['state_id'].to_numpy(np.int64)
    restarts = int((np.diff(sid) < 0).sum())
    r = np.flatnonzero(np.diff(sid) < 0)
    if len(r) and (c['t_ns'].iloc[r[-1] + 1] - c['t_ns'].iloc[0]) * 1e-9 < 10.0:
        c = c.iloc[r[-1] + 1:]                         # restart of the world frame at the start: rows before dropped
    c = c.drop_duplicates('state_id', keep='first').reset_index(drop=True)
    f = pd.read_csv(d / 'final_trajectory.csv', skipinitialspace=True, index_col=False)
    return c, f, restarts


def closures(d: Path, seq: str, tg, Tg, scale: float) -> list[dict]:
    p = d / 'lc_applied.csv'
    if not p.exists() or p.stat().st_size == 0:
        return []
    a = pd.read_csv(p)
    out = []
    for _, r in a.iterrows():
        o = dict(source=int(r['source']), row=int(r['row']), frame_t_ns=int(r['frame_t_ns']), cur_t_ns=int(r['cur_t_ns']),
                 old_t_ns=int(r['old_t_ns']), path=str(r['path']) if isinstance(r['path'], str) else '',
                 status=str(r['status']), matches=int(r['matches']), verify_stage=int(r['verify_stage']),
                 d_m=float(r['d_m']), d_deg=float(r['d_deg']))
        if o['status'] == 'applied':
            T = C.T_of([r['px'], r['py'], r['pz']], [r['qx'], r['qy'], r['qz'], r['qw']])[0]
            Tt, ok = C.interp_poses(tg, Tg, np.array([o['old_t_ns'], o['cur_t_ns']], np.int64))
            j = np.searchsorted(tg, np.array([o['old_t_ns'], o['cur_t_ns']])).clip(1, len(tg) - 1)
            ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
            if ok.all():
                rel = C.inv(Tt[0][None])[0] @ Tt[1]
                e_m = float(np.linalg.norm(T[:3, 3] - scale * rel[:3, 3]))
                e_deg = float(np.degrees(Rotation.from_matrix(rel[:3, :3].T @ T[:3, :3]).magnitude()))
                o.update(e_m=e_m, e_deg=e_deg, dist_m=float(np.linalg.norm(rel[:3, 3])),
                         right=bool(e_m <= 0.5 and (e_deg <= 2.0 if seq in ROT20 else True)))
            else:
                o.update(e_m=None, e_deg=None, right=None)
        out.append(o)
    return out


def eval_run(rep: int, seq: str, row: str) -> dict | None:
    d = run_dir(rep, seq, row)
    if not (d / 'done').exists():
        return None
    c, f, restarts = trajectories(d)
    # body of the truth file: decided once per sequence on the stored log run of the earlier studies (a degraded run
    # of this grid can fail the rotation test of truth_imu, e.g. R_10_hard)
    tg, Tg, info = C.truth_imu(seq, C.okvis_trajectory(seq, 'log'))
    t = c['t_ns'].to_numpy(np.int64)
    P = c[['px', 'py', 'pz']].to_numpy(float)
    Tt, ok = C.interp_poses(tg, Tg, t)
    scale, _ = C.chord_scale(P[ok], Tt[ok, :3, 3], t[ok] * 1e-9, 10.0)
    tf = f['timestamp'].to_numpy(np.int64)
    Pf = f[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float)
    cl = closures(d, seq, tg, Tg, scale)
    app = [x for x in cl if x['status'] == 'applied']
    el = None
    for line in open(d / 'okvis.log'):
        if 'Elapsed (wall clock)' in line:
            v = line.split()[-1].split(':')
            el = sum(float(x) * 60 ** k for k, x in enumerate(reversed(v)))
    return dict(rep=rep, seq=seq, row=row, causal=ate(t, P, tg, Tg), final=ate(tf, Pf, tg, Tg), restarts=restarts,
                truth_body=info['truth_body'], run_scale=scale, wall_s=el,
                applied=len(app), right=sum(1 for x in app if x.get('right') is True),
                wrong=sum(1 for x in app if x.get('right') is False),
                unchecked=sum(1 for x in app if x.get('right') is None),
                verified=sum(1 for x in app if x['path'] == 'verified'),
                injected=sum(1 for x in app if x['path'] == 'injected'),
                dropped={s: sum(1 for x in cl if x['status'] == s) for s in sorted({x['status'] for x in cl}) if s != 'applied'},
                listed=int(pd.read_csv(d / 'inject_list.csv')['item'].nunique()) if (d / 'inject_list.csv').exists() else None,
                closures=cl)


def runs(reps: list[int], seqs: list[str]):
    od = SLAM / 'eval'
    od.mkdir(parents=True, exist_ok=True)
    for rep in reps:
        for seq in seqs:
            for row in ROWS:
                r = eval_run(rep, seq, row)
                if r is None:
                    continue
                (od / f'r{rep}_{seq}_{row}.json').write_text(json.dumps(r))
                print(rep, seq, row, 'causal SE3 %.3f Sim3 %.3f | final SE3 %.3f | closures %d (wrong %d)' % (
                    r['causal']['se3'], r['causal']['sim3'], r['final']['se3'], r['applied'], r['wrong']), flush=True)


def ms(v) -> str:
    v = np.asarray(v, float)
    if not len(v):
        return '-'
    return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' if len(v) > 1 else f'{v.mean():.2f}'


def table():
    rows = [json.loads(p.read_text()) for p in sorted((SLAM / 'eval').glob('r*_*.json'))]
    d = pd.DataFrame([dict(rep=r['rep'], seq=r['seq'], row=r['row'], c_se3=r['causal']['se3'],
                           c_sim3=r['causal']['sim3'], f_se3=r['final']['se3'], f_sim3=r['final']['sim3'],
                           applied=r['applied'], wrong=r['wrong'], right=r['right'], unchecked=r['unchecked'],
                           verified=r['verified'], injected=r['injected'], listed=r['listed'],
                           dropped=sum(r['dropped'].values()), restarts=r['restarts'], n=r['causal']['n'],
                           n_all=r['causal']['n_all']) for r in rows])
    d.to_csv(SLAM / 'eval_runs.csv', index=False)
    lines = []
    for key, title in (('c_se3', 'Causal ATE, SE(3) alignment [m]'), ('c_sim3', 'Causal ATE, Sim(3) alignment [m]'),
                       ('f_se3', 'Final-trajectory ATE, SE(3) alignment [m]'),
                       ('f_sim3', 'Final-trajectory ATE, Sim(3) alignment [m]')):
        lines += [f'### {title}', '', '| Run | ' + ' | '.join(NAMES[r] for r in ROWS) + ' |',
                  '|---|' + '---|' * len(ROWS)]
        for set_name, seqs in (('A', SET_A), ('B', SET_B)):
            for seq in seqs:
                cells = []
                for row in ROWS:
                    v = d[(d.seq == seq) & (d.row == row)][key]
                    cells.append(f'{ms(v)} (n={len(v)})' if len(v) != 5 else ms(v))
                lines.append(f'| {seq}{" (20 Hz)" if seq in ROT20 else ""} | ' + ' | '.join(cells) + ' |')
            cells = []
            for row in ROWS:
                g = d[(d.row == row) & d.seq.isin(seqs)].groupby('seq')[key].mean()
                cells.append(f'{g.mean():.2f}' + ('' if len(g) == len(seqs) else f' ({len(g)} runs)') if len(g) else '-')
            lines.append(f'| **set {set_name}, mean of the run means** | ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['### Causal ATE, SE(3) alignment: median over the repetitions [min, max] (m)', '',
              '| Run | ' + ' | '.join(NAMES[r] for r in ROWS) + ' |', '|---|' + '---|' * len(ROWS)]
    for set_name, seqs in (('A', SET_A), ('B', SET_B)):
        for seq in seqs:
            cells = []
            for row in ROWS:
                v = d[(d.seq == seq) & (d.row == row)]['c_se3']
                cells.append(f'{v.median():.2f} [{v.min():.2f}, {v.max():.3g}]' if len(v) else '-')
            lines.append(f'| {seq} | ' + ' | '.join(cells) + ' |')
        cells = [f"{d[(d.row == row) & d.seq.isin(seqs)].groupby('seq')['c_se3'].median().mean():.2f}" for row in ROWS]
        lines.append(f'| **set {set_name}, mean of the run medians** | ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines += ['### Closures applied per run (mean over the repetitions; wrong = total over the repetitions)', '',
              '| Run | ' + ' | '.join(NAMES[r] for r in ROWS[1:]) + ' |', '|---|' + '---|' * (len(ROWS) - 1)]
    for seq in SET_A + SET_B:
        cells = []
        for row in ROWS[1:]:
            g = d[(d.seq == seq) & (d.row == row)]
            if not len(g):
                cells.append('-')
                continue
            s = f'{g.applied.mean():.1f} applied, {int(g.wrong.sum())} wrong'
            if row in ('ours', 'merge'):
                s += f' (listed {g.listed.mean():.1f}, verified {g.verified.mean():.1f}, dropped {g.dropped.mean():.1f})'
            cells.append(s)
        lines.append(f'| {seq} | ' + ' | '.join(cells) + ' |')
    (SLAM / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['runs', 'table'])
    ap.add_argument('--reps', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--seqs', nargs='+', default=SET_A + SET_B)
    a = ap.parse_args()
    if a.cmd == 'runs':
        runs(a.reps, a.seqs)
    else:
        table()


if __name__ == '__main__':
    main()
