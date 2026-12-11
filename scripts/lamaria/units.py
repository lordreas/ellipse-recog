"""Evaluation units of the LaMAria loop-closure study: query lists, truth references, revisit statistics.

  units.py build [unit ...]     (default: every unit whose runs are on disk)
  units.py list

A unit is a query run and a map run (docs/lamaria_loop_closure.md):
- within ``<seq>``: the queries of a run against the past of the same run (map: landmarks last seen at least 60 s
  before the query);
- across ``<query>__in__<map>``: the queries of a run against the whole run of another sequence of the same area (for
  precision-recall curves and analysis only, user's decision of 2026-12-11);
- control ``<query>__ctl__<map>``: the queries against the whole run of a sequence of another area (every answer is
  false).

Queries: the selected keyframes of the query run (prep.py: at most one per second) that have a truth pose.
Truth (evaluation only): common.truth_imu, interpolated at the keyframe times; a keyframe has truth when the two truth
samples around it are at most 1.1 s apart. References of a query: the map-run keyframes with a truth position within
2 m of the query's (within: at least 60 s before the query). A query with a reference is a positive.

Output: data/work/demos/lamaria/units/<unit>.npz (per query: keyframe index, time, positive flag, references) and
<unit>.json (revisit statistics). The split into development and report sequences is fixed by the brief.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import prep as P  # noqa: E402

GAP_S = 60.0          # within a run: the past is at least this much older
REF_M = 2.0           # reference poses: truth position within this distance
SAME_DEG = 45.0       # viewing direction: same when a reference turns less than this
DEV = ('sequence_2_11', 'R_05_medium', 'sequence_1_19', 'R_11_5cp', 'R_12_10cp')
REPORT = ('R_10_hard', 'R_13_15cp', 'sequence_1_20', 'R_01_easy', 'sequence_4_10', 'sequence_3_17', 'sequence_4_11')
ACROSS_DEV = (('sequence_2_11', 'sequence_1_19'), ('sequence_1_19', 'sequence_2_11'),
              ('R_11_5cp', 'R_12_10cp'), ('R_12_10cp', 'R_11_5cp'))
ACROSS_REPORT = (('R_13_15cp', 'sequence_4_10'), ('sequence_4_10', 'R_13_15cp'), ('sequence_3_17', 'sequence_4_11'),
                 ('sequence_4_11', 'sequence_3_17'), ('R_13_15cp', 'sequence_3_17'), ('sequence_3_17', 'R_13_15cp'))
# control map of every query run: a run of another area (city and R_11-R_13 in one survey frame: no truth position of
# the query run within 100 m of the map run; R_01-R_10 have local frames, so their area relation is not checked)
CONTROL = {'sequence_2_11': 'R_12_10cp', 'sequence_1_19': 'R_11_5cp', 'R_11_5cp': 'sequence_2_11',
           'R_12_10cp': 'sequence_1_19', 'R_05_medium': 'sequence_2_11',
           'R_10_hard': 'sequence_2_11', 'R_13_15cp': 'sequence_1_19', 'sequence_1_20': 'R_12_10cp',
           'R_01_easy': 'sequence_2_11', 'sequence_4_10': 'sequence_1_19', 'sequence_3_17': 'R_11_5cp',
           'sequence_4_11': 'sequence_1_19'}
LOCAL_FRAME = {f'R_{k:02d}' for k in range(1, 11)}


def split_of(seq: str) -> str:
    return 'dev' if seq in DEV else 'report'


def is_local(seq: str) -> bool:
    return seq[:4] in LOCAL_FRAME


def all_units() -> list[dict]:
    out = []
    for s in DEV + REPORT:
        out.append(dict(name=s, kind='within', query=s, map=s, split=split_of(s)))
    for q, m in ACROSS_DEV + ACROSS_REPORT:
        out.append(dict(name=f'{q}__in__{m}', kind='across', query=q, map=m, split=split_of(q)))
    for q in DEV + REPORT:
        out.append(dict(name=f'{q}__ctl__{CONTROL[q]}', kind='control', query=q, map=CONTROL[q], split=split_of(q)))
    return out


def unit(name: str) -> dict:
    return next(u for u in all_units() if u['name'] == name)


def run_ready(seq: str, mode: str | None = None) -> bool:
    return (P.out_dir(seq, mode) / 'snaps.npz').exists()


@lru_cache(maxsize=16)
def run(seq: str, mode: str | None = None) -> dict:
    """Keyframes of a run with their causal poses, the selected keyframes and the truth (evaluation only)."""
    mode = mode or C.state_of(seq)
    d = P.out_dir(seq, mode)
    kf = dict(np.load(d / 'keyframes.npz'))
    traj = C.okvis_trajectory(seq, mode)
    tg, T_GS_all, info = C.truth_imu(seq, traj)
    t = kf['t_ns']
    T_GS, ok = C.interp_poses(tg, T_GS_all, t)
    j = np.searchsorted(tg, t).clip(1, len(tg) - 1)
    ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
    ok[:int(kf['first'])] = False
    return dict(seq=seq, t_ns=t, T_WS=kf['T_WS'], T_GS=T_GS, truth=ok, sel=kf['sel'], seg=kf['seg'],
                truth_info=info, truth_t=tg, truth_T=T_GS_all)


def truth_at(R: dict, t_ns: np.ndarray):
    """Truth IMU poses of run R at arbitrary times (evaluation only) and the mask of the times with truth (inside the
    truth span, the two samples around at most 1.1 s apart)."""
    t_ns = np.asarray(t_ns, np.int64)
    tg = R['truth_t']
    T, ok = C.interp_poses(tg, R['truth_T'], t_ns)
    j = np.searchsorted(tg, t_ns).clip(1, len(tg) - 1)
    return T, ok & ((tg[j] - tg[j - 1]) * 1e-9 <= 1.1)


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(np.einsum('...ji,...jk->...ik', Ra, Rb)).magnitude())


def build(u: dict) -> dict:
    Q, M = run(u['query']), run(u['map'])
    qk = Q['sel'][Q['truth'][Q['sel']]]                       # queries: selected keyframes with truth
    mk = np.flatnonzero(M['truth'])                           # candidate references: map keyframes with truth
    tq, tm = Q['t_ns'][qk] * 1e-9, M['t_ns'][mk] * 1e-9
    pq, pm = Q['T_GS'][qk, :3, 3], M['T_GS'][mk, :3, 3]
    refs, ptr = [], [0]
    if u['kind'] != 'control':
        tree = cKDTree(pm)
        for i, near in enumerate(tree.query_ball_point(pq, REF_M)):
            near = np.asarray(sorted(near), np.int64)
            if u['kind'] == 'within' and len(near):
                near = near[(tq[i] - tm[near] >= GAP_S) & (M['seg'][mk[near]] == Q['seg'][qk[i]])]
            refs.append(mk[near])
            ptr.append(ptr[-1] + len(near))
    else:
        ptr = [0] * (len(qk) + 1)
    ref = np.concatenate(refs) if refs and ptr[-1] else np.zeros(0, np.int64)
    ptr = np.asarray(ptr, np.int64)
    pos = np.diff(ptr) > 0
    # per query: nearest reference distance, smallest turn to a reference, time gap to the nearest reference
    dmin, amin, gap = (np.full(len(qk), np.nan) for _ in range(3))
    for i in np.flatnonzero(pos):
        r = ref[ptr[i]:ptr[i + 1]]
        d = np.linalg.norm(M['T_GS'][r, :3, 3] - pq[i], axis=1)
        a = rot_deg(np.broadcast_to(Q['T_GS'][qk[i], :3, :3], (len(r), 3, 3)), M['T_GS'][r, :3, :3])
        dmin[i], amin[i] = d.min(), a.min()
        gap[i] = tq[i] - M['t_ns'][r[np.argmin(d)]] * 1e-9
    ctl_dist = None
    if u['kind'] == 'control' and not (is_local(u['query']) or is_local(u['map'])):
        ctl_dist = float(cKDTree(pm).query(pq)[0].min())
    out = C.UNITS
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{u['name']}.npz", q_kf=qk, t_ns=Q['t_ns'][qk], positive=pos, ref_ptr=ptr, ref=ref, ref_dist=dmin,
             ref_turn_deg=amin, ref_gap_s=gap)
    s = dict(u, queries=int(len(qk)), positives=int(pos.sum()), positive_share=round(float(pos.mean()), 4) if len(qk) else 0,
             same_direction=int((amin[pos] < SAME_DEG).sum()), other_direction=int((amin[pos] >= SAME_DEG).sum()),
             gap_s_median=float(np.nanmedian(gap)) if pos.any() else None,
             gap_s_range=[float(np.nanmin(gap)), float(np.nanmax(gap))] if pos.any() else None,
             map_keyframes=int(len(M['t_ns'])), query_run_s=round(float(np.ptp(Q['t_ns'])) * 1e-9, 1),
             truth_body_query=Q['truth_info']['truth_body'], truth_body_map=M['truth_info']['truth_body'],
             control_min_distance_m=ctl_dist,
             control_area_checked=None if u['kind'] != 'control' else ctl_dist is not None)
    (out / f"{u['name']}.json").write_text(json.dumps(s, indent=1))
    return s


def load(name: str) -> dict:
    z = np.load(C.UNITS / f'{name}.npz')
    return {k: z[k] for k in z.files} | dict(info=json.loads((C.UNITS / f'{name}.json').read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'list'])
    ap.add_argument('units', nargs='*')
    a = ap.parse_args()
    us = [unit(n) for n in a.units] if a.units else all_units()
    for u in us:
        ready = run_ready(u['query']) and run_ready(u['map'])
        if a.cmd == 'list':
            print(u['name'], u['kind'], u['split'], 'ready' if ready else 'missing')
            continue
        if not ready:
            continue
        s = build(u)
        print(json.dumps({k: s[k] for k in ('name', 'kind', 'split', 'queries', 'positives', 'same_direction',
                                            'other_direction', 'gap_s_median', 'control_min_distance_m')}))


if __name__ == '__main__':
    main()
