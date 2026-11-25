"""Shared loader of the agent "lseq" (docs/lidar_seq.md): the stored held-out runs of the LiDAR reference.

Per query, from `data/work/runs/<run>/results/<method>.jsonl` and `debug/<method>/<uid>.npz` (no engine run):
the present answer and its class, and the group list of the vote (up to 8 groups, decision order: the accepted one
first, else highest count, ties by votes). A group is a pose hypothesis: position (`group_t_cm`, cm, int64) and yaw
(`group_yaw`); its tilt is not stored.

The truth (`gt` of the result file) is read here for the evaluation and the ORACLE parts only; it is kept in its own
arrays (`gt_*`) and never enters a decision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

RUNS = {'gs': 'lv-ho-gs-test', 'fw': 'lv-ho-fw'}
SPLIT_NAME = {'gs': 'Glen Shields test', 'fw': 'Freeway'}
REF, OBJ = 'ours_gpu_tri_comb', 'ours_gpu_tri_comb_lv2o3'
METHODS = {'ref': REF, 'obj': OBJ}
NG = 8
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
BANDS = [0, 5, 15, 30, 50, 1e9]
BAND_LABELS = ['0-5', '5-15', '15-30', '30-50', '> 50']
ABSENT_SETS = {'E', 'FE', 'FN'}            # not in the map: every answer is false


def wrap(a):
    return (np.asarray(a, np.float64) + np.pi) % (2 * np.pi) - np.pi


def yaw_of(T) -> np.ndarray:
    T = np.asarray(T, np.float64)
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


def classify(te, ye_deg) -> np.ndarray:
    """found (within 2 m and 5 deg), near (other, within 15 m), wrong (beyond 15 m), none (NaN)."""
    te = np.asarray(te, np.float64)
    ye = np.asarray(ye_deg, np.float64)
    out = np.full(te.shape, 'none', object)
    ok = np.isfinite(te)
    out[ok & (te <= WRONG_M)] = 'near'
    out[ok & (te <= FOUND_M) & (ye <= FOUND_DEG)] = 'found'
    out[ok & (te > WRONG_M)] = 'wrong'
    return out


def present_class(r: dict) -> str:
    """Class of the stored answer (as scripts/limits/lv_ho_table.py: te and the full rotation error re)."""
    if r['status'] not in ('ok', 'none', 'late'):
        return 'error'
    if r.get('est') is None or r['status'] not in ('ok', 'late'):
        return 'none'
    te, re_ = float(r['te']), float(r['re'])
    return 'found' if te <= FOUND_M and re_ <= FOUND_DEG else ('near' if te <= WRONG_M else 'wrong')


def _read_method(rd: Path, meth: str, landmarks: bool):
    rows, gt, est = [], [], []
    groups = []
    lms = []
    for line in (rd / 'results' / f'{meth}.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append(dict(uid=r['uid'], set=r['set'], sequence=r['sequence'], lidar_stamp=int(r['lidar_stamp']),
                         status=r['status'], cls=present_class(r), te=r.get('te'), re=r.get('re')))
        gt.append(np.asarray(r['gt'], np.float64).reshape(4, 4))
        est.append(np.asarray(r['est'], np.float64).reshape(4, 4) if r.get('est') is not None
                   else np.full((4, 4), np.nan))
        z = rd / 'debug' / meth / f"{r['uid']}.npz"
        g = dict(t=np.full((NG, 3), np.nan), yaw=np.full(NG, np.nan), count=np.zeros(NG, np.int64),
                 votes=np.zeros(NG), count_far=-1, log10_nfa=np.nan, accepted=False, n=0)
        lm = None
        if z.exists():
            f = np.load(z)
            g['n'] = int(f['n']) if 'n' in f.files else 0
            g['accepted'] = bool(f['accepted']) if 'accepted' in f.files else False
            if 'group_count' in f.files and len(f['group_count']):
                k = min(NG, len(f['group_count']))
                g['t'][:k] = np.asarray(f['group_t_cm'][:k], np.float64) / 100.0
                g['yaw'][:k] = np.asarray(f['group_yaw'][:k], np.float64)
                g['count'][:k] = f['group_count'][:k]
                g['votes'][:k] = np.asarray(f['group_votes'][:k], np.float64)
                g['count_far'] = int(f['count_far']) if 'count_far' in f.files else -1
                g['log10_nfa'] = float(f['log10_nfa']) if 'log10_nfa' in f.files else np.nan
            if landmarks and 'q_landmarks' in f.files:
                lm = np.asarray(f['q_landmarks'], np.float32)
        groups.append(g)
        lms.append(lm)
    return pd.DataFrame(rows), np.stack(gt), np.stack(est), groups, lms


def load(split: str, landmarks: bool = False) -> dict:
    """Per-query arrays of one split, in the order of the reference result file. Keys: `q` (DataFrame: uid, set,
    sequence, lidar_stamp, near_map_m, band, cls_ref, cls_obj, te_ref, re_ref, te_obj, re_obj, acc_ref, acc_obj),
    group arrays `g_t` (n, 8, 3), `g_yaw` (n, 8), `g_count` (n, 8), `count_far`, `log10_nfa`; truth `gt_T`
    (n, 4, 4), `gt_s` (arc length of the truth trajectory, from queries.csv); `lm` (list of (k, 3) scan-frame
    landmarks) when asked."""
    rd = work_root() / 'runs' / RUNS[split]
    qa, gta, esta, ga, lma = _read_method(rd, REF, landmarks)
    qb, gtb, estb, gb, _ = _read_method(rd, OBJ, False)
    pos = {u: i for i, u in enumerate(qb['uid'])}
    ib = np.array([pos[u] for u in qa['uid']])
    qb, gtb, estb = qb.iloc[ib].reset_index(drop=True), gtb[ib], estb[ib]
    gb = [gb[i] for i in ib]
    if not np.array_equal(gta, gtb):
        raise ValueError('the two methods hold other truths')
    qcsv = pd.read_csv(rd / 'queries.csv')[['sequence', 'lidar_stamp', 'near_map_m', 's', 'uid']]
    q = qa.rename(columns={'status': 'status_ref', 'cls': 'cls_ref', 'te': 'te_ref', 're': 're_ref'})
    q['status_obj'], q['cls_obj'] = qb['status'].values, qb['cls'].values
    q['te_obj'], q['re_obj'] = qb['te'].values, qb['re'].values
    q = q.merge(qcsv, on=['uid', 'sequence', 'lidar_stamp'], how='left', validate='one_to_one')
    if q['near_map_m'].isna().any():
        raise ValueError('queries without near_map_m')
    q['band'] = pd.cut(q['near_map_m'], BANDS, labels=BAND_LABELS, right=True, include_lowest=True).astype(str)
    q['acc_ref'] = [g['accepted'] for g in ga]
    q['acc_obj'] = [g['accepted'] for g in gb]
    out = dict(q=q, gt_T=gta, gt_s=q['s'].to_numpy(np.float64), est_ref=esta, est_obj=estb,
               g_t=np.stack([g['t'] for g in ga]), g_yaw=np.stack([g['yaw'] for g in ga]),
               g_count=np.stack([g['count'] for g in ga]), count_far=np.array([g['count_far'] for g in ga]),
               log10_nfa=np.array([g['log10_nfa'] for g in ga]), n_lm=np.array([g['n'] for g in ga]),
               g_t_obj=np.stack([g['t'] for g in gb]), g_yaw_obj=np.stack([g['yaw'] for g in gb]))
    if landmarks:
        out['lm'] = lma
    return out


def group_errors(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """ORACLE (evaluation only): position error (3D, m) and yaw error (deg) of every stored group, (n, 8)."""
    gt_t = d['gt_T'][:, :3, 3]
    te = np.linalg.norm(d['g_t'] - gt_t[:, None, :], axis=2)
    ye = np.degrees(np.abs(wrap(d['g_yaw'] - yaw_of(d['gt_T'])[:, None])))
    return te, ye


def tables_dir() -> Path:
    p = work_root() / 'demos' / 'limits' / 'tables'
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_dir() -> Path:
    p = work_root() / 'demos' / 'limits' / 'ls'
    p.mkdir(parents=True, exist_ok=True)
    return p
