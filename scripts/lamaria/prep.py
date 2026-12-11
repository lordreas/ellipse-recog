"""Compact landmark files of one OKVIS2-X run (input of the front-end of ours and of the oracle; no ground truth).

  prep.py <sequence> [--mode vio]

Reads the causal snapshots of the export app (common.snapshots; at every keyframe the landmarks whose latest
observation lies in the last 10 s, with the position as estimated at that time) and writes
data/work/demos/lamaria/prep/<sequence>/<mode>/:

- keyframes.npz: every keyframe of the run (t_ns, T_WS, state id), the selected keyframes ``sel`` (at most one per
  second: a keyframe is selected when it is at least 1 s after the previous selected one) and the segment of every
  keyframe (OKVIS restarts its world frame when the state ids start again; rows before a restart in the first 10 s
  are dropped, a later restart starts a new segment).
- landmarks.npz: every landmark once, sorted by id: its last causal record (position in W, time of its latest
  observation, keyframes and frames that observed it, quality, index of the last keyframe whose snapshot holds it).
- snaps.npz: the rows of the snapshots of the selected keyframes with at least ``min_kf`` (2) observing keyframes:
  landmark index (into landmarks.npz), position in W at the snapshot time, latest observation time, observing
  keyframes and frames at the snapshot time; ``ptr`` gives the rows of selected keyframe k.

Nothing here reads the pseudo ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEL_S = 1.0            # at most one selected keyframe per second
MIN_KF = 2             # rows kept in snaps.npz: observed by at least this many keyframes at the snapshot time


def out_dir(seq: str, mode: str | None = None) -> Path:
    mode = mode or C.state_of(seq)
    return C.LAM / 'prep' / seq / mode


def select(t_ns: np.ndarray, step_s: float = SEL_S) -> np.ndarray:
    out, last = [], -np.inf
    for k, t in enumerate(t_ns * 1e-9):
        if t - last >= step_s - 1e-6:
            out.append(k)
            last = t
    return np.asarray(out, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--mode', default=C.STATE)
    a = ap.parse_args()
    t0 = time.perf_counter()
    si, data, ptr = C.snapshots(a.seq, a.mode)
    od = out_dir(a.seq, a.mode)
    od.mkdir(parents=True, exist_ok=True)
    sid = si['kf_state_id'].to_numpy(np.int64)
    t_kf = si['t_ns'].to_numpy(np.int64)
    # restarts of the world frame (state ids start again)
    seg = np.r_[0, np.cumsum(np.diff(sid) <= 0)]
    first = 0
    if seg.max() > 0:
        r = np.flatnonzero(np.diff(seg))[0] + 1
        if (t_kf[r] - t_kf[0]) * 1e-9 < 10.0:              # restart at the start: drop the rows before it
            first = r
    keep = np.arange(first, len(si))
    seg = seg - seg[first]
    T_WS = C.T_of(si[['px', 'py', 'pz']].to_numpy(float), si[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    # last causal record of every landmark (rows of the kept keyframes only)
    lo = int(ptr[first])
    ids = np.asarray(data['id'][lo:])
    rev = ids[::-1]
    uid, ridx = np.unique(rev, return_index=True)
    last_row = lo + (len(ids) - 1 - ridx)                    # last occurrence in time order
    kf_of_row = np.searchsorted(ptr, last_row, side='right') - 1
    rec = np.asarray(data[last_row])
    np.savez(od / 'landmarks.npz', id=uid, x=rec['x'].astype(np.float64), last_obs_t=rec['last_obs_t'].astype(np.int64),
             n_kf=rec['n_keyframes'].astype(np.int32), n_fr=rec['n_frames'].astype(np.int32),
             quality=rec['quality'].astype(np.float32), last_kf=kf_of_row.astype(np.int32))
    del ids, rev, ridx, last_row, rec
    # selected keyframes and their rows
    sel = keep[select(t_kf[keep])]
    rows_lm, rows_x, rows_t, rows_kf, rows_fr, sptr = [], [], [], [], [], [0]
    for k in sel:
        r = np.asarray(data[ptr[k]:ptr[k + 1]])
        r = r[r['n_keyframes'] >= MIN_KF]
        rows_lm.append(np.searchsorted(uid, r['id']).astype(np.int32))
        rows_x.append(r['x'].astype(np.float64))
        rows_t.append(r['last_obs_t'].astype(np.int64))
        rows_kf.append(r['n_keyframes'].astype(np.int32))
        rows_fr.append(r['n_frames'].astype(np.int32))
        sptr.append(sptr[-1] + len(r))
    np.savez(od / 'snaps.npz', lm=np.concatenate(rows_lm), x=np.concatenate(rows_x), last_obs_t=np.concatenate(rows_t),
             n_kf=np.concatenate(rows_kf), n_fr=np.concatenate(rows_fr), ptr=np.asarray(sptr, np.int64),
             kf=sel.astype(np.int64), min_kf=MIN_KF)
    np.savez(od / 'keyframes.npz', t_ns=t_kf, T_WS=T_WS, state_id=sid, seg=seg, first=first, sel=sel)
    info = dict(sequence=a.seq, mode=a.mode, keyframes=int(len(si)), dropped_before_restart=int(first),
                segments=int(seg[first:].max() + 1), selected=int(len(sel)), landmarks=int(len(uid)),
                landmarks_kf3=int((np.load(od / 'landmarks.npz')['n_kf'] >= 3).sum()), snapshot_rows_kept=int(sptr[-1]),
                seconds=round(time.perf_counter() - t0, 1))
    (od / 'info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
