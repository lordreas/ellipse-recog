"""Loader of the OKVIS2-X export (agent ``okvis``) in the dict format of ``scripts/vio/euroc.py``.

Usage (from scripts/vio):  sys.path.insert(0, str(REPO / 'scripts' / 'okvis')); from okvis_export import load_okvis

Keys: see the docstring of ``scripts/vio/euroc.py``. ``lm_cov`` is the covariance in ``covariance.npz``
(conditional on the final poses, version 1); NaN rows are replaced by a large isotropic covariance (1e6 m^2)
and flagged in ``lm_cov_valid``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc' / 'okvis'


def _T(df: pd.DataFrame) -> np.ndarray:
    T = np.tile(np.eye(4), (len(df), 1, 1))
    T[:, :3, 3] = df[['px', 'py', 'pz']].to_numpy()
    T[:, :3, :3] = Rotation.from_quat(df[['qx', 'qy', 'qz', 'qw']].to_numpy()).as_matrix()
    return T


def load_okvis(seq: str, root: Path = WORK) -> dict:
    d = root / seq
    kf = pd.read_csv(d / 'keyframes.csv')
    lm = pd.read_csv(d / 'landmarks.csv')
    ob = pd.read_csv(d / 'observations.csv')
    tr = pd.read_csv(d / 'trajectory_final.csv')
    out = dict(state_id=kf.state_id.to_numpy(np.int64), state_t=kf.t_ns.to_numpy(np.int64), state_T=_T(kf),
               state_is_kf=kf.is_keyframe_final.to_numpy(),
               traj_t=tr.t_ns.to_numpy(np.int64), traj_T=_T(tr),
               lm_id=lm.lm_id.to_numpy(np.int64), lm_x=lm[['x', 'y', 'z']].to_numpy(), lm_q=lm.quality.to_numpy())
    srow = np.searchsorted(out['state_id'], ob.state_id.to_numpy())
    lrow = np.searchsorted(out['lm_id'], ob.lm_id.to_numpy())
    out.update(obs_lm=lrow, obs_state=srow, obs_t=ob.t_ns.to_numpy(np.int64), obs_cam=ob.cam.to_numpy(),
               obs_uv=ob[['u', 'v']].to_numpy())
    c = np.load(d / 'covariance.npz')
    assert np.array_equal(c['ids'], out['lm_id'])
    cov = c['cov'].copy()
    bad = ~c['valid']
    cov[bad] = np.eye(3) * 1e6
    out.update(lm_cov=cov, lm_cov_valid=c['valid'])
    if (d / 'snapshots.npz').exists():
        s = np.load(d / 'snapshots.npz')
        pos = np.searchsorted(out['lm_id'], s['lm_id'])
        pos = np.clip(pos, 0, len(out['lm_id']) - 1)
        in_final = out['lm_id'][pos] == s['lm_id']
        Ts = np.tile(np.eye(4), (len(s['t_ns']), 1, 1))
        Ts[:, :3, 3] = s['T_WS'][:, :3]
        Ts[:, :3, :3] = Rotation.from_quat(s['T_WS'][:, 3:7]).as_matrix()
        out.update(snap_t=s['t_ns'], snap_ptr=s['ptr'], snap_lm=np.where(in_final, pos, -1), snap_x=s['x'],
                   snap_T=Ts, snap_lm_id=s['lm_id'], snap_last_obs_t=s['last_obs_t_ns'],
                   snap_in_estimator=s['in_estimator'], snap_quality=s['quality'])
        if 'n_keyframes' in s.files:
            out.update(snap_n_frames=s['n_frames'], snap_n_keyframes=s['n_keyframes'])
    return out
