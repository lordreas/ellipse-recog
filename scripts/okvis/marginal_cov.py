"""Marginal landmark covariance (version 2) from the full-graph Jacobian written by ``okvis_app_export``.

The app writes, after the final bundle adjustment, the Jacobian J of all residuals of the OKVIS full graph
(reprojection errors, IMU errors, the prior of the first state that fixes position and yaw) with respect to
all free parameter blocks, in their tangent spaces: poses (6), speed and biases (9), landmarks (3, additive on
the homogeneous x y z with w fixed). H = J^T J is the Gauss-Newton information of the estimator at its final
estimate. The marginal covariance of a landmark is the 3 x 3 block of H^-1, computed by the Schur complement:

    S = H_xx - H_xl H_ll^-1 H_lx,   Sigma_xx = S^-1,
    Sigma_l = H_ll^-1 + H_ll^-1 H_lx Sigma_xx H_xl H_ll^-1,

with x = all state blocks and H_ll block diagonal. Euclidean position p = xyz / w, so Sigma_p = Sigma_l / w^2.
Landmarks with a singular H_ll block (no depth information) are dropped together with all their residual
rows (they carry no information on the states then) and get NaN.

Two Jacobians: ``full_graph_jacobian.bin`` with the robust-loss (Cauchy) weights at the final residuals, as
Ceres uses them in the optimisation, and ``full_graph_jacobian_noloss.bin`` without.

Usage: env -u PYTHONPATH uv run python scripts/okvis/marginal_cov.py V1_01_easy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc' / 'okvis'


def read_crs(path: Path) -> sp.csr_matrix:
    with open(path, 'rb') as f:
        m, n, nnz = np.fromfile(f, dtype=np.int64, count=3)
        rows = np.fromfile(f, dtype=np.int32, count=m + 1)
        cols = np.fromfile(f, dtype=np.int32, count=nnz)
        vals = np.fromfile(f, dtype=np.float64, count=nnz)
    return sp.csr_matrix((vals, cols, rows), shape=(m, n))


def marginal(J: sp.csr_matrix, blocks: pd.DataFrame, yaw_info_add: float = 0.0, chunk: int = 1500) -> dict:
    lmb = blocks[blocks.type == 2]
    nx = int(lmb.col.min())
    assert (blocks[blocks.type != 2].col < nx).all()
    L = len(lmb)
    assert int(lmb.col.max()) + 3 == J.shape[1] and (np.diff(lmb.col.to_numpy()) == 3).all()
    # landmarks with a singular 3x3 information block: drop them with all their residual rows (keeping
    # the rows while leaving the landmark out of the Schur complement would treat it as a fixed point)
    Jl = J[:, nx:].tocsc()
    Hl = (Jl.T @ Jl).tocsc()
    idx = np.arange(L) * 3
    Hb = np.empty((L, 3, 3))
    for a in range(3):
        for b in range(3):
            Hb[:, a, b] = np.asarray(Hl[idx + a, idx + b]).ravel()
    eig = np.linalg.eigvalsh(Hb)
    ok = (eig[:, 0] > 1e-9 * np.maximum(eig[:, 2], 1e-300)) & (eig[:, 0] > 0)
    bad_cols = np.zeros(J.shape[1], bool)
    bad_cols[nx:] = np.repeat(~ok, 3)
    Jc = J.tocsr()
    row_bad = np.asarray((Jc[:, np.flatnonzero(bad_cols)] != 0).sum(axis=1)).ravel() > 0
    J = Jc[~row_bad]
    H = (J.T @ J).tocsc()
    Hxx = H[:nx, :nx].toarray()
    if yaw_info_add > 0:               # tighten the gauge: yaw (global z rotation) of the first pose
        first = blocks[blocks.type == 0].sort_values('id').iloc[0]
        Hxx[int(first.col) + 5, int(first.col) + 5] += yaw_info_add
    Hxl = H[:nx, nx:].tocsr()
    Hb_inv = np.full((L, 3, 3), np.nan)
    Hb_inv[ok] = np.linalg.inv(Hb[ok])
    Dinv_blocks = np.where(ok[:, None, None], Hb_inv, 0.0)
    Dinv = sp.block_diag(list(Dinv_blocks), format='csr')
    B = (Dinv @ Hxl.T).tocsr()            # (3L, nx) = Hll^-1 Hlx, zero rows for invalid landmarks
    S = Hxx - (Hxl @ B).toarray()
    S = 0.5 * (S + S.T)
    c = np.linalg.cholesky(S)            # raises if the states are not fully constrained
    Sxx = np.linalg.inv(S)
    cov = Hb_inv.copy()
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        Bc = B[3 * s:3 * e].toarray()    # (3c, nx)
        BS = Bc @ Sxx
        Bc3 = Bc.reshape(e - s, 3, nx)
        BS3 = BS.reshape(e - s, 3, nx)
        cov[s:e] += np.einsum('lan,lbn->lab', BS3, Bc3)
    w = lmb.w.to_numpy()
    cov = cov / (w ** 2)[:, None, None]
    cond = Hb_inv / (w ** 2)[:, None, None]
    # pose position marginal (first 3 tangent dims of each pose block)
    pb = blocks[blocks.type == 0]
    pos_sd = np.array([np.sqrt(np.diag(Sxx)[c0:c0 + 3]) for c0 in pb.col])
    return dict(cov=cov, cond=cond, valid=ok, pose_pos_sd=pos_sd, pose_ids=pb.id.to_numpy(np.int64),
                n_rows_dropped=int(row_bad.sum()),
                first_pose_rot_sd_deg=np.degrees(np.sqrt(np.diag(Sxx)[int(pb.sort_values('id').col.iloc[0]) + 3:][:3])),
                logdet_check=float(2 * np.sum(np.log(np.diag(c)))))


def run(seq: str) -> dict:
    raw = WORK / seq / 'raw'
    blocks = pd.read_csv(raw / 'full_graph_jacobian_blocks.csv')
    lm_ids = blocks[blocks.type == 2].id.to_numpy(np.int64)
    res = {}
    out = {}
    Jl = read_crs(raw / 'full_graph_jacobian.bin')
    Jn = read_crs(raw / 'full_graph_jacobian_noloss.bin')
    for tag, J, yaw in [('', Jl, 0.0), ('_gauge', Jl, 1e8), ('_noloss_gauge', Jn, 1e8)]:
        r = marginal(J, blocks, yaw)
        out['cov' + tag] = r['cov']
        out['cond' + tag] = r['cond']
        out['valid' + tag] = r['valid']
        out['pose_pos_sd' + tag] = r['pose_pos_sd']
        sd = np.sqrt(np.linalg.eigvalsh(r['cov'][r['valid']])[:, 2])
        sdc = np.sqrt(np.linalg.eigvalsh(r['cond'][r['valid']])[:, 2])
        res['marginal' + tag] = dict(n_valid=int(r['valid'].sum()), max_sd_m_median=float(np.median(sd)),
                                     cond_max_sd_m_median=float(np.median(sdc)),
                                     pose_pos_sd_m_median=float(np.median(r['pose_pos_sd'])),
                                     pose_pos_sd_m_max=float(r['pose_pos_sd'].max()),
                                     first_pose_rot_sd_deg=r['first_pose_rot_sd_deg'].round(4).tolist(),
                                     n_rows_dropped=r['n_rows_dropped'])
    out['pose_ids'] = r['pose_ids']
    # cross-check with version 1 (conditional, from the g2o information matrices and our projection model)
    v1 = np.load(WORK / seq / 'covariance.npz')
    pos = np.searchsorted(v1['ids'], lm_ids)
    pos = np.clip(pos, 0, len(v1['ids']) - 1)
    both = (v1['ids'][pos] == lm_ids) & v1['valid'][pos] & out['valid_noloss_gauge']
    a = v1['cov'][pos[both]]
    b = out['cond_noloss_gauge'][both]
    rel = np.linalg.norm(a - b, axis=(1, 2)) / np.linalg.norm(a, axis=(1, 2))
    res['check_v1_vs_jacobian_noloss_conditional'] = dict(n=int(both.sum()), rel_diff_median=float(np.median(rel)),
                                                         rel_diff_p99=float(np.percentile(rel, 99)))
    np.savez_compressed(
        WORK / seq / 'covariance_marginal.npz', ids=lm_ids, cov=out['cov'], valid=out['valid'],
        cov_gauge=out['cov_gauge'], cov_noloss_gauge=out['cov_noloss_gauge'], cond=out['cond'],
        pose_ids=out['pose_ids'], pose_pos_sd=out['pose_pos_sd'], pose_pos_sd_gauge=out['pose_pos_sd_gauge'],
        kind=np.array('marginal_full_graph_v2'),
        note=np.array('cov: marginal covariance in W [m^2] of the landmark position, block of (J^T J)^-1 of the OKVIS '
                      'full graph after the final BA (reprojection + IMU errors + the first-state prior: position '
                      'information 1e8, yaw information 1e2, i.e. yaw sd 0.1 rad), Jacobian with Ceres robust-loss '
                      'weights. cov_gauge: same with the yaw information of the first state raised to 1e8 (gauge '
                      'fixed; no global yaw uncertainty). cov_noloss_gauge: cov_gauge without robust weights. cond: '
                      'conditional on all states (H_ll^-1), robust weights. Landmarks with singular H_ll: NaN (dropped with their '
                      'residuals). '
                      'The marginal grows with the distance from the first state (gauge = first state).'))
    (WORK / seq / 'covariance_marginal_info.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    a = ap.parse_args()
    for s in a.seqs:
        print(s, json.dumps(run(s), indent=1))
