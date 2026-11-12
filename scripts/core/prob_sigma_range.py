"""sigma(range) of a LiDAR object position from repeated observations of the same map object (item L2, M2).

Map side only (ground truth allowed): the observations of every map object of the ``ours`` map
(``maps/outbound/ours-681279b46ff1``; per-keyframe objects of the extractor cache, keyframe poses of the
map split) are put into the map frame; the leave-one-out residual of an observation is its offset from the
mean of the other observations of the same object. It mimics a new observation against a map object
built from n - 1 observations. Model: isotropic sigma(range)^2 = a^2 + (b * range)^2, fitted per range
bin with robust statistics (median of |e|^2 against the chi-square median), then by least squares.

Output: ``data/work/demos/prob/sigma_range.json`` (a, b, table per bin) and
``data/work/demos/prob/boreas_map_sigma.npz`` (``sigma`` (M,): isotropic standard deviation of every map
object position, sqrt(sum_i sigma(r_i)^2) / n over its observations; ``n``, ``range_mean``).

Usage: env -u PYTHONPATH uv run python scripts/core/prob_sigma_range.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from ellipse_recog.boreas import splits
from ellipse_recog.boreas.sequence import frame_uid
from ellipse_recog.landmarks.base import Landmarks

REPO = Path(__file__).resolve().parents[2]
MAP = REPO / 'data/work/maps/outbound/ours-681279b46ff1'
CACHE = REPO / 'data/work/landmarks/objects-ec9a8b6d43'
OUT = REPO / 'data/work/demos/prob'


def observations():
    """Every map observation: map-frame position, sensor-frame position, keyframe, owner."""
    z = np.load(MAP / 'landmarks.npz')
    mdf = splits.load_map('outbound', REPO / 'configs/splits')
    K = z['keyframes']
    assert len(mdf) == len(K)
    xs, xl, kf = [], [], []
    for k, (s, t) in enumerate(zip(mdf.sequence, mdf.lidar_stamp)):
        uid = frame_uid(s, int(t))
        lm = Landmarks.load(CACHE / uid[:2] / f'{uid}.npz')
        x = lm.xyz.astype(np.float64)
        xl.append(x)
        xs.append(x @ K[k][:3, :3].T + K[k][:3, 3])
        kf.append(np.full(len(x), k))
    xs, xl, kf = np.concatenate(xs), np.concatenate(xl), np.concatenate(kf)
    assert len(xs) == len(z['obs_owner']) and (kf == z['obs_kf']).all(), 'observations do not match the map'
    return z, xs, xl, z['obs_owner']


def loo_residuals(xs, owner, M):
    keep = owner >= 0
    o = owner[keep]
    n = np.bincount(o, minlength=M)
    s = np.zeros((M, 3))
    np.add.at(s, o, xs[keep])
    mean_other = (s[o] - xs[keep]) / np.maximum(n[o] - 1, 1)[:, None]
    e = np.full_like(xs, np.nan)
    e[keep] = xs[keep] - mean_other
    nn = np.zeros(len(xs), int)
    nn[keep] = n[o]
    return e, nn


def main():
    z, xs, xl, owner = observations()
    M = len(z['xyz'])
    mean = np.zeros((M, 3))
    n = np.bincount(owner[owner >= 0], minlength=M)
    np.add.at(mean, owner[owner >= 0], xs[owner >= 0])
    mean /= np.maximum(n, 1)[:, None]
    print('map objects', M, 'observations', len(xs), 'merged into kept objects', int((owner >= 0).sum()))
    print('max |mean - map xyz|', np.abs(mean - z['xyz']).max())
    e, nn = loo_residuals(xs, owner, M)
    rng_ = np.linalg.norm(xl, axis=1)
    ok = (owner >= 0) & (nn >= 3)
    # ray frame of the observation in the map frame: radial (horizontal), tangential (horizontal), vertical
    K = z['keyframes'][z['obs_kf']]
    ray = xs - K[:, :3, 3]
    rad = ray.copy(); rad[:, 2] = 0
    rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    tan = np.stack([-rad[:, 1], rad[:, 0], np.zeros(len(rad))], 1)
    er, et, ez = (e * rad).sum(1), (e * tan).sum(1), e[:, 2]
    e2 = (e ** 2).sum(1)
    med3 = chi2.ppf(0.5, 3)
    bins = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100])
    rows = []
    print('| range m | obs | sigma iso (median) | sigma iso (rms, |e|<1.5) | radial | tangential | vertical (1.4826 MAD) |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = ok & (rng_ >= lo) & (rng_ < hi)
        if sel.sum() < 50:
            continue
        # correction for the n - 1 other observations in the mean: var(e) ~ sigma^2 (1 + 1/(n-1))
        corr = np.median(1 + 1 / (nn[sel] - 1))
        s_med = np.sqrt(np.median(e2[sel]) / med3 / corr)
        inl = sel & (e2 < 1.5 ** 2)
        s_rms = np.sqrt(e2[inl].mean() / 3 / corr)
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(corr)
        rows.append(dict(lo=float(lo), hi=float(hi), mid=float(np.median(rng_[sel])), n=int(sel.sum()), sigma=float(s_med),
                         sigma_rms=float(s_rms), radial=float(mad(er[sel])), tangential=float(mad(et[sel])),
                         vertical=float(mad(ez[sel]))))
        r = rows[-1]
        print(f"| {lo}-{hi} | {r['n']} | {r['sigma']:.3f} | {r['sigma_rms']:.3f} | {r['radial']:.3f} | {r['tangential']:.3f} | {r['vertical']:.3f} |")
    # least squares of sigma^2 = a^2 + b^2 r^2 on the bins, weighted by the observation count
    mid = np.array([r['mid'] for r in rows]); s2 = np.array([r['sigma'] for r in rows]) ** 2
    w = np.sqrt([r['n'] for r in rows])
    A = np.c_[np.ones_like(mid), mid ** 2] * w[:, None]
    coef, *_ = np.linalg.lstsq(A, s2 * w, rcond=None)
    a, b = np.sqrt(max(coef[0], 1e-6)), np.sqrt(max(coef[1], 0))
    print(f'fit: sigma(r) = sqrt({a:.3f}^2 + ({b:.5f} r)^2); at 10 m {np.hypot(a, b * 10):.3f}, 40 m {np.hypot(a, b * 40):.3f}, '
          f'80 m {np.hypot(a, b * 80):.3f}')
    # map objects: sigma of the mean of their observations
    sig_obs = np.sqrt(a * a + (b * rng_) ** 2)
    acc = np.zeros(M)
    np.add.at(acc, owner[owner >= 0], sig_obs[owner >= 0] ** 2)
    sigma_map = np.sqrt(acc) / np.maximum(n, 1)
    rm = np.zeros(M)
    np.add.at(rm, owner[owner >= 0], rng_[owner >= 0])
    rm /= np.maximum(n, 1)
    print(f'map object sigma: median {np.median(sigma_map):.3f}, 90% {np.quantile(sigma_map, .9):.3f}; observations per object '
          f'median {np.median(n):.0f}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'sigma_range.json').write_text(json.dumps(dict(a=float(a), b=float(b), map=str(MAP), cache=str(CACHE), bins=rows),
                                                     indent=1))
    np.savez(OUT / 'boreas_map_sigma.npz', sigma=sigma_map, n=n, range_mean=rm, a=a, b=b)
    print('wrote', OUT / 'sigma_range.json', OUT / 'boreas_map_sigma.npz')


if __name__ == '__main__':
    main()
