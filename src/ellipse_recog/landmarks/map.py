"""Landmark map: per-keyframe landmarks in the map frame, merged by 3D non-maximum suppression.

Observations are visited by decreasing saliency; each unassigned one opens a
landmark and absorbs all unassigned observations within ``merge_radius``.
Position and features are averaged over the members (features nan-aware and
re-normalised); a landmark is kept if it was seen in at least ``min_obs``
keyframes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import MapFrame
from .base import Landmarks, normalise


@dataclass
class LandmarkMap:
    xyz: np.ndarray                    # (N, 3) float64, map frame
    saliency: np.ndarray
    size: np.ndarray
    n_obs: np.ndarray
    features: dict[str, np.ndarray] = field(default_factory=dict)   # (N, D) float32, NaN row = missing
    keyframes: np.ndarray | None = None  # (K, 4, 4) poses of the keyframes used
    kind: str = ''
    obs_kf: np.ndarray | None = None     # (O,) keyframe index of every observation
    obs_owner: np.ndarray | None = None  # (O,) landmark it was merged into, -1 if dropped

    def __len__(self):
        return len(self.xyz)

    def save(self, path: Path) -> None:
        extra = {} if self.obs_kf is None else {'obs_kf': self.obs_kf, 'obs_owner': self.obs_owner}
        np.savez(path, xyz=self.xyz, saliency=self.saliency, size=self.size, n_obs=self.n_obs, **extra,
                 keyframes=self.keyframes if self.keyframes is not None else np.zeros((0, 4, 4)),
                 kind=np.array(self.kind), **{f'f_{k}': v.astype(np.float16) for k, v in self.features.items()})

    @classmethod
    def load(cls, path: Path) -> 'LandmarkMap':
        z = np.load(path)
        feats = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith('f_')}
        return cls(z['xyz'], z['saliency'], z['size'], z['n_obs'], feats, z['keyframes'], str(z['kind']),
                   z['obs_kf'] if 'obs_kf' in z.files else None, z['obs_owner'] if 'obs_owner' in z.files else None)


def merge(obs_xyz, obs_sal, obs_size, obs_feat: dict, obs_kf, merge_radius: float, min_obs: int):
    order = np.argsort(-obs_sal, kind='stable')
    tree = cKDTree(obs_xyz)
    owner = np.full(len(obs_xyz), -1)
    centers = []
    for i in order:
        if owner[i] >= 0:
            continue
        nb = np.asarray(tree.query_ball_point(obs_xyz[i], merge_radius), int)
        nb = nb[owner[nb] < 0]
        owner[nb] = len(centers)
        centers.append(i)
    n = len(centers)
    cnt = np.bincount(owner, minlength=n)
    xyz = np.zeros((n, 3))
    np.add.at(xyz, owner, obs_xyz)
    xyz /= cnt[:, None]
    sal = np.zeros(n)
    np.maximum.at(sal, owner, obs_sal)
    size = np.zeros(n)
    np.add.at(size, owner, obs_size)
    size /= cnt
    nkf = np.array([len(s) for s in _groups(owner, obs_kf, n)])
    feats = {}
    for name, f in obs_feat.items():
        ok = np.isfinite(f).all(1)
        acc = np.zeros((n, f.shape[1]))
        np.add.at(acc, owner[ok], f[ok])
        c = np.bincount(owner[ok], minlength=n)
        mean = np.where(c[:, None] > 0, acc / np.maximum(c, 1)[:, None], np.nan)
        feats[name] = normalise(mean)
    keep = nkf >= min_obs
    new_id = np.full(n, -1)
    new_id[keep] = np.arange(int(keep.sum()))
    return xyz[keep], sal[keep], size[keep], nkf[keep], {k: v[keep] for k, v in feats.items()}, new_id[owner]


def _groups(owner, kf, n):
    pairs = np.unique(np.c_[owner, kf], axis=0)
    out = [set() for _ in range(n)]
    for o, k in pairs:
        out[o].add(k)
    return out


def build_landmark_map(frames: Iterable[MapFrame], extract: Callable[..., Landmarks], *, merge_radius: float = 0.6,
                       min_obs: int = 2, log=print) -> LandmarkMap:
    xs, sal, size, kfs, feats, poses = [], [], [], [], {}, []
    kind = ''
    for k, mf in enumerate(frames):
        lm = extract(mf.frame)
        kind = lm.kind or kind
        T = mf.T_map_lidar
        poses.append(T)
        if not len(lm):
            continue
        xs.append(lm.xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3])
        sal.append(lm.saliency)
        size.append(lm.size)
        kfs.append(np.full(len(lm), k))
        for name, f in lm.features.items():
            feats.setdefault(name, []).append(f)
        if k % 200 == 0:
            log(f'  landmark map: {k} keyframes, {sum(map(len, xs))} observations')
    if not xs:
        raise RuntimeError('no landmarks in any map keyframe')
    obs_feat = {k: np.concatenate(v) for k, v in feats.items() if len(v) == len(xs)}
    obs_kf = np.concatenate(kfs)
    xyz, s, z, n, f, owner = merge(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), obs_feat,
                                   obs_kf, merge_radius, min_obs)
    return LandmarkMap(xyz, s, z, n, f, np.stack(poses), kind, obs_kf.astype(np.int32), owner.astype(np.int32))


def shared_landmark_map(workdir: Path, frames, extract, *, merge_radius: float, min_obs: int,
                        keyframe_stride: int, need_obs: bool = False, log=print) -> LandmarkMap:
    """Landmark map shared by every group-1 method with the same extractor and merge settings.

    Stored next to the method maps (``maps/<split>/_landmark_maps``); the frames
    iterator is only consumed when the map has to be built.
    """
    import hashlib
    import json
    key = json.dumps({'extractor': extract.extractor.config(), 'merge_radius': merge_radius, 'min_obs': min_obs,
                      'keyframe_stride': keyframe_stride}, sort_keys=True, default=str)
    d = workdir.parent / '_landmark_maps'
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{extract.extractor.kind}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz'
    if path.exists():
        lm = LandmarkMap.load(path)
        if lm.obs_kf is not None or not need_obs:
            return lm
    lm = build_landmark_map(frames, extract, merge_radius=merge_radius, min_obs=min_obs, log=log)
    import os
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    lm.save(tmp)
    tmp.replace(path)
    (d / (path.stem + '.json')).write_text(key)
    return LandmarkMap.load(path)
