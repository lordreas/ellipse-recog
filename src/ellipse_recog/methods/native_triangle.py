"""``btc`` and ``std``: the released native cores (plan section 8.6), served by a subprocess.

``scripts/native/runner.cpp serve`` builds the keyframe database once and then
answers one query cloud per stdin line. Configurations start from the upstream
outdoor files (BTC ``config_outdoor.yaml``, STD ``config_kitti.yaml``) with
two changes for prior-free place recognition: ``skip_near_num`` is disabled
(every keyframe is a candidate) and ``icp_threshold`` is 0, so the best
candidate and its plane-verification score are always returned and the
evaluator decides acceptance. ``plane_icp`` (default off) applies the upstream
plane-to-plane refinement after matching; ``btc+icp`` / ``std+icp`` runs set it.
Map keyframes and queries are single scans, voxel-downsampled at the
upstream ``ds_size`` (0.25 m) after removing the ego vehicle (2.5 m).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..boreas.paths import REPO, work_root
from ..landmarks.lidar_corners import voxel_downsample

NATIVE = REPO / 'external'
UPSTREAM = {
    'btc': dict(useful_corner_num=500, plane_detection_thre=0.01, plane_merge_normal_thre=0.1,
                plane_merge_dis_thre=0.3, voxel_size=2, voxel_init_num=10, proj_plane_num=1,
                proj_image_resolution=0.5, proj_image_high_inc=0.1, proj_dis_min=-1.0, proj_dis_max=4.0,
                summary_min_thre=10, line_filter_enable=1, descriptor_near_num=10, descriptor_min_len=2,
                descriptor_max_len=50, max_constrait_dis=2, triangle_resolution=0.2, candidate_num=50,
                similarity_threshold=0.7, rough_dis_threshold=0.01, normal_threshold=0.2, dis_threshold=0.5),
    'std': dict(maximum_corner_num=100, plane_detection_thre=0.01, plane_merge_normal_thre=0.2,
                voxel_size=2.0, voxel_init_num=10, proj_image_resolution=0.5, proj_dis_min=0, proj_dis_max=5,
                corner_thre=10, descriptor_near_num=10, descriptor_min_len=2, descriptor_max_len=50,
                non_max_suppression_radius=2, std_side_resolution=0.2, candidate_num=50,
                vertex_diff_threshold=0.5, rough_dis_threshold=0.01, normal_threshold=0.2, dis_threshold=0.5),
}
OVERRIDES = {
    # every keyframe is a candidate. STD compares `src.frame_id_ - db.frame_id_ > skip_near_num_` with an
    # unsigned frame_id_, so a negative value wraps around and skips everything; 0 is correct for STD because
    # the query id is always larger than every keyframe id. BTC's frame number is signed.
    'btc': dict(skip_near_num=-1000000, icp_threshold=0.0),
    'std': dict(skip_near_num=0, icp_threshold=0.0),
}


def prepare_cloud(frame_points: np.ndarray, intensity: np.ndarray, ds: float) -> np.ndarray:
    p = frame_points.astype(np.float64)
    keep = np.linalg.norm(p[:, :2], axis=1) > 2.5
    p, inten = p[keep], intensity[keep]
    key = np.floor(p / ds).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 1
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 4))
    np.add.at(out, inv, np.c_[p, inten])
    return (out / cnt[:, None]).astype(np.float32)


class NativeTriangle(PlaceRecognizer):
    kind = 'btc'

    def __init__(self, plane_icp: bool = False, ds_size: float = 0.25, config: dict | None = None):
        cfg = {**UPSTREAM[self.kind], **OVERRIDES[self.kind], **(config or {})}
        super().__init__(kind=self.kind, plane_icp=plane_icp, ds_size=ds_size, config=cfg)
        self.proc = None

    def map_key(self) -> dict:
        return {'kind': self.kind, 'ds_size': self.params['ds_size'], 'config': self.params['config']}

    def needs_images_for_map(self) -> bool:
        return False

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        clouds = workdir / 'clouds'
        clouds.mkdir(parents=True, exist_ok=True)
        poses, paths = [], []
        for i, mf in enumerate(frames):
            path = clouds / f'{i:05d}.bin'
            prepare_cloud(mf.frame.points, mf.frame.intensity, self.params['ds_size']).tofile(path)
            poses.append(mf.T_map_lidar)
            paths.append(str(path))
        np.save(workdir / 'poses.npy', np.stack(poses))
        (workdir / 'map_list.txt').write_text('\n'.join(paths) + '\n')
        (workdir / 'config.txt').write_text(''.join(f'{k} {v}\n' for k, v in self.params['config'].items()))

    def load_map(self, workdir: Path) -> None:
        self.poses = np.load(workdir / 'poses.npy')
        (workdir / 'config.txt').write_text(''.join(f'{k} {v}\n' for k, v in self.params['config'].items()))
        rt = NATIVE / 'native_runtime'
        cmd = [str(rt / 'lib64/ld-linux-x86-64.so.2'), '--library-path',
               f'{rt}/lib/x86_64-linux-gnu:{rt}/usr/lib/x86_64-linux-gnu',
               str(NATIVE / 'standalone/build' / f'{self.kind}_forest'), 'serve',
               str(workdir / 'map_list.txt'), str(workdir / 'config.txt')]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                     stderr=open(workdir / 'native.log', 'a'))
        line = ''
        while not line.startswith('READY'):
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'{self.kind} runner exited; see {workdir / "native.log"}')
        _, n, ndesc, build = line.split()
        self.map_info = {'keyframes': int(n), 'descriptors': int(ndesc), 'native_build_s': float(build)}
        self.tmp = Path(tempfile.mkdtemp(prefix=f'{self.kind}-', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        path = self.tmp / 'query.bin'
        prepare_cloud(frame.points, frame.intensity, self.params['ds_size']).tofile(path)
        t1 = time.perf_counter()
        self.proc.stdin.write(f'{path} {int(self.params["plane_icp"])}\n')
        self.proc.stdin.flush()
        line = []
        while not line or line[0] != 'RESULT':   # the libraries print their own messages to stdout
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError(f'{self.kind} runner exited')
            line = raw.split()
        v = [float(x) for x in line[1:]]
        cand, score = int(v[0]), v[1]
        timing = {'prepare_s': t1 - t0, 'native_s': v[14], 'descriptors': v[15]}
        if cand < 0:
            return Estimate(None, -np.inf, timing, {'text': 'no candidate'})
        T_kf_q = np.eye(4)
        T_kf_q[:3, 3] = v[2:5]
        T_kf_q[:3, :3] = np.array(v[5:14]).reshape(3, 3)
        return Estimate(self.poses[cand] @ T_kf_q, score, timing, {'text': f'keyframe {cand} score {score:.3f}'})

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.terminate()
            self.proc = None


@register('btc')
class BTC(NativeTriangle):
    kind = 'btc'


@register('std')
class STD(NativeTriangle):
    kind = 'std'
