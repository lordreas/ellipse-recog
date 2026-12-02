"""KISS-Matcher with the map features computed once (docs/spires_baselines.md section 2.5 item 1): the C++ library of
MIT-SPARK/KISS-Matcher v1.0.2 (MIT) behind our server ``kiss_server.cpp`` (build: ``env_kiss_cpp.sh``).

Same map and query as ``run.KISS`` (the joined and thinned views of the 5 m grid in the site frame; the levelled
query), same default configuration; per query only the query features, the matching, the pruning and the solver run.
Interface of the adapters of ``run.py``: build / load / query / close. Score = number of final inliers.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import common as C

SERVER = Path(os.environ.get('KISS_SERVER', C.BASE / 'third_party' / 'kiss_cpp' / 'build' / 'kiss_server'))
SHM = Path('/dev/shm')


class KISSCpp:
    name = 'kiss_cpp'

    def build(self, views, workdir: Path):
        """The map of the Python row (maps/kiss/<site>_<cloud>/map.npy) if it exists, else built the same way;
        written once more as raw float32 x y z for the server."""
        workdir = Path(workdir)
        src = workdir.parent.parent / 'kiss' / workdir.name / 'map.npy'
        if src.exists():
            shutil.copyfile(src, workdir / 'map.npy')
        else:
            import run
            run.KISS().build(views, workdir)
        pts = np.ascontiguousarray(np.load(workdir / 'map.npy'), dtype=np.float32)
        pts.tofile(workdir / 'map.f32')

    def load(self, workdir: Path, poses):
        workdir = Path(workdir)
        if not (workdir / 'map.f32').exists():
            np.ascontiguousarray(np.load(workdir / 'map.npy'), dtype=np.float32).tofile(workdir / 'map.f32')
        self.close()
        self.proc = subprocess.Popen([str(SERVER), str(workdir / 'map.f32')], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self._read()
        if not line.startswith('READY'):
            raise RuntimeError(f'kiss_server: {line!r}')
        f = line.split()
        self.map_info = dict(map_points=int(f[1]), map_voxels=int(f[2]), map_keypoints=int(f[3]),
                             map_features_s=float(f[4]), map_sparse_voxels=int(f[5]))
        self.qfile = SHM / f'kiss_cpp_{os.getpid()}_{id(self)}.f32'

    def _read(self) -> str:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'kiss_server ended (code {self.proc.poll()})')
            if line.startswith(('READY', 'RESULT', 'ERROR')):        # the library prints warnings on stdout
                return line.strip()

    def query(self, p):
        t0 = time.perf_counter()
        np.ascontiguousarray(p, dtype=np.float32).tofile(self.qfile)
        self.proc.stdin.write(f'{self.qfile}\n')
        self.proc.stdin.flush()
        line = self._read()
        t1 = time.perf_counter()
        if line.startswith('ERROR'):
            raise RuntimeError(line)
        f = line.split()
        valid, n_fin, n_rot = int(f[1]), int(f[2]), int(f[3])
        v = [float(x) for x in f[4:16]]
        t_feat, t_match, t_rej, t_solve, t_total = (float(x) for x in f[16:21])
        T = None
        if valid:
            T = np.eye(4)
            T[:3, :3] = np.asarray(v[:9]).reshape(3, 3)
            T[:3, 3] = v[9:12]
        return dict(cand=[], cand_score=[], T=T, score=float(n_fin) if T is not None else None,
                    t_desc=t_feat, t_retr=t_match, t_pose=t_rej + t_solve, t_total_call=t1 - t0,
                    t_server=t_total, n_rot_inliers=n_rot, n_final_inliers=n_fin)

    def close(self):
        proc = getattr(self, 'proc', None)
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write('\n')
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        self.proc = None
        q = getattr(self, 'qfile', None)
        if q is not None and q.exists():
            q.unlink()
