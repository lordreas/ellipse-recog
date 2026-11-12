"""Are the sessions of a DigiForests plot in one frame? Compare the oracle stems (labels) of the sessions, moved
to each session's SLAM frame with its own poses and merged per session: share of stems of session B with a stem
of session A within 0.5 m / 1 m, the median offset vector, and the same share after a random shift (chance).

Usage: env -u PYTHONPATH uv run python scripts/forest/sessions_frame_check.py --plot d2
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d2_digiforests import OUT, Sess, merge, session_name, sessions  # noqa: E402


def main(a):
    maps = {}
    for s in sessions(a.plot):
        S = Sess(OUT / f'{a.plot}_{session_name(s)}_default.npz', a.kind)
        obs = [S.world(k) for k in range(len(S.sets))]
        fr = np.concatenate([np.full(len(o), k) for k, o in enumerate(obs)])
        x, _ = merge(np.concatenate(obs), fr, 0.5, 3)
        maps[session_name(s)] = x
        print(session_name(s), 'merged', a.kind, len(x), 'extent', np.ptp(x[:, :2], 0).round(1))
    out = {}
    rng = np.random.default_rng(0)
    for A, B in combinations(maps, 2):
        xa, xb = maps[A], maps[B]
        ta = cKDTree(xa[:, :2])
        d, j = ta.query(xb[:, :2])
        v = xa[j[d < 1.5]] - xb[d < 1.5]
        ch = []
        for _ in range(20):
            sh = rng.uniform(-5, 5, 2)
            ch.append((ta.query(xb[:, :2] + sh)[0] < 0.5).mean())
        out[f'{A} vs {B}'] = dict(within_0_5=float((d < 0.5).mean()), within_1=float((d < 1.0).mean()),
                                   chance_0_5=float(np.mean(ch)), median_offset=np.median(v, 0).round(3).tolist(),
                                   median_dist=float(np.median(d)))
        print(A, 'vs', B, out[f'{A} vs {B}'])
    Path(OUT / f'frame_check_{a.plot}_{a.kind}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot', default='d2')
    ap.add_argument('--kind', default='stems')
    main(ap.parse_args())
