"""Learned-retrieval baseline, held-out run: the frozen thresholds (one per K) from the stored TUNE files only.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/lr_freeze.py

Per K (20, 50, 100, 300; prefixes of the K = 300 list): the tail rule 1e-3 (``lr_eval.tail_threshold`` =
``g2_eval.tail_threshold``, N = K) on the inlier counts of all K hypotheses of the CONTROL list (tiles within 300 m of
the truth removed; every hypothesis is false) of ALL 204 tune queries at 2,460 km2, matcher SuperPoint + LightGlue
(store ``match/full_megaloc_black_r24/lg_*.npz``). For information only, the same tail on the false hypotheses of the
in-map lists (fitted pose more than 50 m from the truth). Output: results/lr-report-thresholds.json. Reads no file of
the held-out part.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402
import lr_query as LQ  # noqa: E402
from lr_eval import load_store, table, tail_threshold  # noqa: E402

KS = (20, 50, 100, 300)
P = 100                                                # 2,460 km2


def main():
    meta = json.load(open(f'{L.LR}/q/full/meta.json'))
    frames = np.array(meta['frames'])
    assert len(frames) == 204 and meta.get('part', 'tune') == 'tune'
    T, H = L.truth(frames)
    R = load_store('full', 'megaloc_black_r24', 'lg')
    lin = LQ.merged('full', 'megaloc_black_r24', L.nested(P))
    lco = LQ.merged('full', 'megaloc_black_r24', L.nested(P), control=True)
    out = dict(source='tune part, 204 queries, 2,460 km2, MegaLoc 24 headings, SuperPoint + LightGlue (4 rotations), '
                      'score = RANSAC inliers (2 m)', rule='tail 1e-3 on the control scores of all queries, N = K',
               thr={}, thr_inmap_false_info={}, ctrl_best_max={}, n_ctrl_scores={})
    for K in KS:
        sc_c = table(lco, frames, R, K, 'inl', T, H)[0]
        sc, d, he, dd, found, dc = table(lin, frames, R, K, 'inl', T, H)
        v_in = np.concatenate([sc[q][dd[q] > L.WRONG_M] for q in range(len(frames))])
        out['thr'][K] = tail_threshold(sc_c.ravel(), K)
        out['thr_inmap_false_info'][K] = tail_threshold(v_in, K)
        out['ctrl_best_max'][K] = float(sc_c.max())
        out['n_ctrl_scores'][K] = int(sc_c.size)
        print(f"K {K}: threshold {out['thr'][K]:.2f} (control, {sc_c.size} scores; largest {sc_c.max():.0f}); "
              f"in-map false hypotheses {out['thr_inmap_false_info'][K]:.2f} (information)")
    json.dump(out, open(f'{L.RES}/lr-report-thresholds.json', 'w'), indent=1)
    print('->', f'{L.RES}/lr-report-thresholds.json')


if __name__ == '__main__':
    main()
