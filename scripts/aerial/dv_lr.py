"""The learned baseline on a development flight, everything frozen from AMtown01 (agent "devrun",
docs/aerial_dev.md; protocol of docs/sat_baseline_lr.md section 11): MegaLoc database of the 2,460 km2 map as built
(984,064 tiles of 100 m, stride 50 m), the query at 24 headings (black fill), exact retrieval, the best 300 tiles,
SuperPoint + LightGlue (4 rotations), RANSAC similarity (2 m), score = inliers, thresholds of
``results/lr-report-thresholds.json`` (K = 100 declared; 20 / 50 / 300 side rows of the same matching pass). The
stored scripts run unchanged; only their drone image cache (the flight's ``img025``), their frame list, their truth
(labels and the control tiles, ORACLE) and their output folder (``demos/aerial_dev/baselines/lr``, the database is a
link to the AMtown01 one) are replaced.

    G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    $G shared $M scripts/aerial/dv_lr.py describe AMtown02
    $G shared $M scripts/aerial/dv_lr.py retrieve AMtown02
    $M scripts/aerial/dv_lr.py recall AMtown02;  $M scripts/aerial/dv_lr.py pairs AMtown02
    $G shared $M scripts/aerial/dv_lr.py match AMtown02     # exit code 3: time limit (25 min), run again to resume
    $M scripts/aerial/dv_lr.py eval AMtown02
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402
import lr_common as L  # noqa: E402

VAR = 'megaloc_black_r24'
THR = f'{DC.AER}/results/lr-report-thresholds.json'


def patch(seq):
    from ellipse_recog.aerial import imgcheck as IC
    L.IMG = seq.img_dir()
    IC.IMG = seq.img_dir()
    area = getattr(seq, 'area', 'amtown')
    L.set_area(area, getattr(seq, 'half', None))       # another map: its box, pieces, tiles, frame and shift
    db = L.LR + '/db'                                  # the map's database (AMtown: the stored one)
    if area == 'amtown':
        db = f'{DC.AER}/baselines/lr/db'
    L.LR = f'{DC.DEV}/baselines/lr' + ('' if area == 'amtown' else f'_{area}')
    L.RES = DC.RES
    frames = np.asarray(seq.frames, int)
    L.part_frames = lambda part='tune': frames

    def truth(fr):                                      # EVALUATION ONLY (labels, control tiles)
        t, h = [], []
        for i in fr:
            R, tt, _ = seq.truth(int(i), 80.0)
            t.append(np.asarray(tt, float)[:2])
            h.append(math.atan2(R[1, 0], R[0, 0]))
        return np.array(t), np.array(h)
    L.truth = truth
    os.makedirs(L.LR, exist_ok=True)
    if not os.path.exists(f'{L.LR}/db'):
        os.symlink(db, f'{L.LR}/db')


def run_main(module, argv):
    sys.argv = [module.__name__ + '.py'] + argv
    module.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['describe', 'retrieve', 'recall', 'pairs', 'match', 'eval'])
    ap.add_argument('seq')
    a = ap.parse_args()
    seq = DC.make_seq(a.seq)
    patch(seq)
    tag = a.seq
    st = f'{L.LR}/match/{tag}_{VAR}'
    import lr_query as LQ
    size = str(L.n_pieces())                           # the whole map (AMtown: 100 pieces)
    if a.stage == 'describe':
        LQ.describe(argparse.Namespace(tag=tag, part='tune', nrot=24, fills='black', all_pool=False, gpu_gb=4.0,
                                       check_frames=''))
    elif a.stage == 'retrieve':
        LQ.retrieve(argparse.Namespace(tag=tag, pieces='all', sub='24', models='megaloc', gpu_gb=4.0))
    elif a.stage == 'recall':
        LQ.recall(argparse.Namespace(tag=tag, sizes=size))
    elif a.stage == 'pairs':
        import lr_pairs
        if os.path.exists(f'{st}/pairs_k300.npz'):
            print('pairs exist')
            return
        run_main(lr_pairs, ['--tag', tag, '--var', VAR, '--sizes', size, '--K', '300', '--name', 'k300'])
    elif a.stage == 'match':
        import lr_match_lg
        if os.path.exists(f'{st}/lg_k300.npz'):
            print('matched')
            return
        run_main(lr_match_lg, [f'{st}/pairs_k300.npz', f'{st}/lg_k300.npz', '--nrot', '4'])
    elif a.stage == 'eval':
        import lr_eval
        run_main(lr_eval, ['--tag', tag, '--var', VAR, '--matcher', 'lg', '--sizes', size, '--Ks', '20,50,100,300',
                           '--frozen', THR])


if __name__ == '__main__':
    main()
