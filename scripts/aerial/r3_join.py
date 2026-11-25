"""Join a rerun of some pieces with the stored run of the other pieces (brief "report3", NaN fix of the pair key,
docs/sat_report3.md): every piece of the rerun replaces the stored piece (its query rows put into the order of the
stored run, matched by frame); every other piece is a symbolic link to the stored file. The query table is the stored
one (checked against the rerun: same frames, truth, landmark counts). The result is an ordinary run directory for
pc_eval / pc_order / tk_eval.

    env -u PYTHONPATH uv run python scripts/aerial/r3_join.py <stored tag> <rerun tag> <new tag> [--strip 0|3]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from ellipse_recog.aerial.data import OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stored')
    ap.add_argument('rerun')
    ap.add_argument('new')
    ap.add_argument('--strip', type=int, default=0)
    a = ap.parse_args()
    ds, dr, dn = (f'{OUT}/pieces_runs/{t}' for t in (a.stored, a.rerun, a.new))
    st = a.strip
    ms, mr = json.load(open(f'{ds}/meta.json')), json.load(open(f'{dr}/meta.json'))
    for k in ('map', 'half', 'size', 'margin', 'config', 'map_select', 'qvariant', 'count_variant', 'B', 'order',
              'overlap', 'part', 'strips', 'map_dir', 'form'):
        if ms.get(k) != mr.get(k):
            raise SystemExit(f'meta {k}: stored {ms.get(k)} against rerun {mr.get(k)}')
    qs, qr = np.load(f'{ds}/s{st}/queries.npz'), np.load(f'{dr}/s{st}/queries.npz')
    if sorted(qs['frame'].tolist()) != sorted(qr['frame'].tolist()):
        raise SystemExit('the rerun has other queries')
    pos = {int(f): i for i, f in enumerate(qr['frame'])}
    rows = np.array([pos[int(f)] for f in qs['frame']])     # rerun row of every stored row
    for k in ('frame', 'n', 'frames', 'n_count', 'R', 't', 's'):
        if not np.array_equal(qs[k], qr[k][rows]):
            raise SystemExit(f'queries.npz: {k} differs')
    os.makedirs(f'{dn}/s{st}', exist_ok=True)
    stored = sorted(f for f in glob.glob(f'{ds}/s{st}/[0-9]*.npz') if '.tmp' not in f)
    rerun = {os.path.basename(f) for f in glob.glob(f'{dr}/s{st}/[0-9]*.npz') if '.tmp' not in f}
    n_new = n_link = 0
    for f in stored:
        name = os.path.basename(f)
        dst = f'{dn}/s{st}/{name}'
        if os.path.lexists(dst):
            os.remove(dst)
        if name in rerun:
            z = np.load(f'{dr}/s{st}/{name}')
            out = {k: (z[k] if z[k].ndim == 0 else z[k][rows]) for k in z.files}
            assert np.array_equal(out['frame'], qs['frame'])
            np.savez(f'{dn}/s{st}/{name[:-4]}.tmp.npz', **out)
            os.replace(f'{dn}/s{st}/{name[:-4]}.tmp.npz', dst)
            n_new += 1
        else:
            os.symlink(f, dst)
            n_link += 1
    if os.path.lexists(f'{dn}/s{st}/queries.npz'):
        os.remove(f'{dn}/s{st}/queries.npz')
    os.symlink(f'{ds}/s{st}/queries.npz', f'{dn}/s{st}/queries.npz')
    meta = dict(ms, tag=a.new, joined=dict(stored=a.stored, rerun=a.rerun, pieces_rerun=sorted(int(r[:4]) for r in rerun),
                                           note='NaN fix of the pair key (2026-11-25, docs/sat_report3.md)'))
    json.dump(meta, open(f'{dn}/meta.json', 'w'), indent=1, default=str)
    print(f'{a.new} s{st}: {n_new} pieces from {a.rerun}, {n_link} links to {a.stored}; {len(rows)} queries in the '
          f'stored order')
    if n_new != len(rerun) or n_new + n_link != len(stored):
        raise SystemExit('pieces missing')


if __name__ == '__main__':
    main()
