"""Truth session check of the HeLiPR held-out test (docs/proof/heldout_protocol.md section 5.3): the procedure of
scripts/proof/truth_fix.py unchanged (its register_one, grid search, GICP stages, quality test and constants are
imported, not copied), run on every Town02 query (one per 1 m of truth path) against the Town01 keyframes (one per 2 m)
within 30 m. Start: the stored truth only. Before any method runs; no answer is read.

Only the data access differs from truth_fix.py (which is written for MulRan): the data set is ``helipr``; the query
frames are ``D.sampled(query)`` (truth_fix.py reads them from the stored rows of ours, which do not exist before the
run; they are the same 1 m frames); the outputs live under OUT/helipr_xs/truth_fix, the scan cache on the T9
(truth_fix_helipr/cache; HELIPR_TRUTH_CACHE elsewhere).

  heldout_truth.py plan  [--map Town01 --query Town02]
  heldout_truth.py run   [--map Town01 --query Town02] --part i --nparts n [--every k] [--limit m]
  heldout_truth.py merge [--query Town02]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import truth_fix as TF  # noqa: E402

Dm = TF.Dm
OUTD = Dm.OUT / 'helipr_xs' / 'truth_fix'


def setup(a):
    TF.MAPS[a.query] = a.map                           # register_one reads the map session from MAPS
    TF.CACHE = Path(__import__('os').environ.get('HELIPR_TRUTH_CACHE', TF.T9.parent / 'truth_fix_helipr' / 'cache'))
    return Dm.dataset('helipr')


def cmd_plan(a):
    D = setup(a)
    qf = np.asarray(D.sampled(a.query, 1.0), int)
    if a.every > 1:
        qf = qf[::a.every]
    k = np.asarray(D.sampled(a.map, TF.KEY_STEP), int)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(D.poses(a.query)[qf, :2, 3]).query(D.poses(a.map)[k, :2, 3])
    mk = k[d <= TF.R_LOCAL + 2.0]
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f'plan_{a.query}.json').write_text(json.dumps(dict(queries=qf.tolist(), map=a.map, map_keys=mk.tolist())))
    print(a.query, len(qf), 'queries', a.map, len(mk), 'map keyframes', flush=True)


def cmd_run(a):
    D = setup(a)
    P = json.loads((OUTD / f'plan_{a.query}.json').read_text())
    qf, mk = np.asarray(P['queries'], int), np.asarray(P['map_keys'], int)
    if P['map'] != a.map:
        raise SystemExit(f'plan map {P["map"]} != {a.map}')
    mk_xy = D.poses(a.map)[mk, :2, 3]
    mine = np.array_split(qf, a.nparts)[a.part]
    if a.limit:
        mine = mine[:a.limit]
    outd = OUTD / ('reg_test' if a.limit else 'reg') / a.query
    outd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for c0 in range(0, len(mine), 100):
        f_out = outd / f'p{a.part:02d}_{c0:06d}.parquet'
        if f_out.exists():
            continue
        recs = []
        for f in mine[c0:c0 + 100]:
            try:
                rec = TF.register_one(D, a.query, f, mk_xy, mk, threads=2)
            except Exception as e:  # noqa: BLE001
                rec = dict(seq=a.query, frame=int(f), status=f'error {type(e).__name__}: {str(e)[:120]}')
            recs.append(rec)
        pd.DataFrame(recs).to_parquet(f_out)
        print(f'{a.query} part {a.part} {c0 + len(recs)}/{len(mine)} {(time.time() - t0) / (c0 + len(recs)):.2f} s/query',
              flush=True)


def cmd_merge(a):
    """Refuses (exit 2) unless every planned query frame has a record and no record has an error status (red-team
    finding 22); writes nothing then. An existing merged file is checked the same way."""
    P = json.loads((OUTD / f'plan_{a.query}.json').read_text())
    want = set(int(f) for f in P['queries'])
    fs = sorted((OUTD / 'reg' / a.query).glob('p*.parquet'))
    if not fs:
        raise SystemExit(2)
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).sort_values('frame')
    got = set(d['frame'].astype(int).tolist())
    err = d['status'].astype(str).str.startswith('error')
    rep = dict(planned=len(want), records=len(d), missing=len(want - got), extra=len(got - want),
               repeated=int(d['frame'].duplicated().sum()), error=int(err.sum()))
    if rep['missing'] or rep['extra'] or rep['error'] or rep['repeated']:
        print(a.query, 'REFUSED (session check incomplete or with errors; repair and run the parts again):',
              json.dumps(rep), flush=True)
        raise SystemExit(2)
    (OUTD / 'truth').mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUTD / 'truth' / f'{a.query}.parquet')
    print(a.query, json.dumps(rep), flush=True)          # counts of records only (status counts are read at scoring)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'run', 'merge'])
    ap.add_argument('--map', default='Town01')
    ap.add_argument('--query', default='Town02')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--every', type=int, default=1, help='plan: every k-th query (sample test only)')
    ap.add_argument('--limit', type=int, default=0, help='run: first m queries of the part (test; output reg_test)')
    a = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
