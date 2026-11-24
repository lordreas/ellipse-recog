"""Image check: the table of the fixed protocol for one hypothesis list and its control (docs/sat_imgcheck.md
section 12): (a) gradient rule N = 100, (b) N = 300, (c) N = 100 with the RoMa stage, (d) N = 300 with the RoMa stage;
found, near, wrong place, control accepted; the geometry-only count of the pieces run and the true hypothesis in N.

    env -u PYTHONPATH uv run python scripts/aerial/ic_protocol.py <id> [<control id>]
    (id of pc-hyp1000-pc-<id>.npz, ends in -s0 or -s3; control default <id>-nim)

Reads the per-query files of ic_eval.py (mode thrall100, tag gpu05) and the RoMa scores of ic_roma_h1000.sh; writes
data/work/demos/aerial/imgcheck/protocol_<id>.md. Labels are from the evaluation only.
"""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'
DIR = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck'
THR_N3 = 16


def main():
    rid = sys.argv[1]
    ctl = sys.argv[2] if len(sys.argv) > 2 else f'{rid}-nim'     # id of the control list
    tag = 'gpu05'
    st = rid.split('-')[-1]                          # the set suffix of ic_roma_h1000.sh: s0, s3 or the last part of the id
    assert '-s0' in rid or '-s3' in rid, rid
    key = re.sub(r'[^0-9A-Za-z]', '', re.sub(r'-s[03]$', '', rid))
    rtag = f'_h1000_{rid[:-3]}' if rid.endswith('-s0') else f'_h1000_{rid}'
    import glob
    import os
    cands = [f'{DIR}/roma/scores{rtag}.csv'] + sorted(glob.glob(f'{DIR}/roma/scores_h1000_*.csv'))
    rs = None
    for p in cands:                                  # the RoMa scores that hold this list's sets (run key)
        if os.path.exists(p):
            x = pd.read_csv(p)
            if (x.set == f'{key}a100{st}').any() or (x.set == f'{key}n300{st}').any():
                rs = x
                break
    assert rs is not None, 'no RoMa scores for ' + rid
    form = 'single image' if '-s0' in rid else 'strip of 7'
    lines = ['| Query | N | Geometry found | True in N | Gradient: found / near / wrong / control accepted (own control) '
             '| With RoMa n3 > 16: found / near / wrong / control accepted |', '|---|---|---|---|---|---|']
    for n in [int(x) for x in os.environ.get('IC_NS', '100 300').split()]:    # IC_NS: the N values (default 100 300)
        base = f'ic-h1000-{rid}-{tag}-mean_z-thrall100'
        df = pd.read_csv(f'{RES}/{base}-n{n}.csv')
        cf = pd.read_csv(f'{RES}/ic-h1000-{ctl}-{tag}-mean_z-thrall100-n{n}.csv')
        assert not json.load(open(f'{RES}/ic-h1000-{ctl}-{tag}-mean_z-thrall100.json'))['geometry']['true_any'], \
            'the control list holds true hypotheses'
        geo = json.load(open(f'{RES}/{base}.json'))['geometry']['found']
        a = rs[rs.set == f'{key}a{n}{st}']
        c = rs[rs.set == f'{key}c{n}{st}']
        assert len(a) == int(df.accepted.sum()), (len(a), int(df.accepted.sum()))
        assert len(c) == int(cf.accepted.sum()), (len(c), int(cf.accepted.sum()))
        kept = a[a.n3 > THR_N3]
        lines.append(
            f'| {form} | {n} | {geo} | {int(df.true_in_N.sum())} | {int(df.found.sum())} / {int(df.near.sum())} / '
            f'{int(df.wrong_place.sum())} / {int(cf.wrong_place.sum())} ({int(df.nim_accepted.sum())}) | '
            f'{int((kept.label == 1).sum())} / {int((kept.label == -1).sum())} / {int((kept.label == 0).sum())} / '
            f'{int((c.n3 > THR_N3).sum())} |')
    out = '\n'.join(lines)
    print(out)
    open(f'{DIR}/protocol_{rid}.md', 'w').write(out + '\n')


if __name__ == '__main__':
    main()
