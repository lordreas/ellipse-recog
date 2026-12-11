"""Recount of the saturation study from the per-query files, independent of evaluate.py (docs/synth_saturation.md,
check 7).

  recount.py [--world plane|h1|h2] [--quota 128|256|512] [out.json]

Own pose errors from the stored answer and the query poses of OUT/world/queries_map.npz (position: 3-D distance to the
true pose, whose z is 0; rotation: angle of R_est^T R_true, the true rotation a turn about z by the query heading), own
count form (found within 2 m and 5 deg, wrong beyond 15 m), own threshold (largest score of a wrong answer of the cell or
of a control answer of the map) and found answers above it. Prints every cell that differs from OUT/cells.json, then
the recall table. OUT: the folder of the world (plane: the base folder; h1, h2: base/h1, base/h2).
"""
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

args = sys.argv[1:]
world, quota = 'plane', 256
while args and args[0] in ('--world', '--quota'):
    if args[0] == '--world':
        world = args[1]
    else:
        quota = int(args[1])
    args = args[2:]
assert world in ('plane', 'h1', 'h2') and quota in (128, 256, 512), (world, quota)
B = Path(os.environ.get('SYNTH_OUT', '/home/leonard/git/ellipse-recog/data/work/demos/synth_saturation'))
WO = B if world == 'plane' else B / world                  # maps and query sets of the world
O = WO if quota == 256 else WO / f'q{quota}'               # runs and cells of the quota (design quota 256: WO)
Q = np.load(WO / 'world' / 'queries_map.npz')
cen, yaw = Q['centre'], Q['yaw']
assert len(yaw) == 500

def load(f):
    return [json.loads(s) for s in open(f)]

def errs(rows, truth=True):
    te, re, sc = [], [], []
    for r in rows:
        E = np.array(r['est'], float).reshape(4, 4) if r['est'] is not None else None
        sc.append(-np.inf if r['score'] is None else r['score'])
        if E is None or not truth:
            te.append(np.inf); re.append(np.inf); continue
        k = r['q']
        dx = E[0, 3] - cen[k, 0]; dy = E[1, 3] - cen[k, 1]; dz = E[2, 3]
        te.append(math.sqrt(dx * dx + dy * dy + dz * dz))
        c, s_ = math.cos(yaw[k]), math.sin(yaw[k])
        Rt = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        re.append(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(E[:3, :3].T @ Rt) - 1) / 2)))))
    return np.array(te), np.array(re), np.array(sc)

cells = {(c['R'], round(c['sigma'], 3)): c for c in json.load(open(O / 'cells.json'))}
out, bad = {}, 0
dirs = {}
for tag in ('main', 'red'):                     # red: the runs on the reduced landmark set (maps above R = 900)
    for d in sorted((O / 'runs' / tag).glob('s[0-9]*')):
        if (d / 'control.jsonl').exists():
            dirs.setdefault(int(d.name[1:]), d)
for R, d in sorted(dirs.items()):
    crs = load(d / 'control.jsonl')
    assert len(crs) == 500 and sorted(r['q'] for r in crs) == list(range(500))
    csc = np.array([-np.inf if r['score'] is None else r['score'] for r in crs])
    c_ans = np.array([r['est'] is not None for r in crs])
    cmax = csc[c_ans].max() if c_ans.any() else -np.inf
    for f in sorted(d.glob('s[0-9]*.jsonl')):
        rs = load(f)
        assert len(rs) == 500 and sorted(r['q'] for r in rs) == list(range(500)), f
        sig = round(rs[0]['sigma'], 3)
        assert all(round(r['sigma'], 3) == sig for r in rs) and int(f.stem[1:]) == round(1000 * sig)
        te, re, sc = errs(rs)
        ans = np.isfinite(te)
        found = ans & (te <= 2.0) & (re <= 5.0)
        wrong = ans & (te > 15.0)
        near = ans & ~found & ~wrong
        thr = max(cmax, sc[wrong].max() if wrong.any() else -np.inf)
        f100 = int((found & (sc > thr)).sum())
        # stored errors against my errors
        dte = max([abs(r['te'] - t) for r, t in zip(rs, te) if r['te'] is not None]
                  + [abs(r['re'] - q) for r, q in zip(rs, re) if r['re'] is not None])
        c = cells[(R, sig)]
        mine = (f100, int(found.sum()), int(near.sum()), int(wrong.sum()))
        theirs = (c['found100'], c['found'], c['near'], c['wrong'])
        if mine != theirs or abs(c['threshold'] - thr) > 1e-9 or dte > 1e-6:
            bad += 1
            print('DIFF', R, sig, mine, theirs, thr, c['threshold'], dte)
        out[(R, sig)] = dict(f100=f100, found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()), thr=float(thr),
                             cmax=float(cmax), c_answers=int(c_ans.sum()), landmarks=c['landmarks'],
                             ov=float(np.median([r['oracle_votes'] for r in rs])),
                             far=float(np.median([r['oracle_far_votes'] for r in rs])))
print('cells', len(out), 'cells in cells.json', len(cells), 'cells that differ', bad)
Rs = sorted({k[0] for k in out}); sigs = sorted({k[1] for k in out})
print('landmarks', [out[(R, 0.0)]['landmarks'] for R in Rs])
print('control answers', [out[(R, 0.0)]['c_answers'] for R in Rs], 'max control score', [out[(R, 0.0)]['cmax'] for R in Rs])
for s in sigs:
    print(f'{s:4.2f} ' + ' '.join(f"{out[(R, s)]['f100']:4d}" for R in Rs))
print('found without threshold')
for s in (0.0, 0.25, 0.5, 0.75, 1.0):
    print(f'{s:4.2f} ' + ' '.join(f"{out[(R, s)]['found']:4d}" for R in Rs))
print('median oracle votes / far votes')
for s in (0.0, 0.3, 0.6, 0.9):
    print(f'{s:4.2f} ' + ' '.join(f"{out[(R, s)]['ov']:4.0f}/{out[(R, s)]['far']:.0f}" for R in Rs))
if args:
    json.dump({f'{k[0]}_{k[1]}': v for k, v in out.items()}, open(args[0], 'w'))
sys.exit(1 if bad else 0)
