"""Query-by-query comparison of two runs (docs/scale_limits.md): status, class, pose and counts.

A run is ``run:method`` (common runner: results/<method>.jsonl, group counts from debug/<method>/<uid>.npz) or
``run/pack:method`` (scripts/cross/cross.py: results/<pack>/<method>.jsonl, the first 8 group counts in the row).

Per pair: queries in both, same status (answered or not), same class (found within 2 m and 5 deg, near within 15 m,
wrong place beyond, none), queries with a changed top count / any changed group count, the largest pose difference of
the queries answered by both. Poses are compared as the error transform inv(truth) answer, so a run on a moved map (its
truth moved with it, cross runs) compares with the run on the map in place; the common runner's ``est`` is compared
directly.

    env -u PYTHONPATH uv run python scripts/limits/compare.py scale-c3-g8-gs-val:v3_quat_nb_q8 limits-c1-gs-val:v3_quat_nb_q8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0


def load(spec: str) -> dict:
    """uid -> dict(answered, cls, est (4, 4) or None, gt, counts (array) or None)."""
    run, _, meth = spec.rpartition(':')
    run, _, pack = run.partition('/')
    rd = work_root() / 'runs' / run
    path = rd / 'results' / pack / f'{meth}.jsonl' if pack else rd / 'results' / f'{meth}.jsonl'
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        est = None if r.get('est') is None else np.asarray(r['est'], float).reshape(4, 4)
        gt = None if r.get('gt') is None else np.asarray(r['gt'], float).reshape(4, 4)
        if 'cls' in r:
            cls = r['cls']
        elif est is None or r.get('status') not in ('ok', 'late'):
            cls = 'none'
        else:
            te, re_ = float(r['te']), float(r['re'])
            cls = 'found' if te <= FOUND_M and re_ <= FOUND_DEG else ('near' if te <= WRONG_M else 'wrong')
        counts = None
        if 'groups_count' in r:
            counts = np.asarray(r['groups_count'], np.int64)
        elif not pack:
            d = rd / 'debug' / meth / f"{r['uid']}.npz"
            if d.exists():
                z = np.load(d)
                counts = np.asarray(z['group_count'], np.int64) if 'group_count' in z.files else np.zeros(0, np.int64)
        out[r['uid']] = dict(answered=est is not None, cls=cls, est=est, gt=gt, counts=counts, set=r.get('set'))
    return out


def compare(a: dict, b: dict, cross: bool) -> dict:
    common = sorted(set(a) & set(b))
    same_status = same_cls = top_changed = any_changed = both = 0
    dt, dr = [0.0], [0.0]
    diff_status, diff_counts = [], []
    for u in common:
        x, y = a[u], b[u]
        same_status += x['answered'] == y['answered']
        same_cls += x['cls'] == y['cls']
        if x['answered'] != y['answered'] or x['cls'] != y['cls']:
            diff_status.append(u)
        if x['counts'] is not None and y['counts'] is not None:
            cx, cy = x['counts'], y['counts']
            t_changed = (len(cx) > 0) != (len(cy) > 0) or (len(cx) and len(cy) and cx[0] != cy[0])
            a_changed = len(cx) != len(cy) or not np.array_equal(cx, cy)
            top_changed += bool(t_changed)
            any_changed += bool(a_changed)
            if a_changed:
                diff_counts.append(u)
        if x['answered'] and y['answered']:
            both += 1
            if cross and x['gt'] is not None and y['gt'] is not None:
                A, B = np.linalg.inv(x['gt']) @ x['est'], np.linalg.inv(y['gt']) @ y['est']
            else:
                A, B = x['est'], y['est']
            dt.append(float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
            dr.append(float(np.abs(A[:3, :3] - B[:3, :3]).max()))
    return dict(queries=len(common), same_status=same_status, same_class=same_cls, answered_both=both,
                top_count_changed=top_changed, counts_changed=any_changed, max_t_diff_m=max(dt), max_R_diff=max(dr),
                differing_status=diff_status, differing_counts=diff_counts)


def classes(r: dict) -> dict:
    c = [v['cls'] for v in r.values()]
    return {k: c.count(k) for k in ('found', 'near', 'wrong', 'false', 'none')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b', nargs='+')
    ap.add_argument('--json', help='write the comparisons to this file')
    ap.add_argument('--list', type=int, default=10, help='differing queries listed')
    args = ap.parse_args()
    ra = load(args.a)
    rows = []
    print(f'{args.a}: {len(ra)} queries, {classes(ra)}')
    for spec in args.b:
        rb = load(spec)
        c = compare(ra, rb, cross='/' in args.a or '/' in spec)
        rows.append(dict(a=args.a, b=spec, classes_a=classes(ra), classes_b=classes(rb), **c))
        print(f'{spec}: {classes(rb)}')
        print(f"  queries {c['queries']}, same status {c['same_status']}, same class {c['same_class']}, answered both "
              f"{c['answered_both']}, top count changed {c['top_count_changed']}, any group count changed "
              f"{c['counts_changed']}, largest pose difference {c['max_t_diff_m']:.2e} m / {c['max_R_diff']:.2e}")
        if c['differing_status']:
            print(f"  status differs: {c['differing_status'][:args.list]}")
        if c['differing_counts']:
            print(f"  counts differ: {c['differing_counts'][:args.list]}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
