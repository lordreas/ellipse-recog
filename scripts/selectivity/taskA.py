"""Task A of 2026-12-09: the out-of-map answer of the shape-code designs on n0526 x100 (docs/tuple_selectivity.md 4c).

  taskA.py who                      the answering queries, their count and lead, the rule-A levels of every design
  taskA.py judge --variant V --tag T --null D [--null2 D2]    found / out-of-map of a run under rule A with the
                                                              statistics D (and D2: the larger of the two levels)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import d2  # noqa: E402

B, MN = d2.B, d2.MN
RUNS = {'S1': ('member=65536+ccap=256', '_s_v2'), 'S2': ('member=65536+ccap=512', '_s_v2'),
        'S3': ('member=65536+ccap=512+code=24+ck', '_s_v2'), 'S5': ('member=65536+ccap=2048+code=24+ck', '_s_v2')}


def model(des):
    r = MN.file_rule(np.load(d2.NULL / f'n0526_{des}.npz'))
    ok = np.isfinite(r['best'])
    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
    return tb, tl, float(MN.level(tb)), float(MN.level(tl))


def rows_of(step, v, tag):
    f = C.OUT / 'sl_runs' / 'n0526' / step / f'{B.fname(v)}{tag}.jsonl'
    if not f.exists():                                # own map: the run before the code-frame correction (unaffected)
        f = f.with_name(f'{B.fname(v)}_s.jsonl')
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


LEVEL = 3.0


def accept(rows, tb, tl):
    s, g, has = MN.sg(rows)
    with np.errstate(all='ignore'):
        S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
    return has & (S >= LEVEL) & (G >= LEVEL), s, g


def cmd_who(a):
    ans = {}
    lev = {}
    data = {}
    for des, (v, tag) in RUNS.items():
        tb, tl, th, de = model(des)
        lev[des] = (th, de)
        rows = rows_of('x100', v, tag)
        acc, s, g = accept(rows, tb, tl)
        data[des] = {r['frame']: (si, gi) for r, si, gi in zip(rows, s, g)}
        ans[des] = [r['frame'] for r, ok in zip(rows, acc) if ok]
    frames = sorted({f for v in ans.values() for f in v})
    print('levels of rule A (count theta / lead delta):', {k: (round(x, 1), round(y, 1)) for k, (x, y) in lev.items()})
    print('answering out-of-map queries:', ans)
    for fr in frames:
        print(f'frame {fr}: ' + '; '.join(f'{d}: count {data[d][fr][0]:.1f}, lead {data[d][fr][1]:.1f}' for d in RUNS))
    # where the answering pose sits in the stored groups of every design (votes of the groups, test2 scores)
    allrows = {d: {r['frame']: r for r in rows_of('x100', v, t)} for d, (v, t) in RUNS.items()}
    for des, frs in ans.items():
        for fr in frs:
            r = allrows[des][fr]
            est = np.asarray(r['est']).reshape(4, 4)[:3, 3]
            print(f'{des} frame {fr}: answer at {np.round(est, 1).tolist()}, candidates {r["counts"].get("candidates")}, '
                  f'kept {r["counts"].get("candidates_kept")}')
            for d in RUNS:
                q = allrows[d][fr]
                g = np.asarray(q['g_t'])
                dist = np.linalg.norm(g[:, :2] - est[:2], axis=1)
                print(f'    {d}: rank of that place in the stored groups {np.flatnonzero(dist < 5).tolist()}, '
                      f'votes {q["g_votes"][:6]}, test2 scores {np.round(q["lm_score"], 1).tolist()}')


def cmd_judge(a):
    global LEVEL
    LEVEL = a.level
    tb, tl, th, de = model(a.null)
    if a.null2:
        tb2, tl2, th2, de2 = model(a.null2)
    out = []
    for st in a.steps.split(','):
        rows = rows_of(st, a.variant, a.tag)
        acc, s, g = accept(rows, tb, tl)
        if a.null2:
            acc2, _, _ = accept(rows, tb2, tl2)
            acc &= acc2                       # the larger of the two levels on the count and on the lead
        if st.startswith('x'):
            out.append(f'{st}: {int(acc.sum())} out-of-map answers')
        else:
            c = d2.classify('n0526', rows, acc)
            out.append(f"{st}: {c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}")
    if a.level != 3.0:
        th, de = float(MN.level(tb, eps=10 ** -a.level)), float(MN.level(tl, eps=10 ** -a.level))
    lv = f'level 1e-{a.level:g}: {th:.1f} / {de:.1f}' + (f' and {th2:.1f} / {de2:.1f}' if a.null2 else '')
    print(f'{a.variant}{a.tag} with {a.null}' + (f' + {a.null2}' if a.null2 else '') + f' ({lv}): ' + '; '.join(out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('who')
    p = sp.add_parser('judge')
    p.add_argument('--variant', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--null', required=True)
    p.add_argument('--null2', default='')
    p.add_argument('--steps', default='own,100,x100')
    p.add_argument('--level', type=float, default=3.0, help='-log10 of the tail level (rule A: 3)')
    a = ap.parse_args()
    {'who': cmd_who, 'judge': cmd_judge}[a.cmd](a)


if __name__ == '__main__':
    main()
