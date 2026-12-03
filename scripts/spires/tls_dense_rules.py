"""Round 9: ORACLE table and decision rules of the dense check (tls_dense.py table / apply; section 18).

Labels (evaluation only): class of a hypothesis against the truth (found: within 2 m and 5 deg; wrong place: beyond
15 m; near: between); control: every hypothesis of a query against the map of another site.

Decision rules (the reported pose is the pose of the accepted hypothesis, unchanged):
  a   the vote order stays: accept the first hypothesis if the bound of the reference rule holds, its score s >= theta
      and s - (best score of the hypotheses farther than 5 m from it) >= delta (replaces the ratio)
  b   the score re-ranks the top K: accept the best-scored hypothesis if its vote bound holds (no local term), s >=
      theta and s - (best score farther than 5 m) >= delta
  c   reference rule, or rule a
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import tls_dense as D
import tls_e2e as E

B = E.B
THETAS = [round(x, 3) for x in np.arange(0.20, 0.951, 0.05)]
DELTAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
RULES = ('a', 'b', 'c')
FAR = 5.0
MARGIN = 0.1                         # selection with a margin (declared after the first leave-one-out run)
SELECT = ('max', 'margin')


def _cls(R, t, Rlev, Tg):
    c, te, re = E._class(E._pose_scan(dict(R=np.asarray(R).tolist(), t=np.asarray(t).tolist(), Rlev=np.asarray(Rlev))),
                         Tg)
    return c


def load(split: str, tag: str = '', cloud: str = 'sub', spec: str = 'objects', groups: int = 8):
    """Per form: list of query dicts with the hypotheses (pose, count, bound, class) and their scores."""
    T = B.truth()
    out = {}
    st = D.stem(split, spec, groups, cloud)
    for form in ('B', 'Bc'):
        H = pd.read_pickle(D.DENSE / f'{st}_{form}_hyps{tag}.pkl')
        S = pd.read_pickle(D.DENSE / f'{st}_{form}_dense{tag}.pkl')
        S = S[S['cloud'] == cloud] if 'cloud' in S else S
        sc = {(u, int(k)): r for u, k, r in zip(S['uid'], S['k'], S.to_dict('records'))}
        qs = []
        for r in H.to_dict('records'):
            q = dict(uid=r['uid'], sequence=r['sequence'], env=r['env'], ref=bool(r['accepted']), n=r['n'], k=0)
            if isinstance(r.get('t'), np.ndarray):
                k = len(r['t'])
                q.update(k=k, t=r['t'], count=r['count'], bound=r['bound'], bound_ok=r['bound_ok'],
                         ratio_ok=r['ratio_ok'],
                         cls=np.array(['control'] * k) if form == 'Bc' else
                         np.array([_cls(r['R'][i], r['t'][i], r['Rlev'], T[r['uid']]) for i in range(k)]),
                         sc=[sc[(r['uid'], i)] for i in range(k)])
            qs.append(q)
        out[form] = qs
    return out


def score_of(s: dict, key) -> float:
    """key = (kind, tau index, range index, subset index) or ('fs_viol',) / ('fs_agree',)."""
    if key[0] in ('s1', 's1tol'):
        return float(s[key[0]][key[1], key[2], key[3]])
    return float(s[key[0]]) if np.isfinite(s[key[0]]) else 0.0


def scores(q: dict, key) -> np.ndarray:
    c = q.setdefault('cache', {})
    if key not in c:
        c[key] = np.array([score_of(x, key) for x in q['sc']])
    return c[key]


def decide(q: dict, rule: str, key, theta: float, delta: float):
    """Index of the accepted hypothesis or None."""
    if q['k'] == 0:
        return None
    s = scores(q, key)
    if rule in ('a', 'c'):
        if rule == 'c' and q['ref']:
            return 0
        i = 0
        if not q['bound_ok']:
            return None
    else:
        i = int(np.argmax(s))
        if not q['bound'][i] < np.log10(0.01):
            return None
    d = np.hypot(*(q['t'][:, :2] - q['t'][i, :2]).T)
    rival = s[d > FAR].max() if (d > FAR).any() else 0.0
    return i if (s[i] >= theta and s[i] - rival >= delta) else None


def outcome(data, rule, key, theta, delta, keep=None):
    o = dict(found=0, near=0, wrong=0, control=0, found_in=0, found_out=0, near_in=0, near_out=0, wrong_in=0,
             wrong_out=0)
    for form, qs in data.items():
        for q in qs:
            if keep is not None and not keep(q):
                continue
            i = decide(q, rule, key, theta, delta)
            if i is None:
                continue
            if form == 'Bc':
                o['control'] += 1
                continue
            c = q['cls'][i]
            o[c] += 1
            o[f"{c}_{'in' if q['env'] == 'indoor' else 'out'}"] += 1
    return o


def choose(data, rule, key, keep=None):
    """(theta, delta) at 0 wrong places and 0 control answers: among the settings with at least 99% of the most
    found answers, the strictest (largest theta, then largest delta), for a margin to the first false answer."""
    ok = []
    for th in THETAS:
        for de in DELTAS:
            o = outcome(data, rule, key, th, de, keep)
            if o['wrong'] == 0 and o['control'] == 0:
                ok.append((th, de, o['found']))
    if not ok:
        return None
    mx = max(f for _, _, f in ok)
    return max([x for x in ok if x[2] >= 0.99 * mx], key=lambda x: (x[0], x[1]))[:2]


def choose_margin(data, rule, key, keep=None, margin=None):
    """(theta, delta) with a margin: theta = the smallest grid value at least ``margin`` above the highest score of a
    wrong or control hypothesis that the rule could accept (training sequences); delta = the value with the most
    found answers at 0 wrong places and 0 control answers (ties: the largest)."""
    margin = MARGIN if margin is None else margin
    hi = first_false(data, rule, key, np.inf, 0.0, keep)[0]
    for th in [t for t in THETAS if t >= hi + margin]:
        ok = [(de, outcome(data, rule, key, th, de, keep)) for de in DELTAS]
        ok = [(de, o['found']) for de, o in ok if o['wrong'] == 0 and o['control'] == 0]
        if ok:
            mx = max(f for _, f in ok)
            return th, max(de for de, f in ok if f == mx)
    return None


def first_false(data, rule, key, theta, delta, keep=None):
    """Smallest relaxation that admits a wrong place or a control answer: the largest theta (at delta) and the
    largest delta (at theta) at which one is accepted."""
    th_f, de_f = -np.inf, -np.inf
    for form, qs in data.items():
        for q in qs:
            if q['k'] == 0 or (keep is not None and not keep(q)):
                continue
            s = scores(q, key)
            if rule in ('a', 'c'):
                if rule == 'c' and q['ref']:
                    continue
                i = 0 if q['bound_ok'] else None
            else:
                i = int(np.argmax(s))
                i = i if q['bound'][i] < -2 else None
            if i is None or (form == 'B' and q['cls'][i] != 'wrong'):
                continue
            d = np.hypot(*(q['t'][:, :2] - q['t'][i, :2]).T)
            gap = s[i] - (s[d > FAR].max() if (d > FAR).any() else 0.0)
            if gap >= delta:
                th_f = max(th_f, s[i])
            if s[i] >= theta:
                de_f = max(de_f, gap)
    return th_f, de_f


KEYS = {}
for kind in ('s1', 's1tol'):
    for ti, tau in enumerate(D.TAUS):
        for ri, rg in enumerate(D.RANGES):
            for si, sub in enumerate(D.SUBSETS):
                KEYS[(kind, ti, ri, si)] = f"{kind} tau {tau} range {rg:g} m {sub}"
KEYS[('fs_agree',)] = 'free space: agree share'


def _label_first(q, form):
    return 'control' if form == 'Bc' else {'found': 'true', 'near': '2-15 m', 'wrong': 'false'}[q['cls'][0]]


def cmd_table(a):
    data = load(a.split, '_grow' if a.grow else '', a.clouds[0], a.spec, a.groups)
    L = [f"# Round 9: dense check ({a.split}, {a.spec}, {a.groups} groups, {'growing horizon' if a.grow else 'single view'}, "
         f"cloud {a.clouds[0]})", '']
    # ORACLE: separation of each score for the first hypothesis
    lab = []
    for form, qs in data.items():
        for q in qs:
            if q['k']:
                lab.append((_label_first(q, form), q))
    L += ['## ORACLE: score of the first hypothesis by its class (median (p10, p90)); true first above the highest '
          'false first and control first', '',
          '| score | true | 2-15 m | false (beyond 15 m) | control | highest false or control | true above it |',
          '|---|---|---|---|---|---|---|']
    rank = []
    for key, name in KEYS.items():
        v = {c: np.array([score_of(q['sc'][0], key) for c2, q in lab if c2 == c]) for c in
             ('true', '2-15 m', 'false', 'control')}
        hi = max(v['false'].max(initial=-1), v['control'].max(initial=-1))
        above = int((v['true'] > hi).sum())
        rank.append((above, key))
        L.append(f'| {name} | ' + ' | '.join(
            f"{np.median(x):.3f} ({np.percentile(x, 10):.3f}, {np.percentile(x, 90):.3f})" if len(x) else '-'
            for x in v.values()) + f' | {hi:.3f} | {above} |')
    L.append('')
    nt = sum(1 for c, _ in lab if c == 'true')
    L += [f"First hypotheses: true {nt}, 2-15 m {sum(1 for c, _ in lab if c == '2-15 m')}, false "
          f"{sum(1 for c, _ in lab if c == 'false')}, control {sum(1 for c, _ in lab if c == 'control')}.", '']
    best = sorted(rank, key=lambda x: -x[0])[:6]
    L += ['Scores with the most true first hypotheses above every false and control first: ' +
          '; '.join(f'{KEYS[k]} ({n})' for n, k in best) + '.', '']
    # true place in the top K but not first; re-ranked by the score
    key = a.key if a.key else best[0][1]
    lower = [q for q in data['B'] if q['k'] and q['cls'][0] != 'found' and (q['cls'] == 'found').any()]
    rr = sum(1 for q in lower if q['cls'][int(np.argmax([score_of(x, key) for x in q['sc']]))] == 'found')
    first_kept = sum(1 for q in data['B'] if q['k'] and q['cls'][0] == 'found' and
                     q['cls'][int(np.argmax([score_of(x, key) for x in q['sc']]))] == 'found')
    L += [f"True place in the top {D.K} but not first: {len(lower)}; the score ({KEYS[key]}) puts it first in {rr}. "
          f"True first hypotheses that stay first after the re-ranking: {first_kept} of {nt}.", '']
    # rules
    seqs = sorted({q['sequence'] for q in data['B']})
    L += [f'## Rules (score: {KEYS[key]}, and the same with the tolerance variant)', '',
          '| rule | score | theta, delta | found / near / wrong | indoor | outdoor | control answers | first false at '
          'theta, delta | leave-one-sequence-out: found / near / wrong, control | values in the folds |',
          '|---|---|---|---|---|---|---|---|---|---|']
    o = outcome(data, 'ref', None, 0, 0) if False else None
    ref = dict(found=0, near=0, wrong=0, control=0)
    for form, qs in data.items():
        for q in qs:
            if q['k'] and q['ref']:
                if form == 'Bc':
                    ref['control'] += 1
                else:
                    ref[q['cls'][0]] += 1
    L.append(f"| reference | - | - | {ref['found']} / {ref['near']} / {ref['wrong']} | | | {ref['control']} | - | - | - |")
    keys = [key, ('s1tol',) + tuple(key[1:])] if key[0] == 's1' else [key]
    for kk, sel in [(kk, sel) for kk in keys for sel in SELECT]:
        pick = choose if sel == 'max' else choose_margin
        for rule in RULES:
            v = pick(data, rule, kk)
            if v is None:
                L.append(f'| {rule} ({sel}) | {KEYS[kk]} | none at 0 wrong | | | | | | | |')
                continue
            o = outcome(data, rule, kk, *v)
            ff = first_false(data, rule, kk, *v)
            tot = dict(found=0, near=0, wrong=0, control=0)
            fv = []
            for s in seqs:
                vs = pick(data, rule, kk, keep=lambda q, s=s: q['sequence'] != s)
                fv.append('-' if vs is None else f'{vs[0]:g}/{vs[1]:g}')
                if vs is None:
                    continue
                ob = outcome(data, rule, kk, *vs, keep=lambda q, s=s: q['sequence'] == s)
                for k2 in tot:
                    tot[k2] += ob[k2]
            L.append(f"| {rule} ({sel}) | {KEYS[kk]} | {v[0]:g}, {v[1]:g} | {o['found']} / {o['near']} / {o['wrong']} | "
                     f"{o['found_in']} / {o['near_in']} / {o['wrong_in']} | {o['found_out']} / {o['near_out']} / "
                     f"{o['wrong_out']} | {o['control']} | {ff[0]:.3f}, {ff[1]:.3f} | {tot['found']} / {tot['near']} / "
                     f"{tot['wrong']}, {tot['control']} | {', '.join(fv)} |")
    L += ['', f'Folds: {", ".join(seqs)}.', '']
    txt = '\n'.join(L)
    name = f"r9report_{D.stem(a.split, a.spec, a.groups, a.clouds[0])}{'_grow' if a.grow else ''}.md"
    (E.E2E / name).write_text(txt)
    print(txt)


def cmd_apply(a):
    """The frozen rules (tls_dense.FROZEN: dicts with spec, groups, grow, rule, key, theta, delta) on a split."""
    if not D.FROZEN:
        raise SystemExit('no frozen rule (section 18.0)')
    L = [f'# Round 9: frozen dense rules on {a.split}', '',
         '| variant | rule | found / near / wrong | indoor | outdoor | control answers | reference rule (vote ratio) |',
         '|---|---|---|---|---|---|---|']
    cache = {}
    for f in D.FROZEN:
        v = (f['spec'], f['groups'], f['grow'])
        if v not in cache:
            cache[v] = load(a.split, '_grow' if f['grow'] else '', 'sub', f['spec'], f['groups'])
        data = cache[v]
        ref = dict(found=0, near=0, wrong=0, control=0)
        for form, qs in data.items():
            for q in qs:
                if q['k'] and q['ref']:
                    ref['control' if form == 'Bc' else q['cls'][0]] += 1
        o = outcome(data, f['rule'], tuple(f['key']), f['theta'], f['delta'])
        name = f"{f['spec']}, {f['groups']} groups, {'growing horizon' if f['grow'] else 'single view'}"
        L.append(f"| {name} | {f['rule']}, {KEYS[tuple(f['key'])]}, {f['theta']:g} / {f['delta']:g} | "
                 f"{o['found']} / {o['near']} / {o['wrong']} | {o['found_in']} / {o['near_in']} / {o['wrong_in']} | "
                 f"{o['found_out']} / {o['near_out']} / {o['wrong_out']} | {o['control']} | "
                 f"{ref['found']} / {ref['near']} / {ref['wrong']}, {ref['control']} |")
    txt = '\n'.join(L)
    (E.E2E / f'r9apply_{a.split}.md').write_text(txt)
    print(txt)
