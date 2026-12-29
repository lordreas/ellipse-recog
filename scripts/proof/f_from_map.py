"""Can the third test F take its level from the map, like S and G? (docs/proof/f_from_map.md). DEVELOPMENT data only.

  f_from_map.py run      every variant on every development row group; per-map view statistics; JSON + markdown

Variants (all in addition to S >= 3 and G >= 3; fixed before any count of this script was read):
  V0  no third test
  V1  F >= 3           (F = -log10[q (1 - ln q)], q = 10^-(S+O); same nominal level as S and G)
  V2  F >= 3.7         (current design; must give the stored rows exactly)
  V3  Fc >= 3          (Fc = -log10 P_F(F): P_F = the tail model of map_statistics (Lomax above the 90 % value) fitted
                        to F of the map's own views at their wrong pick; one eps = 1e-3 for all three tests)
  V4  O >= 3           (the object evidence as a test of its own, at the same eps; no combination)

Data read (development only; every file that also holds locked rows is filtered by set / sequence before any count):
  data/work/demos/final_f/rows/rt_ours_uf3.parquet, rt_ours_ufa3.parquet   rows of sets rt_short and rt_glen only
  data/work/demos/fp_audit/dev.pkl                                         development car drives (single scan;
                                                                           accumulated: two-test counts only)
  data/work/demos/fp_audit/obj/: views of the development maps with the object count (audit run, `split`), the
     query object counts of the development drives (dev__*Riverside03*, dev__*2012-05-26*, dev__*2012-08-20*), the
     loop-closure block maps of KITTI 03 04 07 09 10 13 15 16 18 and MulRan Riverside03
  data/work/demos/final_f/rt_stats/rt_{glen,short}_map_f3_accrw.npz        accumulated views (window exclusion)
Output: /media/leonard/T9/ellipse-recog/f_from_map/f_from_map.json and printed markdown tables. Evaluation side only:
nothing here reaches a method's localize; no engine run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.core import map_statistics as MS  # noqa: E402
LEVEL_F_HANDSET = 3.7   # hand-set level of F of 2026-12-24 (decision until 2026-12-29); only to reproduce old rows

MAIN = Path('/home/leonard/git/ellipse-recog')
FF = MAIN / 'data' / 'work' / 'demos' / 'final_f'
AUD = MAIN / 'data' / 'work' / 'demos' / 'fp_audit'
OBJ = AUD / 'obj'
OUT = Path('/media/leonard/T9/ellipse-recog/f_from_map')
EPS = MS.EPS
L3 = -np.log10(EPS)
VARIANTS = ('V0', 'V1', 'V2', 'V3', 'V4')
DEV_RT = {'rt_short': 'rt_short_map', 'rt_glen': 'rt_glen_map'}
RT_NAME = {'rt_short': 'short road', 'rt_glen': 'city route'}
DEV_KITTI = ('03', '04', '07', '09', '10', '13', '15', '16', '18')
DEV_MULRAN_LC = ('Riverside03',)
DEV_XS = {  # (query file, sequence, own, map views); obj_rule.DEVQ, development drives only
    'dev_mulran_xs': [('mulran_xs__runs__ours_uf__Riverside03_own.npy', 'Riverside03', True, 'ours_u_Riverside01'),
                      ('mulran_xs__runs__ours_uf__Riverside03_control.npy', 'Riverside03', False, 'ours_u_DCC01')],
    'dev_nclt': [('nclt_xs__runs__ours_uf__2012-05-26_own.npy', '2012-05-26', True, 'lm_test2'),
                 ('nclt_xs__runs__ours_uf__2012-08-20_own.npy', '2012-08-20', True, 'lm_test2'),
                 ('nclt_xs__runs__ours_uf__2012-05-26_control.npy', '2012-05-26', False, 'control_kitti00_lm_test2'),
                 ('nclt_xs__runs__ours_uf__2012-08-20_control.npy', '2012-08-20', False, 'control_kitti00_lm_test2')]}


# ---- map statistics ---------------------------------------------------------------------------------------------------
def views_of(paths, window=False):
    """best, lead, obj of every view (at its wrong pick) pooled over map-only files; the audit files carry the object
    count in `split[..., 1]`, the files of final_f in `obj`."""
    parts = []
    for p in paths:
        z = np.load(p)
        d = {k: z[k] for k in z.files}
        if 'obj' not in d:
            d['obj'] = d['split'][..., 1]
        v = MS.view_statistics(d, window=window)
        ok = np.isfinite(v['best'])
        parts.append(np.c_[v['best'][ok], v['lead'][ok], v['obj'][ok]])
    return np.vstack(parts)


class MapStat:
    """The three tail models of one map (count, lead, object count) and, for V3, the tail model of F over the views."""

    def __init__(self, name, v):
        self.name, self.V, self.v = name, len(v), v      # v: best, lead, obj of every view
        if not np.isfinite(v[:, 2]).all():
            raise ValueError(f'{name}: view without an object count')
        self.tb, self.tl, self.to = MS.tail_model(v[:, 0]), MS.tail_model(v[:, 1]), MS.tail_model(v[:, 2])
        self.Sv = -np.log10(MS.tail_p(v[:, 0], self.tb))
        self.Gv = -np.log10(MS.tail_p(v[:, 1], self.tl))
        self.Ov = -np.log10(MS.tail_p(v[:, 2], self.to))
        self.Fv = MS.fisher(self.Sv, self.Ov)
        self.tF = MS.tail_model(self.Fv)                 # V3: the same tail model, fitted to the views' F
        self.Fcv = self.Fc(self.Fv)
        self.levelF = float(MS.level(self.tF, EPS))      # the F value at which P_F reaches eps
        sv = np.corrcoef(pd.Series(v[:, 0]).rank(), pd.Series(v[:, 2]).rank())[0, 1]
        self.spearman = float(sv)

    def S(self, s):
        return -np.log10(MS.tail_p(s, self.tb))

    def O(self, o):
        return -np.log10(MS.tail_p(np.where(np.isfinite(o), o, -np.inf), self.to))

    def Fc(self, F):
        return -np.log10(MS.tail_p(F, self.tF))

    def pass_views(self):
        b = (self.Sv >= L3) & (self.Gv >= L3)
        return dict(V0=b, V1=b & (self.Fv >= 3.0), V2=b & (self.Fv >= LEVEL_F_HANDSET), V3=b & (self.Fcv >= L3),
                    V4=b & (self.Ov >= L3), F3=self.Fv >= 3.0, F37=self.Fv >= LEVEL_F_HANDSET, Fc3=self.Fcv >= L3,
                    O3=self.Ov >= L3)

    def summary(self):
        pv = self.pass_views()
        return dict(map=self.name, V=self.V, spearman_b_o=round(self.spearman, 3), levelF_V3=round(self.levelF, 3),
                    u_F=round(self.tF['u'], 3), sigma_F=round(self.tF['sigma'], 3), m_F=self.tF['m'],
                    **{f'views_{k}': int(x.sum()) for k, x in pv.items()})


_CACHE: dict = {}


def mapstat(name, paths, window=False):
    if name not in _CACHE:
        _CACHE[name] = MapStat(name, views_of(paths, window))
    return _CACHE[name]


# ---- row groups -------------------------------------------------------------------------------------------------------
def decide(acc2, S, G, O, F, Fc):
    """Answer of every variant; acc2 is the stored two-test answer (S >= 3, G >= 3)."""
    return dict(V0=acc2, V1=acc2 & (F >= 3.0 - 1e-12), V2=acc2 & (F >= LEVEL_F_HANDSET - 1e-12),
                V3=acc2 & (Fc >= L3 - 1e-12), V4=acc2 & (O >= L3 - 1e-12))


def rt_groups(checks):
    G = []
    x = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    x = x[x['set'].isin(list(DEV_RT))].reset_index(drop=True)          # filter: development routes only
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    a = a[a['set'].isin(list(DEV_RT))].reset_index(drop=True)
    for st, key in DEV_RT.items():
        # single scan: the audit's map views of the route map (the statistics of the stored S, O)
        m = mapstat(key, [OBJ / f'{key}_views.npz'])
        h = x[x['set'] == st]
        acc = h['acc'].to_numpy(bool)
        S, Gs, O, F = (h[c].to_numpy(float) for c in ('S', 'G', 'O', 'F'))
        chk = dict(group=f'RT {st} single', n=int(acc.sum()),
                   S_diff=float(np.nanmax(np.abs(m.S(h['s'].to_numpy(float))[acc] - S[acc]))),
                   O_diff=float(np.nanmax(np.abs(m.O(h['o'].to_numpy(float))[acc] - O[acc]))),
                   F_diff=float(np.nanmax(np.abs(MS.fisher(S, O)[acc] - F[acc]))),
                   V2_equals_stored=bool(np.array_equal(decide(acc, S, Gs, O, F, F)['V2'], h['acc3'].to_numpy(bool))))
        checks.append(chk)
        for dr in ('same', 'opposite'):
            k = (h['direction'] == dr).to_numpy()
            G.append(dict(name=f'RT {RT_NAME[st]}, {dr}, single', kind='rt', maps=[m] * int(k.sum()),
                          lab=h['lab'].to_numpy(object)[k], own=np.ones(int(k.sum()), bool), acc2=acc[k],
                          S=S[k], G=Gs[k], O=O[k], F=F[k], out=(h['d_map'].to_numpy(float) > 200)[k],
                          raw=h[['s', 'g', 'o']].to_numpy(float)[k],
                          ids=('single ' + h['seq'] + ' / ' + h['frame'].astype(str)).to_numpy()[k]))
        # accumulated query, A odometry: the accumulated map views of final_f (window exclusion)
        ma = mapstat(key + '_acc', [FF / 'rt_stats' / f'{key}_f3_accrw.npz'], window=True)
        h = a[a['set'] == st]
        acc = h['accept2'].to_numpy(bool)
        S, Gs, O, F = (h[c].to_numpy(float) for c in ('S', 'G', 'O', 'F'))
        chk = dict(group=f'RT {st} accumulated (A)', n=int(acc.sum()),
                   S_diff=float(np.nanmax(np.abs(ma.S(h['s'].to_numpy(float))[acc] - S[acc]))),
                   O_diff=float(np.nanmax(np.abs(ma.O(h['o'].to_numpy(float))[acc] - O[acc]))),
                   F_diff=float(np.nanmax(np.abs(MS.fisher(S, O)[acc] - F[acc]))),
                   V2_equals_stored=bool(np.array_equal(decide(acc, S, Gs, O, F, F)['V2'], h['accept3'].to_numpy(bool))))
        checks.append(chk)
        for dr in ('same', 'opposite'):
            k = (h['direction'] == dr).to_numpy()
            G.append(dict(name=f'RT {RT_NAME[st]}, {dr}, accumulated (A)', kind='rt', maps=[ma] * int(k.sum()),
                          lab=h['label2'].to_numpy(object)[k], own=np.ones(int(k.sum()), bool), acc2=acc[k],
                          S=S[k], G=Gs[k], O=O[k], F=F[k], out=(h['d_map'].to_numpy(float) > 200)[k],
                          raw=h[['s', 'g', 'o']].to_numpy(float)[k],
                          ids=('acc A ' + h['seq'] + ' / ' + h['i'].astype(str)).to_numpy()[k]))
    return G


def car_dev_groups(checks):
    """Development car drives, single scan: o from the audit's query files, the map of each query from its views."""
    d = pd.read_pickle(AUD / 'dev.pkl')
    G = []
    for st in ('dev_kitti', 'dev_mulran_lc', 'dev_mulran_xs', 'dev_nclt'):
        x = d[(d['set'] == st) & (d['row'] == 'ours_uf')].reset_index(drop=True)
        n = len(x)
        o = np.full(n, np.nan)
        maps = [None] * n
        if st in DEV_XS:
            for fn, seq, own, key in DEV_XS[st]:
                q = np.load(OBJ / ('dev__' + fn))
                oo = dict(zip(q[:, 0].astype(int), q[:, 6]))
                m = mapstat(key, [OBJ / f'{key}_views.npz'])
                sel = np.flatnonzero(((x['seq'] == seq) & (x['own'] == own)).to_numpy())
                for i in sel:
                    o[i] = oo.get(int(x['frame'][i]), np.nan)
                    maps[i] = m
        else:
            data, seqs = ('kitti', DEV_KITTI) if st == 'dev_kitti' else ('mulran', DEV_MULRAN_LC)
            assert set(x['seq'].unique()) == set(seqs), (st, x['seq'].unique())
            for seq in seqs:
                root = OBJ / 'lc' / data / seq
                assert (root / 'done').exists(), root
                blk = {int(p.name.split('_b')[-1][:3]): p for p in sorted(root.glob('*_views.npz'))}
                for qf in sorted(root.glob('q_b*.npy')):
                    b = int(qf.stem[3:])
                    paths = [p for k, p in blk.items() if k <= b]
                    m = mapstat(f'{data} {seq} b{b:03d}', paths)
                    if m.V < MS.MIN_VIEWS:
                        continue
                    q = np.load(qf)
                    oo = dict(zip(q[:, 0].astype(int), q[:, 6]))
                    sel = np.flatnonzero(((x['seq'] == seq) & x['own'] & x['frame'].isin(list(oo))).to_numpy())
                    for i in sel:
                        o[i] = oo[int(x['frame'][i])]
                        maps[i] = m
        S, Gs = x['S'].to_numpy(float), x['G'].to_numpy(float)
        ok = np.isfinite(x['s'].to_numpy(float))
        acc = ok & (S >= L3) & (Gs >= L3)
        miss = acc & (~np.isfinite(o) | np.array([mm is None for mm in maps]))
        if miss.any():
            raise ValueError(f'{st}: {int(miss.sum())} answered queries without an object count or map')
        O = np.array([mm.O(np.array([oi]))[0] if mm is not None else 0.0 for mm, oi in zip(maps, o)])
        F = MS.fisher(S, O)
        Sre = np.array([mm.S(np.array([si]))[0] if mm is not None else np.nan for mm, si in zip(maps, x['s'].to_numpy(float))])
        checks.append(dict(group=f'{st} single', n=int(acc.sum()), S_diff=float(np.nanmax(np.abs(Sre[acc] - S[acc]))),
                           O_diff=None, F_diff=None, V2_equals_stored=None))
        lab = x['lab_dev'].map({'true': 'found'}).fillna(x['lab_dev']).to_numpy(object)
        G.append(dict(name=f'{st} (single)', kind='car', maps=maps, lab=lab, own=x['own'].to_numpy(bool), acc2=acc,
                      S=S, G=Gs, O=O, F=F, out=np.zeros(n, bool),
                      raw=np.c_[x['s'].to_numpy(float), x['g'].to_numpy(float), o],
                      ids=(st + ' ' + x['seq'].astype(str) + ' / ' + x['frame'].astype(str)).to_numpy()))
    return G


def car_dev_acc_v0():
    """Development car drives, accumulated query: two-test counts only (no object count stored for these rows)."""
    d = pd.read_pickle(AUD / 'dev.pkl')
    res = {}
    for st in ('dev_kitti', 'dev_mulran_lc', 'dev_mulran_xs', 'dev_nclt'):
        x = d[(d['set'] == st) & (d['row'] == 'ours_ufa')]
        acc = x['acc'].to_numpy(bool)
        lab = x['lab_dev'].map({'true': 'found'}).fillna(x['lab_dev']).to_numpy(object)
        own = x['own'].to_numpy(bool)
        res[st] = dict(found=int((acc & own & (lab == 'found')).sum()), near=int((acc & own & (lab == 'near')).sum()),
                       wrong=int((acc & own & (lab == 'wrong')).sum()), refused=int((own & ~acc).sum()),
                       control=int((acc & ~own).sum()), n_own=int(own.sum()), n_control=int((~own).sum()))
    return res


# ---- tallies ----------------------------------------------------------------------------------------------------------
def evaluate(g):
    n = len(g['acc2'])
    Fc = np.array([m.Fc(np.array([f]))[0] if m is not None else np.nan for m, f in zip(g['maps'], g['F'])])
    lvl = np.array([m.levelF if m is not None else np.nan for m, f in zip(g['maps'], g['F'])])
    g['Fc'], g['levelF'] = Fc, lvl
    dec = decide(g['acc2'], g['S'], g['G'], g['O'], g['F'], np.where(np.isfinite(Fc), Fc, -np.inf))
    own, lab = g['own'], g['lab']
    out = {}
    for v, a in dec.items():
        out[v] = dict(found=int((a & own & (lab == 'found')).sum()), near=int((a & own & (lab == 'near')).sum()),
                      wrong=int((a & own & (lab == 'wrong')).sum()), refused=int((own & ~a).sum()),
                      control=int((a & ~own).sum()), out_of_map=int((a & own & g['out']).sum()))
    for v in VARIANTS:
        out[v]['found_lost'] = out['V0']['found'] - out[v]['found']
    fa = np.flatnonzero(g['acc2'] & ((lab == 'wrong') | ~own))
    false = [dict(group=g['name'], id=str(g['ids'][i]), S=round(float(g['S'][i]), 3), G=round(float(g['G'][i]), 3),
                  O=round(float(g['O'][i]), 3), F=round(float(g['F'][i]), 3), Fc=round(float(Fc[i]), 3),
                  levelF=round(float(lvl[i]), 3), margin_F=round(float(g['F'][i] - lvl[i]), 3),
                  map=g['maps'][i].name, out_of_map=bool(g['out'][i]),
                  answered={v: bool(dec[v][i]) for v in VARIANTS}) for i in fa]
    return dict(name=g['name'], n_own=int(own.sum()), n_control=int((~own).sum()), n_out=int(g['out'].sum()),
                counts=out), false


def cmd_run():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    groups = rt_groups(checks) + car_dev_groups(checks)
    res, false = [], []
    for g in groups:
        r, f = evaluate(g)
        res.append(r)
        false += f
    acc_v0 = car_dev_acc_v0()
    maps = [m.summary() for m in _CACHE.values()]
    # lc block maps: the last block of each sequence stands for the map (all its views); the range over the blocks
    # that answered a query is given separately
    used = {}
    for g in groups:
        for m, a in zip(g['maps'], g['acc2']):
            if m is not None and a:
                used.setdefault(m.name, 0)
                used[m.name] += 1
    json.dump(dict(checks=checks, groups=res, false=false, car_dev_acc_v0=acc_v0, maps=maps, used=used),
              open(OUT / 'f_from_map.json', 'w'), indent=1)

    print('## checks\n')
    for c in checks:
        print(c)
    print('\n## rows: found / near / wrong / refused; out-of-map answers; control answers; found lost against V0\n')
    print('| group | own | ' + ' | '.join(VARIANTS) + ' |')
    print('|---|---|' + '---|' * len(VARIANTS))
    for r in res:
        cells = []
        for v in VARIANTS:
            c = r['counts'][v]
            cells.append(f"{c['found']} / {c['near']} / {c['wrong']} / {c['refused']}; out {c['out_of_map']}; "
                         f"ctl {c['control']}; lost {c['found_lost']}")
        print(f"| {r['name']} | {r['n_own']} (+{r['n_control']} ctl, {r['n_out']} out) | " + ' | '.join(cells) + ' |')
    print('\n## car development, accumulated (V0 only)\n')
    for k, v in acc_v0.items():
        print(k, v)
    print('\n## false answers of the two-test rule\n')
    print('| group | query | S | G | O | F | level of F (V3) | F - level | Fc | answered V1 V2 V3 V4 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for f in sorted(false, key=lambda f: -f['margin_F']):
        print(f"| {f['group']} | {f['id']} | {f['S']:.2f} | {f['G']:.2f} | {f['O']:.2f} | {f['F']:.2f} | "
              f"{f['levelF']:.2f} | {f['margin_F']:+.2f} | {f['Fc']:.2f} | "
              + ' '.join('y' if f['answered'][v] else '-' for v in VARIANTS[1:]) + ' |')
    print('\n## maps\n')
    keys = ['map', 'V', 'spearman_b_o', 'levelF_V3', 'u_F', 'sigma_F', 'm_F', 'views_V0', 'views_V1', 'views_V2',
            'views_V3', 'views_V4', 'views_F3', 'views_F37', 'views_Fc3', 'views_O3']
    print('| ' + ' | '.join(keys) + ' | answered queries (two tests) |')
    print('|' + '---|' * (len(keys) + 1))
    for s in maps:
        print('| ' + ' | '.join(str(s[k]) for k in keys) + f" | {used.get(s['map'], 0)} |")
    summary(maps, used)
    print('\n## development totals: found / near / wrong / out-of-map answers / control answers; found lost against V0\n')
    print('| row | ' + ' | '.join(VARIANTS) + ' |')
    print('|---|' + '---|' * len(VARIANTS))
    for row in ('single', 'accumulated'):
        cells = []
        for v in VARIANTS:
            t = {k: sum(r['counts'][v][k] for r in res if row in r['name'])
                 for k in ('found', 'near', 'wrong', 'out_of_map', 'control', 'found_lost')}
            cells.append(f"{t['found']} / {t['near']} / {t['wrong']} / {t['out_of_map']} / {t['control']}; "
                         f"lost {t['found_lost']}")
        print(f'| {row} | ' + ' | '.join(cells) + ' |')


def summary(maps, used):
    """One line per map: loop-closure block maps folded into one line per sequence (last block = all views; the
    level of F over the blocks that answered a query, weighted by nothing: min / median / max). Pooled view shares."""
    lines, pool = [], []
    lc = {}
    for s in maps:
        parts = s['map'].split()
        if len(parts) == 3 and parts[2].startswith('b'):
            lc.setdefault(f'{parts[0]} {parts[1]}', []).append(s)
        else:
            lines.append(dict(name=s['map'], last=s, lv=[s['levelF_V3']] if used.get(s['map']) else []))
    for k, L in lc.items():
        L = sorted(L, key=lambda s: s['map'])
        lines.append(dict(name=k + f' ({len(L)} block maps)', last=L[-1],
                          lv=[s['levelF_V3'] for s in L if used.get(s['map'])]))
    print('\n## per map: level of F implied by V3, and map views that pass (last block for loop closure)\n')
    print('| map | views | Spearman(b, o) | level of F (V3) | level range over answering block maps | '
          'pass V0 | V1 | V2 | V3 | V4 | F >= 3 | F >= 3.7 | Fc >= 3 | O >= 3 | eps x views |')
    print('|' + '---|' * 15)
    tot = {k: 0 for k in ('V', 'views_V0', 'views_V1', 'views_V2', 'views_V3', 'views_V4', 'views_F3', 'views_F37',
                          'views_Fc3', 'views_O3')}
    for ln in lines:
        s = ln['last']
        for k in tot:
            tot[k] += s[k]
        rng = (f"{min(ln['lv']):.2f} / {np.median(ln['lv']):.2f} / {max(ln['lv']):.2f}" if len(ln['lv']) > 1
               else (f"{ln['lv'][0]:.2f}" if ln['lv'] else 'no answer'))
        print(f"| {ln['name']} | {s['V']} | {s['spearman_b_o']:.2f} | {s['levelF_V3']:.2f} | {rng} | {s['views_V0']} | "
              f"{s['views_V1']} | {s['views_V2']} | {s['views_V3']} | {s['views_V4']} | {s['views_F3']} | "
              f"{s['views_F37']} | {s['views_Fc3']} | {s['views_O3']} | {EPS * s['V']:.1f} |")
    print(f"| all ({len(lines)} maps) | {tot['V']} | | | | {tot['views_V0']} | {tot['views_V1']} | {tot['views_V2']} | "
          f"{tot['views_V3']} | {tot['views_V4']} | {tot['views_F3']} | {tot['views_F37']} | {tot['views_Fc3']} | "
          f"{tot['views_O3']} | {EPS * tot['V']:.1f} |")
    json.dump(dict(lines=[dict(name=ln['name'], levels=ln['lv'], **ln['last']) for ln in lines], total=tot),
              open(OUT / 'maps_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    {'run': cmd_run}[sys.argv[1]]()
