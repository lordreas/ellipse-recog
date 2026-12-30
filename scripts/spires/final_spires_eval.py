"""Evaluation of the final design on Oxford Spires (docs/spires_final.md): the decision from the map's own views,
applied offline to the engine outputs of final_spires.py (S >= 3, G >= 3, Fc >= 3; reference implementation
MapStat / decide of scripts/proof/f_from_map.py on branch exp/f-from-map, copied here), the scoring of 2026-12-29,
the stored baseline rows scored the same way, and the diagnosis (tuning and validation only). The only reader of the
ground truth besides the stored baseline evaluation.

  table        every table (stdout and /media/leonard/T9/ellipse-recog/spires_final/tables/)
  table --bod  also the Bodleian Library rows (opened site; printed last)

Scoring: true positive = answer within 2 m and 5 deg of the truth; every other answer is a false positive; wrong
place = false positive with a position error above 15 m; a query against the map of another site is a control
(every answer false). Recall at 100 % precision: score min(S, G, Fc), own and control queries together.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_spires as FS  # noqa: E402

B, E = FS.B, FS.E
from ellipse_recog.core import map_statistics as MS  # noqa: E402

L3 = -np.log10(MS.EPS)
LEVEL_F_HANDSET = 3.7   # hand-set level of F of 2026-12-24 (decision until 2026-12-29); only to reproduce old rows
OUT = FS.SF / 'tables'
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
SITE_NAME = {B.CC: 'Christ Church', B.KC: 'Keble College', B.OQ: 'Observatory Quarter', FS.BL: 'Bodleian Library'}
BASELINES = [('bevplace_ft', 'BEVPlace++ fine-tuned'), ('kiss_cpp', 'KISS-Matcher'), ('egonn_ft', 'EgoNN fine-tuned'),
             ('btc@g03', 'BTC'), ('std@s3', 'STD'), ('sc', 'Scan Context')]
SEQ_BASELINES = [('kiss_cpp:dense20', 'KISS-Matcher, accumulated 20 m'), ('bevplace:dense10',
                                                                          'BEVPlace++ (public), accumulated 10 m'),
                 ('sc:acc60', 'Scan Context, accumulated 60 m')]


# ---- map statistics (f_from_map.MapStat, with the window of the virtual walk for accumulated views) -----------------
def view_statistics_walk(z):
    """MS.view_statistics(window=True) with the window of the TLS virtual walk (final_spires.walk_windows): the
    hypotheses within the exclusion radius of the view or of any of its earlier views are dropped."""
    best, lead, objp = [], [], []
    kf, win = z['kf'], z['window']
    for j, sc, t, p, oc in zip(z['view'], z['score'], z['t'], z['pos'], z['obj']):
        w = kf[[int(j)] + [int(k) for k in win[int(j)] if k >= 0]][:, :2]
        dw = np.min(np.hypot(t[:, None, 0] - w[None, :, 0], t[:, None, 1] - w[None, :, 1]), axis=1)
        ok = np.isfinite(sc) & (dw > MS.EXCLUSION_RADIUS)
        s, tt, oo = sc[ok][:MS.CANDIDATES], t[ok][:MS.CANDIDATES], oc[ok][:MS.CANDIDATES]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), objp.append(np.nan)
            continue
        i = int(np.argmax(s))
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > MS.OTHER_PLACE
        o[i] = False
        best.append(s[i]), lead.append(s[i] - (s[o].max() if o.any() else 0.0)), objp.append(oo[i])
    return dict(best=np.array(best), lead=np.array(lead), obj=np.array(objp))


class MapStat:
    """The three tail models of one map (count, lead, object count) and the tail model of F over the views (Fc)."""

    def __init__(self, name, z, window):
        self.name, self.n_views = name, int(z['n_views'])
        v = view_statistics_walk(z) if window else MS.view_statistics(z)
        ok = np.isfinite(v['best'])
        self.V = int(ok.sum())
        b, l, o = v['best'][ok], v['lead'][ok], v['obj'][ok]
        if not np.isfinite(o).all():
            raise ValueError(f'{name}: view without an object count')
        self.tb, self.tl, self.to = MS.tail_model(b), MS.tail_model(l), MS.tail_model(o)
        self.Sv = -np.log10(MS.tail_p(b, self.tb))
        self.Gv = -np.log10(MS.tail_p(l, self.tl))
        self.Ov = -np.log10(MS.tail_p(o, self.to))
        self.Fv = MS.fisher(self.Sv, self.Ov)
        self.tF = MS.tail_model(self.Fv)
        self.Fcv = self.Fc(self.Fv)
        self.levelF = float(MS.level(self.tF, MS.EPS))
        self.min_views = MS.MIN_VIEWS_ACC if window else MS.MIN_VIEWS

    def S(self, s):
        return -np.log10(MS.tail_p(s, self.tb))

    def G(self, g):
        return -np.log10(MS.tail_p(g, self.tl))

    def O(self, o):
        return -np.log10(MS.tail_p(np.where(np.isfinite(o), o, -np.inf), self.to))

    def Fc(self, F):
        return -np.log10(MS.tail_p(F, self.tF))

    def summary(self):
        b = (self.Sv >= L3) & (self.Gv >= L3)
        return dict(map=self.name, views=self.V, level_s=round(float(MS.level(self.tb)), 2),
                    level_g=round(float(MS.level(self.tl)), 2), level_F=round(self.levelF, 2),
                    u_b=round(self.tb['u'], 2), u_l=round(self.tl['u'], 2), u_o=round(self.to['u'], 2),
                    views_two_tests=int(b.sum()), views_all_three=int((b & (self.Fcv >= L3)).sum()),
                    views_Fc=int((self.Fcv >= L3).sum()))


_MS: dict = {}


def mapstat(site, cloud, mode):
    k = (site, cloud, mode)
    if k not in _MS:
        z = dict(np.load(FS.STATS / f'{site}_{cloud}_{mode}.npz'))
        _MS[k] = MapStat(f'{site} {cloud} {mode}', z, mode == 'acc')
    return _MS[k]


def decide(d: pd.DataFrame) -> pd.DataFrame:
    """S, G, O, F, Fc and the answers of every row (decision applied offline; the engine run stores s, g, o)."""
    d = d.copy()
    for c in ('S', 'G', 'O', 'F', 'Fc'):
        d[c] = np.nan
    for (ms, cloud, mode), g in d.groupby(['map_site', 'cloud', 'mode']):
        st = mapstat(ms, cloud, mode)
        s, gg, o = (g[c].to_numpy(float) for c in ('s', 'g', 'o'))
        S, G, O = st.S(np.where(np.isfinite(s), s, -np.inf)), st.G(np.where(np.isfinite(gg), gg, -np.inf)), st.O(o)
        F = MS.fisher(S, O)
        d.loc[g.index, 'S'], d.loc[g.index, 'G'], d.loc[g.index, 'O'] = S, G, O
        d.loc[g.index, 'F'], d.loc[g.index, 'Fc'] = F, st.Fc(F)
        if st.V < st.min_views:
            d.loc[g.index, ['S', 'G']] = 0.0
    fin = np.isfinite(d['s'])
    two = fin & (d['S'] >= L3) & (d['G'] >= L3)
    if (two & ~np.isfinite(d['o'])).any():
        raise ValueError('queries pass S and G without an object count')
    d['ans2'] = two
    d['ans'] = two & (d['Fc'] >= L3)
    d['ans37'] = two & (d['F'] >= LEVEL_F_HANDSET)
    d['score'] = np.where(fin, np.minimum(np.minimum(d['S'], d['G']), d['Fc']), -np.inf)
    return d


# ---- ground truth (evaluation only) -------------------------------------------------------------------------------
_T = None


def truth():
    global _T
    if _T is None:
        _T = B.truth()
        z = np.load(FS.FAIR / 'truth.npz')
        _T.update(dict(zip(z['uid'].tolist(), z['T'])))
    return _T


def errors(d: pd.DataFrame) -> pd.DataFrame:
    from ellipse_recog.geometry import pose_errors
    T = truth()
    te, re = [], []
    for r in d.itertuples():
        a, b = pose_errors(r.T, T[r.uid]) if r.T is not None else (np.nan, np.nan)
        te.append(a), re.append(b)
    d = d.copy()
    d['te'], d['re'] = te, re
    d['own'] = d['form'] == 'own'
    d['tp_pose'] = (d['te'] <= FOUND_M) & (d['re'] <= FOUND_DEG) & d['own']
    return d


def load(split, cloud, mode) -> pd.DataFrame:
    return errors(decide(pd.read_pickle(FS.RES / f'{split}_{cloud}_{mode}.pkl')))


# ---- tables ------------------------------------------------------------------------------------------------------
def counts(own: pd.DataFrame, ans: str, ctl: pd.DataFrame | None, ctl_main: pd.DataFrame | None = None) -> dict:
    a = own[ans]
    tp = a & own['tp_pose']
    fp = a & ~own['tp_pose']
    wr = fp & (own['te'] > WRONG_M)
    out = dict(queries=len(own), tp=int(tp.sum()), fp=int(fp.sum()), wrong=int(wr.sum()), none=int((~a).sum()))
    if ctl is not None:
        out['ctl'] = int(ctl[ans].sum())
        out['ctl_n'] = len(ctl)
    if ctl_main is not None:
        out['ctl1'] = int(ctl_main[ans].sum())
        out['ctl1_n'] = len(ctl_main)
    return out


def r100(score_own, tp_own, score_ctl, n_own) -> float:
    """Recall at 100 % precision: true positives with a score above the highest score of any false positive
    (an own query with a pose that is not a true positive, or a control query)."""
    so = np.asarray(score_own, float)
    tp = np.asarray(tp_own, bool)
    bad = np.r_[so[~tp], np.asarray(score_ctl, float)]
    bad = bad[np.isfinite(bad)]
    thr = bad.max() if len(bad) else -np.inf
    return 100.0 * float(((so > thr) & tp & np.isfinite(so)).sum()) / max(n_own, 1)


def fmt(c: dict) -> str:
    s = f"{c['queries']:,} | {c['tp']:,} | {c['fp']} | {c['wrong']} | {c['none']:,}"
    if 'ctl' in c:
        s += f" | {c['ctl']} of {c['ctl_n']:,}"
    return s


def ours_table(d: pd.DataFrame, name: str, ans='ans', sites=FS.DEV) -> list[str]:
    own, ctl = d[d['own']], d[~d['own']]
    lines = []
    for site in (*sites, None):
        o = own if site is None else own[own['site'] == site]
        c = ctl if site is None else ctl[ctl['site'] == site]
        cm = c[c['form'] == 'Bc'] if 'Bc' in set(c['form']) else None
        k = counts(o, ans, c, cm)
        sc = r100(o['score'], o['tp_pose'], c['score'], len(o))
        ctl1 = f"{k['ctl1']} of {k['ctl1_n']:,}" if 'ctl1' in k else '-'
        lines.append(f"| {name} | {SITE_NAME.get(site, 'total')} | {fmt(k)} | {ctl1} | {sc:.1f} |")
    return lines


HDR = ('| Row | Site | queries | TP | FP | wrong place | no answer | control answers (all control maps) | control '
       'answers (map of tls_e2e.OTHER, as the baselines) | R100 % |\n|---|---|---|---|---|---|---|---|---|---|')


def baseline_frame(split, m, cloud, form):
    import evaluate as EV
    d = EV.load(split, m, cloud, form)
    if d is None:
        return None
    return EV.score_rows(d)


def baseline_rows(split: str, cloud: str, rows=BASELINES) -> tuple[list[str], list[str]]:
    sys.path.insert(0, str(FS.REPO / 'scripts' / 'spires_baselines'))
    import evaluate as EV
    thr = json.loads(EV.THR.read_text())
    lines, missing = [], []
    for m, nm in rows:
        base, _, acc = m.partition(':')
        key = f"{base}{':' + acc if acc else ''}_{cloud}"
        own, ctl = baseline_frame(split, m, cloud, 'own'), baseline_frame(split, m, cloud, 'control')
        if own is None or key not in thr:
            missing.append(f'{nm} ({cloud}, {split})')
            continue
        t = thr[key]['threshold']
        for x in (own, ctl):
            if x is not None:
                x['ansb'] = x['has'] & (x['score'] > t)
        own['te'] = own['te'].astype(float)
        own['tp_pose'] = (own['te'] <= FOUND_M) & (own['re'] <= FOUND_DEG)
        for site in (*FS.DEV, None):
            o = own if site is None else own[own['site'] == site]
            c = None if ctl is None else (ctl if site is None else ctl[ctl['site'] == site])
            k = counts(o, 'ansb', c)
            sc = r100(np.where(o['has'], o['score'], np.nan), o['tp_pose'],
                      [] if c is None else np.where(c['has'], c['score'], np.nan), len(o))
            lines.append(f"| {nm} | {SITE_NAME.get(site, 'total')} | {fmt(k)} | - | {sc:.1f} |")
    return lines, missing


# ---- diagnosis (tuning and validation only) ------------------------------------------------------------------------
def found_again(d: pd.DataFrame) -> pd.DataFrame:
    """ORACLE: share of the query landmarks of the current 1 s submap (per type) with a map landmark of the same type
    within 0.3 m (the radius of the count check) and 1 m (the bench) at the true pose; true place in the top 5 and in
    the list of 50; tilt error of the IMU levelling against the truth."""
    from scipy.spatial import cKDTree
    T = truth()
    trees = {}
    for site in FS.DEV:
        z = np.load(FS.map_dir(site, 'sub') / 'landmarks.npz')
        trees[site] = {tg: cKDTree(z['xyz'][z['tag'] == tg]) for tg in (0, 1)}
    out = []
    for r in d.itertuples():
        x, _, _, tg = FS.lm_raw('sub', r.uid)
        Tg = T[r.uid]
        xs = x @ Tg[:3, :3].T + Tg[:3, 3]
        rec = dict(uid=r.uid)
        for t, nm in ((0, 'obj'), (1, 'cor')):
            k = tg == t
            if k.sum():
                dd, _ = trees[r.site][t].query(xs[k], k=1)
                rec[f'fa03_{nm}'], rec[f'fa10_{nm}'] = float((dd <= 0.3).mean()), float((dd <= 1.0).mean())
            else:
                rec[f'fa03_{nm}'] = rec[f'fa10_{nm}'] = np.nan
        p = Tg[:3, 3]
        rec['in5'] = bool(r.lm_t is not None and (np.linalg.norm(np.asarray(r.lm_t) - p, axis=1) <= FOUND_M).any())
        rec['in50'] = bool(r.group_t is not None and (np.linalg.norm(np.asarray(r.group_t) - p, axis=1)
                                                      <= FOUND_M).any())
        up = np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up']
        tz = Tg[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        rec['tilt_deg'] = float(np.degrees(np.arccos(np.clip(up @ tz / np.linalg.norm(up), -1, 1))))
        # the lead's competitor: best other place (more than 5 m from the pick) among the top 5
        if r.lm_t is not None and r.pick is not None:
            t5 = np.asarray(r.lm_t)
            sc = np.asarray(r.lm_score, float)
            far = np.hypot(*(t5[:, :2] - t5[r.pick, :2]).T) > MS.OTHER_PLACE
            far[r.pick] = False
            rec['d_comp'] = float(np.hypot(*(t5[np.flatnonzero(far)[np.argmax(sc[far])], :2] - t5[r.pick, :2])))\
                if far.any() else np.nan
        else:
            rec['d_comp'] = np.nan
        out.append(rec)
    return d.merge(pd.DataFrame(out), on='uid', how='left')


def cause(r) -> str:
    """Class of an own query that is not a true positive."""
    if r.ans:
        return 'FP: wrong place' if r.te > WRONG_M else 'FP: near (2-15 m or > 5 deg)'
    if not r.in50:
        return 'no answer: true place not in the list of 50'
    if not r.tp_pose:
        return 'no answer: true place in the list, another place picked'
    if r.S < L3:
        return 'no answer: right pick, count test S fails'
    if r.G < L3:
        return 'no answer: right pick, S passes, lead test G fails'
    return 'no answer: right pick, S and G pass, third test Fc fails'


def diagnosis(d: pd.DataFrame, title: str) -> list[str]:
    own = found_again(d[d['own']].copy())
    own['cls'] = [('TP' if (r.ans and r.tp_pose) else cause(r)) for r in own.itertuples()]
    L = [f'### {title}', '']
    # classes by environment and site
    tab = own.groupby(['cls', 'env']).size().unstack(fill_value=0)
    L.append('| class | indoor | outdoor | total |')
    L.append('|---|---|---|---|')
    for c, r in tab.iterrows():
        L.append(f"| {c} | {r.get('indoor', 0)} | {r.get('outdoor', 0)} | {int(r.sum())} |")
    L.append(f"| all | {int((own.env == 'indoor').sum())} | {int((own.env == 'outdoor').sum())} | {len(own)} |")
    L.append('')
    tab = own.groupby(['cls', 'site']).size().unstack(fill_value=0)
    L.append('| class | ' + ' | '.join(SITE_NAME[s] for s in tab.columns) + ' |')
    L.append('|---' * (len(tab.columns) + 1) + '|')
    for c, r in tab.iterrows():
        L.append(f'| {c} | ' + ' | '.join(str(int(r[s])) for s in tab.columns) + ' |')
    L.append('')
    # quantities per class
    L.append('| class | n | objects (median) | corners (median) | found again 0.3 m obj / cor | found again 1 m obj / '
             'cor | in top 5 % | in list of 50 % | tilt error deg (median / p95) |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for c, g in own.groupby('cls'):
        L.append(f"| {c} | {len(g)} | {g.n_obj.median():.0f} | {g.n_cor.median():.0f} | "
                 f"{g.fa03_obj.median():.2f} / {g.fa03_cor.median():.2f} | {g.fa10_obj.median():.2f} / "
                 f"{g.fa10_cor.median():.2f} | {100 * g.in5.mean():.0f} | {100 * g.in50.mean():.0f} | "
                 f"{g.tilt_deg.median():.2f} / {g.tilt_deg.quantile(0.95):.2f} |")
    L.append('')
    for env, g in own.groupby('env'):
        L.append(f"- {env}: {len(g)} queries; objects median {g.n_obj.median():.0f}, corners {g.n_cor.median():.0f}; "
                 f"found again at 0.3 m objects {g.fa03_obj.median():.2f}, corners {g.fa03_cor.median():.2f}; "
                 f"at 1 m {g.fa10_obj.median():.2f} / {g.fa10_cor.median():.2f}; true place in the list of 50: "
                 f"{100 * g.in50.mean():.0f} %; TP {int((g.cls == 'TP').sum())} ({100 * (g.cls == 'TP').mean():.0f} %)")
    # found-again bins against the answer rate
    own['fa'] = own[['fa03_obj', 'fa03_cor']].mean(axis=1)
    bins = [0, 0.05, 0.1, 0.2, 0.3, 1.01]
    own['fab'] = pd.cut(own['fa'], bins, right=False)
    L.append('')
    L.append('| found again at 0.3 m (mean of both types) | queries | TP % | true place in the list of 50 % |')
    L.append('|---|---|---|---|')
    for b, g in own.groupby('fab', observed=True):
        L.append(f"| {b} | {len(g)} | {100 * (g.cls == 'TP').mean():.0f} | {100 * g.in50.mean():.0f} |")
    # lead refusals: distance of the competitor
    gref = own[own.cls.str.contains('lead test G')]
    if len(gref):
        dc = gref['d_comp']
        L.append('')
        L.append(f"- Lead refusals ({len(gref)}): competitor 5-15 m from the pick {int(((dc > 5) & (dc <= 15)).sum())}, "
                 f"15-30 m {int(((dc > 15) & (dc <= 30)).sum())}, more than 30 m {int((dc > 30).sum())}; median "
                 f"{dc.median():.1f} m.")
    fps = own[own.cls.str.startswith('FP')]
    if len(fps):
        L.append('')
        L.append('| FP query | site | env | error m / deg | S | G | Fc | objects / corners | found again 0.3 m obj / cor |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for r in fps.itertuples():
            L.append(f"| {r.sequence[11:]} / {r.uid} | {SITE_NAME[r.site]} | {r.env} | {r.te:.1f} / {r.re:.1f} | "
                     f"{r.S:.2f} | {r.G:.2f} | {r.Fc:.2f} | {r.n_obj} / {r.n_cor} | {r.fa03_obj:.2f} / "
                     f"{r.fa03_cor:.2f} |")
    own.drop(columns=['T', 'lm_t', 'lm_score', 'lm_obj', 'group_t', 'group_count']).to_pickle(
        OUT / f"diag_{title.split()[0]}.pkl")
    return L


def calibration(data: dict) -> list[str]:
    """Map statistics against the real negatives of the same map (ORACLE): the count s of control queries on the map
    and of own queries whose pick is more than 15 m from the truth, against the views' count b at their wrong pick."""
    L = ['| map | views: b at 50 / 90 / 99 % / max | real negatives | negatives: s at 50 / 90 / 99 % / max | '
         'share above the views\' 90 % value | share with S >= 1 / 2 / 3 (nominal 0.1 / 0.01 / 0.001) | largest '
         'min(S, G, Fc) of a negative |', '|---|---|---|---|---|---|---|']
    for mode in ('single', 'acc'):
        neg = []
        for split in ('tune', 'val'):
            d = data.get((split, 'sub', mode))
            if d is None:
                continue
            neg.append(d[(~d['own']) | (d['own'] & (d['te'] > WRONG_M))])
        if not neg:
            continue
        neg = pd.concat(neg)
        neg = neg[np.isfinite(neg['s'])]
        for site in FS.DEV:
            st = mapstat(site, 'sub', mode)
            n = neg[neg['map_site'] == site]
            b = st.tb['smp']
            q = lambda x: ' / '.join(f'{v:.1f}' for v in (*np.quantile(x, [0.5, 0.9, 0.99]), np.max(x)))  # noqa: E731
            L.append(f"| {site} {mode} | {q(b)} | {len(n)} | {q(n['s'])} | {(n['s'] > st.tb['u']).mean():.3f} | "
                     f"{(n['S'] >= 1).mean():.3f} / {(n['S'] >= 2).mean():.4f} / {(n['S'] >= 3).mean():.4f} | "
                     f"{n['score'].max():.2f} |")
    return L


def refusing_tests(d: pd.DataFrame) -> str:
    o = d[d['own'] & ~d['ans'] & np.isfinite(d['s'])]
    s, g, f = o['S'] < L3, o['G'] < L3, o['Fc'] < L3
    return (f"refused own queries {len(o)}: S fails {int(s.sum())}, G fails {int(g.sum())}, Fc fails {int(f.sum())}; "
            f"only S {int((s & ~g & ~f).sum())}, only G {int((~s & g & ~f).sum())}, only Fc {int((~s & ~g & f).sum())}, "
            f"S and G {int((s & g).sum())}")


def cmd_table(a):
    OUT.mkdir(parents=True, exist_ok=True)
    L = ['# Final design on Oxford Spires: tables', '']
    rows = [('sub', 'single', 'ours_uf, single view (1 s submap)'), ('sub', 'acc', 'ours_ufa, earlier views (60 m)'),
            ('scan', 'single', 'ours_uf, single raw scan')]
    data = {}
    for split in ('tune', 'val'):
        L += [f'## {split}', '', HDR]
        for cloud, mode, nm in rows:
            p = FS.RES / f'{split}_{cloud}_{mode}.pkl'
            if not p.exists():
                continue
            d = load(split, cloud, mode)
            data[(split, cloud, mode)] = d
            L += ours_table(d, nm)
        for cloud in ('sub', 'scan'):
            bl, miss = baseline_rows(split, cloud)
            L += bl
            if miss:
                L.append(f"| missing: {'; '.join(miss)} | | | | | | | | | |")
        bl, miss = baseline_rows(split, 'sub', SEQ_BASELINES)
        L += bl
        L.append('')
    # sensitivity: two tests and F >= 3.7 (context, same runs)
    L += ['## Decision variants (same engine runs; totals, tuning / validation)', '',
          '| Row | decision | tuning TP / FP / wrong / control | validation TP / FP / wrong / control |', '|---|---|---|---|']
    for cloud, mode, nm in rows:
        for ans, dn in (('ans2', 'S, G only'), ('ans37', 'S, G, F >= 3.7'), ('ans', 'S, G, Fc >= 3 (final)')):
            cells = []
            for split in ('tune', 'val'):
                d = data.get((split, cloud, mode))
                if d is None:
                    cells.append('-')
                    continue
                k = counts(d[d['own']], ans, d[~d['own']])
                cells.append(f"{k['tp']} / {k['fp']} / {k['wrong']} / {k['ctl']}")
            L.append(f'| {nm} | {dn} | ' + ' | '.join(cells) + ' |')
    L.append('')
    # map statistics
    L += ['## Map statistics (views at their wrong pick; levels at eps 1e-3)', '',
          '| map | views | level of s | level of g | level of F (Fc = 3) | views passing S and G | views passing all three |',
          '|---|---|---|---|---|---|---|']
    for (site, cloud, mode) in [(s, c, m) for c, m in (('sub', 'single'), ('sub', 'acc'), ('scan', 'single'))
                                for s in FS.DEV]:
        if (FS.STATS / f'{site}_{cloud}_{mode}.npz').exists():
            x = mapstat(site, cloud, mode).summary()
            L.append(f"| {x['map']} | {x['views']} | {x['level_s']} | {x['level_g']} | {x['level_F']} | "
                     f"{x['views_two_tests']} | {x['views_all_three']} |")
    L.append('')
    L += ['## Map statistics against the real negatives (ORACLE; tuning and validation, 1 s submaps)', '']
    L += calibration(data) + ['']
    # refusing tests
    L += ['## Which test refuses (own queries without an answer that have a pick)', '']
    for (split, cloud, mode), d in data.items():
        L.append(f'- {split} {cloud} {mode}: {refusing_tests(d)}')
    L.append('')
    # run time of the query runs (engine + decision; shared GPU)
    L += ['## Engine and count check per query in the runs (shared GPU lock; not a clean time)', '']
    for (split, cloud, mode), d in data.items():
        w = 1e3 * d['t_wall']
        L.append(f'- {split} {cloud} {mode}: median {w.median():.2f} ms, p95 {w.quantile(0.95):.2f} ms '
                 f'(landmarks per query median {d.n.median():.0f})')
    L.append('')
    # diagnosis
    L += ['## Diagnosis (tuning and validation; ORACLE: reads the ground truth)', '']
    for key, title in ((('tune', 'sub', 'single'), 'tune_single tuning, single view'),
                       (('val', 'sub', 'single'), 'val_single validation, single view'),
                       (('tune', 'sub', 'acc'), 'tune_acc tuning, earlier views'),
                       (('val', 'sub', 'acc'), 'val_acc validation, earlier views')):
        if key in data:
            L += diagnosis(data[key], title) + ['']
    if a.bod:
        L += bodleian()
    txt = '\n'.join(L)
    (OUT / ('tables_bod.md' if a.bod else 'tables.md')).write_text(txt)
    print(txt)


def bodleian() -> list[str]:
    """Bodleian Library 02 (opened site; scored once with the final design; nothing chosen on it)."""
    L = ['## Bodleian Library 02 (opened site; reported last, once)', '', HDR]
    for mode, nm in (('single', 'ours_uf, single view (1 s submap)'), ('acc', 'ours_ufa, earlier views (60 m)')):
        d = load('bod', 'sub', mode)
        dc = load('tune_on_bod', 'sub', mode)
        own = d[d['own']]
        ctl = pd.concat([d[~d['own']], dc])
        k = counts(own, 'ans', ctl)
        sc = r100(own['score'], own['tp_pose'], ctl['score'], len(own))
        L.append(f"| {nm} | Bodleian Library | {fmt(k)} | Bodleian on the 3 development maps "
                 f"{int(d[~d['own']]['ans'].sum())} of {int((~d['own']).sum())}; development tuning on Bodleian "
                 f"{int(dc['ans'].sum())} of {len(dc)} | {sc:.1f} |")
        for env, g in own.groupby('env'):
            L.append(f"| {nm}, {env} | | {fmt(counts(g, 'ans', None))} | | | |")
        x = mapstat(FS.BL, 'sub', mode).summary()
        L.append(f"| map statistics {mode} | views {x['views']}, level of s {x['level_s']}, of g {x['level_g']}, "
                 f"of F {x['level_F']} | | | | | | | | |")
    sys.path.insert(0, str(FS.REPO / 'scripts' / 'spires_baselines'))
    import evaluate as EV
    thr = json.loads(EV.THR.read_text())
    for m, nm in BASELINES:
        for cloud in ('sub', 'scan'):
            key = f'{m}_{cloud}'
            p = EV.C.RUNS / 'fair' / f'{m}_{cloud}_own_vs_{FS.BL}.jsonl'
            if not p.exists() or key not in thr:
                L.append(f'| {nm} ({cloud}) | missing | | | | | | | | |')
                continue

            def rd(path):
                x = pd.DataFrame([json.loads(s) for s in path.read_text().splitlines() if s.strip()])
                return EV.score_rows(x)
            own = rd(p)
            ctl = pd.concat([rd(EV.C.RUNS / 'fair' / f'{m}_{cloud}_own_vs_{s}.jsonl') for s in FS.DEV] +
                            [rd(EV.C.RUNS / 'tune' / f'{m}_{cloud}_own_vs_{FS.BL}.jsonl')])
            t = thr[key]['threshold']
            for x in (own, ctl):
                x['ansb'] = x['has'] & (x['score'] > t)
            own['tp_pose'] = (own['te'] <= FOUND_M) & (own['re'] <= FOUND_DEG)
            k = counts(own, 'ansb', ctl)
            sc = r100(np.where(own['has'], own['score'], np.nan), own['tp_pose'],
                      np.where(ctl['has'], ctl['score'], np.nan), len(own))
            L.append(f"| {nm} ({cloud}) | Bodleian Library | {fmt(k)} | - | {sc:.1f} |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['table'])
    ap.add_argument('--bod', action='store_true')
    a = ap.parse_args()
    cmd_table(a)


if __name__ == '__main__':
    main()
