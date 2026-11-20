"""Tables of the cross-dataset runs (docs/cross_dataset.md). Every count comes from the per-query result files
data/work/runs/<run id>/results/<pack>/<method>.jsonl.

  identity  --run R [--packs ...]            own-map runs against the stored reference runs (same status per query)
  summary   --runs R1 R2 ...                 found / near / wrong / false / refused per run, pack, method
  change    --own R1 --joint R2              own map -> joint map per pack and method; rules that refused the lost ones
  loo       --runs R...                      leave one dataset out: answers to queries whose dataset is not in the map
  scale     --runs R...                      distractor test: cost and false answers against map size

    env -u PYTHONPATH uv run python scripts/cross/report.py identity --run cross-own-gs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.cross import data as D  # noqa: E402

RUNS = work_root() / 'runs'
OUT = D.CROSS / 'tables'
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
CLASSES = ('found', 'near', 'wrong', 'false', 'none')


def load(run: str, pack: str | None = None, method: str | None = None) -> pd.DataFrame:
    rows = []
    for p in sorted((RUNS / run / 'results').glob('*/*.jsonl')):
        if (pack and p.parent.name != pack) or (method and p.stem != method):
            continue
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    d = pd.DataFrame(rows)
    if len(d):
        d['run'] = run
    return d


def manifest(run: str) -> dict:
    return json.loads((RUNS / run / 'manifest.json').read_text())


def stored(run: str, method: str) -> pd.DataFrame:
    """A stored reference run (common runner or spires_e2e) with the same classes as cross.py."""
    p = RUNS / run / 'results' / f'{method}.jsonl'
    d = pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])
    ans = d['est'].notna()
    te, re = d['te'].astype(float), d['re'].astype(float)
    found = ans & (te <= FOUND_M) & (re <= FOUND_DEG)
    wrong = ans & (te > WRONG_M)
    d['cls'] = np.select([found, wrong, ans], ['found', 'wrong', 'near'], 'none')
    return d


def _pose(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else np.asarray(v, np.float64).reshape(4, 4)


def cmd_identity(a):
    lines = ['| Run | Pack | Method | Reference run | Queries | Same class | Found here / reference | Largest position '
             'difference of the answers, m |', '|---|---|---|---|---|---|---|---|']
    for pk, refs in D.REFS.items():
        if a.packs and pk not in a.packs:
            continue
        for method, ref in refs.items():
            d = load(a.run, pk, method)
            if not len(d):
                continue
            r = stored(ref, method).set_index('uid')
            d = d.set_index('uid')
            common = d.index.intersection(r.index)
            same = (d.loc[common, 'cls'] == r.loc[common, 'cls'])
            dmax = 0.0
            for u in common:
                a1, b1 = _pose(d.at[u, 'est']), _pose(r.at[u, 'est'])
                if a1 is not None and b1 is not None:
                    dmax = max(dmax, float(np.linalg.norm(a1[:3, 3] - b1[:3, 3])))
            lines.append(f"| {a.run} | {pk} | {method} | {ref} | {len(common)} of {len(d)} | {int(same.sum())} | "
                         f"{int((d['cls'] == 'found').sum())} / {int((r['cls'] == 'found').sum())} | {dmax:.1e} |")
            if (~same).any():
                for u in common[~same.to_numpy()][:10]:
                    print(f'  differs {pk} {method} {u}: here {d.at[u, "cls"]}, reference {r.at[u, "cls"]}')
    print('\n'.join(lines))


def counts(d: pd.DataFrame) -> dict:
    c = d['cls'].value_counts()
    out = {k: int(c.get(k, 0)) for k in CLASSES}
    out['queries'] = len(d)
    if 'ans_part' in d:
        other = d['cls'].isin(['near', 'wrong', 'false']) & d['ans_part'].notna() & (d['ans_part'] != d['dataset'])
        out['other_dataset'] = int(other.sum())
    else:
        out['other_dataset'] = 0
    wm = d['t_gpu_peak_mb'] - d['t_gpu_resident_mb']
    out.update(cand_med=float(d['candidates'].median()) if 'candidates' in d else np.nan,
               cand_max=float(d['candidates'].max()) if 'candidates' in d else np.nan,
               ms_med=1000 * float(d['t_backend_s'].median()), ms_p95=1000 * float(d['t_backend_s'].quantile(0.95)),
               ms_max=1000 * float(d['t_backend_s'].max()), wm_med=float(wm.median()), wm_max=float(wm.max()))
    return out


def cmd_summary(a):
    lines = ['| Run | Map | Pack | Method | Queries | Found | Near | Wrong place | of which in another dataset | False | '
             'Refused | Candidates median / max | Engine ms median / p95 / max | Working MB median / max | Map GPU MB '
             '| Map km | Map MB per km |', '|' + '---|' * 17]
    for run in a.runs:
        man = manifest(run)
        d = load(run)
        if not len(d):
            continue
        for (pk, method), g in d.groupby(['pack', 'method'], sort=False):
            c = counts(g)
            mi = man['methods'].get(method, {})
            mb, km = mi.get('gpu_map_mb', np.nan), mi.get('km', np.nan)
            lines.append(f"| {run} | {man['map']} | {pk} | {method} | {c['queries']} | {c['found']} | {c['near']} | "
                         f"{c['wrong']} | {c['other_dataset']} | {c['false']} | {c['none']} | {c['cand_med']:.0f} / "
                         f"{c['cand_max']:.0f} | {c['ms_med']:.2f} / {c['ms_p95']:.2f} / {c['ms_max']:.2f} | "
                         f"{c['wm_med']:.1f} / {c['wm_max']:.1f} | {mb:.1f} | {km:.2f} | {mb / km:.2f} |")
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / a.out).write_text(txt + '\n')


def refused_by(r) -> str:
    """The rule that refused a query: ratio, bound (global term), bound (local term), or none of them (no group)."""
    if not r.get('groups_n'):
        return 'no group'
    ratio = not bool(r.get('ratio_ok'))
    bound = not bool(r.get('bound_ok')) if r.get('bound_ok') is not None else False
    glob = not bool(r.get('global_ok')) if r.get('global_ok') is not None else False
    parts = []
    if ratio:
        parts.append('ratio')
    if bound:
        parts.append('bound (global)' if glob else 'bound (local)')
    return ' + '.join(parts) if parts else 'accepted'


def cmd_change(a):
    lines = ['| Pack | Method | Queries | Found own / joint | Lost | Gained | Near own / joint | Wrong own / joint | in another '
             'dataset (joint) | Refused own / joint | Lost: refused by ratio / bound global / bound local / ratio + '
             'bound / answered elsewhere | Lost with the rival in another dataset | Candidates median own / joint | '
             'Engine ms median own / joint | Working MB max own / joint |', '|' + '---|' * 15]
    sets = ['| Pack | Method | Set | Queries | Found own | Found joint | Near joint | Wrong place joint |',
            '|---|---|---|---|---|---|---|---|']
    detail = []
    for (own_run, joint_run) in zip(a.own, a.joint):
        do, dj = load(own_run), load(joint_run)
        for (pk, method), gj in dj.groupby(['pack', 'method'], sort=False):
            go = do[(do['pack'] == pk) & (do['method'] == method)]
            if not len(go):
                continue
            o, j = go.set_index('uid'), gj.set_index('uid')
            common = o.index.intersection(j.index)
            o, j = o.loc[common], j.loc[common]
            lost = (o['cls'] == 'found') & (j['cls'] != 'found')
            gained = (o['cls'] != 'found') & (j['cls'] == 'found')
            why = j[lost].apply(lambda r: refused_by(r) if r['cls'] == 'none' else 'answered ' + r['cls'], axis=1)
            rival_other = j[lost & (j['cls'] == 'none')]
            rival_other = int(((rival_other.get('rival_part') != rival_other['dataset'])
                               & rival_other.get('rival_part').notna()).sum()) if 'rival_part' in j else 0
            n_ratio = int((why == 'ratio').sum())
            n_bg = int((why == 'bound (global)').sum())
            n_bl = int((why == 'bound (local)').sum())
            n_both = int(why.str.startswith('ratio + ').sum())
            n_ans = int(why.str.startswith('answered').sum())
            co, cj = counts(o.reset_index()), counts(j.reset_index())
            lines.append(f"| {pk} | {method} | {len(common)} | {co['found']} / {cj['found']} | {int(lost.sum())} | "
                         f"{int(gained.sum())} | {co['near']} / {cj['near']} | {co['wrong']} / {cj['wrong']} | "
                         f"{cj['other_dataset']} | {co['none']} / {cj['none']} | {n_ratio} / {n_bg} / {n_bl} / {n_both} / "
                         f"{n_ans} | {rival_other} | {co['cand_med']:.0f} / {cj['cand_med']:.0f} | {co['ms_med']:.2f} / "
                         f"{cj['ms_med']:.2f} | {co['wm_max']:.1f} / {cj['wm_max']:.1f} |")
            for u in common[lost.to_numpy()]:
                r = j.loc[u]
                detail.append(dict(pack=pk, method=method, uid=u, set=r['set'], n=r['n'], own_count=o.at[u, 'top_count'],
                                   joint_count=r.get('top_count'), true_group_joint=_true_group(r), why=why.loc[u],
                                   rival_part=r.get('rival_part'), rival_count=r.get('rival_count'),
                                   own_rival=o.at[u, 'rival_count'], log10_nfa_own=o.at[u, 'log10_nfa'],
                                   log10_nfa_joint=r.get('log10_nfa'), log10_global_joint=r.get('log10_global'),
                                   log10_local_joint=r.get('log10_local'), H_own=o.at[u, 'H'], H_joint=r.get('H'),
                                   p_own=o.at[u, 'chance_p'], p_joint=r.get('chance_p'),
                                   cand_own=o.at[u, 'candidates'], cand_joint=r.get('candidates')))
            for s, gs in j.groupby('set'):
                sets.append(f"| {pk} | {method} | {s} | {len(gs)} | {int((o.loc[gs.index, 'cls'] == 'found').sum())} | "
                            f"{int((gs['cls'] == 'found').sum())} | {int((gs['cls'] == 'near').sum())} | "
                            f"{int((gs['cls'] == 'wrong').sum())} |")
    txt = '\n'.join(lines) + '\n\nPer query set (found own / joint; near and wrong place on the joint map):\n\n' + \
        '\n'.join(sets)
    print(txt)
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / a.out).write_text(txt + '\n')
        pd.DataFrame(detail).to_csv(OUT / a.out.replace('.md', '_lost.csv'), index=False)


def _true_group(r) -> int | None:
    """Largest count of a stored group within 2 m (x, y) of the truth (None: no such group among the first 8)."""
    gt, g, c = r.get('gt'), r.get('groups_t'), r.get('groups_count')
    if gt is None or not isinstance(g, list) or not len(g):
        return None
    t = np.asarray(gt, np.float64).reshape(4, 4)[:2, 3]
    d = np.linalg.norm(np.asarray(g, np.float64)[:, :2] - t, axis=1)
    return int(np.asarray(c)[d <= 2.0].max()) if (d <= 2.0).any() else None


def cmd_loo(a):
    """Step D: the queries of a dataset against the joint map without that dataset. Every answer away from the truth
    is a false answer; an answer at the true place through another map of the same frame (Glen Shields and freeway)
    is found. Per run, pack and method: answers, found there, near, false (wrong place) and the part it landed in."""
    lines = ['| Map | Pack | Method | Queries | Answers | Found (true place, through another map) | Near | False '
             '(beyond 15 m) | Parts of the false answers | Refused | Log10 bound of the false answers (max) |',
             '|' + '---|' * 11]
    for run in a.runs:
        d, man = load(run), manifest(run)
        for (pk, method), g in d.groupby(['pack', 'method'], sort=False):
            ans = g['cls'] != 'none'
            false = g['cls'].isin(['wrong', 'false'])
            parts = g.loc[false, 'ans_part'].value_counts().to_dict() if 'ans_part' in g else {}
            worst = g.loc[false, 'log10_nfa'].max() if false.any() else np.nan
            lines.append(f"| {man['map']} | {pk} | {method} | {len(g)} | {int(ans.sum())} | "
                         f"{int((g['cls'] == 'found').sum())} | {int((g['cls'] == 'near').sum())} | {int(false.sum())} | "
                         f"{', '.join(f'{k} {v}' for k, v in parts.items()) or '-'} | {int((~ans).sum())} | "
                         f"{worst:.1f} |")
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / a.out).write_text(txt + '\n')


def cmd_scale(a):
    """Step E (distractor test, cost and chance answers only): per map size and method on one fixed query sample:
    map objects, tuples, GPU map, km, time, working memory, candidates, found, answers in a distractor copy (false),
    other wrong places. ``--base`` (the joint map without copies) is restricted to the uids of the sample."""
    lines = ['| Map | Method | km | Map objects | Map tuples | GPU map MB | MB per km | Load s | Queries | Found | '
             'Near | Wrong place in a real part | Answers in a distractor copy | Candidates median / max | Queries at the '
             'cap | Engine ms median / p95 / max | Working MB median / max |', '|' + '---|' * 17]
    runs = list(a.runs)
    uids = None
    frames = {}
    for run in runs:
        d = load(run)
        frames[run] = d
        u = set(zip(d['pack'], d['uid']))
        uids = u if uids is None else uids & u
    if a.base:
        runs = [a.base] + runs
        d = load(a.base)
        frames[a.base] = d[[k in uids for k in zip(d['pack'], d['uid'])]]
    for run in runs:
        d, man = frames[run], manifest(run)
        for method, g in d.groupby('method', sort=False):
            mi = man['methods'][method]
            copy = g['ans_part'].fillna('').str.contains('~') & (g['cls'] != 'found')
            wrong_real = (g['cls'] == 'wrong') & ~copy
            wm = g['t_gpu_peak_mb'] - g['t_gpu_resident_mb']
            lines.append(f"| {man['map']} | {method} | {mi['km']:.1f} | {mi['map_objects']} | {mi['map_tuples']} | "
                         f"{mi['gpu_map_mb']:.0f} | {mi['gpu_map_mb'] / mi['km']:.2f} | {mi['load_map_s']:.0f} | {len(g)} | "
                         f"{int((g['cls'] == 'found').sum())} | {int((g['cls'] == 'near').sum())} | {int(wrong_real.sum())} | "
                         f"{int(copy.sum())} | {g['candidates'].median():.0f} / {g['candidates'].max():.0f} | "
                         f"{int((g['candidates'] >= 4_000_000).sum())} | {1000 * g['t_backend_s'].median():.2f} / "
                         f"{1000 * g['t_backend_s'].quantile(0.95):.2f} / {1000 * g['t_backend_s'].max():.2f} | "
                         f"{wm.median():.1f} / {wm.max():.1f} |")
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / a.out).write_text(txt + '\n')


def cmd_bound(a):
    """The map-size terms of the decision, own map against joint map, on the queries found on both: chance p at the
    top group (ratio joint / own), H = max(candidate poses that voted, map views), and the bound (log10 NFA)."""
    lines = ['| Pack | Method | Queries found on both | p joint / own: median (p10-p90) | H own median | H joint median | '
             'Map views own / joint | log10 bound own / joint (median) | log10 H joint / own (median) |',
             '|' + '---|' * 9]
    for own_run, joint_run in zip(a.own, a.joint):
        do, dj = load(own_run), load(joint_run)
        mo, mj = manifest(own_run), manifest(joint_run)
        for (pk, method), gj in dj.groupby(['pack', 'method'], sort=False):
            go = do[(do['pack'] == pk) & (do['method'] == method)]
            if not len(go):
                continue
            o, j = go.set_index('uid'), gj.set_index('uid')
            both = o.index[(o['cls'] == 'found')].intersection(j.index[j['cls'] == 'found'])
            if not len(both):
                continue
            r = (j.loc[both, 'chance_p'] / o.loc[both, 'chance_p']).astype(float)
            h = np.log10(j.loc[both, 'H'].astype(float) / o.loc[both, 'H'].astype(float))
            lines.append(f"| {pk} | {method} | {len(both)} | {r.median():.2f} ({r.quantile(0.1):.2f}-{r.quantile(0.9):.2f}) | "
                         f"{o.loc[both, 'H'].median():.0f} | {j.loc[both, 'H'].median():.0f} | "
                         f"{mo['methods'][method]['n_views']} / {mj['methods'][method]['n_views']} | "
                         f"{o.loc[both, 'log10_nfa'].median():.1f} / {j.loc[both, 'log10_nfa'].median():.1f} | {h.median():.2f} |")
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / a.out).write_text(txt + '\n')


def _engine_meta(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return json.loads(str(z['meta'])).get('map_select', {}), z


def cmd_stoplist(a):
    """The stop list (map_select cap_random) of the own maps and of a joint map: tuples before, the limit K per lookup
    cell, removed share; per dataset of the joint map the share of its own tuples that the joint stop list removes."""
    from ellipse_recog.core.engine import map_key
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.methods.ours_engine import engine_cache_path
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.cross.joint import placement
    sys.path.insert(0, str(REPO / 'scripts' / 'cross'))
    from make_config import source
    lines = ['| Method | Map | Tuples before | Limit K per cell | Removed share | Kept |', '|---|---|---|---|---|---|']
    per = ['| Method | Dataset | Tuples before (own map) | Kept, own map | Kept in the joint map | Removed share own / '
           'joint |', '|---|---|---|---|---|---|']
    for method in ('v3_quat_nb_q', 'ours_gpu_tri_comb'):
        m = source(method)
        ecfg = config_from_dict(m['engine']) if 'engine' in m else EngineConfig()
        sel = dict(m['map_select'])
        own = {}
        for name in D.JOINT_ORDER:
            info, z = _engine_meta(engine_cache_path(D.MAPS[name], ecfg, sel))
            own[name] = (info['tuples_in'], len(z['tuples']))
            lines.append(f"| {method} | own {name} | {info['tuples_in']} | {info['limit']} | "
                         f"{info['removed_share']:.3f} | {len(z['tuples'])} |")
        wd = D.JOINT_MAPS / a.joint_map
        info, z = _engine_meta(engine_cache_path(wd, ecfg, sel))
        lines.append(f"| {method} | joint {a.joint_map} | {info['tuples_in']} | {info['limit']} | "
                     f"{info['removed_share']:.3f} | {len(z['tuples'])} |")
        first = np.asarray(z['tuples'])[:, 0]
        for p in placement(wd)['parts']:
            mem = p.get('members') or [dict(name=p['source'], objects=[0, p['objects'][1] - p['objects'][0]])]
            for m in mem:
                lo, hi = p['objects'][0] + m['objects'][0], p['objects'][0] + m['objects'][1]
                kept = int(((first >= lo) & (first < hi)).sum())
                tin, ko = own[m['name']]
                per.append(f"| {method} | {m['name']} | {tin} | {ko} | {kept} | {1 - ko / tin:.3f} / "
                           f"{1 - kept / tin:.3f} |")
    txt = '\n'.join(lines) + '\n\n' + '\n'.join(per)
    print(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'stoplist_{a.joint_map}.md').write_text(txt + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['identity', 'summary', 'change', 'stoplist', 'bound', 'scale', 'loo'])
    ap.add_argument('--base')
    ap.add_argument('--joint-map', default='all5')
    ap.add_argument('--run')
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--own', nargs='*', default=[])
    ap.add_argument('--joint', nargs='*', default=[])
    ap.add_argument('--packs', nargs='*')
    ap.add_argument('--out')
    a = ap.parse_args()
    {'identity': cmd_identity, 'summary': cmd_summary, 'change': cmd_change, 'stoplist': cmd_stoplist,
     'bound': cmd_bound, 'scale': cmd_scale, 'loo': cmd_loo}[a.cmd](a)


if __name__ == '__main__':
    main()
