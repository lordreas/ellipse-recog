"""Tables and figures of the saturation study (docs/synth_saturation.md).

  evaluate.py --tag main [--figs]

Count form: found = answer within 2 m and 5 deg of the true pose; wrong = beyond 15 m; near = between. Score = the
test-2 score of the picked candidate. Recall at 100% precision of a cell (map, sigma): the score is swept from the top
over the 500 answers of the cell and the 500 control answers of that map (every control answer is a false answer); the
found answers before the first score group that holds a wrong or control answer count (scripts/lidar_benchmarks/
u_test_eval.py r100: a group = the answers at one score), divided by 500. Output: OUT/cells_<tag>.json,
OUT/maps_<tag>.json (tag main: cells.json, maps.json), figures in OUT/figs/ (--figs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import world as W  # noqa: E402

N_Q = W.N_QUERIES
TITLE = {'plane': 'plane world', 'h1': 'heights up to 10 m, most below 2 m', 'h2': 'heights up to 10 m, wider spread'}
QT = '' if C.QUOTA == C.DESIGN_QUOTA else f', quota {C.QUOTA}'
LINE_SIGMAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
VOTE_SIGMAS = (0.0, 0.3, 0.6, 0.9)


def rows(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text().splitlines()]


def r100_count(right, false, sc):
    """Found answers before the first score group with a false answer (u_test_eval.r100, as a count)."""
    o = np.argsort(-sc, kind='stable')
    sc, right, false = sc[o], right[o], false[o]
    tp, i = 0, 0
    while i < len(sc) and np.isfinite(sc[i]):
        j = i
        while j < len(sc) and sc[j] == sc[i]:
            j += 1
        if false[i:j].any():
            break
        tp += int(right[i:j].sum())
        i = j
    return tp


def arrays(rs):
    te = np.array([np.inf if r['te'] is None else r['te'] for r in rs])
    re = np.array([np.inf if r['re'] is None else r['re'] for r in rs])
    sc = np.array([-np.inf if r['score'] is None else r['score'] for r in rs])
    ans = np.isfinite(te)
    return te, re, sc, ans


def med(v):
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) else None


def cells_of(tag: str, extra: tuple = ()):
    """Cells and maps of the runs of ``tag``; maps without a run there are taken from the tags ``extra`` (the runs on
    the reduced landmark set, tag 'red')."""
    cells, maps = [], []
    seen = set()
    dirs = []
    for tg in (tag,) + tuple(extra):
        for d in sorted((C.OUT / 'runs' / tg).glob('s[0-9]*')):
            if int(d.name[1:]) not in seen and (d / 'control.jsonl').exists():
                seen.add(int(d.name[1:]))
                dirs.append((tg, d))
    for tg, d in sorted(dirs, key=lambda v: int(v[1].name[1:])):
        R = int(d.name[1:])
        cf = d / 'control.jsonl'
        if not cf.exists():
            continue
        crs = rows(cf)
        _, _, csc, cans = arrays(crs)
        ctrl_max = float(csc[cans].max()) if cans.any() else -np.inf
        b = C.build_info(R)
        times = [r['t_engine'] for r in crs]
        for f in sorted(d.glob('s[0-9]*.jsonl')):
            rs = rows(f)
            assert len(rs) == N_Q, f
            sigma = float(rs[0]['sigma'])
            te, re, sc, ans = arrays(rs)
            found = ans & (te <= 2.0) & (re <= 5.0)
            wrong = ans & (te > 15.0)
            near = ans & ~found & ~wrong
            right = np.r_[found, np.zeros(len(crs), bool)]
            false = np.r_[wrong, cans]
            tp = r100_count(right, false, np.r_[sc, csc])
            wmax = float(sc[wrong].max()) if wrong.any() else -np.inf
            ov = [r['oracle_votes'] for r in rs]
            orank = [r['oracle_rank'] for r in rs if r['oracle_rank'] >= 0]
            cells.append(dict(
                R=R, landmarks=b['landmarks'], sigma=sigma, recall100=100.0 * tp / N_Q, found100=tp,
                found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()), answers=int(ans.sum()),
                threshold=max(wmax, ctrl_max), wrong_score_max=wmax, control_score_max=ctrl_max,
                score_found_median=med(sc[found]), lead_found_median=med([r['lead'] for r, f in zip(rs, found) if f]),
                best_votes_median=med([r['best_votes'] or 0 for r in rs]),
                candidates_median=med([r.get('candidates', 0) for r in rs]),
                probes_median=med([r.get('probes', 0) for r in rs]),
                oracle_votes_median=med(ov), oracle_far_votes_median=med([r['oracle_far_votes'] for r in rs]),
                oracle_rank_median=med(orank), oracle_present=int(sum(v > 0 for v in ov)),
                oracle_checked=int(sum(bool(r['oracle_checked']) for r in rs)),
                engine_ms_median=1e3 * med([r['t_engine'] for r in rs])))
            times += [r['t_engine'] for r in rs]
        if not (d / 'load.json').exists():                       # reduced landmark set: no load of the whole map
            maps.append(dict(R=R, landmarks=b['landmarks'], area_km2=b['area_km2'], map_triples=b['map_triples'],
                             selected=b['selected'], select_cap=b['select_cap'], table_entries=b['table_entries'],
                             table_share_of_selected=b['table_entries'] / b['selected'],
                             table_share_of_map=b['table_entries'] / b['map_triples'], subcells=b['subcells'],
                             subcells_at_quota=b['subcells_at_quota'],
                             subcells_at_quota_share=b['subcells_at_quota_share'], build_s=b['build_s'],
                             select_s=b['select_s'], table_s=b['table_s'], gpu_map_gb=None, host_rss_after_load_gb=None,
                             load_s=None, engine_ms_median=1e3 * med(times), queries_run=len(times), form=['f32'],
                             path='reduced', run_tag=tg))
            continue
        loads = json.loads((d / 'load.json').read_text())
        loads = loads if isinstance(loads, list) else [loads]
        gpu = max(x['gpu_after_load']['total_gb'] for x in loads)
        maps.append(dict(R=R, landmarks=b['landmarks'], area_km2=b['area_km2'], map_triples=b['map_triples'],
                         selected=b['selected'], select_cap=b['select_cap'], table_entries=b['table_entries'],
                         table_share_of_selected=b['table_entries'] / b['selected'],
                         table_share_of_map=b['table_entries'] / b['map_triples'], subcells=b['subcells'],
                         subcells_at_quota=b['subcells_at_quota'], subcells_at_quota_share=b['subcells_at_quota_share'],
                         build_s=b['build_s'], select_s=b['select_s'], table_s=b['table_s'],
                         gpu_map_gb=gpu, gpu_torch_alloc_gb=max(x['gpu_after_load']['torch_alloc_gb'] for x in loads),
                         gpu_cupy_gb=max(x['gpu_after_load'].get('cupy_used_gb', 0.0) for x in loads),
                         host_rss_after_load_gb=max(x['rss_after_load'].get('VmHWM', 0.0) for x in loads),
                         load_s=loads[-1]['load_s'], engine_ms_median=1e3 * med(times), queries_run=len(times),
                         form=sorted({x.get('form', x['params']['gpu']['lookup'].split('fmt=')[1].split(',')[0])
                                      for x in loads}),
                         gpu_memory_gb=max(x['params']['gpu']['gpu_memory_gb'] for x in loads), path='whole map',
                         run_tag=tg))
    return cells, maps


def table_text(cells, maps):
    sig = sorted({c['sigma'] for c in cells})
    Rs = sorted({c['R'] for c in cells})
    by = {(c['R'], c['sigma']): c for c in cells}
    lines = ['| sigma (m) | ' + ' | '.join(f"{next(m['landmarks'] for m in maps if m['R'] == R):,}" for R in Rs) + ' |',
             '|---|' + '---|' * len(Rs)]
    for s in sig:
        lines.append(f'| {s:.3f} | ' + ' | '.join(f"{by[(R, s)]['found100']}" if (R, s) in by else '' for R in Rs)
                     + ' |')
    return '\n'.join(lines)


def figs(cells, maps, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm
    fd = C.OUT / 'figs'
    fd.mkdir(parents=True, exist_ok=True)
    Rs = sorted({c['R'] for c in cells})
    sig = sorted({c['sigma'] for c in cells})
    N = np.array([next(m['landmarks'] for m in maps if m['R'] == R) for R in Rs], float)
    by = {(c['R'], c['sigma']): c for c in cells}
    Z = np.array([[by[(R, s)]['recall100'] if (R, s) in by else np.nan for R in Rs] for s in sig])
    lx = np.log10(N)
    xe = 10 ** np.r_[lx[0] - (lx[1] - lx[0]) / 2, (lx[1:] + lx[:-1]) / 2, lx[-1] + (lx[-1] - lx[-2]) / 2]
    st = sig[1] - sig[0]
    ye = np.r_[np.array(sig) - st / 2, sig[-1] + st / 2]
    drop = [m for m in sorted(maps, key=lambda m: m['R']) if m['table_entries'] < m['selected']]
    for name, line in (('saturation_heat.png', False), ('saturation_heat_line.png', True)):
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        pc = ax.pcolormesh(xe, ye, Z, cmap='Blues', vmin=0, vmax=100, shading='flat')
        ax.set_xscale('log')
        ax.set_xlabel('map size (landmarks)')
        ax.set_ylabel('landmark noise sigma (m)')
        ax.set_title(f'Recall at 100% precision, {TITLE[C.WORLD]}{QT}')
        cb = fig.colorbar(pc, ax=ax)
        cb.set_label('recall at 100% precision (%)')
        if line and drop:
            ax.axvline(drop[0]['landmarks'], color='#eb6834', ls='--', lw=2, label='table first drops triples')
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(fd / name, dpi=150)
        plt.close(fig)
    colors = cm.Blues(np.linspace(0.35, 1.0, len(LINE_SIGMAS)))
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for s, col in zip(LINE_SIGMAS, colors):
        if not any(abs(s - x) < 1e-9 for x in sig):
            continue
        s0 = min(sig, key=lambda x: abs(x - s))
        ax.plot(N, [by[(R, s0)]['recall100'] for R in Rs], '-o', color=col, lw=2, ms=5, label=f'sigma {s:.1f} m')
    ax.set_xscale('log')
    ax.set_ylim(0, 102)
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('recall at 100% precision (%)')
    ax.set_title(f'Recall at 100% precision against map size, {TITLE[C.WORLD]}{QT}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / 'saturation_lines.png', dpi=150)
    plt.close(fig)
    ms = sorted(maps, key=lambda m: m['R'])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot([m['landmarks'] for m in ms], [100 * m['table_share_of_selected'] for m in ms], '-o', color='#2a78d6', lw=2,
            ms=5, label='selected map triples kept in the table')
    ax.plot([m['landmarks'] for m in ms], [100 * m['subcells_at_quota_share'] for m in ms], '-s', color='#eb6834', lw=2,
            ms=5, label=f'occupied sub-cells at the quota ({C.QUOTA})')
    ax.set_xscale('log')
    ax.set_ylim(0, 102)
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('share (%)')
    ax.set_title(f'Quota table against map size, {TITLE[C.WORLD]}{QT}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / 'saturation_table.png', dpi=150)
    plt.close(fig)
    from matplotlib.lines import Line2D
    colors = cm.Blues(np.linspace(0.4, 1.0, len(VOTE_SIGMAS)))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    hs = []
    for s, col in zip(VOTE_SIGMAS, colors):
        if not any(abs(s - x) < 1e-9 for x in sig):
            continue
        s0 = min(sig, key=lambda x: abs(x - s))
        ov = [by[(R, s0)]['oracle_votes_median'] or np.nan for R in Rs]       # a median of 0: no point (log axis)
        fv = [by[(R, s0)]['oracle_far_votes_median'] or np.nan for R in Rs]
        ax.plot(N, ov, '-o', color=col, lw=2, ms=5)
        ax.plot(N, fv, '--x', color=col, lw=2, ms=6)
        hs.append(Line2D([], [], color=col, lw=3, label=f'sigma {s:.1f} m'))
    hs += [Line2D([], [], color='0.2', ls='-', marker='o', lw=2, label='group at the true pose'),
           Line2D([], [], color='0.2', ls='--', marker='x', lw=2, label='best group beyond 15 m')]
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('votes of the group (median, oracle)')
    ax.set_title(f'Votes at the true pose and at the best wrong place, {TITLE[C.WORLD]}{QT}')
    ax.grid(alpha=0.3, which='both')
    ax.legend(handles=hs, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(fd / 'saturation_votes.png', dpi=150)
    plt.close(fig)


def table_points(world: str) -> list[dict]:
    """Table statistics of every map of a world: build.json of the built maps (whole map or table only) and the count
    passes of gbuild.py stats (OUT/stats)."""
    out = {}
    o = C.out_of(world)
    pre = '' if world == 'plane' else f'{world}_'
    for f in sorted((o / 'maps').glob(f'synth_{pre}s[0-9]*/build.json')):
        b = json.loads(f.read_text())
        out[b['R']] = dict(R=b['R'], landmarks=b['landmarks'], map_triples=b['map_triples'], selected=b['selected'],
                           table_entries=b['table_entries'], subcells=b['subcells'],
                           subcells_at_quota_share=b['subcells_at_quota_share'], source='build')
    for f in sorted((o / 'stats').glob('stats_R*.json')):
        b = json.loads(f.read_text())
        if b['R'] not in out:
            out[b['R']] = dict(R=b['R'], landmarks=b['landmarks'], map_triples=b['map_triples'], selected=b['selected'],
                               table_entries=b['table_entries'], subcells=b['subcells'],
                               subcells_at_quota_share=b['subcells_at_quota_share'], source='count passes')
    return [out[R] for R in sorted(out)]


COLORS = {'plane': '#2a78d6', 'h1': '#eb6834', 'h2': '#3a9b4a'}


def compare_figs():
    """The two figures across the worlds: share of the selected map triples kept in the table, and recall at 100%
    precision at sigma 0.3 and 0.6 m, against map size."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fd = C.BASE / 'figs'
    fd.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for w in C.WORLDS:
        pts = table_points(w)
        if pts:
            ax.plot([p['landmarks'] for p in pts], [100 * p['table_entries'] / p['selected'] for p in pts], '-o',
                    color=COLORS[w], lw=2, ms=5, label=TITLE[w])
    ax.set_xscale('log')
    ax.set_ylim(0, 102)
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('selected map triples kept in the table (%)')
    ax.set_title('Quota table against map size, three worlds')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(fd / 'compare_table_share.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for w in C.WORLDS:
        f = C.out_of(w) / 'cells.json'
        if not f.exists():
            continue
        cl = json.loads(f.read_text())
        for s, ls in ((0.3, '-'), (0.6, '--')):
            pts = sorted((c['landmarks'], c['recall100']) for c in cl if abs(c['sigma'] - s) < 1e-9)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker='o', color=COLORS[w], lw=2, ms=4,
                        label=f'{TITLE[w]}, sigma {s:.1f} m')
    ax.set_xscale('log')
    ax.set_ylim(0, 102)
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('recall at 100% precision (%)')
    ax.set_title('Recall at 100% precision against map size, three worlds')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / 'compare_recall.png', dpi=150)
    plt.close(fig)


QCOL = {128: '#9ec5f0', 256: '#2a78d6', 512: '#0b2e6b'}


def quota_figs():
    """Figures of the quota ablation: per world recall at 100% precision against map size at sigma 0.3 and 0.6 m (one
    line per quota); share of the selected map triples kept in the table against map size (one panel per world, one line
    per quota); time per query (median of the method's call, sigma 0.3 m, exclusive lock) against map size (one panel per
    world, one line per quota)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fd = C.BASE / 'figs'
    fd.mkdir(parents=True, exist_ok=True)
    for w in C.WORLDS:
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        for q in C.QUOTAS:
            f = C.out_of(w, q) / 'cells.json'
            if not f.exists():
                continue
            cl = json.loads(f.read_text())
            for sg, ls in ((0.3, '-'), (0.6, '--')):
                pts = sorted((c['landmarks'], c['recall100']) for c in cl if abs(c['sigma'] - sg) < 1e-9)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker='o', color=QCOL[q], lw=2, ms=4,
                            label=f'quota {q}, sigma {sg:.1f} m')
        ax.set_xscale('log')
        ax.set_ylim(0, 102)
        ax.set_xlabel('map size (landmarks)')
        ax.set_ylabel('recall at 100% precision (%)')
        ax.set_title(f'Recall at 100% precision per quota, {TITLE[w]}')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fd / f'quota_recall_{w}.png', dpi=150)
        plt.close(fig)
    def points(w, q, name):
        pts = []
        for d in sorted((C.out_of(w) / 'maps').glob(f"synth_{'' if w == 'plane' else w + '_'}s[0-9]*")):
            bf = d / ('build.json' if q == C.DESIGN_QUOTA else f'table_q{q}.json')
            if not bf.exists() or not (d / 'build.json').exists():
                continue
            b = json.loads((d / 'build.json').read_text())
            t = json.loads(bf.read_text())
            if name == 'share':
                pts.append((b['landmarks'], 100.0 * t['table_entries'] / b['selected']))
            else:
                tf = C.out_of(w) / 'timing' / f"R{b['R']}_q{q}.json"
                if tf.exists():
                    pts.append((b['landmarks'], 1e3 * json.loads(tf.read_text())['backend_s_median']))
        return sorted(pts)
    # share kept: one figure, colour = world, line style = quota
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    for w in C.WORLDS:
        for q, ls in ((128, ':'), (256, '-'), (512, '--')):
            pts = points(w, q, 'share')
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker='o', color=COLORS[w], lw=2, ms=3,
                        label=f'{TITLE[w]}, quota {q}')
    ax.set_xscale('log')
    ax.set_ylim(0, 102)
    ax.set_xlabel('map size (landmarks)')
    ax.set_ylabel('selected map triples kept in the table (%)')
    ax.set_title('Quota table against map size, per quota and world')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(fd / 'quota_share.png', dpi=150)
    plt.close(fig)
    # time per query: one figure per world, one line per quota
    for w in C.WORLDS:
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        for q in C.QUOTAS:
            pts = points(w, q, 'time')
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=QCOL[q], lw=2, ms=4, label=f'quota {q}')
        ax.set_xscale('log')
        ax.set_ylim(bottom=0)
        ax.set_xlabel('map size (landmarks)')
        ax.set_ylabel('time per query, median (ms)')
        ax.set_title(f'Time per query against map size, {TITLE[w]}')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fd / f'quota_time_{w}.png', dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    ap.add_argument('--extra', default='red', help='run tags for maps without a run of --tag (comma list)')
    ap.add_argument('--figs', action='store_true')
    ap.add_argument('--compare', action='store_true', help='only the two figures across the worlds')
    ap.add_argument('--quota-figs', action='store_true', help='only the figures of the quota ablation')
    a = ap.parse_args()
    if a.compare:
        compare_figs()
        return
    if a.quota_figs:
        quota_figs()
        return
    cells, maps = cells_of(a.tag, tuple(t for t in a.extra.split(',') if t) if a.tag == 'main' else ())
    sfx = '' if a.tag == 'main' else f'_{a.tag}'
    C.write_json(C.OUT / f'cells{sfx}.json', cells)
    C.write_json(C.OUT / f'maps{sfx}.json', maps)
    print(table_text(cells, maps))
    for m in maps:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
    if a.figs:
        figs(cells, maps, a.tag)


if __name__ == '__main__':
    main()
