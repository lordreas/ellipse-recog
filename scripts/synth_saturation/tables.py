"""Markdown tables of docs/synth_saturation.md from the outputs (cells.json, maps.json, build.json, stats, checks).

  tables.py [maps|recall|counts|heights|stats|reduced|all]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

NAMES = {'plane': 'plane world', 'h1': 'heights up to 10 m, most below 2 m', 'h2': 'heights up to 10 m, wider spread'}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def n_short(n: int) -> str:
    if n >= 1e9:
        return f'{n / 1e9:.2f} G'
    if n >= 1e6:
        return f'{n / 1e6:.3g} M'
    if n >= 1e3:
        return f'{n / 1e3:.3g} k'
    return str(n)


def maps_table(world: str) -> str:
    o = C.out_of(world)
    maps = {m['R']: m for m in (load(o / 'maps.json') or [])}
    pre = '' if world == 'plane' else f'{world}_'
    rows = ['| landmarks | area (km2) | map triples | after selection (K) | table entries | kept of selected | '
            'sub-cells (at quota) | build (s) | table form | GPU map (GB) | host peak (GB) | engine (ms) |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for f in sorted((o / 'maps').glob(f'synth_{pre}s[0-9]*/build.json'), key=lambda p: json.loads(p.read_text())['R']):
        b = json.loads(f.read_text())
        m = maps.get(b['R'], {})
        form = ', '.join(m.get('form', [])) if m else '-'
        if m.get('path') == 'reduced':
            form += ' (reduced set)'
        gpu = f"{m['gpu_map_gb']:.2f}" if m.get('gpu_map_gb') is not None else '-'
        host = f"{m['host_rss_after_load_gb']:.2f}" if m.get('host_rss_after_load_gb') is not None else '-'
        eng = f"{m['engine_ms_median']:.1f}" if m.get('engine_ms_median') is not None else '-'
        rows.append(f"| {b['landmarks']:,} | {b['area_km2']:,.2f} | {b['map_triples']:,} | {b['selected']:,} "
                    f"({b['select_cap']:,}) | {b['table_entries']:,} | {100 * b['table_entries'] / b['selected']:.1f}% | "
                    f"{b['subcells']:,} ({100 * b['subcells_at_quota_share']:.1f}%) | {b['build_s']:,.0f} | {form} | "
                    f"{gpu} | {host} | {eng} |")
    return '\n'.join(rows)


def recall_table(world: str, step: float = 0.05) -> str:
    cells = load(C.out_of(world) / 'cells.json') or []
    Rs = sorted({c['R'] for c in cells})
    lm = {c['R']: c['landmarks'] for c in cells}
    sig = sorted({round(c['sigma'], 3) for c in cells})
    sig = [s for s in sig if abs(round(s / step) * step - s) < 1e-9]
    by = {(c['R'], round(c['sigma'], 3)): c for c in cells}
    rows = ['| sigma (m) | ' + ' | '.join(n_short(lm[R]) for R in Rs) + ' |', '|---|' + '---|' * len(Rs)]
    for s in sig:
        rows.append(f'| {s:.2f} | ' + ' | '.join(str(by[(R, s)]['found100']) if (R, s) in by else '' for R in Rs) + ' |')
    return '\n'.join(rows)


def counts_table(world: str) -> str:
    cells = load(C.out_of(world) / 'cells.json') or []
    by = {(c['R'], round(c['sigma'], 3)): c for c in cells}
    Rs = sorted({c['R'] for c in cells})
    rows = ['| landmarks | sigma 0: found / near / wrong | sigma 0.5 | sigma 1.0 | largest control score |',
            '|---|---|---|---|---|']
    for R in Rs:
        f = lambda s: (lambda c: f"{c['found']} / {c['near']} / {c['wrong']}" if c else '')(by.get((R, s)))  # noqa
        c0 = by.get((R, 0.0))
        rows.append(f"| {c0['landmarks']:,} | {f(0.0)} | {f(0.5)} | {f(1.0)} | {c0['control_score_max']:.2f} |")
    return '\n'.join(rows)


def quota_recall_table(world: str, sigmas=(0.0, 0.3, 0.6)) -> str:
    """Found at 100% precision (of 500) per map size for the three quotas at a few noise levels."""
    by, lm = {}, {}
    for q in C.QUOTAS:
        for c in load(C.out_of(world, q) / 'cells.json') or []:
            by[(q, c['R'], round(c['sigma'], 3))] = c
            lm[c['R']] = c['landmarks']
    Rs = sorted(lm)
    rows = ['| sigma (m) | quota | ' + ' | '.join(n_short(lm[R]) for R in Rs) + ' |', '|---|---|' + '---|' * len(Rs)]
    for s in sigmas:
        for q in C.QUOTAS:
            rows.append(f'| {s:.1f} | {q} | ' + ' | '.join(str(by[(q, R, s)]['found100']) if (q, R, s) in by else ''
                                                           for R in Rs) + ' |')
    return '\n'.join(rows)


def quota_table_stats(world: str) -> str:
    """Table entries, share of the selected triples kept, sub-cells at the quota, per quota and map."""
    o = C.out_of(world)
    pre = '' if world == 'plane' else f'{world}_'
    rows = ['| landmarks | selected | entries 128 | entries 256 | entries 512 | kept 128 / 256 / 512 | '
            'sub-cells at quota 128 / 256 / 512 |', '|---|---|---|---|---|---|---|']
    for f in sorted((o / 'maps').glob(f'synth_{pre}s[0-9]*/build.json'), key=lambda p: json.loads(p.read_text())['R']):
        b = json.loads(f.read_text())
        t = {256: b}
        for q in (128, 512):
            t[q] = load(f.parent / f'table_q{q}.json')
        if t[128] is None or t[512] is None:
            continue
        rows.append(f"| {b['landmarks']:,} | {b['selected']:,} | {t[128]['table_entries']:,} | {b['table_entries']:,} | "
                    f"{t[512]['table_entries']:,} | " + ' / '.join(f"{100 * t[q]['table_entries'] / b['selected']:.1f}%"
                                                                  for q in (128, 256, 512)) + ' | ' +
                    ' / '.join(f"{100 * t[q]['subcells_at_quota_share']:.1f}%" for q in (128, 256, 512)) + ' |')
    return '\n'.join(rows)


def first_drop(world: str) -> str:
    """Map size at which the table first drops selected triples, per quota."""
    o = C.out_of(world)
    pre = '' if world == 'plane' else f'{world}_'
    out = []
    for q in C.QUOTAS:
        first = None
        for f in sorted((o / 'maps').glob(f'synth_{pre}s[0-9]*/build.json'), key=lambda p: json.loads(p.read_text())['R']):
            b = json.loads(f.read_text())
            t = b if q == 256 else load(f.parent / f'table_q{q}.json')
            if t is not None and t['table_entries'] < b['selected']:
                first = (b['landmarks'], b['selected'] - t['table_entries'])
                break
        out.append(f'quota {q}: ' + (f'{first[0]:,} landmarks ({first[1]:,} triples dropped)' if first else 'none'))
    return '; '.join(out)


def timing_table(world: str) -> str:
    """Time per query (median / 90% value, ms) of the method's call, stage split (median, ms), candidates and probes
    (median), per map and quota; sigma 0.3 m, exclusive lock."""
    d = C.out_of(world) / 'timing'
    rows = ['| landmarks | quota | form | call (median / 90%) | lookup | fits and votes | groups | count check | '
            'candidates | probes | GPU (GB) | idle % (vmstat) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    lm = {}
    for f in (C.out_of(world) / 'maps').glob('*/build.json'):
        b = json.loads(f.read_text())
        lm[b['R']] = b['landmarks']
    for f in sorted(d.glob('R*_q*.json'), key=lambda p: (int(p.stem[1:].split('_')[0]), int(p.stem.split('q')[-1]))):
        t = json.loads(f.read_text())
        ms = lambda k: f"{1e3 * t[k]:.2f}"  # noqa: E731
        rows.append(f"| {lm.get(t['R'], t['R']):,} | {t['quota']} | {t['form']} | {ms('backend_s_median')} / "
                    f"{ms('backend_s_p90')} | {ms('lookup_median')} | {ms('fits_votes_median')} | {ms('groups_median')} | "
                    f"{ms('count_check_median')} | {t['candidates_median']:,.0f} | {t['probes_median']:,.0f} | "
                    f"{t['gpu_after_load']['total_gb']:.2f} | {min(t['vmstat']['idle_percent'])} |")
    return '\n'.join(rows)


def votes_table(R: int = 9, step: float = 0.1) -> str:
    """Median votes of the group at the true pose (oracle; 0 when no group lies there) and found at 100% precision per
    noise level on the smallest map, the three worlds side by side."""
    by = {}
    for w in C.WORLDS:
        for c in load(C.out_of(w) / 'cells.json') or []:
            if c['R'] == R:
                by[(w, round(c['sigma'], 3))] = c
    sig = sorted({s for (_, s) in by if abs(round(s / step) * step - s) < 1e-9})
    rows = ['| sigma (m) | ' + ' | '.join(f'{NAMES[w]}: votes / found' for w in C.WORLDS) + ' |',
            '|---|' + '---|' * len(C.WORLDS)]
    for s in sig:
        rows.append(f'| {s:.1f} | ' + ' | '.join(
            f"{by[(w, s)]['oracle_votes_median']:.0f} / {by[(w, s)]['found100']}" if (w, s) in by else '' for w in C.WORLDS)
            + ' |')
    return '\n'.join(rows)


def heights_table() -> str:
    d = load(C.BASE / 'checks' / 'real_heights.json')
    rows = ['| map | landmarks | z std (m) | dz std, 8 nearest in x, y (m) | median abs dz (m) | dz std, 8 nearest in 3-D '
            '(m) | median abs dz (m) | map triples (table input) | occupied sub-cells | sub-cells per 1,000 triples |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for name, r in d['real'].items():
        t = r.get('table_selected_triples', {})
        rows.append(f"| {name} | {r['landmarks']:,} | {r['z_std']:.2f} | {r['2d']['dz_std']:.2f} | "
                    f"{r['2d']['dz_abs_median']:.2f} | {r['3d']['dz_std']:.2f} | {r['3d']['dz_abs_median']:.2f} | "
                    f"{t.get('triples', 0):,} | {t.get('subcells', 0):,} | {1000 * t.get('subcells', 0) / max(t.get('triples', 1), 1):.0f} |")
    for w, r in d['synthetic'].items():
        pre = '' if w == 'plane' else f'{w}_'
        for R in (28, 42):                                  # built maps of a size near the real maps (selected triples)
            b = load(C.out_of(w) / 'maps' / f'synth_{pre}s{R:03d}' / 'build.json')
            if b is None:
                continue
            dz = r if R == r['R_dz'] else None
            rows.append(f"| {NAMES[w]}, map R {R} | {b['landmarks']:,} | "
                        + (f"{r['z_std']:.2f} | {r['2d']['dz_std']:.2f} | {r['2d']['dz_abs_median']:.2f} | "
                           f"{r['3d']['dz_std']:.2f} | {r['3d']['dz_abs_median']:.2f}" if dz else ' | '.join(['-'] * 5)) +
                        f" | {b['selected']:,} | {b['subcells']:,} | {1000 * b['subcells'] / b['selected']:.0f} |")
    return '\n'.join(rows)


def stats_table() -> str:
    rows = ['| world | landmarks | map triples | selected | table entries | kept of selected | sub-cells | at quota | from |',
            '|---|---|---|---|---|---|---|---|---|']
    sys.path.insert(0, str(HERE))
    import evaluate as E
    for w in C.WORLDS:
        for p in E.table_points(w):
            rows.append(f"| {NAMES[w]} | {p['landmarks']:,} | {p['map_triples']:,} | {p['selected']:,} | "
                        f"{p['table_entries']:,} | {100 * p['table_entries'] / p['selected']:.1f}% | {p['subcells']:,} | "
                        f"{100 * p['subcells_at_quota_share']:.1f}% | {p['source']} |")
    return '\n'.join(rows)


def reduced_table() -> str:
    rows = ['| map (landmarks) | cell | iterations | landmarks of the last set | of which table entries | tiles | '
            'largest rho (m) |', '|---|---|---|---|---|---|---|']
    for d in sorted((C.BASE / 'runs' / 'red').glob('s[0-9]*')):
        for f in sorted(d.glob('*.cover.json')):
            c = json.loads(f.read_text())
            it = c['iterations']
            rows.append(f"| R {c['R']} | {c['kind']} {c['sigma']:.2f} | {len(it)} | {it[-1]['landmarks']:,} | "
                        f"{it[-1]['table_landmarks']:,} | {it[-1]['tiles']:,} | {c['rho_max']:.1f} |")
    return '\n'.join(rows)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('maps', 'all'):
        for w in C.WORLDS:
            print(f'\n### maps, {NAMES[w]}\n\n' + maps_table(w))
    if what in ('recall', 'all'):
        for w in C.WORLDS:
            print(f'\n### recall, {NAMES[w]}\n\n' + recall_table(w))
    if what in ('counts', 'all'):
        for w in C.WORLDS:
            print(f'\n### counts, {NAMES[w]}\n\n' + counts_table(w))
    if what in ('quota', 'all'):
        for w in C.WORLDS:
            print(f'\n### quota, {NAMES[w]}\n\nfirst drop: ' + first_drop(w) + '\n\n' + quota_recall_table(w) + '\n\n'
                  + quota_table_stats(w))
    if what in ('timing', 'all'):
        for w in C.WORLDS:
            print(f'\n### timing, {NAMES[w]}\n\n' + timing_table(w))
    if what in ('votes', 'all'):
        print('\n### votes at the true pose, smallest map\n\n' + votes_table())
    if what in ('heights', 'all'):
        print('\n### heights\n\n' + heights_table())
    if what in ('stats', 'all'):
        print('\n### table statistics\n\n' + stats_table())
    if what in ('reduced', 'all'):
        print('\n### reduced set\n\n' + reduced_table())


if __name__ == '__main__':
    main()
