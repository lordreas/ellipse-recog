"""Markdown tables of docs/jetson_runtime.md from WORK_ROOT/demos/jetson/out/summary.json (compare.py, Jetson against
the workstation) and summary_ws.json (compare.py --jetson ws --ws ws: the workstation run alone).

    WORK_ROOT=... python scripts/jetson/tables.py
"""
from __future__ import annotations

import json

from common import BENCH

S = json.loads((BENCH / 'out' / 'summary.json').read_text())
W = json.loads((BENCH / 'out' / 'summary_ws.json').read_text())
DS = {'gs': ('gs_tri', 'gs_quad8'), 'fw': ('fw_tri', 'fw_quad8'),
      'sp': ('sp_ss_single', 'sp_ss_grow', 'sp_obj_single', 'sp_obj_grow')}
GROUPS = {'gs': ['all'], 'fw': ['same', 'opposite', 'other drives'], 'sp': ['all']}
FE = {'gs': [('objects_ms', 'objects')], 'fw': [('objects_ms', 'objects')],
      'sp': [('gicp_ms', 'submap: GICP of the window'), ('gicp_pair_ms', 'submap: GICP of one new scan pair'),
             ('accumulate_level_ms', 'submap: accumulation and levelling'), ('objects_ms', 'objects (processor)'),
             ('ss_ms', 'scale space ss_tsdf@D030 (graphics processor)')]}


def f(x, d=1):
    return '-' if x is None else f'{x:.{d}f}'


def cpu(row, g, t, src):
    r = src['rows'].get(f'{row}_cpu_t{t}')
    if not r:
        return '-'
    x = r['jetson'].get(g)
    return f"{f(x['med'])} ({x['n']})" if x else '-'


def power(stem):
    p = S.get('power', {}).get(stem)
    return p


for ds, rows in DS.items():
    print(f'\n### {ds}: engine\n')
    print('| row | group | queries | differ (status / pose) | Jetson GPU med / p90 / p99 ms | Jetson stages lookup / vote / '
          'count+groups / decision ms | Jetson CPU 1 / 8 threads med ms (queries) | workstation GPU med / p90 ms '
          '(this script) | workstation CPU 1 / 8 threads med ms |')
    print('|---|---|---|---|---|---|---|---|---|')
    for row in rows:
        r, w = S['rows'].get(row), W['rows'].get(row)
        for g in GROUPS[ds]:
            j = r['jetson'].get(g) if r else None
            c = r.get('correct') if r else None
            wj = w['jetson'].get(g) if w else None
            base = row.replace('_single', '').replace('_grow', '')
            cp = f"{cpu(row, g, 1, S)} / {cpu(row, g, 8, S)}" if not row.endswith('_grow') else 'no CPU path'
            wc = f"{cpu(row, g, 1, W)} / {cpu(row, g, 8, W)}" if not row.endswith('_grow') else '-'
            print(f"| {row} | {g} | {j['n'] if j else '-'} | "
                  f"{(str(c['status_differ']) + ' / ' + str(c['pose_differ'])) if c else '-'} | "
                  f"{f(j['med']) + ' / ' + f(j['p90']) + ' / ' + f(j['p99']) if j else '-'} | "
                  f"{' / '.join(f(j[k], 2) for k in ('lookup', 'vote', 'verify+group', 'decide')) if j else '-'} | "
                  f"{cp} | {f(wj['med'], 2) + ' / ' + f(wj['p90'], 2) if wj else '-'} | {wc} |")
    print(f'\n### {ds}: map and memory (Jetson; per map of the row)\n')
    print('| row | map | map on disk MB | load s (first run) | GPU map MB | GPU working peak MB | process peak RSS MB | '
          'idle / run board power W | GPU load before / during % | energy per query mJ |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for row in rows:
        r = S['rows'].get(row)
        if not r:
            continue
        p = power(row)
        e = p['run_w'] * r['jetson']['all']['med'] if p else None
        for ld in r['loads']:
            print(f"| {row} | {ld['map'].split('/')[-1]} | {f(r['files_bytes'] / 2 ** 20 / max(len(r['loads']), 1), 0)} | "
                  f"{f(ld['load_s'], 2)} | {f(ld.get('gpu_map_mb'))} | {f(ld.get('gpu_work_peak_mb'))} | "
                  f"{f(ld['end_VmHWM'], 0)} | {(f(p['idle_w']) + ' / ' + f(p['run_w'])) if p else '-'} | "
                  f"{(f(p['idle_gr3d'], 0) + ' / ' + f(p['run_gr3d'], 0)) if p else '-'} | {f(e, 0)} |")
    fe = S['fe'][ds]
    print(f'\n### {ds}: front-end per scan (50 scans; median / p90 ms)\n')
    print('| stage | where | Jetson | workstation | landmarks differ (scans with another count / largest distance m) |')
    print('|---|---|---|---|---|')
    lm = fe.get('lm') or {}
    for k, name in FE[ds]:
        jj, ww = (fe.get('jetson') or {}).get(k), (fe.get('ws') or {}).get(k)
        key = 'ss' if k == 'ss_ms' else ('objects' if k == 'objects_ms' else None)
        d = lm.get(key) if key else None
        dtxt = (f"{d['count_differ']} / {d['max_d']:.1e} ({d['landmarks_a']} against {d['landmarks']} landmarks, "
                f"{d['beyond_1cm']} more than 1 cm from every workstation landmark)") if d else '-'
        print(f"| {name} | {'graphics processor' if k == 'ss_ms' else 'processor'} | "
              f"{(f(jj[0]) + ' / ' + f(jj[1])) if jj else '-'} | {(f(ww[0]) + ' / ' + f(ww[1])) if ww else '-'} | "
              f"{dtxt} |")
    p = power(f'fe_{ds}')
    if p:
        print(f"\nfront-end {ds}: board power idle {f(p['idle_w'])} W, run {f(p['run_w'])} W; GPU load before "
              f"{f(p['idle_gr3d'], 0)}%, during {f(p['run_gr3d'], 0)}%")
print('\n### quiet check and loads\n')
for k, v in S.get('power', {}).items():
    print(f"- {k}: load average before {v['load_idle']}, row {v['seconds']:.0f} s")
