"""Tables of the baseline-scale runs (fullscale.py run): data/work/demos/baseline_scale/report.md.

Per (method, query set, row, step): form (b) found / near / wrong / answer in a distractor part over all queries at the
frozen threshold; out-of-map answers (same step without the own map; every answer is false); form (a) over the
positives (an own-map entry within 5 m): true by place / by pose (answers, wrong); recall@1 at 5 m of the first
candidate before the threshold; queries whose first candidate lies in a distractor part; best distractor against the
true candidate (global similarity, threshold score); median ms per stage; memory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullscale as F  # noqa: E402

MS, Pa = F.MS, F.Pa
METHODS = ('bevplace', 'egonn', 'sc')


def rot_err(T, G):
    return float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1))))


def load(q, row, m):
    f = F.OUT / F.RUNS / f'{q}_{row}_{m}.jsonl'
    if not f.exists():
        return None, None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return rows, json.loads(f.with_suffix('.meta.json').read_text())


def evaluate(q, row, m, thr):
    rows, meta = load(q, row, m)
    if rows is None:
        return None
    data, qseq, mseq = F.QSETS[q][:3]
    D = Pa.source(data)
    Pq = D.poses(qseq)
    own = D.poses(mseq)[F.own_frames(q)]
    n_own = meta['n_own']
    gt = np.stack([Pq[r['frame']] for r in rows])
    dmin = np.min(np.linalg.norm(gt[:, None, :3, 3] - own[None, :, :3, 3], axis=2), axis=1)
    pos = dmin <= 5.0

    def ok(s):
        return s is not None and s > thr if thr is not None else s is not None

    out = {}
    for st in [s for s in F.STEPS if s in meta['steps']]:
        c = dict(found=0, near=0, wrong=0, distractor=0, A=0, P_place=0, P_pose=0, W=0, r1=0, dwin=0, dwin_pos=0,
                 xans=0, flips=0)
        tr, tp, td, dsim, osim, dsc, osc, x_sc = [], [], [], [], [], [], [], []
        for k, r in enumerate(rows):
            s = r['steps'][st]
            td.append(r['t_desc'])
            tr.append(s['t_retr'])
            tp.append(s['t_pose'])
            c['flips'] += int(bool(s.get('flip')))
            isd = s['c'] >= n_own
            c['dwin'] += int(isd)
            c['dwin_pos'] += int(isd and pos[k])
            if pos[k] and not isd and np.linalg.norm(own[s['c'], :3, 3] - gt[k, :3, 3]) <= 5.0:
                c['r1'] += 1
            if st != 'own':
                x = r['x'][st]
                dsim.append(x['sim'])
                osim.append(r['own']['sim'])
                dsc.append(x['score'] if x['score'] is not None else 0.0)
                osc.append(r['own']['score'] if r['own']['score'] is not None else 0.0)
                c['xans'] += int(ok(x['score']) and x['est'] is not None)
            if not (ok(s['score']) and s['est'] is not None):
                continue
            T = np.asarray(s['est']).reshape(4, 4)
            if pos[k]:
                c['A'] += 1
            if isd:
                c['distractor'] += 1
                if pos[k]:
                    c['W'] += 1
                continue
            te = float(np.linalg.norm(T[:3, 3] - gt[k, :3, 3]))
            re = rot_err(T, gt[k])
            lab = 'found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
            c[lab] += 1
            if pos[k]:
                if te <= 5:
                    c['P_place'] += 1
                else:
                    c['W'] += 1
                if lab == 'found':
                    c['P_pose'] += 1
        c['n'] = len(rows)
        c['pos'] = int(pos.sum())
        c['entries'] = n_own + meta['steps'][st]['E']
        c['km'] = meta['steps'][st]['km']
        c['ms_desc'] = 1e3 * float(np.median(td))
        c['ms_retr'] = 1e3 * float(np.median(tr))
        c['ms_pose'] = 1e3 * float(np.median(tp))
        if dsim:
            dsim, osim, dsc, osc = map(np.asarray, (dsim, osim, dsc, osc))
            c['sim_d_gt_own'] = int((dsim > osim).sum())
            c['sim_d_gt_own_pos'] = int(((dsim > osim) & pos).sum())
            c['sim_d_p50'], c['sim_d_p99'], c['sim_d_max'] = (float(np.percentile(dsim, 50)),
                                                             float(np.percentile(dsim, 99)), float(dsim.max()))
            c['sim_o_p50_pos'] = float(np.median(osim[pos])) if pos.any() else float('nan')
            c['sc_d_p50'], c['sc_d_p99'], c['sc_d_max'] = (float(np.percentile(dsc, 50)), float(np.percentile(dsc, 99)),
                                                          float(dsc.max()))
            c['sc_o_p50_pos'] = float(np.median(osc[pos])) if pos.any() else float('nan')
            c['sc_d_gt_own_pos'] = int(((dsc > osc) & pos).sum())
        out[st] = c
    # data set of the best distractor (step full) for the queries where its score reaches half the threshold
    last = [st for st in F.STEPS if st in meta['steps']][-1]
    cum = np.cumsum(meta['block_sizes'])
    src = {}
    for r in rows:
        x = r['x'][last]
        s = x['score'] if x['score'] is not None else 0.0
        if thr is not None and s >= 0.5 * thr:
            b = int(np.searchsorted(cum, x['c'], 'right'))
            key = meta['block_data'][b]
            src[key] = src.get(key, 0) + 1
    out[last]['strong_d_src'] = src
    out['last'] = last
    return out, meta


def fit(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0])


def main():
    thr_all = MS.thresholds()
    L = ['# Baseline scale: results (written by scripts/baseline_scale/report.py)', '',
         'Found / near / wrong (2 m and 5 deg; beyond 15 m) and D = answers in a distractor part, over all 1,000 queries, '
         'at the frozen threshold. X = out-of-map answers (the same step without the own map; every answer is false). '
         'Form (a): over the positives (an own-map entry within 5 m): true by place (5 m) / by pose (answers A, wrong W). '
         'R@1 = first candidate within 5 m, before the threshold, over the positives. Dwin = queries whose first '
         'candidate is in a distractor part (all / positives). Sim / score of the best distractor: median / p99 / max; '
         '"d>t" = positives where the best distractor beats the best own-map candidate. ms: median per stage.', '']
    laws = []
    for m in METHODS:
        for q in F.QSETS:
            thr = thr_all[F.THR_KEY[q]].get(m, {}).get('threshold')
            for row in ('all', 'car'):
                ev = evaluate(q, row, m, thr)
                if ev is None:
                    continue
                res, meta = ev
                L += [f'## {m}, {q}, row {row} (threshold {thr}; positives {res["own"]["pos"]} of {res["own"]["n"]})', '',
                      '| step | km | entries | found | near | wrong | D | X | form (a) place / pose (A, W) | R@1 | Dwin | '
                      'fp16 flips | sim best distractor (true p50) | d>t sim | score best distractor (true p50) | d>t score '
                      '| ms desc / retr / pose |', '|' + '---|' * 17]
                xs, ys = [], []
                for st in [s for s in F.STEPS if s in res]:  # noqa
                    c = res[st]
                    km = c['km'] if st != 'own' else 0.0
                    simtxt = scotxt = dts = dtc = ''
                    if 'sim_d_p50' in c:
                        simtxt = f"{c['sim_d_p50']:.3f} / {c['sim_d_p99']:.3f} / {c['sim_d_max']:.3f} ({c['sim_o_p50_pos']:.3f})"
                        scotxt = f"{c['sc_d_p50']:.3g} / {c['sc_d_p99']:.3g} / {c['sc_d_max']:.3g} ({c['sc_o_p50_pos']:.3g})"
                        dts, dtc = str(c['sim_d_gt_own_pos']), str(c['sc_d_gt_own_pos'])
                    L.append(f"| {st} | {km:.1f} | {c['entries']} | {c['found']} | {c['near']} | {c['wrong']} | "
                             f"{c['distractor']} | {c['xans'] if st != 'own' else ''} | {c['P_place']} / {c['P_pose']} "
                             f"({c['A']}, {c['W']}) | {100 * c['r1'] / max(c['pos'], 1):.1f} | {c['dwin']} / "
                             f"{c['dwin_pos']} | {c['flips']} | {simtxt} | {dts} | {scotxt} | {dtc} | "
                             f"{c['ms_desc']:.1f} / {c['ms_retr']:.2f} / {c['ms_pose']:.1f} |")
                    if st in ('30', '100', '300', 'full', '316', '1000'):
                        xs.append(c['entries'])
                        ys.append(c['ms_retr'])
                tb = meta['table_bytes']
                last = res['last']
                n_full = res[last]['entries']
                mem = ', '.join(f'{k} {v / 1e9:.2f} GB ({v / n_full / 1e3:.1f} KB per entry)' for k, v in tb.items())
                L += ['', f"Memory at step {last} ({n_full} entries): {mem}; host peak {meta['host_peak_gb']:.2f} GB"
                      + (f", GPU peak {meta['gpu_peak_gb']:.2f} GB" if 'gpu_peak_gb' in meta else '')
                      + f"; table load {meta['load_s']:.0f} s. Best distractor (largest step) with at least half the "
                      f"threshold score, by data set: {res[last]['strong_d_src'] or 'none'}.", '']
                laws.append(f'| {m} | {q} | {row} | {fit(xs, ys):+.2f} | {ys[-1]:.2f} | '
                            f"{', '.join(f'{v / n_full / 1e3:.1f}' for v in tb.values())} |")
    L += ['Not run: EgoNN nclt0204 and nclt0317 (both rows), stopped by the lead on 2026-12-07 to free the GPU; '
          'EgoNN ends at 300 km (all rows) and 100 km (car rows).', '']
    L += ['## Laws (retrieval ms against entries, log-log slope over 30 km .. full)', '',
          '| method | query set | row | slope of retrieval ms | retrieval ms at full | KB per entry (table parts) |',
          '|---|---|---|---|---|---|'] + laws
    (F.OUT / ('report1000.md' if F.RUNS == 'runs1000' else 'report.md')).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
