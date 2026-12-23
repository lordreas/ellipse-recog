"""Evaluation of the Outram-protocol runs (docs/outram_protocol.md). Reads the ground truth (evaluation only).

Readings per pair (queries every scan) and method (ours_uf single scan, ours_ufa accumulated query):
- forced answer (the method's pose, no refusal): success = translation error < 5 m and rotation error < 10 deg
  (Outram), mean errors of the successes; found = 2 m / 5 deg (ours);
- with our decision (frozen map rule: S, G >= 3 against the map-only statistics of the map; single scan: mode
  'final', at least 20 views; accumulation: 'final_accrw', at least 100 views): answered share, success among the
  answers, wrong (> 15 m), found;
- the 500-query sample with the truth corrected by registration (truth.py);
- time per query (timing passes, exclusive GPU lock, extraction of the query scan included) and bytes of the maps.

  evaluate.py   -> OP/eval.json, OP/eval.md
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('outram_run', HERE / 'run.py')
RN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RN)
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'lidar_benchmarks'))
import map_null as MN  # noqa: E402

OP = RN.OP
DEC = {'ours_uf': ('final', 'final', False, 20), 'ours_ufa': ('final_accr', 'final_accrw', True, 100)}
RAW = {'DCC01': 5542, 'DCC02': 7561, 'KAIST01': 8226, 'KAIST03': 8629}      # scans of Outram's Table I


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def load(method, qseq, mseq, tag=''):
    return [json.loads(x) for x in open(OP / 'runs' / method / f'{qseq}_{mseq}{tag}.jsonl')]


def errors(P, rows, ref=None):
    te, re = [], []
    for r in rows:
        T = P[r['frame']] if ref is None or r['frame'] not in ref else ref[r['frame']]
        if r['est'] is None:
            te.append(np.inf), re.append(np.inf)
            continue
        E = np.asarray(r['est']).reshape(4, 4)
        te.append(float(np.linalg.norm(E[:3, 3] - T[:3, 3])))
        re.append(rot_deg(E[:3, :3].T @ T[:3, :3]))
    return np.array(te), np.array(re)


def decision(method, mseq, rows):
    """acc (bool per row), S, G, views of the map."""
    smode, rmode, window, minv = DEC[method]
    z = np.load(OP / 'map_null' / smode / f'ours_u_{mseq}.npz')
    MN.set_mode(rmode)
    r = MN.file_rule(z, window=window)
    ok = np.isfinite(r['best'])
    best, lead = r['best'][ok], r['lead'][ok]
    s = np.array([-np.inf if x.get('lm_pick') is None else float(x['lm_score'][int(x['lm_pick'])]) for x in rows])
    g = np.array([-np.inf if x.get('lm_margin') is None else float(x['lm_margin']) for x in rows])
    if len(best) < minv:
        return np.zeros(len(rows), bool), None, None, len(best)
    S = -np.log10(MN.tail_p(s, MN.tail_model(best)))
    G = -np.log10(MN.tail_p(g, MN.tail_model(lead)))
    est = np.array([x['est'] is not None for x in rows])
    return est & (S >= 3) & (G >= 3), S, G, len(best)


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def main():
    D = RN.Dm.dataset('mulran')
    res = {}
    tr = OP / 'truth' / 'samples.parquet'
    T = pd.read_parquet(tr) if tr.exists() else None
    for qseq, mseq in RN.PAIRS.items():
        P = D.poses(qseq)
        for method in ('ours_uf', 'ours_ufa'):
            f = OP / 'runs' / method / f'{qseq}_{mseq}.jsonl'
            if not f.exists():
                continue
            rows = load(method, qseq, mseq)
            te, re = errors(P, rows)
            n = len(rows)
            ok5 = (te < 5) & (re < 10)
            fd = (te <= 2) & (re <= 5)
            acc, S, G, V = decision(method, mseq, rows)
            o = dict(queries=n, scans_paper=RAW[qseq],
                     forced=dict(success=int(ok5.sum()), rate=pct(ok5.sum(), n), rate_of_paper_scans=pct(ok5.sum(), RAW[qseq]),
                                 ate=round(float(te[ok5].mean()), 3), are=round(float(re[ok5].mean()), 3),
                                 found=int(fd.sum()), found_rate=pct(fd.sum(), n),
                                 wrong=int((te > 15).sum()), median_te=round(float(np.median(te)), 2)),
                     decision=dict(views=V, answered=int(acc.sum()), answered_share=pct(acc.sum(), n),
                                   success=int((acc & ok5).sum()), success_of_answers=pct((acc & ok5).sum(), acc.sum()),
                                   success_of_queries=pct((acc & ok5).sum(), n),
                                   wrong=int((acc & (te > 15)).sum()), found=int((acc & fd).sum()),
                                   found_of_queries=pct((acc & fd).sum(), n),
                                   near=int((acc & ~fd & (te <= 15)).sum())))
            if T is not None:
                t = T[T['seq'] == qseq]
                cnt = t[t['same'] & (t['start_b'] == 'ours_uf')]
                ref = {int(r.frame): np.asarray(r.W).reshape(4, 4) for r in cnt.itertuples()}
                by = {r['frame']: (k, r) for k, r in enumerate(rows)}
                sel = [by[int(x)][0] for x in t['frame']]
                srows = [rows[k] for k in sel]
                te0, re0 = te[sel], re[sel]
                te1, re1 = errors(P, srows, ref)
                s0, s1 = (te0 < 5) & (re0 < 10), (te1 < 5) & (re1 < 10)
                f0, f1 = (te0 <= 2) & (re0 <= 5), (te1 <= 2) & (re1 <= 5)
                a = acc[sel]
                o['sample'] = dict(n=len(sel), counted=len(ref), far=int((t['start_b'] == 'truth').sum()),
                                   offset_median=round(float(np.median(np.hypot(cnt['off_x'], cnt['off_y']))), 2) if len(cnt) else None,
                                   offset_p90=round(float(np.quantile(np.hypot(cnt['off_x'], cnt['off_y']), 0.9)), 2) if len(cnt) else None,
                                   forced_success_stored=int(s0.sum()), forced_success_corrected=int(s1.sum()),
                                   failures_5m_stored=int((~s0).sum()), failures_5m_offset=int((~s0 & s1).sum()),
                                   failures_5m_stay=int((~s0 & ~s1).sum()), success_lost=int((s0 & ~s1).sum()),
                                   forced_rate_stored=pct(s0.sum(), len(sel)), forced_rate_corrected=pct(s1.sum(), len(sel)),
                                   ate_corrected=round(float(te1[s1].mean()), 3) if s1.any() else None,
                                   are_corrected=round(float(re1[s1].mean()), 3) if s1.any() else None,
                                   found_stored=int(f0.sum()), found_corrected=int(f1.sum()),
                                   dec_answered=int(a.sum()), dec_success_stored=int((a & s0).sum()),
                                   dec_success_corrected=int((a & s1).sum()), dec_found_stored=int((a & f0).sum()),
                                   dec_found_corrected=int((a & f1).sum()), dec_wrong=int((a & (te0 > 15)).sum()))
            ft = OP / 'runs' / method / f'{qseq}_{mseq}_time.jsonl'
            if ft.exists():
                tt = load(method, qseq, mseq, '_time')
                w = np.array([x['wall_s'] for x in tt]) * 1e3
                fe = np.array([x['timing'].get('frontend_wall_s', np.nan) for x in tt]) * 1e3
                be = np.array([x['timing'].get('backend_s', np.nan) for x in tt]) * 1e3
                o['time_ms'] = dict(n=len(tt), median=round(float(np.median(w)), 1), p90=round(float(np.quantile(w, 0.9)), 1),
                                    mean=round(float(w.mean()), 1), frontend_median=round(float(np.nanmedian(fe)), 1),
                                    engine_median=round(float(np.nanmedian(be)), 1))
            res[f'{qseq}/{method}'] = o
            print(qseq, method, json.dumps(o), flush=True)
    for mseq in sorted(set(RN.PAIRS.values())):
        wd = RN.map_dir(mseq)
        eng = sorted((OP / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'ours_u_{mseq}-map-*'))
        lm = (wd / 'landmarks.npz').stat().st_size
        res[f'map/{mseq}'] = dict(keyframes=int(len(np.load(wd / 'landmarks.npz')['keyframes'])),
                                  landmarks_mb=round(lm / 1e6, 2), index_mb=round((wd / 'index.npz').stat().st_size / 1e6, 1)
                                  if (wd / 'index.npz').exists() else None,
                                  engine_files={p.name: round(p.stat().st_size / 1e6, 1) for p in eng}, stats_bytes=24,
                                  km=round(float(np.linalg.norm(np.diff(D.poses(mseq)[:, :3, 3], axis=0), axis=1).sum() / 1e3), 2))
        print(mseq, json.dumps(res[f'map/{mseq}']), flush=True)
    (OP / 'eval.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
