"""Section 5.1 table: map-only orders of the sub-cell entries against the even selection, K = 256 and 128 (no code).
Per order, K, query set and step: the right pose among the candidates of the count check (ORACLE: one of the 5
candidates within 2 m), found / near / wrong / distractor under rule A (own-map statistics of the same order and K) and
under the frozen pair, map tuples read, whole call median / p90 ms (exclusive lock).

  orders_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import d2  # noqa: E402

B, MN = d2.B, d2.MN
frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
STEPS = ('own', '10', '30', '100', 'm300')


def right_in_cands(qs, rows):
    """ORACLE: queries with a candidate of the count check within 2 m of the truth (bits_ours.cmd_size rule)."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    T = {int(i): z['T'][k] for k, i in enumerate(np.load(B.OUT / 'queries' / f'{qs}_frames.npy'))}
    n = 0
    for r in rows:
        if not isinstance(r.get('lm_score'), list) or r.get('lm_pick') is None or not r.get('g_t'):
            continue
        sc, g, k = np.array(r['lm_score'], float), np.array(r['g_t']), int(r['lm_pick'])
        d = np.linalg.norm(g[:, :2] - T[r['frame']][:2, 3], axis=1)
        idx = list(range(1, k + 1)) + [0] + list(range(k + 1, len(g)))
        n += int((d[idx][:len(sc)] <= 2).any())
    return n


def main():
    recs = []
    print('| query set | step | order | K | right pose among the candidates | rule A: found / near / wrong / distractor | '
          'frozen pair | reads | ms median (p90) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for qs in ('n0526', 'k13'):
        for st in STEPS:
            for o in d2.ORDERS:
                for k in (256, 128):
                    f = C.OUT / 'sl_runs' / qs / st / f'{B.fname(f"member=65536+ccap={k}")}_o{o}.jsonl'
                    nf = d2.NULL / f'{qs}_O_{o}_{k}.npz'
                    if not (f.exists() and nf.exists()):
                        continue
                    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                    r = MN.file_rule(np.load(nf))
                    ok = np.isfinite(r['best'])
                    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
                    s, g, has = MN.sg(rows)
                    with np.errstate(all='ignore'):
                        S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
                    ca = d2.classify(qs, rows, has & (S >= 3) & (G >= 3))
                    pair = frozen[B.QSETS[qs]['pair']]
                    cp = d2.classify(qs, rows, has & (s >= pair['theta']) & (g >= pair['delta']))
                    w = np.array([x['wall_s'] for x in rows]) * 1e3
                    rd = float(np.median([x['counts'].get('examined', 0) for x in rows]))
                    rc = right_in_cands(qs, rows)
                    fmt = lambda c: f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"  # noqa: E731
                    print(f'| {qs} | {st} | {o} | {k} | {rc} | {fmt(ca)} | {fmt(cp)} | {rd / 1e6:.0f} M | '
                          f'{np.median(w):.1f} ({np.percentile(w, 90):.1f}) |')
                    recs.append(dict(qset=qs, step=st, order=o, K=k, right=rc, ruleA=ca, pair=cp, reads=rd,
                                     ms=float(np.median(w)), ms90=float(np.percentile(w, 90))))
    (C.OUT / 'orders_table.json').write_text(json.dumps(recs, indent=1))


if __name__ == '__main__':
    main()
