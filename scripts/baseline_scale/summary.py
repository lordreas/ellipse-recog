"""One line per (method, query set, row): own map against the largest step (input for docs/baseline_scale.md)."""
import report as R
import fullscale as F

thr_all = R.MS.thresholds()
for m in R.METHODS:
    for q in F.QSETS:
        thr = thr_all[F.THR_KEY[q]].get(m, {}).get('threshold')
        for row in ('all', 'car'):
            ev = R.evaluate(q, row, m, thr)
            if ev is None:
                continue
            res, meta = ev
            o, f = res['own'], res[res['last']]
            print(f"{m} {q} {row} | own {o['found']}/{o['near']}/{o['wrong']} R1 {100 * o['r1'] / o['pos']:.1f} "
                  f"fa {o['P_place']}/{o['P_pose']} ({o['A']},{o['W']}) | {res['last']} {f['km']:.0f}km {f['entries']} "
                  f"{f['found']}/{f['near']}/{f['wrong']} D{f['distractor']} X{f['xans']} R1 {100 * f['r1'] / f['pos']:.1f} "
                  f"dwin {f['dwin']}/{f['dwin_pos']} d>t sim {f.get('sim_d_gt_own_pos')} sc {f.get('sc_d_gt_own_pos')} "
                  f"dmax {f.get('sc_d_max', 0):.3g} true p50 {f.get('sc_o_p50_pos', 0):.3g} | fa {f['P_place']}/{f['P_pose']} "
                  f"({f['A']},{f['W']}) | ms {o['ms_desc']:.1f} / {o['ms_retr']:.2f}->{f['ms_retr']:.2f} / {f['ms_pose']:.1f}"
                  f" | src {f.get('strong_d_src')}")
