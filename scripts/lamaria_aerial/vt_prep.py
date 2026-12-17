import sys, numpy as np, vt_common as V
V.mask_lidar(); V.mask_cad()
for s in sys.argv[1:]:
    for lp in (25.0, 40.0):
        P=V.pieces(s, lp)
        nl=[len(p['segs']) for p in P]
        print(s, lp, len(P), 'lines/piece med', np.median(nl), 'sum', sum(nl), flush=True)
