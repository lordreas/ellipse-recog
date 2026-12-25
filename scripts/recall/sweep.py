"""Recall study: second look by the accumulated query at a stricter level L of its own tests (S, G >= L, F >= 3.7 + L - 3),
so that the union of the two tests stays near the set rate (Bonferroni: 1e-3 + 10^-L)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import ana as A

d = pd.read_pickle(A.BIG / 'eval_second_acc.pkl')
a1 = A.accept(d, 'final'); l1 = A.label(d, 'final', a1)
inmap = (d['own'] & (d['dmin'] <= 5.0)).to_numpy()
h1 = A.accept(d, 'final', hard=True) & inmap
for L in (3.0, 3.5, 4.0, 4.5):
    out = []
    for hard in (False, True):
        h = 'h' if hard else ''
        S, G, F = (d[f'{h}{c}a'].to_numpy(float) for c in ('S', 'G', 'F'))
        ok = np.isfinite(d['sa'].to_numpy(float)) & (d['nviews_a'] >= 100).to_numpy() & (S >= L) & (G >= L) & (F >= 3.7 + L - 3)
        out.append(ok)
    la = A.label_acc(d, out[0]); comb = np.where(l1 != 'none', l1, la); hc = h1 | (out[1] & inmap)
    row = []
    for st in sorted(d['set'].unique()):
        m = (d['set'] == st).to_numpy()
        row.append(f"{A.SETNAME[st]}: " + ' / '.join(str(int((comb[m] == k).sum())) for k in ('found', 'near', 'wrong', 'control')) + f", h {int(hc[m].sum())}/{int(inmap[m].sum())}")
    print(f'| acc second look at level {L} | ' + ' | '.join(row) + ' |')

# distance of the hard-query false answers of the accumulated row from the truth (window length 60 m)
e = d.set_index(['set', 'job', 'uid'])
dist = []
for dd, H in A.load_rows('acc'):
    st, job = dd['set'].iloc[0], dd['job'].iloc[0]
    T = np.array(dd['truth'].tolist()).reshape(-1, 4, 4)[:, :3, 3]
    pk, s, g, o, ok = A.simulate(H['split'][..., 0], H['t'], H['split'], drop_pos=T)
    te = np.linalg.norm(H['t'][np.arange(len(dd)), pk] - T, axis=1)
    keys = list(zip(dd['set'], dd['job'], dd['uid']))
    x = e.loc[keys]
    hacc = (np.isfinite(x['sa'].to_numpy(float)) & (x['hSa'].to_numpy() >= 3) & (x['hGa'].to_numpy() >= 3)
            & (x['hFa'].to_numpy() >= 3.7) & (x['own'].to_numpy(bool)) & (x['dmin'].to_numpy() <= 5))
    dist += list(te[hacc])
dist = np.array(dist)
print('acc hard false answers:', len(dist), 'distance to truth (m) quartiles', np.percentile(dist, [0, 25, 50, 75, 100]).round(1),
      'share within 60 m', np.mean(dist <= 60).round(2))
