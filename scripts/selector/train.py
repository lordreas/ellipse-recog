"""Selectors of the query triples (docs/selector.md): logistic regression on a few features and a small MLP, one model
for all data sets, trained on the training sets of data.py only (the validation sets k13 and n0526 are never read here
but by ``offline``). Processor only.

  train.py fit                 models -> SEL/models/<name>.npz (lr5, mlp_g: geometry, mlp_gr: geometry + map reads)
  train.py offline             found-again triples and map entries read of the selected triples, every rule, budgets
                               1,024 and 512, training (held-out queries) and validation sets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'src'))
import seldata as SD  # noqa: E402
from ellipse_recog.gpu import select_tri as ST  # noqa: E402

MODELS = SD.SEL / 'models'
NEG = 3000              # negatives per training query (weighted to all)
HOLD = 0.15             # share of the training queries held out (model choice)
SEED = 20261208


def load(name):
    z = np.load(SD.SEL / 'labels' / f'{name}.npz')
    return dict(F=z['F'], y=z['ntrue'] > 0, reads=z['reads'], ncand=z['ncand'], off=z['off'], frame=z['frame'])


def family(name):
    return SD.FAMILY[name[0]] if name not in SD.VAL else ('kitti' if name == 'k13' else 'nclt')


def split_queries(sets):
    """(train, hold) lists of (set, query index) with a fixed draw."""
    rng = np.random.default_rng(SEED)
    tr, ho = [], []
    for s, d in sets.items():
        for q in range(len(d['off']) - 1):
            (ho if rng.random() < HOLD else tr).append((s, q))
    return tr, ho


def sample(sets, qlist, rng):
    """Rows of the training queries: all positives and NEG negatives each (weight = negatives / NEG); every data-set
    family gets the same total weight."""
    X, Y, W, fam = [], [], [], []
    for s, q in qlist:
        d = sets[s]
        a, b = d['off'][q], d['off'][q + 1]
        y = d['y'][a:b]
        pos = np.flatnonzero(y)
        neg = np.flatnonzero(~y)
        w_neg = 1.0
        if len(neg) > NEG:
            w_neg = len(neg) / NEG
            neg = rng.choice(neg, NEG, replace=False)
        idx = np.r_[pos, neg]
        X.append(d['F'][a:b][idx].astype(np.float32))
        Y.append(y[idx].astype(np.float32))
        W.append(np.r_[np.ones(len(pos)), np.full(len(neg), w_neg)].astype(np.float32))
        fam.append(np.full(len(idx), ['kitti', 'nclt', 'mulran'].index(family(s))))
    X, Y, W, fam = np.concatenate(X), np.concatenate(Y), np.concatenate(W), np.concatenate(fam)
    for f in range(3):
        m = fam == f
        if m.any():
            W[m] *= W.sum() / 3 / W[m].sum()
    return X, Y, W / W.mean()


def topk_metric(sets, qlist, score_fn, B):
    """Sum over queries of found-again triples, map entries read and candidates of the B selected triples (stable:
    ties in the present order). score_fn(set, a, b) -> scores (T,) or None (present order)."""
    tot = dict(found=0, reads=0, ncand=0, sel=0, avail=0)
    for s, q in qlist:
        d = sets[s]
        a, b = d['off'][q], d['off'][q + 1]
        T = b - a
        sc = score_fn(s, a, b)
        if sc is None or T <= B:
            idx = np.arange(min(T, B))
        else:
            idx = np.argsort(-sc, kind='stable')[:B]
        tot['found'] += int(d['y'][a:b][idx].sum())
        tot['reads'] += int(d['reads'][a:b][idx].astype(np.int64).sum())
        tot['ncand'] += int(d['ncand'][a:b][idx].astype(np.int64).sum())
        tot['sel'] += len(idx)
        tot['avail'] += min(int(d['y'][a:b].sum()), B)
    return tot


def fit_mlp(X, Y, W, feats, hidden=(64, 64), epochs=12, lr=2e-3, wd=1e-4, seed=SEED, log=print):
    torch.manual_seed(seed)
    idx = [ST.ALL.index(f) for f in feats]
    X = torch.as_tensor(X[:, idx])
    mean, std = X.mean(0), X.std(0).clamp_min(1e-3)
    X = (X - mean) / std
    Y, W = torch.as_tensor(Y), torch.as_tensor(W)
    dims = [len(feats), *hidden, 1]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i + 2 < len(dims):
            layers.append(torch.nn.ReLU())
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 8192):
            j = perm[i:i + 8192]
            out = net(X[j]).reshape(-1)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, Y[j], reduction='none') * W[j]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
        sched.step()
        log(f'    epoch {ep}: loss {tot / n:.4f}')
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return dict(kind='mlp', feats=feats, mean=mean.numpy(), std=std.numpy(),
                layers=[(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in lin])


def fit_lr(X, Y, W, feats, l2=1e-4):
    idx = [ST.ALL.index(f) for f in feats]
    Xt = torch.as_tensor(X[:, idx]).double()
    mean, std = Xt.mean(0), Xt.std(0).clamp_min(1e-3)
    Xt = (Xt - mean) / std
    Yt, Wt = torch.as_tensor(Y).double(), torch.as_tensor(W).double()
    w = torch.zeros(len(feats), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        out = Xt @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, Yt, reduction='none') * Wt).mean() + \
            l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(kind='linear', feats=feats, mean=mean.float().numpy(), std=std.float().numpy(),
                layers=[(w.detach().float().numpy().reshape(-1, 1), b.detach().float().numpy())])


def save(m, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(kind=m['kind'], feats=json.dumps(m['feats']), mean=m['mean'].astype(np.float32),
              std=m['std'].astype(np.float32))
    if m['kind'] == 'linear':
        kw.update(w=m['layers'][0][0].reshape(-1).astype(np.float32), b=np.float32(m['layers'][0][1][0]))
    else:
        for k, (W, b) in enumerate(m['layers']):
            kw[f'W{k}'], kw[f'b{k}'] = W.astype(np.float32), b.astype(np.float32)
    np.savez(path, **kw)


def np_score(m, F):
    """Scores of a model dict on float16 features (numpy; the same operations as select_tri.model_score)."""
    idx = [ST.ALL.index(f) for f in m['feats']]
    h = (F[:, idx].astype(np.float32) - m['mean']) / m['std']
    for k, (W, b) in enumerate(m['layers']):
        h = h @ W + b
        if k + 1 < len(m['layers']):
            h = np.maximum(h, 0)
    return h.reshape(-1)


def load_npz_model(path):
    z = np.load(path)
    layers = []
    k = 0
    while f'W{k}' in z.files:
        layers.append((z[f'W{k}'], z[f'b{k}']))
        k += 1
    if 'w' in z.files:
        layers = [(z['w'].reshape(-1, 1), np.atleast_1d(z['b']))]
    return dict(kind=str(z['kind']), feats=json.loads(str(z['feats'])), mean=z['mean'], std=z['std'], layers=layers)


def rules(sets, models):
    """name -> score function (set, a, b) -> scores or None."""
    out = {'span': lambda s, a, b: None,
           'rare': lambda s, a, b: np.where(sets[s]['reads'][a:b] > 0, -np.log1p(sets[s]['reads'][a:b].astype(np.float64)),
                                            -1e30)}
    for name, m in models.items():
        out[name] = (lambda mm: (lambda s, a, b: np_score(mm, sets[s]['F'][a:b])))(m)
    return out


def cmd_fit(a):
    t0 = time.perf_counter()
    sets = {s: load(s) for s in SD.TRAIN}
    tr, ho = split_queries(sets)
    rng = np.random.default_rng(SEED)
    X, Y, W = sample(sets, tr, rng)
    print(f'training rows {len(X)} ({int(Y.sum())} found again), queries {len(tr)} train / {len(ho)} held out '
          f'({time.perf_counter() - t0:.0f} s)', flush=True)
    B = 1024
    # (c) logistic regression on at most 5 features: greedy forward choice on the held-out found-again count
    chosen, best_total = [], -1
    sub = rng.choice(len(X), min(len(X), 1_500_000), replace=False)
    Xs, Ys, Ws = X[sub], Y[sub], W[sub]
    for step in range(5):
        best = None
        for f in ST.ALL:
            if f in chosen:
                continue
            m = fit_lr(Xs, Ys, Ws, chosen + [f])
            r = topk_metric(sets, ho, lambda s, a, b: np_score(m, sets[s]['F'][a:b]), B)
            if best is None or r['found'] > best[0]:
                best = (r['found'], f, m)
        chosen.append(best[1])
        print(f'  lr step {step + 1}: + {best[1]}: held-out found {best[0]}', flush=True)
        if best[0] <= best_total:
            chosen.pop()
            break
        best_total = best[0]
    save(fit_lr(X, Y, W, chosen), MODELS / 'lr.npz')
    print(f'  lr features: {chosen}', flush=True)
    for name, feats in (('mlp_g', list(ST.GEOM)), ('mlp_gr', list(ST.ALL))):
        print(f'  {name}: {len(feats)} features', flush=True)
        m = fit_mlp(X, Y, W, feats)
        save(m, MODELS / f'{name}.npz')
        r = topk_metric(sets, ho, lambda s, a, b, mm=m: np_score(mm, sets[s]['F'][a:b]), B)
        print(f'  {name}: held-out found {r["found"]} of {r["avail"]} available', flush=True)
    print(f'fit done in {time.perf_counter() - t0:.0f} s')


def cmd_offline(a):
    models = {n: load_npz_model(MODELS / f'{n}.npz') for n in a.models.split(',') if n}
    out = []
    tsets = {s: load(s) for s in SD.TRAIN}
    _, ho = split_queries(tsets)
    groups = [('held-out training queries', tsets, ho)]
    for v in SD.VAL:
        d = load(v)
        groups.append((v, {v: d}, [(v, q) for q in range(len(d['off']) - 1)]))
    for fam in ('kitti', 'nclt', 'mulran'):
        groups.append((f'held-out {fam}', tsets, [(s, q) for s, q in ho if family(s) == fam]))
    for gname, sets, ql in groups:
        R = rules(sets, models)
        for B in (1024, 512):
            for rn, fn in R.items():
                r = topk_metric(sets, ql, fn, B)
                out.append(dict(group=gname, B=B, rule=rn, queries=len(ql), **r))
    (SD.SEL / 'offline.json').write_text(json.dumps(out, indent=1))
    print('| queries | budget | rule | found-again triples | share of selected | of available | map entries read (M) | '
          'candidates (M) |')
    print('|' + '---|' * 8)
    for r in out:
        print(f"| {r['group']} ({r['queries']}) | {r['B']} | {r['rule']} | {r['found']:,} | {r['found'] / max(r['sel'], 1):.4f} | "
              f"{r['found'] / max(r['avail'], 1):.3f} | {r['reads'] / 1e6:.1f} | {r['ncand'] / 1e6:.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'offline'])
    ap.add_argument('--models', default='lr,mlp_g,mlp_gr')
    a = ap.parse_args()
    {'fit': cmd_fit, 'offline': cmd_offline}[a.cmd](a)


if __name__ == '__main__':
    main()
