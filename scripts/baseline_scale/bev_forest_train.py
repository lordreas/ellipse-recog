"""BEVPlace++ trained on forest data (docs/baseline_forest_retrain.md): the upstream training of zjuluolun/BEVPlace2
(main.py --mode=train, kitti_dataset.TrainingDataset; submodule external/bevplace2 at 2d0636d) on forest images.

  bev_forest_train.py images --set wp|df|map:<session>   top-view image cache (uint8) and metadata
  bev_forest_train.py posecheck                          Karawatha session poses: do they agree? (training labels)
  bev_forest_train.py train --run R --set S --start kitti|random --lr L [--epochs 40] [--minutes 13]
                                                         one resumable piece of a training run (checkpoint, exit)
  bev_forest_train.py summary                            validation table of all runs (validation.md)
  bev_forest_train.py freeze --name N --run R --epoch E  copy the chosen weights, write checksum and settings

Sets. ``wp`` (Wild-Places weights): Karawatha K-01..K-04, one image per 1 m of travel. Held out: the Karawatha test
regions of Wild-Places (the polygons of TreeLoc++ eval.cpp, ``treeloc_data.WILD_K_POLYGONS``). Training pool: the
images more than 30 m outside every region; validation: the images inside a region, every ordered session pair (query
session a against map session b, 12 pairs). No Venman scan is read. ``df`` (DigiForests weights): the plots that are
not test plots (m1, m3, m4, m5; one session each, 2023-03), every scan. Held out: plot m5 (validation: a scan of m5
against the scans of m5 more than 60 s apart in time); training pool: m1, m3, m4. No scan of C1, D2, M2 is read.
``map:<session>`` (stage 2): every 1 m of travel (Wild-Places) or every scan (DigiForests) of one map session;
no validation.

Images. The pre-processing of inference in forest.py: training and map images from the cloud levelled with the roll
and pitch of its pose (map builder; ground truth may build training data), validation queries from the raw cloud
levelled from its own ground (forest.level_query, no pose). Then methods/bevplace.bev_image (40 m crop, 0.4 m cells,
201 x 201, pixel = min(30 * count, 255)); network input pixel / 256, three equal channels (upstream).

Training (upstream values): triplet loss on the global descriptor (margin 0.3, distances not squared), per anchor the
maximum over its 10 negatives, summed over the batch of 4 anchors and divided by 4; positives within 5 m (3D), one
drawn at random per anchor; negatives beyond 7 m, the 10 nearest in descriptor space from a cache of the global
descriptors of the whole pool, rebuilt at the start of every epoch (images randomly rotated, as upstream
``__getitem__``); random rotation (integer degrees) of every training image; Adam, no weight decay, no learning-rate
decay (upstream main.py does not use its lrStep / lrGamma / weightDecay flags); seed 1024; 40 epochs.
Deviations, each forced: (1) an epoch is 3,000 anchors drawn without replacement from the pool (the size of the
upstream KITTI 00 training set) when the pool is larger, else the whole pool; (2) the batch of 4 anchors runs as two
passes of 2 anchors (24 images) with summed gradients (48 images need about 14 GB of GPU memory; the limit is 12 GB),
so BatchNorm sees 24 images instead of 48; (3) start "random": the ResNet34 stages with the default initialisation of
PyTorch (upstream loads ImageNet weights, which are not on disk; no download), NetVLAD initialised as upstream
``getClusters`` (10,000 local features of 400 pool images, 64 clusters, 100 Lloyd iterations; faiss is not installed,
the same algorithm in PyTorch); (4) model selection by recall@1 at 5 m (horizontal) on the held-out forest part after
every epoch (upstream: KITTI and NCLT recall).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'forest'))
import forest as FB  # noqa: E402

MS, Dm, Pa = FB.MS, FB.Dm, FB.Pa
OUT = FB.OUT.parent / 'bevforest'
MODELS = Dm.MAIN / 'data' / 'work' / 'models' / 'bevplace_forest'
UPSTREAM = Dm.MAIN / 'external' / 'bevplace2'
KITTI_WEIGHTS = UPSTREAM / 'runs' / 'Aug08_10-17-29' / 'model_best.pth.tar'
KARAWATHA = ('K-01', 'K-02', 'K-03', 'K-04')
DF_TRAIN_PLOTS, DF_VAL_PLOT = ('m1', 'm3', 'm4'), 'm5'
BUFFER_M = 30.0                   # training images more than this outside every held-out region
POS_M, NEG_M, N_NEG, MARGIN, BATCH, SEED = 5.0, 7.0, 10, 0.3, 4, 1024
EPOCH_ANCHORS = 3000
PASS_ANCHORS = 2
REVISIT_S = 60.0


# ---------------------------------------------------------------------------------------- images
def poly_dist(xy):
    """Horizontal distance to the nearest Karawatha test region (0 inside)."""
    from treeloc_data import WILD_K_POLYGONS, in_test_polygons
    xy = np.asarray(xy, float)
    d = np.full(len(xy), np.inf)
    for poly in WILD_K_POLYGONS:
        for i in range(len(poly)):
            a, b = np.asarray(poly[i - 1], float), np.asarray(poly[i], float)
            t = np.clip(((xy - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            d = np.minimum(d, np.linalg.norm(xy - (a + t[:, None] * (b - a)), axis=1))
    d[in_test_polygons(xy, WILD_K_POLYGONS)] = 0.0
    return d


def _bev(p):
    from ellipse_recog.methods.bevplace import bev_image
    return bev_image(p)


def _wp_raw(s, i):
    D = Pa.source('wildplaces')
    return np.fromfile(D.ROOT / s / 'Clouds_downsampled' / f'{D.frames(s)["names"][i]}.bin',
                       np.float32).reshape(-1, 4)[:, :3]


def _one(job):
    """(data, session, frame, query image too) -> (map image, query image or None)."""
    data, s, i, q = job
    D = Pa.source(data)
    m = _bev(D.scan(s, i))
    if not q:
        return m, None
    raw = _wp_raw(s, i) if data == 'wildplaces' else D.raw(s, i)
    pl, _ = FB.level_query(raw)
    return m, _bev(pl)


def cmd_images(a):
    out = OUT / 'cache' / a.set.replace(':', '_')
    if (out / '.done').exists():
        print('exists', out)
        return
    rows = []                                    # (data, session, frame, part)
    if a.set == 'wp':
        D = Pa.source('wildplaces')
        for s in KARAWATHA:
            kf = Dm.keyframes(D.poses(s), np.arange(D.n(s)), 1.0)
            d = poly_dist(D.poses(s)[kf, :2, 3])
            for i, di in zip(kf, d):
                if di == 0.0:
                    rows.append(('wildplaces', s, int(i), 'val'))
                elif di > BUFFER_M:
                    rows.append(('wildplaces', s, int(i), 'train'))
    elif a.set == 'df':
        D = Pa.source('digiforests')
        for s in D.SEQS:
            plot = s[:2]
            if plot in DF_TRAIN_PLOTS + (DF_VAL_PLOT,):
                rows += [('digiforests', s, i, 'val' if plot == DF_VAL_PLOT else 'train') for i in range(D.n(s))]
    elif a.set.startswith('map:'):
        s = a.set[4:]
        assert s.startswith('V-') or '_2023-03_' in s, s
        if s.startswith('V-'):
            D = Pa.source('wildplaces')
            rows = [('wildplaces', s, int(i), 'train') for i in Dm.keyframes(D.poses(s), np.arange(D.n(s)), 1.0)]
        else:
            D = Pa.source('digiforests')
            rows = [('digiforests', s, i, 'train') for i in range(D.n(s))]
    else:
        raise SystemExit(f'unknown set {a.set}')
    t0 = time.time()
    jobs = [(d, s, i, part == 'val') for d, s, i, part in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=16))
    img = np.stack([m for m, _ in res])
    qi = [k for k, (_, q) in enumerate(res) if q is not None]
    qimg = np.stack([res[k][1] for k in qi]) if qi else np.zeros((0,) + img.shape[1:], np.uint8)
    pos, yaw, t = [], [], []
    for d, s, i, _ in rows:
        D = Pa.source(d)
        T = D.poses(s)[i]
        pos.append(T[:3, 3])
        yaw.append(np.arctan2(T[1, 0], T[0, 0]))
        t.append(D.times(s)[i])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'img.npy', img)
    np.save(out / 'qimg.npy', qimg)
    np.savez(out / 'meta.npz', data=np.array([r[0] for r in rows]), seq=np.array([r[1] for r in rows]),
             frame=np.array([r[2] for r in rows]), part=np.array([r[3] for r in rows]), pos=np.array(pos),
             yaw=np.array(yaw), t=np.array(t), qrow=np.array(qi, int))
    info = dict(set=a.set, images=len(rows), train=sum(r[3] == 'train' for r in rows),
                val=sum(r[3] == 'val' for r in rows), per_seq={}, s=round(time.time() - t0, 1))
    for d, s, i, part in rows:
        info['per_seq'].setdefault(s, {}).setdefault(part, 0)
        info['per_seq'][s][part] += 1
    (out / 'info.json').write_text(json.dumps(info, indent=1))
    (out / '.done').write_text('ok')
    print(json.dumps(info), flush=True)


def load_set(name):
    d = OUT / 'cache' / name.replace(':', '_')
    z = dict(np.load(d / 'meta.npz'))
    return dict(img=np.load(d / 'img.npy'), qimg=np.load(d / 'qimg.npy'), **z)


# ---------------------------------------------------------------------------------------- pose check
def icp(src, dst, iters=40, dmax=1.0):
    """Point-to-point ICP (labels check only, no method uses it): returns the 4x4 correction of src onto dst."""
    from scipy.spatial import cKDTree
    tr = cKDTree(dst)
    T = np.eye(4)
    s = src.copy()
    for k in range(iters):
        d, j = tr.query(s, distance_upper_bound=dmax if k < iters // 2 else dmax / 2)
        ok = np.isfinite(d)
        if ok.sum() < 50:
            return None, 0.0
        a, b = s[ok], dst[j[ok]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        t = cb - R @ ca
        s = s @ R.T + t
        Tk = np.eye(4)
        Tk[:3, :3], Tk[:3, 3] = R, t
        T = Tk @ T
    d, _ = tr.query(s, distance_upper_bound=0.3)
    return T, float(np.isfinite(d).mean())


def world_cloud(D, s, i, centre, r=25.0, vox=0.2):
    from ellipse_recog.methods.bevplace import voxel_down
    T = D.poses(s)[i]
    p = D.scan(s, i).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    p = p[np.linalg.norm(p[:, :2] - centre[:2], axis=1) < r]
    return voxel_down(p, vox)


def cmd_posecheck(a):
    """Rule written before the check: cross-session pairs are used for training if, for every pair of Karawatha
    sessions, the constant offset between the two sessions (the component-wise median of the ICP corrections of
    nearby submap pairs) is below 1 m (a fifth of the 5 m positive radius). Reference: the same numbers within a
    session (revisits more than 60 s apart). Samples: 40 submaps per session pair, evenly spread over the training
    region, partner = the nearest submap of the other session within 2 m; every ICP with at least 50 correspondences
    counts (a first version kept only samples with more than half of the points within 0.3 m after ICP: the sparse
    submaps rarely reach that, also within a session)."""
    from scipy.spatial import cKDTree
    D = Pa.source('wildplaces')
    kf = {s: Dm.keyframes(D.poses(s), np.arange(D.n(s)), 1.0) for s in KARAWATHA}
    kf = {s: f[poly_dist(D.poses(s)[f, :2, 3]) > BUFFER_M] for s, f in kf.items()}
    res = {}
    pairs = [(x, y) for i, x in enumerate(KARAWATHA) for y in KARAWATHA[i:]]
    for sa, sb in pairs:
        Pa_, Pb = D.poses(sa)[kf[sa]], D.poses(sb)[kf[sb]]
        tb = cKDTree(Pb[:, :2, 3])
        cand = []
        for k in range(len(Pa_)):
            for j in tb.query_ball_point(Pa_[k, :2, 3], 2.0):
                if sa != sb or abs(D.times(sa)[kf[sa][k]] - D.times(sb)[kf[sb][j]]) > REVISIT_S:
                    cand.append((k, j))
                    break
        if not cand:
            res[f'{sa}/{sb}'] = dict(samples=0)
            continue
        pick = [cand[int(x)] for x in np.linspace(0, len(cand) - 1, min(40, len(cand)))]
        corr, fit = [], []
        for k, j in pick:
            ia, ib = int(kf[sa][k]), int(kf[sb][j])
            c = D.poses(sa)[ia][:3, 3]
            T, f = icp(world_cloud(D, sa, ia, c), world_cloud(D, sb, ib, c))
            if T is None:
                continue
            corr.append(T[:3, :3] @ c + T[:3, 3] - c)          # shift of the submap centre
            fit.append(f)
        corr = np.array(corr)
        med = np.median(corr, 0)
        nrm = np.linalg.norm(corr, axis=1)
        res[f'{sa}/{sb}'] = dict(candidates=len(cand), samples=len(corr), offset=med.round(3).tolist(),
                                 offset_norm=float(np.linalg.norm(med)), median_norm=float(np.median(nrm)),
                                 p90_norm=float(np.percentile(nrm, 90)), median_fit=float(np.median(fit)),
                                 shifts=corr.round(3).tolist(), fits=np.round(fit, 3).tolist())
        print(sa, sb, {k: v for k, v in res[f'{sa}/{sb}'].items() if k not in ('shifts', 'fits')}, flush=True)
    across = [v['offset_norm'] for k, v in res.items() if k[:4] != k[5:] and 'offset_norm' in v]
    within = [v['offset_norm'] for k, v in res.items() if k[:4] == k[5:] and 'offset_norm' in v]
    ok = len(across) == 6 and max(across) < 1.0
    res['verdict'] = dict(within_max=float(max(within)), across_max=float(max(across)), cross_session_pairs=ok)
    (OUT / 'posecheck.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['verdict']), flush=True)


# ---------------------------------------------------------------------------------------- network
def make_net(start):
    import importlib.util
    import types
    import torch
    import torchvision
    spec = importlib.util.spec_from_file_location('bevplace2_rein_train', UPSTREAM / 'REIN.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.models = types.SimpleNamespace(resnet34=lambda pretrained=False: torchvision.models.resnet34(weights=None))
    torch.manual_seed(SEED)
    net = mod.REIN()
    if start == 'kitti':
        net.load_state_dict(torch.load(KITTI_WEIGHTS, map_location='cpu', weights_only=False)['state_dict'])
    return net.cuda()


def to_tensor(imgs, rng=None):
    """uint8 top views -> (B, 3, H, W) / 256; with ``rng`` each image is rotated by a random integer angle (upstream)."""
    import cv2
    import torch
    out = []
    for im in imgs:
        if rng is not None:
            mat = cv2.getRotationMatrix2D((im.shape[1] // 2, im.shape[0] // 2), int(rng.integers(0, 360)), 1)
            im = cv2.warpAffine(im, mat, im.shape[:2])
        out.append(im)
    x = torch.from_numpy(np.stack(out).astype(np.float32) / 256).cuda()
    return x[:, None].repeat(1, 3, 1, 1)


def describe(net, imgs, rng=None, bs=64):
    import torch
    net.eval()
    g = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            g.append(net(to_tensor(imgs[i:i + bs], rng))[2])
    return torch.cat(g)


def kmeans_init(net, S, pool, rng):
    """Upstream getClusters: 10,000 local features (25 per image of 400 pool images), 64 clusters, 100 iterations."""
    import torch
    n_desc, per = 10000, 25
    pick = rng.choice(pool, int(np.ceil(n_desc / per)), replace=False)
    net.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(pick), 64):
            f = net(to_tensor(S['img'][pick[i:i + 64]], rng))[0]
            f = f.view(f.size(0), 128, -1).permute(0, 2, 1)
            for k in range(f.size(0)):
                feats.append(f[k, torch.from_numpy(rng.choice(f.size(1), per, replace=False)).cuda()])
    X = torch.cat(feats)[:n_desc]
    C = X[torch.from_numpy(rng.choice(len(X), 64, replace=False)).cuda()].clone()
    for _ in range(100):
        lab = torch.cdist(X, C).argmin(1)
        for c in range(64):
            m = lab == c
            if m.any():
                C[c] = X[m].mean(0)
    net.pooling.init_params(C.cpu().numpy(), X.cpu().numpy())
    net.cuda()


# ---------------------------------------------------------------------------------------- validation
def validate(net, S):
    """Recall@1 at 5 m (horizontal) of the held-out part: (pooled recall, per pair {pair: [hits, positives]})."""
    import torch
    val = np.flatnonzero(S['part'] == 'val')
    if len(val) == 0:
        return None, {}
    qrow = S['qrow']
    gm = describe(net, S['img'][val])
    gq = describe(net, S['qimg'])
    row_of_val = {r: k for k, r in enumerate(val)}
    qk = np.array([row_of_val[r] for r in qrow])            # query image k belongs to val row qrow[k]
    xy = S['pos'][val, :2]
    seq = S['seq'][val]
    t = S['t'][val]
    out = {}
    if S['data'][0] == 'wildplaces':
        for a in np.unique(seq):
            for b in np.unique(seq):
                if a == b:
                    continue
                mi = np.flatnonzero(seq == b)
                qi = np.flatnonzero(seq[qk] == a)
                d = torch.cdist(gq[qi], gm[mi])
                top = mi[d.argmin(1).cpu().numpy()]
                dist = np.linalg.norm(xy[qk[qi]][:, None] - xy[mi][None], axis=2)
                pos = dist.min(1) <= POS_M
                hit = np.linalg.norm(xy[top] - xy[qk[qi]], axis=1) <= POS_M
                out[f'{a}>{b}'] = [int((hit & pos).sum()), int(pos.sum())]
    else:
        d = torch.cdist(gq, gm).cpu().numpy()
        hits = n = 0
        for k, r in enumerate(qk):
            ok = (seq == seq[r]) & (np.abs(t - t[r]) > REVISIT_S)
            dist = np.linalg.norm(xy - xy[r], axis=1)
            if not (ok & (dist <= POS_M)).any():
                continue
            j = np.flatnonzero(ok)[np.argmin(d[k, ok])]
            n += 1
            hits += dist[j] <= POS_M
        out[f'{DF_VAL_PLOT} revisits'] = [int(hits), int(n)]
    h = sum(v[0] for v in out.values())
    n = sum(v[1] for v in out.values())
    return h / max(n, 1), out


# ---------------------------------------------------------------------------------------- training
def neighbours(S, pool):
    from scipy.spatial import cKDTree
    P = S['pos'][pool]
    tr = cKDTree(P)
    pos = [np.array([j for j in tr.query_ball_point(P[i], POS_M) if j != i], int) for i in range(len(pool))]
    near = [np.array(tr.query_ball_point(P[i], NEG_M), int) for i in range(len(pool))]   # not a negative
    return pos, near


def cmd_train(a):
    import torch
    t_start = time.time()
    rd = OUT / 'runs' / a.run
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / '.done').exists():
        print('done already', rd)
        return
    cfg = dict(set=a.set, start=a.start, lr=a.lr, epochs=a.epochs, batch=BATCH, pass_anchors=PASS_ANCHORS,
               epoch_anchors=EPOCH_ANCHORS, pos_m=POS_M, neg_m=NEG_M, n_neg=N_NEG, margin=MARGIN, seed=SEED,
               cross_session=a.cross_session)
    S = load_set(a.set)
    pool = np.flatnonzero(S['part'] == 'train')
    pos, near = neighbours(S, pool)
    sq = S['seq'][pool]
    if a.set == 'df' or not a.cross_session:     # positives of the same session only
        pos = [p[sq[p] == sq[i]] for i, p in enumerate(pos)]
    if a.set == 'df':                            # each DigiForests plot has its own frame: other plots are negatives
        near = [p[sq[p] == sq[i]] for i, p in enumerate(near)]
    anchors = np.array([i for i in range(len(pool)) if len(pos[i])])
    net = make_net(a.start)
    st_f = rd / 'state.pt'
    rng = np.random.default_rng(SEED)
    if st_f.exists():
        st = torch.load(st_f, map_location='cpu', weights_only=False)
        assert st['cfg'] == cfg, (st['cfg'], cfg)
        net.load_state_dict(st['net'])
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=a.lr)
        opt.load_state_dict(st['opt'])
        rng.bit_generator.state = st['rng']
        epoch, step, order, losses = st['epoch'], st['step'], st['order'], st['losses']
        cache = torch.from_numpy(np.load(rd / 'cache.npy')).cuda() if step > 0 else None
    else:
        if a.start == 'random':
            kmeans_init(net, S, pool, rng)
        # the optimizer after the NetVLAD initialisation (it replaces two parameters), as upstream main.py
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=a.lr)
        (rd / 'config.json').write_text(json.dumps(dict(cfg, pool=len(pool), anchors=len(anchors)), indent=1))
        r, per = validate(net, S)
        torch.save({'state_dict': net.state_dict(), 'epoch': 0}, rd / 'epoch_00.pth.tar')
        with open(rd / 'log.jsonl', 'a') as f:
            f.write(json.dumps(dict(epoch=0, loss=None, val=r, per=per, s=round(time.time() - t_start, 1))) + '\n')
        print(f'{a.run} epoch 0: val {r}', flush=True)
        epoch, step, order, losses, cache = 1, 0, None, [], None
    budget = 60 * a.minutes
    while epoch <= a.epochs:
        if step == 0:                            # new epoch: anchors and the mining cache (upstream: every epoch)
            n = min(EPOCH_ANCHORS, len(anchors))
            order = rng.permutation(anchors)[:n] if len(anchors) > n else rng.permutation(anchors)
            cache = describe(net, S['img'][pool], rng)
            losses = []
        net.train()
        nb = (len(order) + BATCH - 1) // BATCH
        while step < nb:
            if time.time() - t_start > budget - 60:
                break
            batch = order[step * BATCH:(step + 1) * BATCH]
            opt.zero_grad()
            total = 0.0
            for h in range(0, len(batch), PASS_ANCHORS):
                part = batch[h:h + PASS_ANCHORS]
                q, p, ng = [], [], []
                for i in part:
                    dn = torch.linalg.norm(cache - cache[i], dim=1)
                    dn[torch.from_numpy(near[i]).cuda()] = float('inf')
                    hard = torch.topk(dn, N_NEG, largest=False).indices.cpu().numpy()
                    q.append(S['img'][pool[i]])
                    p.append(S['img'][pool[rng.choice(pos[i])]])
                    ng.extend(S['img'][pool[hard]])
                x = torch.cat([to_tensor(q, rng), to_tensor(p, rng), to_tensor(ng, rng)])
                g = net(x)[2]
                B = len(part)
                gq, gp, gn = g[:B], g[B:2 * B], g[2 * B:]
                loss = 0
                for k in range(B):
                    dpos = torch.sqrt(((gq[k] - gp[k]) ** 2).sum())
                    dneg = torch.sqrt(((gq[k][None] - gn[k * N_NEG:(k + 1) * N_NEG]) ** 2).sum(1))
                    loss = loss + torch.max(torch.relu(dpos - dneg + MARGIN))
                loss = loss / BATCH
                loss.backward()
                total += loss.item()
            opt.step()
            losses.append(total)
            step += 1
        if step < nb:                            # time is up within the epoch: checkpoint and leave
            break
        r, per = validate(net, S)
        torch.save({'state_dict': net.state_dict(), 'epoch': epoch}, rd / f'epoch_{epoch:02d}.pth.tar')
        with open(rd / 'log.jsonl', 'a') as f:
            f.write(json.dumps(dict(epoch=epoch, loss=float(np.mean(losses)), val=r, per=per,
                                    s=round(time.time() - t_start, 1))) + '\n')
        print(f'{a.run} epoch {epoch}: loss {np.mean(losses):.4f} val {r}', flush=True)
        epoch, step = epoch + 1, 0
        if time.time() - t_start > budget - 240:
            break
    torch.save(dict(cfg=cfg, net=net.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state, epoch=epoch,
                    step=step, order=order, losses=losses), rd / 'state.tmp')
    os.replace(rd / 'state.tmp', st_f)
    if step > 0:
        np.save(rd / 'cache.npy', cache.cpu().numpy())
    with open(rd / 'pieces.jsonl', 'a') as f:
        f.write(json.dumps(dict(end=time.strftime('%Y-%m-%d %H:%M:%S'), s=round(time.time() - t_start, 1),
                                epoch=epoch, step=step)) + '\n')
    if epoch > a.epochs:
        (rd / '.done').write_text('ok')
        (rd / 'cache.npy').unlink(missing_ok=True)
        print(f'{a.run} finished', flush=True)


# ---------------------------------------------------------------------------------------- summary, freeze
def read_log(rd):
    return [json.loads(x) for x in (rd / 'log.jsonl').read_text().splitlines() if x.strip()]


def cmd_summary(a):
    L = ['# Validation of the BEVPlace++ forest trainings (written by bev_forest_train.py summary)', '',
         '| run | set | start | lr | epochs done | epoch 0 | best epoch | best recall@1 | last | GPU min |',
         '|---|---|---|---|---|---|---|---|---|---|']
    best = {}
    for rd in sorted((OUT / 'runs').glob('*')):
        if not (rd / 'log.jsonl').exists() or not (rd / 'config.json').exists():
            continue
        c = json.loads((rd / 'config.json').read_text())
        lg = read_log(rd)
        gpu = sum(json.loads(x)['s'] for x in (rd / 'pieces.jsonl').read_text().splitlines()) / 60 \
            if (rd / 'pieces.jsonl').exists() else 0

        def pc(x):
            return '-' if x is None else f'{100 * x:.2f}'
        if lg[0]['val'] is None:                 # stage 2: no validation
            L.append(f"| {rd.name} | {c['set']} | {c['start']} | {c['lr']:g} | {lg[-1]['epoch']} | - | - | - | - | "
                     f"{gpu:.0f} |")
            continue
        h, n = sum(v[0] for v in lg[0]['per'].values()), sum(v[1] for v in lg[0]['per'].values())
        b = max(lg, key=lambda x: (x['val'], -x['epoch']))
        L.append(f"| {rd.name} | {c['set']} | {c['start']} | {c['lr']:g} | {lg[-1]['epoch']} | {pc(lg[0]['val'])} "
                 f"({h} of {n}) | {b['epoch']} | {pc(b['val'])} | {pc(lg[-1]['val'])} | {gpu:.0f} |")
        best.setdefault(c['set'], []).append((b['val'], -b['epoch'], rd.name))
    L += ['', 'Choice per set (highest recall@1; a tie goes to the earlier epoch, then to the run name in order):', '']
    for s, v in best.items():
        r = max(v, key=lambda x: (x[0], x[1], [-ord(ch) for ch in x[2]]))
        L.append(f'- {s}: run {r[2]}, epoch {-r[1]}, recall@1 {100 * r[0]:.2f}')
    (OUT / 'validation.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def sha256(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cmd_freeze(a):
    rd = OUT / 'runs' / a.run
    src = rd / f'epoch_{a.epoch:02d}.pth.tar'
    MODELS.mkdir(parents=True, exist_ok=True)
    dst = MODELS / f'{a.name}.pth.tar'
    shutil.copyfile(src, dst)
    fz = MODELS / 'frozen.json'
    d = json.loads(fz.read_text()) if fz.exists() else {}
    d[a.name] = dict(weights=str(dst), sha256=sha256(dst), run=a.run, epoch=a.epoch,
                     config=json.loads((rd / 'config.json').read_text()),
                     val=[x for x in read_log(rd) if x['epoch'] == a.epoch][0]['val'])
    write_frozen(d)
    print(json.dumps(d[a.name]), flush=True)


def write_frozen(d):
    (MODELS / 'frozen.json').write_text(json.dumps(d, indent=1))
    (HERE.parent.parent / 'configs' / 'forest' / 'bevplace_frozen.json').write_text(json.dumps(d, indent=1) + '\n')


def cmd_threshold(a):
    """The accept threshold of a row from its development pair alone (the stored rule of forest.py: the lowest score
    with no answer outside 1 m and 5 deg in 3D), written into the frozen record before the report pairs run.
    One threshold per row and data set: bevplace_rt with the stage-1 weights; bevplace_map with the weights of the
    development pair's map (V-03; C1 2023-03), used for all maps of that data set."""
    if a.data == 'wp':
        f = FB.OUT / f'wp_{FB.WP_DEV}_{a.method}.jsonl'
    else:
        s = next(x for x in Pa.source('digiforests').SEQS if x.startswith(f'{FB.DF_DEV[0]}_{FB.DF_DEV[1]}'))
        f = FB.OUT / f'df_{s}_{a.method}.jsonl'
    t = FB.dev_threshold(FB.load(f))
    d = json.loads((MODELS / 'frozen.json').read_text())
    d.setdefault('thresholds', {}).setdefault(a.method, {})[a.data] = dict(
        value=t, development_file=f.name, sha256_development_file=sha256(f), set=time.strftime('%Y-%m-%d %H:%M'),
        note=a.note)
    write_frozen(d)
    print(a.method, a.data, t, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['images', 'posecheck', 'train', 'summary', 'freeze', 'threshold'])
    ap.add_argument('--method', default='bevplace_rt')
    ap.add_argument('--data', choices=['wp', 'df'])
    ap.add_argument('--note', default='')
    ap.add_argument('--set', default='wp')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--run')
    ap.add_argument('--start', choices=['kitti', 'random'], default='kitti')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--minutes', type=float, default=13.0)
    ap.add_argument('--cross-session', type=int, default=1)
    ap.add_argument('--name')
    ap.add_argument('--epoch', type=int)
    a = ap.parse_args()
    {'images': cmd_images, 'posecheck': cmd_posecheck, 'train': cmd_train, 'summary': cmd_summary,
     'freeze': cmd_freeze, 'threshold': cmd_threshold}[a.cmd](a)


if __name__ == '__main__':
    main()
