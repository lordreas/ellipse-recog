"""Round 2, item 4: fine-tuning of BEVPlace++ on the development data (docs/spires_baselines.md section 2.5).

The upstream training (zjuluolun/BEVPlace2 main.py, kitti_dataset.TrainingDataset) with our data:
- anchors: the 'train' part of the tuning queries (common.ft_split), single scans and 1 s submaps, as BEV images of
  the same pre-processing as the adapter (operator points removed, levelled, methods/bevplace.bev_image);
- positives: the TLS virtual views of the same site and cloud kind within 5 m (3D) of the true query position;
  negatives: the views beyond 7 m of the same site and every view of the other sites (upstream: 5 m / 7 m);
- loss: the upstream triplet loss on the global descriptor (margin 0.3, the hardest of 10 mined negatives per anchor,
  mean over the batch), batch 4, random rotation of every image, hard negatives mined from cached descriptors once
  per epoch; Adam, learning rate 1e-5 (upstream 1e-4), start from the released weights;
- model selection: recall@1 within 5 m of the held-out queries ('hold') against the views of their site, after every
  epoch (epoch 0 = released weights); the best epoch is saved as W/bev_ft/model_best.pth.tar ('state_dict').
Ground truth (true query positions) is read here, as by a map builder; the inference code reads none.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common as C
from common import B

POS_M, NEG_M, N_NEG, MARGIN = 5.0, 7.0, 10, 0.3
OUT = C.BASE / 'bev_ft'


def bev_of(points):
    from ellipse_recog.methods.bevplace import bev_image
    return bev_image(points)


def build_images():
    """BEV images (uint8) of the tuning queries (both clouds) and of the views of every site (both kinds)."""
    f = OUT / 'images.npz'
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    S = C.ft_split()
    T = B.truth()
    out = {}
    for cloud in ('scan', 'sub'):
        q = []
        for u in S['uid']:
            p, R = C.query_cloud(u, cloud)
            q.append(bev_of(C.level(C.min_range(p), R)))
        out[f'q_{cloud}'] = np.stack(q)
        v, site, eye = [], [], []
        for s in C.SITES:
            for i, pts in enumerate(C.map_views(s, cloud)):
                v.append(bev_of(np.asarray(pts, np.float64)))
                site.append(s)
            eye.append(C.eyes(s))
        out[f'v_{cloud}'] = np.stack(v)
        out['v_site'] = np.asarray(site)
        out['v_eye'] = np.concatenate(eye)
    out['q_uid'] = S['uid'].to_numpy()
    out['q_site'] = S['site'].to_numpy()
    out['q_part'] = S['part'].to_numpy()
    out['q_pos'] = np.stack([T[u][:3, 3] for u in S['uid']])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def load_model():
    import importlib.util
    import types
    import torch
    import torchvision
    from ellipse_recog.methods import bevplace as bp
    up = C.MAIN / 'external' / 'bevplace2'
    spec = importlib.util.spec_from_file_location('bevplace2_rein_ft', up / 'REIN.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.models = types.SimpleNamespace(resnet34=lambda pretrained=False: torchvision.models.resnet34(weights=None))
    net = mod.REIN()
    net.load_state_dict(torch.load(up / bp.WEIGHTS, map_location='cpu', weights_only=False)['state_dict'])
    return net.cuda()


def to_tensor(imgs, rotate: bool, rng):
    import cv2
    import torch
    out = []
    for im in imgs:
        if rotate:                                    # upstream: random rotation about the image centre
            mat = cv2.getRotationMatrix2D((im.shape[1] // 2, im.shape[0] // 2), int(rng.integers(0, 360)), 1)
            im = cv2.warpAffine(im, mat, im.shape[:2])
        out.append(im)
    x = torch.from_numpy(np.stack(out).astype(np.float32) / 256).cuda()
    return x[:, None].repeat(1, 3, 1, 1)


def describe(net, imgs, bs=16):
    import torch
    net.eval()
    g = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            g.append(net(to_tensor(imgs[i:i + bs], False, None))[2].float().cpu().numpy())
    return np.concatenate(g)


def recall_hold(net, D):
    """Recall@1 within 5 m of the held-out queries (both clouds) against the views of their site."""
    hits, n = 0, 0
    for cloud in ('scan', 'sub'):
        gq = describe(net, D[f'q_{cloud}'][D['q_part'] == 'hold'])
        gv = describe(net, D[f'v_{cloud}'])
        pos = D['q_pos'][D['q_part'] == 'hold']
        sites = D['q_site'][D['q_part'] == 'hold']
        for g, p, s in zip(gq, pos, sites):
            idx = np.flatnonzero(D['v_site'] == s)
            j = idx[np.argmin(np.linalg.norm(gv[idx] - g, axis=1))]
            hits += np.linalg.norm(D['v_eye'][j] - p) <= POS_M
            n += 1
    return hits / n


def main():
    import torch
    import torch.nn.functional as F
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--max-hours', type=float, default=8.0)
    a = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(1024)
    torch.manual_seed(1024)
    D = build_images()
    print(f'images: {len(D["q_uid"])} queries x 2 clouds, {len(D["v_site"])} views x 2 kinds '
          f'({time.time() - t_start:.0f} s)', flush=True)
    # training pairs: (cloud, query index, positives, negatives) by the true distance
    tr = np.flatnonzero(D['q_part'] == 'train')
    pairs = []
    for cloud in ('scan', 'sub'):
        for i in tr:
            same = D['v_site'] == D['q_site'][i]
            d = np.linalg.norm(D['v_eye'] - D['q_pos'][i], axis=1)
            pos = np.flatnonzero(same & (d <= POS_M))
            neg = np.flatnonzero(~same | (d > NEG_M))
            if len(pos):
                pairs.append((cloud, i, pos, neg))
    print(f'training anchors with a positive: {len(pairs)} (of {2 * len(tr)})', flush=True)
    net = load_model()
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=a.lr)
    log = []
    r0 = recall_hold(net, D)
    best = (r0, 0)
    log.append(dict(epoch=0, loss=None, recall_hold=r0, s=time.time() - t_start))
    print(f'epoch 0 (released weights): held-out recall@1 {r0:.4f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': net.state_dict(), 'epoch': 0}, OUT / 'model_best.pth.tar')
    for ep in range(1, a.epochs + 1):
        if (time.time() - t_start) / 3600 > a.max_hours:
            print('time limit reached', flush=True)
            break
        gq = {c: describe(net, D[f'q_{c}']) for c in ('scan', 'sub')}           # hard-negative mining cache
        gv = {c: describe(net, D[f'v_{c}']) for c in ('scan', 'sub')}
        net.train()
        order = rng.permutation(len(pairs))
        losses = []
        for b0 in range(0, len(order), a.batch):
            batch = [pairs[k] for k in order[b0:b0 + a.batch]]
            imgs_q, imgs_p, imgs_n = [], [], []
            for cloud, i, pos, neg in batch:
                dn = np.linalg.norm(gv[cloud][neg] - gq[cloud][i], axis=1)
                hard = neg[np.argsort(dn)[:N_NEG]]
                imgs_q.append(D[f'q_{cloud}'][i])
                imgs_p.append(D[f'v_{cloud}'][rng.choice(pos)])
                imgs_n.extend(D[f'v_{cloud}'][hard])
            # one anchor (query, positive, 10 negatives) per forward pass, gradients summed over the batch of 4: the
            # same loss as upstream with less graphics memory (the GPU is shared; BatchNorm sees 12 images per pass)
            opt.zero_grad()
            total = 0.0
            for k in range(len(batch)):
                x = torch.cat([to_tensor(imgs_q[k:k + 1], True, rng), to_tensor(imgs_p[k:k + 1], True, rng),
                               to_tensor(imgs_n[k * N_NEG:(k + 1) * N_NEG], True, rng)])
                g = net(x)[2]
                dpos = torch.sqrt(((g[0] - g[1]) ** 2).sum())
                dneg = torch.sqrt(((g[0][None] - g[2:]) ** 2).sum(1))
                loss = F.relu(dpos - dneg + MARGIN).max() / a.batch
                loss.backward()
                total += float(loss)
            opt.step()
            losses.append(total)
        r = recall_hold(net, D)
        log.append(dict(epoch=ep, loss=float(np.mean(losses)), recall_hold=r, s=time.time() - t_start))
        print(f'epoch {ep}: loss {np.mean(losses):.4f}, held-out recall@1 {r:.4f} ({time.time() - t_start:.0f} s)',
              flush=True)
        if r > best[0]:
            best = (r, ep)
            torch.save({'state_dict': net.state_dict(), 'epoch': ep}, OUT / 'model_best.pth.tar')
        (OUT / 'train_log.json').write_text(json.dumps(dict(log=log, best_epoch=best[1], best_recall=best[0],
                                                            lr=a.lr, batch=a.batch, pairs=len(pairs)), indent=1))
    print(f'best epoch {best[1]}: held-out recall@1 {best[0]:.4f}; GPU time {(time.time() - t_start) / 3600:.2f} h',
          flush=True)


if __name__ == '__main__':
    main()
