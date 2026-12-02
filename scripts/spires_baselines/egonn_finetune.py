"""Fine-tuning of EgoNN on the development data (docs/spires_baselines.md section 2.5 item 4).

Training data, as EgoNN's own training (jac99/Egonn 84d5cc2: training/trainer.py, models/loss.py,
datasets/mulran/generate_training_tuples.py, datasets/dataset_utils.py, datasets/samplers.py):

- anchors: the 'train' part of common.ft_split() (tuning queries), both clouds (single scans and 1 s submaps); one model
  for both kinds. Partners are the TLS virtual views of the same cloud kind (scan queries <-> virtual scans, submap
  queries <-> virtual submaps); no hand-held to hand-held pair and no view-to-view pair.
- positives: views of the same site within 2 m (3D) of the true query position, negatives: views beyond 10 m or of
  another site (generate_training_tuples.py defaults pos_threshold 2, neg_threshold 10; the released pickles
  train_*_2_10). Between 2 and 10 m: neither. A query without a view within 2 m is not an anchor.
- global loss: batch-hard triplet margin loss (margin 0.2) on batches of (query, positive view) pairs built as
  BatchSampler (k = 2), each batch of one cloud kind; batch 32 elements, expanded by 1.4 up to 128 when the share of
  active triplets falls below 0.7 (config_egonn.txt). Augmentation aug_mode 2 (TrainTransform, TrainSetTransform).
- local loss: KeypointCorrLoss (l_gammas 1, 1, 1, 4) on pairs (query, random positive view) with the true relative pose
  T_view_level = inv(T_site_view) @ T_site_level and the random yaw (+-pi) and shift (+-5 m) of
  MulranTraining6DOFDataset; local batch 8. Gradients of both losses are added, then one optimiser step (trainer.py).
- Adam, lr 1e-4 (the authors' 1e-3 / 10), weight decay 1e-4, MultiStepLR milestone 80 (gamma 0.1), 160 epochs or the
  graphics-processor budget, starting from the public weights.
- model selection: recall@1 (nearest view within 5 m, 3D) of the 'hold' queries against the views of their site, both
  kinds, after every epoch; epoch 0 = public weights. Best weights -> W/egonn_ft/model_best.pth, log -> train.log.

Input exactly as egonn_adapter.EgoNN._embed: query = min_range, levelled with R; zero points removed, z > -0.9,
polar quantiser. Views: the stored points (site axes, relative to the viewpoint), same filter.
T_site_level = T_site_scan @ [[R^T, 0], [0, 1]] (x_level = R x_scan); T_site_view = [I | eye].

Ground truth (tls_bench.truth) is read only here (training labels, held-out score), never by egonn_adapter.py.

Runs in env/me_gpu (env_me_gpu.sh). The run is cut into calls of at most --minutes (shared GPU lock, jobs under 30 min);
every call resumes from W/egonn_ft/ckpt_last.pth. Exit code 0 = finished, 3 = budget of this call used, call again.
  scripts/spires_baselines/egonn_finetune.py check      # cuda vs cpu global descriptor, 3 clouds
  scripts/spires_baselines/egonn_finetune.py train --minutes 25
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('WANDB_MODE', 'disabled')
import numpy as np

import common as C

UPSTREAM = C.BASE / 'third_party' / 'Egonn'
sys.path.insert(0, str(UPSTREAM))
import torch  # noqa: E402
import MinkowskiEngine as ME  # noqa: E402
from misc.utils import ModelParams  # noqa: E402
from models.model_factory import model_factory  # noqa: E402
from models.loss import BatchHardTripletLossWithMasks, KeypointCorrLoss  # noqa: E402
from datasets.augmentation import TrainTransform, TrainSetTransform  # noqa: E402
from misc.poses import apply_transform  # noqa: E402

WEIGHTS0 = UPSTREAM / 'weights' / 'model_egonn_20210916_1104.pth'
OUT = Path(os.environ.get('EGONN_FT_OUT', str(C.BASE / 'egonn_ft')))     # another folder for test runs
GROUND_Z = -0.9
KINDS = ('scan', 'sub')
POS_M, NEG_M, PLACE_M = 2.0, 10.0, 5.0
# config_egonn.txt with lr / 10
CFG = dict(lr=1e-4, weight_decay=1e-4, epochs=160, milestones=[80], batch_size=32, batch_size_limit=128,
           batch_expansion_rate=1.4, batch_expansion_th=0.7, local_batch_size=8, margin=0.2,
           l_gammas=(1., 1., 1., 4.), aug_mode=2, rot_max=math.pi, trans_max=5.0)


class TripletLoss(BatchHardTripletLossWithMasks):
    """models/loss.py BatchHardTripletLossWithMasks unchanged (same miner, TripletMarginLoss with swap, AvgNonZeroReducer);
    only the statistics are read under the names of pytorch_metric_learning 2.x (num_past_filter instead of
    triplets_past_filter of the 0.9 release the authors used)."""

    def __call__(self, embeddings, positives_mask, negatives_mask):
        hard = self.miner_fn(embeddings, positives_mask, negatives_mask)
        loss = self.loss_fn(embeddings, torch.arange(embeddings.shape[0]).to(embeddings.device), hard)
        return loss, {'loss': loss.item(), 'num_non_zero_triplets': int(self.loss_fn.reducer.num_past_filter),
                      'num_triplets': len(hard[0])}, hard


def prep(p) -> np.ndarray:
    """egonn_adapter.EgoNN._embed filter (zero points, ground cut)."""
    p = np.asarray(p, np.float32)
    p = p[~np.all(np.isclose(p, 0), axis=1)]
    return p[p[:, 2] > GROUND_Z]


class Data:
    """Items: training queries (both kinds) and the views of every site and kind. Labels from the truth."""

    def __init__(self, part: str):
        q = C.ft_split()
        q = q[q['part'] == part].reset_index(drop=True)
        T = C.B.truth()
        self.eyes = {s: C.eyes(s) for s in C.SITES}
        self.views = {(s, k): C.map_views(s, k) for s in C.SITES for k in KINDS}
        it = []                                         # (is_query, kind, site, uid or view index)
        for k in KINDS:
            for r in q.itertuples():
                it.append((True, k, r.site, r.uid))
        self.nq = len(it)
        for k in KINDS:
            for s in C.SITES:
                for v in range(len(self.eyes[s])):
                    it.append((False, k, s, v))
        self.items = it
        self.is_q = np.array([e[0] for e in it])
        self.kind = np.array([KINDS.index(e[1]) for e in it])
        self.site = np.array([C.SITES.index(e[2]) for e in it])
        self.pos = np.array([T[e[3]][:3, 3] if e[0] else self.eyes[e[2]][e[3]] for e in it], np.float64)
        self.T = {}                                     # T_site_level of each query
        for i in range(self.nq):
            uid, k = it[i][3], it[i][1]
            if (uid, k) not in self.T:
                _, R = C.query_cloud(uid, k)
                L = np.eye(4)
                L[:3, :3] = R.T
                self.T[(uid, k)] = T[uid] @ L
        # positives of each query: views of the same kind and site within 2 m
        self.positives = {}
        vidx = np.nonzero(~self.is_q)[0]
        for i in range(self.nq):
            m = vidx[(self.kind[vidx] == self.kind[i]) & (self.site[vidx] == self.site[i])]
            d = np.linalg.norm(self.pos[m] - self.pos[i], axis=1)
            self.positives[i] = m[d < POS_M]
        self.anchors = [i for i in range(self.nq) if len(self.positives[i])]

    def cloud(self, i: int) -> np.ndarray:
        isq, k, s, u = self.items[i]
        if isq:
            p, R = C.query_cloud(u, k)
            return prep(C.level(C.min_range(p), R))
        return prep(self.views[(s, k)][u])

    def T_site(self, i: int) -> np.ndarray:
        isq, k, s, u = self.items[i]
        if isq:
            return self.T[(u, k)]
        T = np.eye(4)
        T[:3, 3] = self.eyes[s][u]
        return T

    def masks(self, idx):
        """EgoNN masks: positive within 2 m, negative beyond 10 m (or another site); only query-view pairs of one kind."""
        idx = np.asarray(idx)
        qv = self.is_q[idx][:, None] != self.is_q[idx][None, :]
        same_k = self.kind[idx][:, None] == self.kind[idx][None, :]
        same_s = self.site[idx][:, None] == self.site[idx][None, :]
        d = np.linalg.norm(self.pos[idx][:, None] - self.pos[idx][None, :], axis=2)
        d[~same_s] = np.inf
        ok = qv & same_k
        return torch.tensor(ok & (d < POS_M)), torch.tensor(ok & (d > NEG_M))


class GlobalSet(torch.utils.data.Dataset):
    def __init__(self, data: Data):
        self.data = data
        self.transform = TrainTransform(CFG['aug_mode'])

    def __len__(self):
        return len(self.data.items)

    def __getitem__(self, i):
        return self.transform(torch.tensor(self.data.cloud(i), dtype=torch.float)), i


def batches(data: Data, batch_size: int):
    """BatchSampler.generate_batches (k = 2) over the query anchors, one cloud kind per batch."""
    out = []
    for k in range(len(KINDS)):
        unused = [i for i in data.anchors if data.kind[i] == k]
        random.shuffle(unused)
        used_v = set()
        cur = []
        for a in unused:
            pos = list(data.positives[a])
            free = [v for v in pos if v not in used_v]
            v = random.choice(free if free else pos)
            used_v.add(v)
            cur += [a, int(v)]
            if len(cur) >= batch_size:
                out.append(cur)
                cur = []
        if len(cur) >= 4:
            out.append(cur)
    random.shuffle(out)
    return out


class GlobalCollate:
    def __init__(self, data: Data, quantizer):
        self.data, self.q = data, quantizer
        self.set_transform = TrainSetTransform(CFG['aug_mode'])

    def __call__(self, lst):
        clouds = [e[0] for e in lst]
        idx = [e[1] for e in lst]
        lens = [len(c) for c in clouds]
        clouds = self.set_transform(torch.cat(clouds, 0)).split(lens)
        coords = [self.q(c)[0] for c in clouds]
        pm, nm = self.data.masks(idx)
        return coords, pm, nm


class LocalSet(torch.utils.data.Dataset):
    """MulranTraining6DOFDataset: anchor = query, partner = random positive view, true relative pose with random
    yaw and shift of the partner; points = one per quantised cell."""

    def __init__(self, data: Data, quantizer):
        self.data, self.q = data, quantizer

    def __len__(self):
        return len(self.data.anchors)

    def __getitem__(self, j):
        a = self.data.anchors[j]
        v = int(np.random.choice(self.data.positives[a]))
        pa = torch.tensor(self.data.cloud(a), dtype=torch.float)
        pv = torch.tensor(self.data.cloud(v), dtype=torch.float)
        T = torch.tensor(np.linalg.inv(self.data.T_site(v)) @ self.data.T_site(a), dtype=torch.float)
        ang = np.random.uniform(-CFG['rot_max'], CFG['rot_max'])
        c, s = np.cos(ang), np.sin(ang)
        m = torch.eye(4, dtype=torch.float)
        m[:3, :3] = torch.tensor([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]], dtype=torch.float)
        m[:2, 3] = torch.rand((1, 2)) * 2. * CFG['trans_max'] - CFG['trans_max']
        pv = apply_transform(pv, m)
        T = m @ T
        _, i1 = self.q(pa)
        _, i2 = self.q(pv)
        return pa[i1], pv[i2], T


class LocalCollate:
    def __init__(self, quantizer):
        self.q = quantizer

    def __call__(self, lst):
        a = [e[0] for e in lst]
        p = [e[1] for e in lst]
        ca = ME.utils.batched_coordinates([self.q(e)[0] for e in a])
        cp = ME.utils.batched_coordinates([self.q(e)[0] for e in p])
        return dict(anc_pcd=torch.cat(a, 0), pos_pcd=torch.cat(p, 0), T_gt=torch.stack([e[2] for e in lst]),
                    len_batch=[[len(x), len(y)] for x, y in zip(a, p)],
                    anc_batch=dict(coords=ca, features=torch.ones((len(ca), 1))),
                    pos_batch=dict(coords=cp, features=torch.ones((len(cp), 1))))


def to_dev(b, dev):
    return {'coords': b['coords'].to(dev), 'features': b['features'].to(dev)}


def global_forward_backward(model, coords, pm, nm, loss_fn, dev, chunk: int, train: bool):
    """Global loss of one batch. If the batch has more clouds than `chunk`, the embeddings are computed without graph,
    the loss gradient w.r.t. the embeddings is taken, and the chunks are run again with graph (exact gradient up to
    batch-norm statistics, which are then per chunk)."""
    def run(cs):
        bc = ME.utils.batched_coordinates(cs)
        return model({'coords': bc.to(dev), 'features': torch.ones((len(bc), 1), device=dev)})['global']
    if len(coords) <= chunk:
        with torch.set_grad_enabled(train):
            e = run(coords)
            loss, st, _ = loss_fn(e, pm, nm)
            if train:
                loss.backward()
        return loss.item(), st
    with torch.no_grad():
        e = torch.cat([run(coords[i:i + chunk]) for i in range(0, len(coords), chunk)])
    e = e.detach().requires_grad_(train)
    loss, st, _ = loss_fn(e, pm, nm)
    if train:
        loss.backward()
        g = e.grad
        for i in range(0, len(coords), chunk):
            (run(coords[i:i + chunk]) * g[i:i + chunk]).sum().backward()
    return loss.item(), st


class CoordSet(torch.utils.data.Dataset):
    def __init__(self, data: Data, quantizer):
        self.data, self.q = data, quantizer

    def __len__(self):
        return len(self.data.items)

    def __getitem__(self, i):
        c = self.q(torch.tensor(self.data.cloud(i), dtype=torch.float))[0]
        return c.to(torch.int16)


def eval_coords(hold: Data, quantizer, workers: int):
    """Quantised coordinates of every held-out query and every view (no augmentation: computed once per call)."""
    dl = torch.utils.data.DataLoader(CoordSet(hold, quantizer), batch_size=None, num_workers=workers)
    return [c for c in dl]


@torch.no_grad()
def embed_all(model, coords, idx, dev, bs=8):
    """Global descriptors (eval mode, as egonn_adapter: one quantised cloud per batch element)."""
    out = []
    for i in range(0, len(idx), bs):
        bc = ME.utils.batched_coordinates([coords[j].to(torch.int32) for j in idx[i:i + bs]])
        y = model({'coords': bc.to(dev), 'features': torch.ones((len(bc), 1), device=dev)})
        out.append(y['global'].cpu().numpy())
    return np.concatenate(out)


def held_out_recall(model, hold: Data, coords, dev):
    """Recall@1 (nearest view within 5 m, 3D) of the held-out queries against the views of their site, per kind."""
    model.eval()
    res = {}
    q_idx = np.arange(hold.nq)
    G = embed_all(model, coords, q_idx, dev)
    for k in range(len(KINDS)):
        hit = tot = 0
        for si, s in enumerate(C.SITES):
            v_idx = np.nonzero((~hold.is_q) & (hold.kind == k) & (hold.site == si))[0]
            qs = q_idx[(hold.kind[:hold.nq] == k) & (hold.site[:hold.nq] == si)]
            if len(qs) == 0:
                continue
            V = embed_all(model, coords, v_idx, dev)
            d = np.linalg.norm(G[qs][:, None] - V[None], axis=2)
            nn = v_idx[np.argmin(d, axis=1)]
            hit += int((np.linalg.norm(hold.pos[nn] - hold.pos[qs], axis=1) <= PLACE_M).sum())
            tot += len(qs)
        res[KINDS[k]] = (hit, tot)
    h = sum(x[0] for x in res.values())
    t = sum(x[1] for x in res.values())
    return h / t, {k: v[0] / v[1] for k, v in res.items()}


def log(msg: str):
    print(msg, flush=True)
    with open(OUT / 'train.log', 'a') as f:
        f.write(msg + '\n')


def cmd_train(a):
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    params = ModelParams(str(UPSTREAM / 'models' / 'egonn.txt'))
    quantizer = params.quantizer
    model = model_factory(params).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, CFG['milestones'], gamma=0.1)
    ck = OUT / 'ckpt_last.pth'
    hold = Data('hold')
    hc = eval_coords(hold, quantizer, a.workers)
    print(f'held-out input ready: {len(hc)} clouds, {(time.perf_counter() - t_start) / 60:.1f} min', flush=True)
    if ck.exists():
        s = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched'])
        st = s['state']
    else:
        model.load_state_dict(torch.load(WEIGHTS0, map_location='cpu'))
        r, rk = held_out_recall(model, hold, hc, dev)
        st = dict(epoch=0, batch_size=CFG['batch_size'], best=r, best_epoch=0, gpu_s=0.0)
        torch.save(model.state_dict(), OUT / 'model_best.pth')
        log(f'# EgoNN fine-tuning, settings {CFG}, pos < {POS_M} m, neg > {NEG_M} m, chunk {a.chunk}')
        log('epoch\tbatch\tsteps\tglobal_loss\tactive_triplets\tlocal_loss\tr1_hold\tr1_scan\tr1_sub\tminutes')
        log(f"0\t-\t-\t-\t-\t-\t{r:.4f}\t{rk['scan']:.4f}\t{rk['sub']:.4f}\t{(time.perf_counter() - t_start) / 60:.1f}")
        st['gpu_s'] += time.perf_counter() - t_start
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=st), ck)
        t_start = time.perf_counter()
    train = Data('train')
    if st['epoch'] == 0 and not (OUT / 'anchors.txt').exists():
        (OUT / 'anchors.txt').write_text(
            f"train queries {train.nq // 2} per kind, anchors with a view within {POS_M} m: "
            f"scan {sum(train.kind[i] == 0 for i in train.anchors)}, sub {sum(train.kind[i] == 1 for i in train.anchors)}; "
            f"hold queries {hold.nq // 2} per kind\n")
    loss_g, loss_l = TripletLoss(CFG['margin']), KeypointCorrLoss(
        gamma_chamfer=CFG['l_gammas'][0], gamma_p2p=CFG['l_gammas'][1], gamma_c=CFG['l_gammas'][2],
        beta=CFG['l_gammas'][3])
    gset, lset = GlobalSet(train), LocalSet(train, quantizer)
    budget = a.minutes * 60
    ep_time = None
    while st['epoch'] < CFG['epochs'] and st['gpu_s'] < a.gpu_hours * 3600:
        elapsed = time.perf_counter() - t_start
        if ep_time is not None and elapsed + ep_time > budget:
            break
        if ep_time is None and elapsed > 0.5 * budget:
            break
        t0 = time.perf_counter()
        ep = st['epoch'] + 1
        random.seed(ep)
        np.random.seed(ep)
        torch.manual_seed(ep)
        gl = torch.utils.data.DataLoader(gset, batch_sampler=batches(train, st['batch_size']),
                                         collate_fn=GlobalCollate(train, quantizer), num_workers=a.workers)
        ll = torch.utils.data.DataLoader(lset, batch_size=CFG['local_batch_size'], shuffle=True,
                                         collate_fn=LocalCollate(quantizer), num_workers=a.workers)
        model.train()
        rs = []
        for (coords, pm, nm), lb in zip(gl, ll):
            if pm.sum() == 0 or nm.sum() == 0:
                continue
            opt.zero_grad()
            lg, sg = global_forward_backward(model, coords, pm, nm, loss_g, dev, a.chunk, True)
            torch.cuda.empty_cache()
            y1 = model(to_dev(lb['anc_batch'], dev))
            y2 = model(to_dev(lb['pos_batch'], dev))
            lo, _ = loss_l(lb['anc_pcd'].to(dev), y1['keypoints'], y1['sigma'], y1['descriptors'],
                           lb['pos_pcd'].to(dev), y2['keypoints'], y2['sigma'], y2['descriptors'],
                           lb['T_gt'].to(dev), lb['len_batch'])
            lo.backward()
            opt.step()
            torch.cuda.empty_cache()
            rs.append((lg, sg['num_non_zero_triplets'], sg['num_triplets'], lo.item()))
            if a.max_steps and len(rs) >= a.max_steps:
                print(f'test: {len(rs)} steps, {time.perf_counter() - t0:.1f} s, peak GPU '
                      f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB', flush=True)
                break
        sched.step()
        rs = np.array(rs, np.float64)
        rnz = rs[:, 1].mean() / rs[:, 2].mean()
        r, rk = held_out_recall(model, hold, hc, dev)
        dt = time.perf_counter() - t0
        st['gpu_s'] += dt
        log(f"{ep}\t{st['batch_size']}\t{len(rs)}\t{rs[:, 0].mean():.4f}\t{rnz:.3f}\t{rs[:, 3].mean():.4f}\t{r:.4f}\t"
            f"{rk['scan']:.4f}\t{rk['sub']:.4f}\t{dt / 60:.1f}")
        if r > st['best']:
            st['best'], st['best_epoch'] = r, ep
            torch.save(model.state_dict(), OUT / 'model_best.pth')
        if rnz < CFG['batch_expansion_th']:
            st['batch_size'] = min(int(st['batch_size'] * CFG['batch_expansion_rate']), CFG['batch_size_limit'])
            st['batch_size'] -= st['batch_size'] % 2
        st['epoch'] = ep
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=st), ck)
        ep_time = dt if ep_time is None else max(ep_time, dt)
        torch.cuda.reset_peak_memory_stats()
        if a.max_steps:
            break
    if st['epoch'] >= CFG['epochs'] or st['gpu_s'] >= a.gpu_hours * 3600:
        log(f"# done: best epoch {st['best_epoch']} r1_hold {st['best']:.4f}, GPU hours {st['gpu_s'] / 3600:.2f}")
        return 0
    print(f"call ended at epoch {st['epoch']}, GPU hours so far {st['gpu_s'] / 3600:.2f}", flush=True)
    return 3


def cmd_check(a):
    """EgoNN global descriptor on cuda vs cpu for 3 clouds (2 queries, 1 view), max abs difference."""
    params = ModelParams(str(UPSTREAM / 'models' / 'egonn.txt'))
    w = torch.load(WEIGHTS0, map_location='cpu')
    q = C.queries('tune')
    clouds = [prep(C.level(C.min_range(C.query_cloud(q.uid[0], 'scan')[0]), C.query_cloud(q.uid[0], 'scan')[1])),
              prep(C.level(C.min_range(C.query_cloud(q.uid[1], 'sub')[0]), C.query_cloud(q.uid[1], 'sub')[1])),
              prep(C.map_views(C.SITES[0], 'sub')[0])]
    out = {}
    for dev in ('cpu', 'cuda'):
        m = model_factory(params)
        m.load_state_dict(w)
        m.to(dev).eval()
        g = []
        for p in clouds:
            coords, _ = params.quantizer(torch.tensor(p, dtype=torch.float))
            with torch.no_grad():
                bc = ME.utils.batched_coordinates([coords])
                y = m({'coords': bc.to(dev), 'features': torch.ones((bc.shape[0], 1), device=dev)})
            g.append(y['global'].cpu().numpy()[0])
        out[dev] = np.stack(g)
    d = np.abs(out['cpu'] - out['cuda'])
    for i in range(len(clouds)):
        print(f'cloud {i} ({len(clouds[i])} points): max abs diff {d[i].max():.3e}, |g| {np.linalg.norm(out["cpu"][i]):.4f}')
    print(f'max abs difference over 3 clouds: {d.max():.3e}')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('check')
    t = sp.add_parser('train')
    t.add_argument('--minutes', type=float, default=25.0, help='wall-clock budget of this call')
    t.add_argument('--gpu_hours', type=float, default=8.0, help='total budget of the run')
    t.add_argument('--chunk', type=int, default=32, help='clouds per forward pass of the global batch')
    t.add_argument('--workers', type=int, default=6)
    t.add_argument('--max_steps', type=int, default=0, help='test runs only: steps per epoch')
    t.add_argument('--batch0', type=int, default=0, help='test runs only: initial batch size')
    a = ap.parse_args()
    if a.cmd == 'train' and a.batch0:
        CFG['batch_size'] = a.batch0
    if a.cmd == 'check':
        cmd_check(a)
        return 0
    return cmd_train(a)


if __name__ == '__main__':
    sys.exit(main())
