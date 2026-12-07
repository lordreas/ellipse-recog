"""Wall edges: the vertical edge where two wall planes meet, with its two wall directions (docs/tuple_selectivity.md,
task 3). New extractor kind ``wall_edges``, off by default; no method uses it. A front-end only (no matching).

Input: a levelled cloud (z up), the sensor at the origin. All steps run on the GPU (PyTorch):

1. Height above the local ground (lowest point of the 3 x 3 cells of ``ground_cell``, the rule of the top-view corners);
   points 0.3-6 m above the ground and within ``min_range``-``max_range`` (horizontal) are kept.
2. Voxels of ``voxel`` metres (centroids). Normal of each voxel: smallest eigenvector of the covariance of the voxel
   centroids in the 3 x 3 x 3 cells of ``normal_cell`` around its cell. Wall voxels: at least 6 voxels in the block,
   flat (l_min < ``flat`` l_mid), normal within ``max_nz`` of horizontal; the normal is turned toward the sensor.
3. Top view at ``pixel`` metres: a wall pixel holds wall voxels over at least ``min_wall_height`` of height; its
   normal is the mean of their normals.
4. Wall segments: connected wall pixels (8 neighbours) whose normals differ by less than ``max_turn``; per segment a
   line fit (principal axis of the pixel centres), length at least ``min_length``, width at most ``max_width``.
5. Wall edges: two segments at ``min_angle``-(180 - ``min_angle``) to each other whose lines meet within
   ``end_tol`` of an end of each segment. Landmark: the meeting point; z = ground under it + ``z_above``. Attributes:
   the two wall directions (``arms``, angles of the unit vectors from the edge along each wall), the opening angle,
   ``convex`` (the wall normals point away from the opening: a convex corner seen from outside), score = the
   shorter wall length. Radius suppression ``nms`` metres (the higher score stays).
"""
from __future__ import annotations

import math

import numpy as np

from ..api import Frame
from .base import Extractor, Landmarks

WALL_DEFAULTS = dict(voxel=0.15, normal_cell=0.3, pixel=0.3, ground_cell=2.0, min_range=1.0, max_range=40.0,
                     flat=0.15, max_nz=0.3, min_wall_height=0.5, max_turn=20.0, min_pixels=4, min_length=1.0,
                     max_width=0.3, min_angle=35.0, end_tol=0.8, z_above=1.25, nms=0.5)
# option ``wall_rule = 'span'`` (docs/wall_landmarks.md, off by default; replaces steps 2-3 and needs no voxel normals,
# for sparse scanners such as the 32 rings of NCLT): a top-view pixel is a wall pixel when its points span at least
# ``min_span`` metres of height and fill at least ``min_levels`` distinct height bins of ``level`` metres; the pixel
# direction is the principal axis of the wall pixels in the square window of half size ``dir_radius`` (top view), the
# pixel normal its perpendicular turned toward the sensor; pixels whose window is not line-like (the smaller
# eigenvalue above ``max_lin`` times the larger) are dropped. These keys are stored (and enter the cache key) only
# with the option on.
SPAN_DEFAULTS = dict(min_span=1.5, min_levels=3, level=0.15, dir_radius=0.75, max_lin=0.25)
BIG = 2 ** 62


def _pack3(ijk, off):
    return ((ijk[:, 0] + off) << 42) | ((ijk[:, 1] + off) << 21) | (ijk[:, 2] + off)


class WallEdges(Extractor):
    kind = 'wall_edges'

    def __init__(self, **params):
        rule = params.pop('wall_rule', 'normals')
        if rule not in ('normals', 'span'):
            raise ValueError("wall_rule must be 'normals' or 'span'")
        extra = SPAN_DEFAULTS if rule == 'span' else {}
        unknown = set(params) - set(WALL_DEFAULTS) - set(extra)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        full = {**WALL_DEFAULTS, **extra, **params}
        if rule == 'span':
            full['wall_rule'] = 'span'
        super().__init__(**full)

    def run(self, points, timed: bool = False):
        """Edges of a levelled cloud: dict(xyz (M, 3), score (M,), arms (M, 2) rad, opening (M,), convex (M,),
        segments (S, 6): centre x, y, direction x, y, length, normal angle), and the GPU time (s) with ``timed``."""
        import torch
        P = self.params
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        if timed and dev == 'cuda':
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        p = torch.as_tensor(np.asarray(points, np.float32), device=dev)
        self.dbg = {}
        out = self._run(p, torch)
        out['dbg'] = dict(self.dbg)
        if timed and dev == 'cuda':
            e1.record()
            torch.cuda.synchronize()
            out['gpu_s'] = e0.elapsed_time(e1) / 1000.0
        return out

    def _run(self, p, torch):
        P = self.params
        empty = dict(xyz=np.zeros((0, 3)), score=np.zeros(0), arms=np.zeros((0, 2)), opening=np.zeros(0),
                     convex=np.zeros(0, np.int8), segments=np.zeros((0, 6)), ends=np.zeros((0, 3)))
        r = torch.hypot(p[:, 0], p[:, 1])
        p = p[(r >= P['min_range']) & (r <= P['max_range'])]
        if len(p) < 50:
            return empty
        # 1. ground: lowest point of the 3 x 3 cells
        gc = P['ground_cell']
        o = torch.floor(p[:, :2].min(0).values / gc) * gc
        gij = torch.floor((p[:, :2] - o) / gc).long()
        gw, gh = (gij.max(0).values + 1).tolist()
        low = torch.full((gw * gh,), float('inf'), device=p.device)
        low.scatter_reduce_(0, gij[:, 0] * gh + gij[:, 1], p[:, 2], 'amin')
        low = low.view(1, 1, gw, gh)
        low = torch.where(torch.isfinite(low), low, torch.full_like(low, 1e6))
        g = -torch.nn.functional.max_pool2d(-low, 3, 1, 1).view(gw, gh)
        h = p[:, 2] - g[gij[:, 0], gij[:, 1]]
        keep = (h > 0.3) & (h < 6.0)
        p, h = p[keep], h[keep]
        if len(p) < 50:
            return empty
        if P.get('wall_rule') == 'span':
            sp = self._span_pixels(p, h, torch)
            if sp is None:
                return empty
            isw, nn, po, W, H = sp
            vs = P['pixel']
            return self._segments(isw, nn, po, W, H, vs, o, gc, gw, gh, g, empty, torch)
        # 2. voxels and normals
        vs = P['voxel']
        ijk = torch.floor(p / vs).long()
        off = 1 << 20
        key = _pack3(ijk, off)
        ukey, inv = torch.unique(key, return_inverse=True)
        V = len(ukey)
        cnt = torch.zeros(V, device=p.device).index_add_(0, inv, torch.ones(len(p), device=p.device))
        c = torch.zeros((V, 3), device=p.device).index_add_(0, inv, p) / cnt[:, None]
        hv = torch.zeros(V, device=p.device).index_add_(0, inv, h) / cnt
        # normals per cell of ``normal_cell`` from the voxel centres of its 3 x 3 x 3 cells (sums per cell, then
        # the sums of the 27 neighbours); each voxel takes the normal of its cell
        nc = P['normal_cell']
        cijk = torch.floor(c / nc).long()
        ckey = _pack3(cijk, off)
        ucell, cinv0 = torch.unique(ckey, return_inverse=True)
        U = len(ucell)
        s1 = torch.zeros((U, 3), device=p.device).index_add_(0, cinv0, c)
        s2 = torch.zeros((U, 3, 3), device=p.device).index_add_(0, cinv0, c[:, :, None] * c[:, None, :])
        s0 = torch.zeros(U, device=p.device).index_add_(0, cinv0, torch.ones(V, device=p.device))
        uijk = torch.stack([(ucell >> 42) & ((1 << 21) - 1), (ucell >> 21) & ((1 << 21) - 1),
                            ucell & ((1 << 21) - 1)], 1)
        S1 = torch.zeros((U, 3), device=p.device)
        S2 = torch.zeros((U, 3, 3), device=p.device)
        n = torch.zeros(U, device=p.device)
        rng = torch.arange(-1, 2, device=p.device)
        offs = torch.stack(torch.meshgrid(rng, rng, rng, indexing='ij'), -1).reshape(-1, 3)
        for d in offs:
            nk = _pack3(uijk + d, 0)
            idx = torch.searchsorted(ucell, nk).clamp(max=U - 1)
            w = (ucell[idx] == nk).float()
            S1 += s1[idx] * w[:, None]
            S2 += s2[idx] * w[:, None, None]
            n += s0[idx] * w
        mu = S1 / n[:, None]
        cov = S2 / n[:, None, None] - mu[:, :, None] * mu[:, None, :]
        cov = cov[cinv0]
        n = n[cinv0]
        ev, evec = torch.linalg.eigh(cov.double())
        ev, nrm = ev.float(), evec[:, :, 0].float()
        wall = (n >= 6) & (ev[:, 0] < P['flat'] * ev[:, 1]) & (nrm[:, 2].abs() < P['max_nz'])
        self.dbg.update(voxels=V, wall_voxels=int(wall.sum()))
        if wall.sum() < 10:
            return empty
        c, hv, nrm = c[wall], hv[wall], nrm[wall]
        nxy = nrm[:, :2] / nrm[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
        flip = (nxy * (-c[:, :2])).sum(1) < 0                          # toward the sensor
        nxy = torch.where(flip[:, None], -nxy, nxy)
        # 3. wall pixels
        vs = P['pixel']
        pij = torch.floor(c[:, :2] / vs).long()
        po = pij.min(0).values - 1
        pij = pij - po
        W, H = (pij.max(0).values + 2).tolist()
        lin = pij[:, 0] * H + pij[:, 1]
        hmin = torch.full((W * H,), float('inf'), device=p.device).scatter_reduce_(0, lin, hv, 'amin')
        hmax = torch.full((W * H,), -float('inf'), device=p.device).scatter_reduce_(0, lin, hv, 'amax')
        ns = torch.zeros((W * H, 2), device=p.device).index_add_(0, lin, nxy)
        isw = (hmax - hmin >= P['min_wall_height']) & torch.isfinite(hmin)
        nn = ns / ns.norm(dim=1, keepdim=True).clamp_min(1e-6)
        self.dbg['wall_pixels'] = int(isw.sum())
        if isw.sum() < 6:
            return empty
        return self._segments(isw, nn, po, W, H, vs, o, gc, gw, gh, g, empty, torch)

    def _span_pixels(self, p, h, torch):
        """Option ``wall_rule = 'span'``: wall pixels from the height span of the points (no voxel normals) and the
        pixel normal from the top-view principal axis of the wall pixels around it; (isw, nn, po, W, H) or None."""
        P = self.params
        vs = P['pixel']
        pij = torch.floor(p[:, :2] / vs).long()
        po = pij.min(0).values - 1
        pij = pij - po
        W, H = (pij.max(0).values + 2).tolist()
        lin = pij[:, 0] * H + pij[:, 1]
        hmin = torch.full((W * H,), float('inf'), device=p.device).scatter_reduce_(0, lin, h, 'amin')
        hmax = torch.full((W * H,), -float('inf'), device=p.device).scatter_reduce_(0, lin, h, 'amax')
        lev = torch.floor(h / P['level']).long()
        ul = torch.unique(lin * 1024 + lev.clamp(0, 1023))
        nlev = torch.zeros(W * H, device=p.device).index_add_(0, ul // 1024, torch.ones(len(ul), device=p.device))
        isw = (hmax - hmin >= P['min_span']) & (nlev >= P['min_levels']) & torch.isfinite(hmin)
        self.dbg['span_pixels'] = int(isw.sum())
        if isw.sum() < 6:
            return None
        # top-view principal axis of the wall pixels in the window (box sums by a convolution)
        k = max(1, int(round(P['dir_radius'] / vs)))
        f = isw.view(1, 1, W, H).float()
        ii = torch.arange(W, device=p.device, dtype=torch.float32).view(1, 1, W, 1).expand(1, 1, W, H)
        jj = torch.arange(H, device=p.device, dtype=torch.float32).view(1, 1, 1, H).expand(1, 1, W, H)
        stack = torch.cat([f, f * ii, f * jj, f * ii * ii, f * jj * jj, f * ii * jj], 1)
        box = torch.ones((6, 1, 2 * k + 1, 2 * k + 1), device=p.device)
        S = torch.nn.functional.conv2d(stack, box, padding=k, groups=6)[0].view(6, -1)
        n0 = S[0].clamp_min(1.0)
        mx, my = S[1] / n0, S[2] / n0
        sxx, syy, sxy = S[3] / n0 - mx * mx, S[4] / n0 - my * my, S[5] / n0 - mx * my
        ang = 0.5 * torch.atan2(2 * sxy, sxx - syy)
        tr, det = sxx + syy, sxx * syy - sxy ** 2
        disc = torch.sqrt(((tr / 2) ** 2 - det).clamp_min(0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        isw = isw & (S[0] >= 3) & (l2 <= P['max_lin'] * l1.clamp_min(1e-6))
        self.dbg['wall_pixels'] = int(isw.sum())
        if isw.sum() < 6:
            return None
        nrm = torch.stack([-torch.sin(ang), torch.cos(ang)], 1)
        idx = torch.arange(W * H, device=p.device)
        cxy = (torch.stack([idx // H, idx % H], 1).float() + po.float() + 0.5) * vs
        flip = (nrm * (-cxy)).sum(1) < 0                                 # toward the sensor
        nn = torch.where(flip[:, None], -nrm, nrm)
        return isw, nn, po, W, H

    def _segments(self, isw, nn, po, W, H, vs, o, gc, gw, gh, g, empty, torch):
        """Steps 4-5 (and the wall ends) from the wall pixels ``isw`` (W * H) and their normals ``nn`` (W * H, 2)."""
        P = self.params
        dev = isw.device
        # 4. segments: connected components by label propagation with pointer jumping
        isw2 = isw.view(W, H)
        nn2 = nn.view(W, H, 2)
        lab = torch.where(isw, torch.arange(W * H, device=dev), torch.full((W * H,), BIG, device=dev))
        lab2 = lab.view(W, H)
        cmin = math.cos(math.radians(P['max_turn']))
        shifts = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        compat = []
        for dx, dy in shifts:
            sw = torch.roll(isw2, (dx, dy), (0, 1))
            sn = torch.roll(nn2, (dx, dy), (0, 1))
            compat.append(isw2 & sw & ((nn2 * sn).sum(-1) > cmin))
        for it in range(400):
            old = lab2.clone()
            for (dx, dy), cm in zip(shifts, compat):
                lab2 = torch.minimum(lab2, torch.where(cm, torch.roll(lab2, (dx, dy), (0, 1)), BIG))
            flat = lab2.view(-1)
            j = flat.clamp(max=W * H - 1)
            flat = torch.where(flat < BIG, torch.minimum(flat, flat[j]), flat)
            lab2 = flat.view(W, H)
            if it % 4 == 3 and torch.equal(old, lab2):
                break
        flat = lab2.view(-1)
        wl = torch.nonzero(isw).squeeze(1)
        comp, cinv = torch.unique(flat[wl], return_inverse=True)
        K = len(comp)
        xy = (torch.stack([wl // H, wl % H], 1).float() + po.float() + 0.5) * vs
        one = torch.ones(len(wl), device=dev)
        cc = torch.zeros(K, device=dev).index_add_(0, cinv, one)
        m = torch.zeros((K, 2), device=dev).index_add_(0, cinv, xy) / cc[:, None]
        dxy = xy - m[cinv]
        sxx = torch.zeros(K, device=dev).index_add_(0, cinv, dxy[:, 0] ** 2) / cc
        syy = torch.zeros(K, device=dev).index_add_(0, cinv, dxy[:, 1] ** 2) / cc
        sxy = torch.zeros(K, device=dev).index_add_(0, cinv, dxy[:, 0] * dxy[:, 1]) / cc
        ang = 0.5 * torch.atan2(2 * sxy, sxx - syy)
        d = torch.stack([torch.cos(ang), torch.sin(ang)], 1)
        tr, det = sxx + syy, sxx * syy - sxy ** 2
        lmin = tr / 2 - torch.sqrt((tr / 2) ** 2 - det).nan_to_num(0)
        s = (dxy * d[cinv]).sum(1)
        smin = torch.full((K,), float('inf'), device=dev).scatter_reduce_(0, cinv, s, 'amin')
        smax = torch.full((K,), -float('inf'), device=dev).scatter_reduce_(0, cinv, s, 'amax')
        nseg = torch.zeros((K, 2), device=dev).index_add_(0, cinv, nn[wl])
        L = smax - smin + vs
        good = (cc >= P['min_pixels']) & (L >= P['min_length']) & (lmin.clamp_min(0).sqrt() <= P['max_width'])
        self.dbg.update(components=K, comp6=int((cc >= 6).sum()), segments=int(good.sum()), iters=it)
        if good.sum() < 2:
            return empty
        m, d, smin, smax, L, nseg = m[good], d[good], smin[good], smax[good], L[good], nseg[good]
        nseg = nseg / nseg.norm(dim=1, keepdim=True).clamp_min(1e-6)
        S = len(m)
        # 5. edges: pairs of segments meeting near an end of each
        i, j = torch.triu_indices(S, S, 1, device=dev)
        di, dj = d[i], d[j]
        cr = di[:, 0] * dj[:, 1] - di[:, 1] * dj[:, 0]
        sa = math.sin(math.radians(P['min_angle']))
        ok = cr.abs() >= sa
        w = m[j] - m[i]
        a = (w[:, 0] * dj[:, 1] - w[:, 1] * dj[:, 0]) / cr.where(ok, torch.ones_like(cr))
        b = (w[:, 0] * di[:, 1] - w[:, 1] * di[:, 0]) / cr.where(ok, torch.ones_like(cr))
        t = P['end_tol']
        ea = torch.minimum((a - smin[i]).abs(), (a - smax[i]).abs())
        eb = torch.minimum((b - smin[j]).abs(), (b - smax[j]).abs())
        ok &= (ea <= t) & (eb <= t) & (a >= smin[i] - t) & (a <= smax[i] + t) & (b >= smin[j] - t) & (b <= smax[j] + t)
        self.dbg['pairs_angle'] = int((cr.abs() >= sa).sum())
        self.dbg['pairs_ok'] = int(ok.sum())
        if not ok.any():
            return empty
        i, j, a, b = i[ok], j[ok], a[ok], b[ok]
        X = m[i] + a[:, None] * d[i]
        ui = d[i] * torch.where((smax[i] - a).abs() > (smin[i] - a).abs(), 1.0, -1.0)[:, None]
        uj = d[j] * torch.where((smax[j] - b).abs() > (smin[j] - b).abs(), 1.0, -1.0)[:, None]
        bis = ui + uj
        bis = bis / bis.norm(dim=1, keepdim=True).clamp_min(1e-6)
        convex = (((nseg[i] + nseg[j]) * bis).sum(1) < 0).to(torch.int8)
        opening = torch.acos((ui * uj).sum(1).clamp(-1, 1))
        score = torch.minimum(L[i], L[j])
        arms = torch.stack([torch.atan2(ui[:, 1], ui[:, 0]), torch.atan2(uj[:, 1], uj[:, 0])], 1)
        # radius suppression (greedy on the GPU: few edges per scan)
        order = torch.argsort(-score)
        X, score, arms, opening, convex = X[order], score[order], arms[order], opening[order], convex[order]
        D = torch.cdist(X, X)
        alive = torch.ones(len(X), dtype=torch.bool, device=dev)
        sup = (D < P['nms']) & (torch.arange(len(X), device=dev)[None, :] >
                                torch.arange(len(X), device=dev)[:, None])
        for k in range(len(X)):
            if alive[k]:
                alive &= ~sup[k]
        X, score, arms, opening, convex = X[alive], score[alive], arms[alive], opening[alive], convex[alive]
        gi = torch.floor((X - o) / gc).long()
        gi[:, 0] = gi[:, 0].clamp(0, gw - 1)
        gi[:, 1] = gi[:, 1].clamp(0, gh - 1)
        z = g[gi[:, 0], gi[:, 1]] + P['z_above']
        segs = torch.cat([m, d, L[:, None], torch.atan2(nseg[:, 1], nseg[:, 0])[:, None]], 1)
        # wall ends (variant): both ends of every segment that are not within ``nms`` of an edge
        ends = torch.cat([m + (smin - 0.5 * vs)[:, None] * d, m + (smax + 0.5 * vs)[:, None] * d])
        if len(X):
            ends = ends[torch.cdist(ends, X).min(1).values >= P['nms']]
        ge = torch.floor((ends - o) / gc).long()
        ge[:, 0] = ge[:, 0].clamp(0, gw - 1)
        ge[:, 1] = ge[:, 1].clamp(0, gh - 1)
        ze = g[ge[:, 0], ge[:, 1]] + P['z_above']
        return dict(xyz=torch.cat([X, z[:, None]], 1).double().cpu().numpy(), score=score.double().cpu().numpy(),
                    arms=arms.double().cpu().numpy(), opening=opening.double().cpu().numpy(),
                    convex=convex.cpu().numpy(), segments=segs.double().cpu().numpy(),
                    ends=torch.cat([ends, ze[:, None]], 1).double().cpu().numpy())

    def extract(self, frame: Frame) -> Landmarks:
        r = self.run(frame.points)
        x = r['xyz']
        return Landmarks(x.astype(np.float32), r['score'].astype(np.float32), np.zeros(len(x), np.float32), {},
                         self.kind)


EXTRACTOR = WallEdges
