"""Pose-search bound in (x, y, yaw) for landmark sets in levelled frames (diagnosis with ground truth).

For every yaw on a grid (``yaw_step``), the number of query landmarks that land within ``radius`` (XY) of a
map landmark is evaluated for EVERY translation on a grid of cell ``cell`` over the whole map: each pair
(query landmark i, map landmark j) adds one to all cells within ``radius`` of ``m_j - R q_i`` (a count field,
pairs not made one-to-one). The query passes the bound if the highest count near the true pose (within
``near_t`` and ``near_yaw``) is strictly higher than the highest count at all other poses. No retrieval on
these landmarks can find more queries.

Used by ``d3_treeloc`` (trees) and ``d2_digiforests`` (generic objects).
"""
from __future__ import annotations

import math

import numpy as np
import torch


class PoseBound:
    def __init__(self, map_xy: np.ndarray, radius: float = 0.4, cell: float = 0.2, yaw_step_deg: float = 2.0,
                 near_t: float = 1.0, near_yaw_deg: float = 5.0, margin: float = 2.0, device="cuda", batch: int = 2):
        self.dev = torch.device(device)
        self.m = torch.as_tensor(np.asarray(map_xy, np.float32)[:, :2], device=self.dev)
        self.lo = self.m.min(0).values - 40.0           # the query may stick out of the map by its own size
        hi = self.m.max(0).values + 40.0
        self.cell, self.radius = cell, radius
        self.W, self.H = [int(v) + 1 for v in ((hi - self.lo) / cell).tolist()]
        k = int(math.ceil(radius / cell))
        off = [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1) if math.hypot(a, b) * cell <= radius]
        self.off = torch.tensor(off, device=self.dev)
        self.yaws = np.radians(np.arange(0.0, 360.0, yaw_step_deg))
        self.near_t, self.near_yaw, self.margin = near_t, math.radians(near_yaw_deg), margin
        self.batch = batch

    def fields(self, q: torch.Tensor, yaws: np.ndarray):
        c, s = torch.cos(torch.as_tensor(yaws, device=self.dev)), torch.sin(torch.as_tensor(yaws, device=self.dev))
        R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).float()       # (Y, 2, 2)
        rq = torch.einsum('yab,nb->yna', R, q)                                                 # (Y, N, 2)
        d = self.m[None, None] - rq[:, :, None]                                                # (Y, N, M, 2)
        g = torch.floor((d - self.lo) / self.cell).long().reshape(len(yaws), -1, 2)
        base = torch.arange(len(yaws), device=self.dev)[:, None] * (self.W * self.H)
        f = torch.zeros(len(yaws) * self.W * self.H, dtype=torch.int32, device=self.dev)
        for o in self.off:                       # one disc offset at a time bounds the memory
            go = g + o
            ok = (go[..., 0] >= 0) & (go[..., 0] < self.W) & (go[..., 1] >= 0) & (go[..., 1] < self.H)
            lin = (go[..., 0] * self.H + go[..., 1] + base)[ok]
            f += torch.bincount(lin, minlength=len(f)).int()
            del go, ok, lin
        return f.view(len(yaws), self.W, self.H)

    def __call__(self, q_xy: np.ndarray, true_yaw: float, true_t: np.ndarray) -> dict:
        q = torch.as_tensor(np.asarray(q_xy, np.float32)[:, :2], device=self.dev)
        ti = ((torch.as_tensor(np.asarray(true_t[:2], np.float32), device=self.dev) - self.lo) / self.cell).long()
        rn = int(math.ceil(self.near_t / self.cell))
        rm = int(math.ceil(self.margin / self.cell))
        best_true, best_false, best_false_pose = 0, 0, None
        for a in range(0, len(self.yaws), self.batch):
            ys = self.yaws[a:a + self.batch]
            f = self.fields(q, ys)
            for k, y in enumerate(ys):
                dy = abs((y - true_yaw + math.pi) % (2 * math.pi) - math.pi)
                fk = f[k]
                if dy <= self.near_yaw:
                    x0, x1 = max(int(ti[0]) - rn, 0), min(int(ti[0]) + rn + 1, self.W)
                    y0, y1 = max(int(ti[1]) - rn, 0), min(int(ti[1]) + rn + 1, self.H)
                    best_true = max(best_true, int(fk[x0:x1, y0:y1].max()) if x1 > x0 and y1 > y0 else 0)
                if dy <= self.near_yaw + math.radians(1.0):       # exclude the neighbourhood of the truth
                    fk = fk.clone()
                    fk[max(int(ti[0]) - rm, 0):int(ti[0]) + rm + 1, max(int(ti[1]) - rm, 0):int(ti[1]) + rm + 1] = 0
                v = int(fk.max())
                if v > best_false:
                    j = int(fk.argmax())
                    best_false = v
                    best_false_pose = (float(y), float(self.lo[0]) + (j // self.H + 0.5) * self.cell,
                                       float(self.lo[1]) + (j % self.H + 0.5) * self.cell)
            del f
        return dict(true=best_true, false=best_false, ok=best_true > best_false, false_pose=best_false_pose, n=len(q_xy))
