"""Descriptor lookup with a radius per probe (normalised descriptors, covariance gate).

``gpu/torch_ops.HashGrid`` searches one fixed radius (cell = 2 x radius, 2 cells per axis) and stays the
lookup of the fixed-radius gate. :class:`ReachGrid` takes a radius per probe: a probe visits every cell
that its ball touches (any number per axis), then the exact distance test keeps the map tuples within its
radius. Same cell keys and packing as ``HashGrid``.
"""
from __future__ import annotations

import torch

from ..gpu.torch_ops import DEV, expand


class ReachGrid:
    def __init__(self, hashes, cell: float):
        h = torch.as_tensor(hashes, dtype=torch.float32, device=DEV)
        self.c, self.dim = float(cell), h.shape[1]
        self.lo = h.min(0).values - self.c
        idx = torch.floor((h - self.lo) / self.c).long()
        self.top = idx.max(0).values + 1
        self.bits = int(idx.max().item() + 2).bit_length()
        if self.bits * self.dim > 62:
            raise ValueError('descriptor cell too small for the key packing; raise the cell')
        key = self._pack(idx)
        order = torch.argsort(key)
        self.h, self.rows = h[order], order
        self.ukeys, count = torch.unique_consecutive(key[order], return_counts=True)
        self.start, self.count = torch.cumsum(count, 0) - count, count

    def _pack(self, idx):
        key = torch.zeros(idx.shape[:-1], dtype=torch.long, device=DEV)
        for d in range(self.dim):
            key = (key << self.bits) | idx[..., d]
        return key

    def query(self, q: torch.Tensor, r: torch.Tensor, max_cells: int = 1 << 22, max_entries: int = 1 << 24):
        """q (Q, dim) float32, r (Q,) radius per probe. Returns (query row, map tuple row) of all pairs
        with a distance of at most the probe's radius."""
        q = q.float()
        r = r.float().clamp_min(0)
        lo = torch.floor((q - r[:, None] - self.lo) / self.c).long().clamp_min(0)
        hi = torch.minimum(torch.floor((q + r[:, None] - self.lo) / self.c).long(), self.top)
        n = (hi - lo + 1).clamp_min(0)                                  # cells per axis
        total = n.prod(1)
        if int(total.sum()) > max_cells:
            raise ValueError(f'lookup visits {int(total.sum())} cells; the radius is too large for the cell')
        first = torch.cumsum(total, 0) - total
        probe = torch.repeat_interleave(torch.arange(len(q), device=DEV), total)
        local = torch.arange(len(probe), device=DEV) - first[probe]
        cells = torch.empty((len(probe), self.dim), dtype=torch.long, device=DEV)
        for d in range(self.dim - 1, -1, -1):                           # mixed-radix digits of the local index
            nd = n[probe, d]
            cells[:, d] = lo[probe, d] + local % nd
            local = local // nd
        key = self._pack(cells)
        pos = torch.searchsorted(self.ukeys, key).clamp_max(len(self.ukeys) - 1)
        ok = self.ukeys[pos] == key
        probe, pos = probe[ok], pos[ok]
        # visited cells in slices of at most max_entries map tuples (bounded memory), in probe order
        cum = torch.cumsum(self.count[pos], 0)
        total = int(cum[-1]) if len(cum) else 0
        bounds = [0]
        while total and bounds[-1] < len(pos):
            base = int(cum[bounds[-1] - 1]) if bounds[-1] else 0
            nxt = int(torch.searchsorted(cum, torch.tensor(base + max_entries, device=DEV), right=True))
            bounds.append(min(max(nxt, bounds[-1] + 1), len(pos)))
        qs, ms = [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            entry, rep = expand(self.start[pos[a:b]], self.count[pos[a:b]])
            qrow = probe[a:b][rep]
            keep = ((self.h[entry] - q[qrow]) ** 2).sum(-1) <= r[qrow] ** 2
            qs.append(qrow[keep])
            ms.append(self.rows[entry[keep]])
        if not qs:
            e = torch.zeros(0, dtype=torch.long, device=DEV)
            return e, e
        return torch.cat(qs), torch.cat(ms)                              # grouped by probe, as HashGrid


class _CellTable:
    """Per-cell values of the occupied cells only; indexing with dense cell ids (as ``ObjectGrid.count`` /
    ``ObjectGrid.start``) gives 0 for empty cells."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        self.keys, self.values = keys, values

    def __getitem__(self, cid):
        pos = torch.searchsorted(self.keys, cid).clamp_max(len(self.keys) - 1)
        return torch.where(self.keys[pos] == cid, self.values[pos], torch.zeros_like(self.values[pos]))


class SparseObjectGrid:
    """``gpu/torch_ops.ObjectGrid`` for maps whose dense 2D cell array would be too large (wide 2D maps):
    same fields and cell ids, but ``count`` and ``start`` hold only occupied cells (looked up by binary
    search). ``vote_ops.match_objects`` works on it unchanged."""

    def __init__(self, xyz, radius: float, center=None):
        self.center = torch.as_tensor(xyz.mean(0) if center is None else center, device=DEV)
        x = (torch.as_tensor(xyz, device=DEV) - self.center).float()
        self.r, self.c, self.n = radius, 2 * radius, len(x)
        self.lo = x[:, :2].min(0).values - self.c
        ij = torch.floor((x[:, :2] - self.lo) / self.c).long()
        self.nx, self.ny = (int(v) + 2 for v in ij.max(0).values)
        cell = ij[:, 0] * self.ny + ij[:, 1]
        order = torch.argsort(cell)
        self.x, self.ids = x[order], order
        keys, count = torch.unique_consecutive(cell[order], return_counts=True)
        self.count = _CellTable(keys, count)
        self.start = _CellTable(keys, torch.cumsum(count, 0) - count)
        self.offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=DEV)


def object_grid(xyz, radius: float, max_cells: int = 50_000_000, center=None):
    """``ObjectGrid`` (dense cells, as ``ours_vote``) unless it would hold more than ``max_cells`` cells.
    ``center``: the origin of the float32 positions instead of the mean of the objects (a precision test of the
    count, docs/scale_limits.md)."""
    import numpy as np
    from ..gpu.torch_ops import ObjectGrid
    ext = np.ptp(np.asarray(xyz)[:, :2], axis=0) / (2 * radius) + 4
    if float(ext[0]) * float(ext[1]) > max_cells:
        return SparseObjectGrid(xyz, radius, center)
    return ObjectGrid(xyz, radius, center)
