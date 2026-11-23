"""The map in pieces (aerial/pieces.py, night 2026-11-23): the pieces own every map triple exactly once (without
overlap) or at least once (with overlap); the GPU count with directions equals the host count of the features work;
the lattice choose equals the choose kernel."""
import tomllib
from pathlib import Path

import numpy as np
import pytest


def _cfg():
    from ellipse_recog.core.engine import config_from_dict
    c = dict(tomllib.load(open(Path(__file__).parents[1] / 'configs/aerial/p3_final/tri_harris5k.toml', 'rb'))['engine'])
    extra = c.pop('extra')
    cfg = config_from_dict(c)
    cfg.extra.update(extra)
    return cfg


def _rows(t):
    k = np.asarray(t, np.int64)
    return k[np.lexsort(k.T[::-1])]


@pytest.mark.parametrize('overlap', [0.0, 120.0])
def test_pieces_own_the_triples_of_the_single_map(overlap):
    from ellipse_recog.aerial.blocktuples import block_tuples
    from ellipse_recog.aerial.pieces import PieceGrid, lift, piece_tuples
    cfg = _cfg()
    rng = np.random.default_rng(5)
    x = lift(rng.uniform(0, 1600, (900, 2)))                     # continuous: no ties of equal distances
    t1, _ = block_tuples(x, cfg, block_m=500.0)
    grid = PieceGrid([0.0, 0.0], [1600.0, 1600.0], 700.0)       # 3 x 3 pieces, the last ones narrower
    pid = grid.index(x)
    parts = [piece_tuples(x, pid, p, *grid.box(p), cfg, block_m=300.0, overlap=overlap)[0] for p in range(len(grid))]
    allp = np.concatenate(parts)
    u = np.unique(_rows(allp), axis=0)
    assert np.array_equal(u, _rows(t1))
    if overlap == 0:
        assert len(allp) == len(t1)                              # each triple in exactly one piece
    else:
        assert len(allp) > len(t1)


def test_gpu_count_equals_host_count():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    import math
    from ellipse_recog.aerial.pieces import GpuCount
    from ellipse_recog.aerial.tri_gpu import DirCount
    rng = np.random.default_rng(2)
    xm = np.c_[rng.uniform(0, 300, (3000, 2)), np.zeros(3000)]
    md = rng.uniform(0, math.pi / 2, 3000)
    md[::7] = np.nan
    xq = np.c_[rng.uniform(-60, 60, (80, 2)), np.zeros(80)]
    qd = rng.uniform(0, math.pi / 2, 80)
    qd[::11] = np.nan
    host = DirCount(xm, md, 2.0, math.pi / 2)
    gpu = GpuCount(xm, md, 2.0, math.pi / 2)
    R, t = [], []
    for g in range(40):
        a = rng.uniform(0, 2 * math.pi)
        R.append(np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]))
        t.append(np.r_[rng.uniform(60, 240, 2), 0.0])
    R, t = np.array(R), np.array(t)
    xg = torch.as_tensor(xq, device='cuda')
    qg = torch.as_tensor(qd, device='cuda')
    for tol in (None, math.radians(10)):
        c = gpu.count(R, t, xg, qg, tol)
        h = [host.count(R[g], t[g], xq, qd, tol)[0] for g in range(len(R))]
        assert c.tolist() == h
        assert max(h) > 0


def test_lattice_choose_equals_the_kernel():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    from ellipse_recog.aerial.pieces import choose, choose_lattice
    rng = np.random.default_rng(4)
    dev = 'cuda'

    def keys(g, n):
        kx = rng.integers(-40, 40, n)
        ky = rng.integers(-40, 40, n)
        kz = rng.integers(-1, 1, n)
        ka = rng.integers(0, 36, n)
        k = (np.int64(g) << 62) | ((kx + (1 << 21)) << 40) | ((ky + (1 << 21)) << 18) | ((kz + (1 << 11)) << 6) | ka
        return np.unique(k)
    for trial in range(3):
        u0, u1 = keys(0, 3000), keys(1, 3000)
        v0, v1 = rng.integers(1, 12, len(u0)), rng.integers(1, 12, len(u1))
        a = [torch.as_tensor(z, device=dev) for z in (u0, v0, u1, v1)]
        for order in ('stable', 'topk'):
            for L in (8, 64, 300, 1500):
                k1, w1 = choose_lattice(a[0], a[1], a[2], a[3], L, 36, order)
                k2, w2 = choose(a[0], a[1], a[2], a[3], L, 5.0, 2 * np.pi / 36, order)
                assert torch.equal(k1, k2) and torch.equal(w1, w2)


def test_local_term_factor_option():
    """core.decision.decide_nfa, option nfa_local_ref_fits (off when absent): the local term times H / ref."""
    import math
    from ellipse_recog.core.decision import decide_nfa, log10_local, log10_nfa
    cnt, vts = np.array([30, 12, 11]), np.array([40, 20, 18])
    t = np.array([[0.0, 0, 0], [100, 0, 0], [200, 0, 0]])
    shc = np.full(32, 14)
    base = decide_nfa(cnt, vts, t, 120, 10 ** 7, 0.05, {}, 0, shc)
    same = decide_nfa(cnt, vts, t, 120, 10 ** 7, 0.05, {'nfa_local_ref_fits': None}, 0, shc)
    assert base[2]['log10_nfa'] == same[2]['log10_nfa']
    on = decide_nfa(cnt, vts, t, 120, 10 ** 7, 0.05, {'nfa_local_ref_fits': 10 ** 5}, 0, shc)
    loc = log10_local(30, 120, shc) + 2.0
    want = math.log10(10 ** log10_nfa(30, 120, 0.05, 10 ** 7) + 10 ** loc)
    assert abs(on[2]['log10_nfa'] - want) < 1e-9
