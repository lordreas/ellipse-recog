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


def test_speed_options_keep_the_groups():
    """run_piece options of the agent "speed" (2026-11-26): the query side made once (QuerySide, built with another
    piece), no decision terms (terms=False, PieceEngine chance=False) and the local cell mask give the same groups as
    the default; the local cell mask equals the full one."""
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    import math
    from ellipse_recog.aerial.pieces import PieceEngine, PieceGrid, QuerySide, lift, piece_tuples, run_piece
    from ellipse_recog.core.engine import config_from_dict
    c = dict(tomllib.load(open(Path(__file__).parents[1] / 'configs/aerial/standard/single.toml', 'rb'))['engine'])
    extra = c.pop('extra')
    cfg = config_from_dict(c)
    cfg.extra.update(extra)
    rng = np.random.default_rng(7)
    xm = lift(rng.uniform(0, 900, (2600, 2)))
    md = rng.uniform(0, math.pi / 2, len(xm))
    grid = PieceGrid([0.0, 0.0], [900.0, 900.0], 450.0)
    pid = grid.index(xm)
    engines = []
    for p in (0, 3):                                   # two pieces; the query lies in piece 0
        c0, c1 = grid.box(p)
        tu, hs = piece_tuples(xm, pid, p, c0, c1, cfg, block_m=300.0, overlap=50.0)
        gid = np.flatnonzero((xm[:, 0] >= c0[0] - 200) & (xm[:, 0] < c1[0] + 200) &
                             (xm[:, 1] >= c0[1] - 200) & (xm[:, 1] < c1[1] + 200))
        tu = np.searchsorted(gid, tu).astype(np.int32)
        engines.append([PieceEngine(xm[gid, :2], tu, hs, cfg, dict(rule='cap_random', drop=0.2), chance=ch,
                                    mdir=md[gid], count_x=xm[gid, :2], count_dir=md[gid]) for ch in (True, False)])
    a, ctr = math.radians(25.0), np.array([220.0, 230.0])
    near = np.flatnonzero(np.hypot(*(xm[:, :2] - ctr).T) < 110)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q = (xm[near, :2] - ctr) @ R                       # map = R q + ctr
    qd = np.mod(md[near] - a, math.pi / 2)
    q = q + rng.normal(0, 0.2, q.shape)
    shared = QuerySide(engines[1][1].backend, lift(q), qd, (q, qd))      # made with the other piece
    best = []
    for (e_ref, e_new) in engines:
        ref = run_piece(e_ref, lift(q), 128, qdir=qd, count_q=(q, qd))
        new = run_piece(e_new, lift(q), 128, qdir=qd, count_q=(q, qd), terms=False, query=shared, local_mask=True)
        assert ref['chosen'] == new['chosen'] > 0
        for k in ('g_count', 'g_votes', 'g_pairs', 'g_t', 'g_head', 'g_bvotes', 'g_key', 'g_count_geo'):
            assert np.array_equal(ref[k], new[k], equal_nan=k in ('g_t', 'g_head')), k
        assert (ref['top'] >= 0).any() and (new['top'] == -1).all() and (new['rt_idx'] == -1).all()
        best.append(int(ref['g_count'].max()))
    assert best[0] >= 20 > best[1]                     # the query's place is in piece 0 only
    pe = engines[0][1]                                 # the local cell mask equals the full one
    for n, D in ((1, 30.0), (7, 153.0), (64, 260.0)):
        cen = rng.uniform(-300, 900, (n, 2))           # also centres outside the piece
        cen[0] = rng.uniform(100, 500, 2)
        assert torch.equal(pe.cell_mask(cen, D), pe.cell_mask(cen, D, local=True))
        assert pe.cell_mask(cen, D).any()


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
