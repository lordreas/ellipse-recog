"""Attribute key of the lookup (gpu/attr_key.py, option of 2026-11-24): with the bound of the AB angle (and with the
direction differences) the key keeps exactly the candidates that the direction test after the lookup keeps, in the
same order with the same twin masks; with a fixed tolerance and with a generic attribute the candidates are those of
the plain lookup that pass the key's code test (brute force on the host)."""
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no GPU', allow_module_level=True)


def _cfg():
    from ellipse_recog.core.engine import config_from_dict
    c = dict(tomllib.load(open(Path(__file__).parents[1] / 'configs/aerial/ft/c64_h25_f10n10.toml', 'rb'))['engine'])
    extra = c.pop('extra')
    cfg = config_from_dict(c)
    cfg.extra.update(extra)
    return cfg


def _scene(seed=3, n=4000, box=900.0):
    """Map points (continuous), directions modulo 90 deg (60% near a grid angle, the rest uniform), a query from a
    disc of the map turned and moved, with noise and outliers."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, box, (n, 2))
    P = math.pi / 2
    d = np.where(rng.random(n) < 0.6, 0.3 + rng.normal(0, 0.05, n), rng.uniform(0, P, n)) % P
    d[rng.random(n) < 0.01] = np.nan
    c = np.array([box / 2, box / 2])
    sel = np.flatnonzero(((x - c) ** 2).sum(1) < 120.0 ** 2)
    th = 0.7
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    q = (x[sel] - c) @ R + rng.normal(0, 0.5, (len(sel), 2))      # query frame: map = R q + c
    qd = (d[sel] - th + rng.normal(0, math.radians(3), len(sel))) % P
    out = rng.uniform(-120, 120, (40, 2))
    q = np.r_[q, out]
    qd = np.r_[qd, rng.uniform(0, P, 40)]
    return x, d, q, qd


def _backend(cfg, x, d):
    from ellipse_recog.aerial.blocktuples import block_tuples
    from ellipse_recog.aerial.pieces import lift
    from ellipse_recog.gpu.backend_tri import TripleBackend
    from ellipse_recog.gpu.lookup_inplace import parse_spec
    xm = lift(x)
    tu, hs = block_tuples(xm, cfg, block_m=500.0)
    be = TripleBackend(xm, tu, hs, cfg, lookup=parse_spec('inplace:fmt=none'))
    be.set_directions(d, 10.0, 90.0)
    return be


def _query(be, q, qd):
    from ellipse_recog.aerial.pieces import lift
    xq = be.upload(lift(q))
    pool, ntup = be.pool(xq)
    h, good = be.descriptors(xq, pool, ntup)
    be.qdir = torch.as_tensor(qd.astype(np.float32), device='cuda').contiguous()
    return xq, pool, h, good


def _filter(be, cand, pool, xq):
    from ellipse_recog.gpu import kernels_scale as KS
    return KS.dir_filter(cand.clone(), pool, xq, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)


@pytest.mark.parametrize('mode', ['bound', 'diff'])
def test_lossless_key_keeps_the_candidates_of_the_test(mode):
    cfg = _cfg()
    x, d, q, qd = _scene()
    be = _backend(cfg, x, d)
    xq, pool, h, good = _query(be, q, qd)
    c0, n0 = be.grid.candidates(h, good, None, nper=6)
    k0 = _filter(be, c0, pool, xq)
    be.set_dir_key(mode)
    c1, n1 = be.lookup(h, good, pool, xq, None)
    k1 = _filter(be, c1, pool, xq)
    assert n1 < n0 and len(k0) > 100
    assert torch.equal(k0, k1)                                     # same keys, same order, same twin masks
    # in pieces of probes (run_compact's direction path) the same
    step = 6 * 16
    parts = []
    for a0 in range(0, len(good), step):
        c, _ = be.lookup(h[a0:a0 + step], good[a0:a0 + step], pool, xq, None, a0=a0)
        if len(c):
            parts.append(_filter(be, c + (a0 << 32), pool, xq))
    assert torch.equal(torch.cat(parts), k0)


def _host_pass(key, be, cand, pool, xq, qattr, mattr):
    """Brute force of the key's code test for the candidates ``cand`` (host, numpy)."""
    from ellipse_recog.gpu.kernels_tri import PERM3
    c = cand.cpu().numpy()
    slot, row = (c >> 32) & 0xffff, c & 0xffffffff
    t, o = slot // 6, slot % 6
    pl = pool.cpu().numpy()
    qi = pl[t][np.arange(len(t))[:, None], PERM3[o]]                # (n, 3) query members in ordering order
    mt = be.mtup.cpu().numpy()[row]                                 # (n, 3) map members, canonical order
    X, XM = xq.cpu().numpy(), be.xm.cpu().numpy()
    vq = key.numbers(torch.as_tensor(X[qi]), torch.as_tensor(qattr[qi])).numpy()
    vm = key.numbers(torch.as_tensor(XM[mt]), torch.as_tensor(mattr[mt])).numpy()
    tol = key.tolerances(torch.as_tensor(X[qi])).numpy()
    codes = key.codes(torch.as_tensor(vm)).numpy().T                # (n, K)
    ok = np.ones(len(c), bool)
    for k, s in enumerate(key._spec_of_number()):
        cm = codes[:, k].astype(float)
        has = (codes[:, k] != 255) & np.isfinite(vq[:, k])
        if s.period:
            mid = (cm + 0.5) * s.step
            dd = np.abs((vq[:, k] - mid + s.period / 2) % s.period - s.period / 2)
            pas = dd <= tol[:, k] + s.step / 2 + 1e-9
        else:
            a0 = np.where(cm == 0, -np.inf, s.lo + cm * s.step)
            a1 = np.where(cm == 254, np.inf, s.lo + (cm + 1) * s.step)
            pas = (vq[:, k] + tol[:, k] >= a0 - 1e-9) & (vq[:, k] - tol[:, k] <= a1 + 1e-9)
        ok &= ~has | pas
    return ok


def test_fixed_key_and_generic_attribute_equal_brute_force():
    from ellipse_recog.gpu.attr_key import AttrKey, AttrSpec
    cfg = _cfg()
    x, d, q, qd = _scene(seed=7)
    be = _backend(cfg, x, d)
    xq, pool, h, good = _query(be, q, qd)
    c0, n0 = be.grid.candidates(h, good, None, nper=6)
    low = c0 & ((1 << 48) - 1)
    rng = np.random.default_rng(1)
    size_m = rng.uniform(0, 10, len(x))
    size_q = np.r_[np.full(len(q) - 40, 5.0), rng.uniform(0, 10, 40)]
    cases = [('fixed', None), ('generic', AttrKey([AttrSpec('ab', math.pi / 2, math.radians(12)),
                                                    AttrSpec('raw', None, 1.5, lo=0.0, hi=10.0, members=(0, 2), col=1)],
                                                   float(cfg.hash_radius)))]
    for name, key in cases:
        if name == 'fixed':
            be.set_dir_key('fixed', 12.0)
            mattr, qattr = d[:, None], qd[:, None]
        else:
            mattr, qattr = np.c_[d, size_m], np.c_[qd, size_q]
            be.set_attr_key(key, mattr)
            be.qattr = torch.as_tensor(qattr.astype(np.float32), device='cuda')
        c1, n1 = be.lookup(h, good, pool, xq, None)
        ok = _host_pass(be.akey.key, be, c0, pool, xq, qattr.astype(np.float32).astype(np.float64),
                        mattr.astype(np.float32).astype(np.float64))
        assert 0 < ok.sum() < len(ok)
        exp = low[torch.as_tensor(ok, device='cuda')]
        assert torch.equal(c1 & ((1 << 48) - 1), exp)              # the plain candidates that pass, same order
        assert n1 == len(exp)
