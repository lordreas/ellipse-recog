"""Image check of pose hypotheses (aerial/imgcheck.py): the correlation finds a known shift; the satellite sampler
agrees with the north-up raster of aerial/satellite.py (skipped without the tiles)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from ellipse_recog.aerial import imgcheck as IC


def _texture(h, w, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = rng.normal(0, 1, (h, w)).astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), 2.0) * 40 + 128


def test_correlate_finds_shift():
    m, h, w, g = 8, 60, 70, 0.5
    big = _texture(h + 2 * m, w + 2 * m)
    dy, dx = 3, -2                                     # the drone image is the crop shifted by (dx, dy) pixels
    drone = big[m + dy:m + dy + h, m + dx:m + dx + w]
    Fd, md = IC.fields(drone, np.ones((h, w), bool), 1.0)
    T = IC.Template(Fd, md, m)
    Fs, ms = IC.fields(big, np.ones(big.shape, bool), 1.0, erode=0)
    r = IC.correlate(T, Fs, ms, g, r_peak=3.0, r_ring=3.5)
    for k in ('ngc', 'goc', 'gou'):
        peak, z, sx, sy = r[k]
        assert (sx, sy) == (dx * g, dy * g)
        assert peak > 0.9 and z > 5


TILES = IC.S.STUDENT_ROOT / 'google_sat' / '19'


@pytest.mark.skipif(not TILES.exists(), reason='satellite tiles not on this machine')
def test_sampler_matches_raster():
    gsd = 0.25
    e0, n1 = 100.0, 300.0
    h, w = 160, 200
    img, valid = IC.S.raster(IC.S.TileCache('google_sat', 19, IC.S.STUDENT_ROOT), e0, n1 - h * gsd, e0 + w * gsd, n1, gsd)
    import cv2
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    nad = np.array([w / 2, h / 2])
    t = np.array([e0 + (nad[0] + 0.5) * gsd, n1 - (nad[1] + 0.5) * gsd])
    sat, sv = IC.SatSampler(shift=(0.0, 0.0)).sample(0.0, t, nad, (h, w), gsd)
    m = valid & sv
    assert m.mean() > 0.95
    assert float(np.abs(sat[m] - ref[m]).mean()) < 3.0
    if os.environ.get('IC_DEBUG'):
        print(float(np.abs(sat[m] - ref[m]).mean()))


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not TILES.exists() or not _cuda() or not os.path.exists(f'{IC.IMG}/000616.png'),
                    reason='needs the satellite tiles, the drone image cache and a CUDA GPU')
def test_gpu_scorer_matches_cpu():
    """The GPU batch scorer gives the same scores as the CPU path (true pose and two wrong poses of one image)."""
    gray, valid, nad = IC.load_drone(616)
    heads = np.array([0.5, 0.5, 2.0])
    ts = np.array([[-57.5, -50.1], [400.0, 300.0], [-1200.0, 800.0]])
    g = IC.GpuScorer(cache_slots=200, threads=1)
    g.set_query(gray, valid, nad)
    peak, z, _, _ = g.score(heads, ts)
    S = IC.SatSampler()
    dg, dv = IC.downsample(gray, valid, 2)
    Fd, md = IC.fields(dg, dv, 1.0)
    T = IC.Template(Fd, md, 32)
    for b in range(len(heads)):
        sat, sv = S.sample(heads[b], ts[b], nad, gray.shape, IC.G0, margin_px=64)
        sg, svv = IC.downsample(sat, sv, 2)
        Fs, ms = IC.fields(sg, svv, 1.0, erode=0)
        r = IC.correlate(T, Fs, ms, 0.5, 3.0, 6.0)
        for i, f in enumerate(IC.FIELD_NAMES):
            assert abs(r[f][1] - z[b, i]) < 0.1
            assert abs(r[f][0] - peak[b, i]) < 2e-3
