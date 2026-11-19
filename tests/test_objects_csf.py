"""Ground step of the object extractor with the cloth simulation filter (``ground = "csf"``, an ablation option)."""
import numpy as np
import pytest

from ellipse_recog.api import Frame
from ellipse_recog.landmarks.objects import CSF_DEFAULTS, Objects, height_above_ground

PARAMS = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)   # ours_gpu_tri_comb


def test_default_cache_key_unchanged():
    a = Objects(**PARAMS)
    assert 'ground' not in a.params and 'csf' not in a.params
    assert a.config_hash() == 'ec9a8b6d43'                    # the stored object cache of the combined variants
    assert Objects(**PARAMS, ground='grid').config_hash() == a.config_hash()
    b = Objects(**PARAMS, ground='csf')
    assert b.params['csf'] == CSF_DEFAULTS and b.config_hash() != a.config_hash()
    # one key per setting, whatever the number type in the configuration
    assert Objects(**PARAMS, ground='csf', csf=dict(resolution=1, rigidness=3.0)).config_hash() == b.config_hash()
    with pytest.raises(ValueError):
        Objects(ground='csf', csf=dict(cloth=1.0))
    with pytest.raises(ValueError):
        Objects(csf=dict(resolution=1.0))
    with pytest.raises(ValueError):
        Objects(ground='plane')


def slope_scene(seed=0, grade=0.10):
    """Ground on a constant grade along x (from 4 m range out), with poles; a scan-like density (denser near)."""
    rng = np.random.default_rng(seed)
    r = 4 + 60 * rng.random(60000) ** 2
    a = rng.uniform(-np.pi, np.pi, len(r))
    g = np.c_[r * np.cos(a), r * np.sin(a)]
    ground = np.c_[g, grade * g[:, 0] - 1.8 + rng.normal(0, 0.02, len(g))]
    poles = []
    centres = []
    for _ in range(40):
        rr, aa = rng.uniform(6, 50), rng.uniform(-np.pi, np.pi)
        c = np.array([rr * np.cos(aa), rr * np.sin(aa)])
        t = rng.uniform(0, 2 * np.pi, 150)
        poles.append(np.c_[c + 0.12 * np.c_[np.cos(t), np.sin(t)], grade * c[0] - 1.8 + rng.uniform(0, 3, 150)])
        centres.append(c)
    return ground, np.concatenate(poles), np.array(centres)


def frame(p):
    p = p.astype(np.float32)
    return Frame('synthetic', p, np.zeros(len(p), np.float32), np.zeros(len(p), np.uint8),
                 np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))


def test_cloth_follows_a_slope_where_the_cell_minimum_does_not():
    pytest.importorskip('CSF')
    from ellipse_recog.landmarks.objects import height_above_cloth
    ground, poles, centres = slope_scene()
    p = np.r_[ground, poles]
    h_grid = height_above_ground(p)[:len(ground)]
    h_csf = height_above_cloth(p, **CSF_DEFAULTS)[:len(ground)]
    # 10% grade: a point of the centre cell lies up to 4 m above the lower edge of the 3 x 3 window (0.4 m), so
    # much of the ground passes the 0.3 m height filter; the cloth follows the grade
    assert np.mean(h_grid > 0.3) > 0.3
    assert np.mean(np.abs(h_csf) < 0.15) > 0.97
    # with the cell minimum, ground patches become objects or join the poles; with the cloth the poles stay apart
    a = Objects(**PARAMS).extract(frame(p))
    b = Objects(**PARAMS, ground='csf').extract(frame(p))
    da, db = (np.linalg.norm(lm.xyz[:, None, :2] - centres[None], axis=2).min(1) for lm in (a, b))
    assert (da < 0.5).sum() < 32 and (da >= 0.5).sum() > 5
    assert (db < 0.5).sum() >= 38 and (db >= 0.5).sum() <= 3
    # on a grade of 5% both ground steps give the same 40 poles
    ground, poles, centres = slope_scene(0, grade=0.05)
    f = frame(np.r_[ground, poles])
    for lm in (Objects(**PARAMS).extract(f), Objects(**PARAMS, ground='csf').extract(f)):
        d = np.linalg.norm(lm.xyz[:, None, :2] - centres[None], axis=2).min(1)
        assert len(lm) == 40 and np.all(d < 0.5)


def test_cloth_height_matches_the_library_split():
    """Interpolation of the exported cloth = the library's own ground / non-ground split (c2cdist)."""
    CSF = pytest.importorskip('CSF')
    from ellipse_recog.landmarks.objects import _quiet_stdout, cloth_height, cloth_surface
    ground, poles, _ = slope_scene(1, grade=0.05)
    p = np.r_[ground, poles][::3]
    z, x0, y0, step = cloth_surface(p, resolution=1.0, slope_smooth=True, down=0)
    h = p[:, 2] - cloth_height(z, x0, y0, step, p[:, :2])
    c = CSF.CSF()
    c.params.bSloopSmooth = True
    c.params.cloth_resolution = 1.0
    c.params.class_threshold = 0.5
    c.setPointCloud(np.ascontiguousarray(p, dtype=np.float64))
    gi, oi = CSF.VecInt(), CSF.VecInt()
    with _quiet_stdout():
        c.do_filtering(gi, oi, False)
    lib = np.zeros(len(p), bool)
    lib[np.asarray(gi, int)] = True
    mine = np.abs(h) < 0.5
    assert np.mean(lib == mine) > 0.999                     # equal up to float rounding at the threshold
