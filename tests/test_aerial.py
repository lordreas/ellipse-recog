"""Aerial demo front-end helpers: geodesy, camera levelling, growing-bag reader, pose-search bound."""
import struct

import numpy as np

from ellipse_recog.aerial import bag as B
from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import geo
from ellipse_recog.aerial.maps import pose_search_bound


def test_enu_round_trip():
    lat, lon, h = np.array([39.9, 40.3]), np.array([44.7, 45.2]), np.array([1100.0, 900.0])
    e = geo.geodetic_to_enu(lat, lon, h)
    la, lo, hh = geo.enu_to_geodetic(e[:, 0], e[:, 1], e[:, 2])
    assert np.allclose(la, lat, atol=1e-9) and np.allclose(lo, lon, atol=1e-9) and np.allclose(hh, h, atol=1e-4)


def test_mercator_round_trip():
    x, y = geo.latlon_to_pixel(39.92, 44.825, 18)
    la, lo = geo.pixel_to_latlon(x, y, 18)
    assert abs(la - 39.92) < 1e-9 and abs(lo - 44.825) < 1e-9
    assert 0.45 < geo.ground_resolution(39.92, 18) < 0.47


def test_level_camera_is_identity_and_query_pixels_invert():
    R = C.quat_to_R(np.array([0, 0, np.sin(0.3), np.cos(0.3)])) @ C.mount(0.7)   # level body, any heading
    assert np.allclose(C.level_homography(R), np.eye(3), atol=1e-9)
    theta, tilt = C.camera_heading_tilt(R)
    assert abs(tilt) < 1e-6
    uv = np.array([[10.0, 20.0], [300.0, 5.0]])
    nad = np.array([100.0, 120.0])
    assert np.allclose(C.query_to_pixels(C.pixels_to_query(uv, nad, 0.25), nad, 0.25), uv)


def test_tilted_camera_levelled_ray_points_down():
    a = np.radians(4.0)
    Rt = C.quat_to_R(np.array([np.sin(a / 2), 0, 0, np.cos(a / 2)])) @ C.mount(0.0)   # roll of 4 deg
    _, tilt = C.camera_heading_tilt(Rt)
    assert abs(tilt - 4.0) < 1e-6
    Rv = C.level_rotation(Rt)
    # the optical axis of the virtual camera, in ENU, points straight down
    R_enu_virt = Rt @ Rv.T
    assert np.allclose(R_enu_virt[:, 2], [0, 0, -1], atol=1e-9)


def _record(fields: dict, data: bytes) -> bytes:
    h = b''.join(struct.pack('<I', len(k) + 1 + len(v)) + k.encode() + b'=' + v for k, v in fields.items())
    return struct.pack('<I', len(h)) + h + struct.pack('<I', len(data)) + data


def test_bag_reader_on_partial_file(tmp_path):
    conn_hdr = b''.join(struct.pack('<I', len(x)) + x for x in (b'topic=/t', b'type=std_msgs/Int16', b'md5sum=x',
                                                                 b'message_definition=int16 data'))
    msgs = [_record({'op': b'\x02', 'conn': struct.pack('<I', 0), 'time': struct.pack('<II', 10 + k, 5)},
                    struct.pack('<h', k)) for k in range(3)]
    chunk_data = _record({'op': b'\x07', 'conn': struct.pack('<I', 0), 'topic': b'/t'}, conn_hdr) + b''.join(msgs)
    chunk = _record({'op': b'\x05', 'compression': b'none', 'size': struct.pack('<I', len(chunk_data))}, chunk_data)
    header = _record({'op': b'\x03', 'index_pos': struct.pack('<Q', 10 ** 9), 'conn_count': struct.pack('<I', 1),
                      'chunk_count': struct.pack('<I', 2)}, b' ' * 16)
    full = b'#ROSBAG V2.0\n' + header + chunk + chunk
    p = tmp_path / 'x.bag'
    p.write_bytes(full[:-5])                         # second chunk incomplete (file still growing)
    idx = B.scan(str(p))
    assert len(idx.stamp) == 3 and idx.conns[0].topic == '/t'
    s, o, n = idx.messages('/t')
    assert [struct.unpack('<h', B.read(str(p), oo, nn))[0] for oo, nn in zip(o, n)] == [0, 1, 2]
    p.write_bytes(full)                              # the rest arrives: extend the index
    idx = B.scan(str(p), idx)
    assert len(idx.stamp) == 6


def test_pose_search_bound_clean_query_wins():
    rng = np.random.default_rng(0)
    m = rng.uniform(0, 400, (400, 2))
    c = np.array([200.0, 200.0])
    near = m[np.abs(m - c).max(1) < 50]
    th = 0.8
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = (near - c) @ R
    b = pose_search_bound(q, m, R, c, 1.0, 2.0, (0, 0, 400, 400))
    assert b['win'] and b['true'] == len(q)


def test_triple_2d_descriptor_invariance():
    from ellipse_recog.core.triples import canonical_2d
    rng = np.random.default_rng(1)
    P = rng.uniform(-20, 20, (50, 3, 2))
    th, s, t = 0.7, 1.6, np.array([5.0, -3.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Q = s * P @ R.T + t
    h1, o1, v1 = canonical_2d(P, normalised=True)
    h2, o2, v2 = canonical_2d(Q, normalised=True)
    assert np.allclose(h1, h2, atol=1e-9) and (o1 == o2).all()
    m1, _, _ = canonical_2d(P, normalised=False)
    m2, _, _ = canonical_2d(Q, normalised=False)
    assert np.allclose(m2, s * m1, atol=1e-9)
    # a mirrored triangle changes the sign of the across coordinate (handedness is known from above)
    h3, _, _ = canonical_2d(P * np.array([1, -1]), normalised=True)
    assert np.allclose(h3[:, 1], -h1[:, 1], atol=1e-9)


def test_triple_2d_engine_finds_similarity():
    import pytest
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('GPU engine')
    from ellipse_recog.core.engine import Engine
    from ellipse_recog.core.types import EngineConfig, LandmarkSet
    rng = np.random.default_rng(3)
    m = rng.uniform(0, 600, (1500, 2))
    c = np.array([300.0, 300.0])
    near = m[np.abs(m - c).max(1) < 50]
    th, s = 1.1, 1.3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = ((near - c) @ R) / s                               # map = s R q + c
    for scale, sigma in (('normalised', 0.0), ('none', 0.0)):
        qq = q * s if scale == 'none' else q
        cfg = EngineConfig(dim=2, take=6, neighborhood_radius=60.0, min_span=5.0, max_span=120.0, hash_radius=0.5,
                           fit_radius=0.5, vote_cell=3.0, scale=scale, vote_scale=scale == 'normalised',
                           count_radius=0.5, final_radius=0.3, pool_radii=(2.0, 0.5, 0.5), decision='nfa',
                           extra=dict(tuple='triple_2d', min_landmarks=5))
        res = Engine(LandmarkSet(m), cfg).localize(LandmarkSet(qq, scale_sigma=sigma))
        assert res.accepted and np.hypot(*(res.t - c)) < 0.05
        assert abs(np.arctan2(res.R[1, 0], res.R[0, 0]) - th) < 1e-3
        assert abs(res.s - (s if scale == 'normalised' else 1.0)) < 1e-3


def test_block_tuples_equal_map_tuples_without_ties():
    """Map tuples built block by block (aerial/blocktuples.py) are the tuples of core.tuples.map_tuples."""
    import tomllib
    from pathlib import Path

    from ellipse_recog.aerial.blocktuples import block_tuples
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.core.tuples import map_tuples
    c = tomllib.load(open(Path(__file__).parents[1] / 'configs/aerial/p3_final/tri_harris5k.toml', 'rb'))['engine']
    c = dict(c)
    extra = c.pop('extra')
    cfg = config_from_dict(c)
    cfg.extra.update(extra)
    rng = np.random.default_rng(3)
    x = np.c_[rng.uniform(0, 1500, (700, 2)), np.zeros(700)]    # continuous: no ties of equal distances
    t1, h1 = map_tuples(x, None, cfg)
    t2, h2 = block_tuples(x, cfg, block_m=400.0)
    k1 = np.asarray(t1, np.int64)
    k2 = np.asarray(t2, np.int64)
    o1, o2 = np.lexsort(k1.T[::-1]), np.lexsort(k2.T[::-1])
    assert len(k1) == len(k2) > 1000
    assert np.array_equal(k1[o1], k2[o2])
    assert np.abs(np.asarray(h1, np.float32)[o1] - h2[o2]).max() < 1e-3


def test_direction_test_of_the_triple_candidates():
    """Option of 2026-11-23 (aerial/tri_gpu, s2_dir): with consistent directions the right pose keeps its
    candidates and its count; with random query directions the candidate test removes most candidates; the host
    count (DirCount) equals the backend count with the test off."""
    import math
    import pytest
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('GPU engine')
    from ellipse_recog.aerial.tri_gpu import TriGpuEngine
    from ellipse_recog.core.types import EngineConfig, LandmarkSet
    rng = np.random.default_rng(5)
    m = rng.uniform(0, 600, (3000, 2))
    md = rng.uniform(0, np.pi / 2, len(m))
    c = np.array([300.0, 300.0])
    sel = np.abs(m - c).max(1) < 50
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = (m[sel] - c) @ R                                   # map = R q + c
    qd = np.mod(md[sel] - th, np.pi / 2)                   # the same edges seen from the query
    base = dict(dim=3, take=6, neighborhood_radius=60.0, min_span=5.0, max_span=120.0, hash_radius=0.5,
                fit_radius=0.5, vote_cell=3.0, vote_dof='gravity', count_radius=0.5, final_radius=0.3,
                pool_radii=(2.0, 0.5, 0.5), decision='nfa')
    ex = dict(tuple='triple_gravity', min_landmarks=5, regroup=1.0, nfa_local=True)
    off = TriGpuEngine(m, EngineConfig(**base, extra=dict(ex, recount=True)))
    on = TriGpuEngine(m, EngineConfig(**base, extra=dict(ex, dir_period_deg=90.0, dir_filter_deg=5.0,
                                                          dir_count_deg=5.0)), map_dir=md)
    x = np.c_[q, np.zeros(len(q))]
    r0 = off.localize(LandmarkSet(x))
    assert r0.stats['count_check'] == 0                    # host count == backend count
    good = LandmarkSet(x, meta=dict(dir=qd))
    r1 = on.localize(good)
    assert r1.accepted and np.hypot(*(r1.t[:2] - c)) < 0.05
    assert abs(math.atan2(r1.R[1, 0], r1.R[0, 0]) - th) < 1e-3
    assert r1.count == r0.count                            # every pair of the right pose agrees in direction
    bad = LandmarkSet(x, meta=dict(dir=rng.uniform(0, np.pi / 2, len(x))))
    r2 = on.localize(bad)
    assert r2.stats['candidates_dir'] < 0.2 * r1.stats['candidates_dir']
    # the lookup in pieces of query triples gives the same kept candidates and the same answer as one piece
    on.backend.dir_chunk = 10 ** 6
    r3 = on.localize(good)
    on.backend.dir_chunk = 3
    r4 = on.localize(good)
    assert r3.stats['candidates_dir'] == r4.stats['candidates_dir'] == r1.stats['candidates_dir']
    assert r3.count == r4.count and np.allclose(r3.t, r4.t)
