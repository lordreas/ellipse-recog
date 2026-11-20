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
