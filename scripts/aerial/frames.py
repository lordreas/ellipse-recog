"""Frame table of the AMtown bag: per camera image its time, file offset, RTK position (ENU), attitude and the
LiDAR height above ground. Ground truth for map building, evaluation and diagnosis only.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/frames.py
Output: $WORK_ROOT/demos/aerial/frames.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from ellipse_recog.aerial import bag as B
from ellipse_recog.aerial import geo
from ellipse_recog.aerial.camera import quat_to_R

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
LIDAR_DT = np.dtype([('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('refl', 'u1'), ('tag', 'u1'),
                     ('line', 'u1')])


def lidar_points(b: bytes) -> np.ndarray:
    r = B._Buf(b)
    r.header()
    r.take('Q')
    r.take('I')
    r.take('B')
    r.take('3B')
    cnt = r.u32()
    return np.frombuffer(b, LIDAR_DT, count=cnt, offset=r.i)


def header_stamps(path, offs, lens) -> np.ndarray:
    out = np.empty(len(offs))
    with open(path, 'rb') as f:
        for i, (o, n) in enumerate(zip(offs, lens)):
            f.seek(int(o))
            b = f.read(16)
            seq, sec, nsec = np.frombuffer(b[:12], '<u4')
            out[i] = sec + nsec * 1e-9
    return out


def slerp_quats(t_src, q_src, t):
    """Quaternion per time ``t`` by normalised linear interpolation (100 Hz source: exact enough)."""
    q = q_src.copy()
    for i in range(1, len(q)):                       # one hemisphere
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    out = np.stack([np.interp(t, t_src, q[:, k]) for k in range(4)], -1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=f'{OUT}/bag_index.npz')
    ap.add_argument('--lidar-every', type=int, default=5)
    a = ap.parse_args()
    idx = B.BagIndex.load(a.index)
    path = idx.path
    # RTK (5 Hz)
    _, o, n = idx.messages('/dji_osdk_ros/rtk_position')
    rtk = [B.navsatfix(B.read(path, oo, nn)) for oo, nn in zip(o, n)]
    t_rtk = np.array([r['header']['stamp'] for r in rtk])
    lla = np.array([[r['lat'], r['lon'], r['alt']] for r in rtk])
    enu_rtk = geo.geodetic_to_enu(lla[:, 0], lla[:, 1], lla[:, 2])
    # attitude (100 Hz)
    _, o, n = idx.messages('/dji_osdk_ros/attitude')
    att = [B.quaternion_stamped(B.read(path, oo, nn)) for oo, nn in zip(o, n)]
    t_att = np.array([x['header']['stamp'] for x in att])
    q_att = np.array([x['q'] for x in att])
    # images
    _, oi, ni = idx.messages('/left_camera/image/compressed')
    t_img = header_stamps(path, oi, ni)
    ok = (t_img >= t_rtk[0]) & (t_img <= t_rtk[-1]) & (t_img >= t_att[0]) & (t_img <= t_att[-1])
    enu = np.stack([np.interp(t_img, t_rtk, enu_rtk[:, k]) for k in range(3)], -1)
    lat = np.interp(t_img, t_rtk, lla[:, 0])
    lon = np.interp(t_img, t_rtk, lla[:, 1])
    hgt = np.interp(t_img, t_rtk, lla[:, 2])
    q = slerp_quats(t_att, q_att, t_img)
    Rb = quat_to_R(q)
    yaw = np.arctan2(Rb[:, 1, 0], Rb[:, 0, 0])
    tilt_body = np.degrees(np.arccos(np.clip(Rb[:, 2, 2], -1, 1)))
    vel = np.stack([np.gradient(enu_rtk[:, k], t_rtk) for k in range(3)], -1)
    v_img = np.stack([np.interp(t_img, t_rtk, vel[:, k]) for k in range(3)], -1)
    # LiDAR height above ground: median range along the LiDAR x axis (points down) near the centre
    tl, ol, nl = idx.messages('/livox/lidar')
    _, ol, nl = idx.messages('/livox/lidar')
    agl = np.full(len(t_img), np.nan)
    lid_t = []
    lid_h = []
    with open(path, 'rb') as f:
        for i in range(0, len(ol), a.lidar_every):
            f.seek(int(ol[i]))
            b = f.read(int(nl[i]))
            st = np.frombuffer(b[4:12], '<u4')
            p = lidar_points(b)
            sel = (p['x'] > 5) & (np.abs(p['y']) < 15) & (np.abs(p['z']) < 15)
            if sel.sum() > 100:
                lid_t.append(st[0] + st[1] * 1e-9)
                lid_h.append(float(np.median(p['x'][sel])))
    lid_t, lid_h = np.array(lid_t), np.array(lid_h)
    if len(lid_t):
        agl = np.interp(t_img, lid_t, lid_h, left=np.nan, right=np.nan)
    np.savez(f'{OUT}/frames.npz', t=t_img, offset=oi, length=ni, ok=ok, enu=enu, lat=lat, lon=lon, h=hgt,
             q=q, yaw=yaw, tilt_body=tilt_body, vel=v_img, agl=agl, lidar_t=lid_t, lidar_agl=lid_h,
             t_rtk=t_rtk, enu_rtk=enu_rtk, bag=path)
    cruise = ok & (enu[:, 2] > np.nanmax(enu[:, 2]) - 5)
    sp = np.linalg.norm(v_img[:, :2], axis=1)
    print(f'{len(t_img)} images, {ok.sum()} with pose, {cruise.sum()} at cruise height; '
          f'AGL median {np.nanmedian(agl[cruise]):.1f} m (5-95%: {np.nanpercentile(agl[cruise], 5):.1f}-'
          f'{np.nanpercentile(agl[cruise], 95):.1f}); body tilt median {np.median(tilt_body[cruise]):.2f} deg, '
          f'95% {np.percentile(tilt_body[cruise], 95):.2f}, max {tilt_body[cruise].max():.2f}; speed median '
          f'{np.median(sp[cruise]):.2f} m/s; E {enu[cruise, 0].min():.0f}..{enu[cruise, 0].max():.0f}, '
          f'N {enu[cruise, 1].min():.0f}..{enu[cruise, 1].max():.0f}')


if __name__ == '__main__':
    main()
