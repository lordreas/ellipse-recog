"""Frame table of one MARS-LVIG sequence from the UAVScenes release (images stay in the archive on the drive).

Per sequence: (1) the UAVScenes camera poses (``sampleinfos_interpolated.json``, 10 Hz, camera to its world frame)
are moved into the local east-north-up frame of the area by a rigid fit of the camera centres to the RTK track
(``rtk_positions_raw.csv``, 5 Hz, interpolated at the image time + ``--dt``; robust, cruise only); (2) the image and
LiDAR members of the archive (every 5th frame) are matched to the poses by the image header time; (3) the height above
ground is the median LiDAR range near the axis (the AMtown01 rule); (4) the cruise flag is: camera height within 5 m
of the cruise height and speed above 1 m/s. Ground truth side only (map building, evaluation, diagnosis).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/prep_uavscenes.py AMtown02 AMtown03
Output: data/datasets/mars_lvig/<seq>/frames_uavscenes.npz and prep_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile

import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import geo
from ellipse_recog.aerial import uavscenes as U

META = f'{U.DATA}/uavscenes_meta'


def rigid_fit(a, b, w=None):
    w = np.ones(len(a)) if w is None else w
    ma = (w[:, None] * a).sum(0) / w.sum()
    mb = (w[:, None] * b).sum(0) / w.sum()
    H = ((a - ma) * w[:, None]).T @ (b - mb)
    U_, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U_.T))])
    R = Vt.T @ D @ U_.T
    return R, mb - R @ ma


def robust_fit(a, b, iters=5, gate=3.0):
    keep = np.ones(len(a), bool)
    for _ in range(iters):
        R, t = rigid_fit(a[keep], b[keep])
        r = np.linalg.norm(b - (a @ R.T + t), axis=1)
        keep = r < max(gate, 3 * np.median(r))
    return R, t, r, keep


def load_rtk(seq, org):
    import pandas as pd
    d = pd.read_csv(f'{META}/interval5_CAM_LIDAR__interval5_{seq}__rtk_positions_raw.csv')
    t = d['headerstamp'].to_numpy(float)
    o = np.argsort(t)
    t, lat, lon, alt = t[o], d['lat'].to_numpy()[o], d['lon'].to_numpy()[o], d['alt'].to_numpy()[o]
    ok = np.isfinite(lat) & (np.abs(lat) > 1e-6)
    enu = geo.geodetic_to_enu(lat[ok], lon[ok], alt[ok], org)
    return t[ok], enu


def interp(t, tr, er):
    return np.stack([np.interp(t, tr, er[:, k]) for k in range(er.shape[1])], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--zip', default=U.ZIP)
    ap.add_argument('--dt', type=float, default=0.15, help='image time offset of the RTK interpolation (s)')
    ap.add_argument('--fixed-dt', action='store_true', help='use --dt instead of the best offset of the scan')
    a = ap.parse_args()
    zf = zipfile.ZipFile(a.zip)
    names = zf.namelist()
    for seq in a.seqs:
        t0 = time.time()
        org = U.origin(seq)
        info = json.load(open(f'{META}/interval5_CAM_LIDAR__interval5_{seq}__sampleinfos_interpolated.json'))
        ts = np.array([float(x['OriginalImageName'][:-4]) for x in info])
        T = np.array([x['T4x4'] for x in info], float)
        tr, er = load_rtk(seq, org)
        vel = np.stack([np.gradient(er[:, k], tr) for k in range(3)], -1)
        inside = (ts + a.dt > tr[0]) & (ts + a.dt < tr[-1])
        e_s = interp(ts + a.dt, tr, er)
        v_s = interp(ts + a.dt, tr, vel)
        sp_s = np.linalg.norm(v_s[:, :2], axis=1)
        zc = e_s[:, 2]
        cruise_s = inside & (zc > np.nanmax(zc[inside]) - 5) & (sp_s > 1.0)
        # offset of the RTK interpolation: the one with the smallest median residual of the rigid fit (scan in
        # steps of 0.05 s; the minimum moves with the speed, i.e. it is mostly a lever arm along the flight
        # direction, see docs/aerial_datasets.md); --dt is the fallback when --fixed-dt is given
        dts = {}
        for dt in np.arange(-1.0, 1.01, 0.05):
            e2 = interp(ts[cruise_s] + dt, tr, er)
            R2, t2, r2, _ = robust_fit(T[cruise_s, :3, 3], e2)
            dts[round(float(dt), 2)] = float(np.median(r2))
        dt_used = a.dt if a.fixed_dt else min(dts, key=dts.get)
        R, t, r, keep = robust_fit(T[cruise_s, :3, 3], interp(ts[cruise_s] + dt_used, tr, er))
        # image and LiDAR members of this sequence
        pre = f'interval5_CAM_LIDAR/interval5_{seq}/'
        imgs = sorted(n for n in names if n.startswith(pre + 'interval5_CAM/') and n.endswith('.jpg'))
        lid = {n.split('/')[-1].split('_lidar')[0][5:]: n for n in names
               if n.startswith(pre + 'interval5_LIDAR/') and n.endswith('.txt')}
        t_img = np.array([float(n.split('/')[-1][:-4]) for n in imgs])
        k = np.searchsorted(ts, t_img)
        k = np.clip(k, 1, len(ts) - 1)
        k = np.where(np.abs(ts[k - 1] - t_img) < np.abs(ts[k] - t_img), k - 1, k)
        matched = np.abs(ts[k] - t_img) < 1e-3
        Tm = T[k]
        enu = Tm[:, :3, 3] @ R.T + t
        Rc = np.einsum('ij,njk->nik', R, Tm[:, :3, :3])
        theta, tilt = C.camera_heading_tilt(Rc)
        agl = np.full(len(imgs), np.nan)
        lidar_members = np.array([lid.get(n.split('/')[-1][:-4], '') for n in imgs], dtype=object)
        for i, m in enumerate(lidar_members):
            if m:
                agl[i] = U.lidar_agl(U.parse_lidar_txt(zf.read(m)))
        v = interp(t_img + dt_used, tr, vel)
        sp = np.linalg.norm(v[:, :2], axis=1)
        ok = matched & (t_img + dt_used > tr[0]) & (t_img + dt_used < tr[-1])
        cruise = ok & (enu[:, 2] > np.nanmax(enu[ok, 2]) - 5) & (sp > 1.0)
        lat, lon, h = geo.enu_to_geodetic(enu[:, 0], enu[:, 1], enu[:, 2], org)
        # query list: every 5th frame (2.5 s, as AMtown01); fewer steps when that gives under 200 queries
        usable = np.flatnonzero(ok & cruise & np.isfinite(agl))
        every = 5
        while every > 1 and len(usable[::every]) < 200:
            every -= 1
        queries = usable[::every]
        rtk_img = interp(t_img + dt_used, tr, er)
        os.makedirs(f'{U.DATA}/{seq}', exist_ok=True)
        np.savez(U.frames_path(seq), seq=seq, t=t_img, member=np.array(imgs), lidar_member=lidar_members.astype(str),
                 enu=enu, R_enu_cam=Rc, heading=theta, tilt=tilt, agl=agl, lat=lat, lon=lon, h=h, vel=v, speed=sp,
                 ok=ok, cruise=cruise, rtk_enu=rtk_img, origin=np.array(org), zip=a.zip, fit_R=R, fit_t=t, dt=dt_used, query_every=every)
        # summary
        c = cruise & np.isfinite(agl)
        step = np.linalg.norm(np.diff(er[:, :2], axis=0), axis=1)
        path_km = float(step[(tr[1:] > t_img[ok][0]) & (tr[1:] < t_img[ok][-1])].sum() / 1000)
        lat_c, lon_c = lat[c], lon[c]
        S = dict(seq=seq, origin=list(org), images=len(imgs), matched=int(matched.sum()), with_pose=int(ok.sum()),
                 cruise=int(cruise.sum()), with_agl=int(np.isfinite(agl).sum()),
                 fit_residual_median_m=float(np.median(r[keep])), fit_residual_p95_m=float(np.percentile(r[keep], 95)),
                 fit_rotation_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), fit_inliers=int(keep.sum()),
                 fit_poses=int(cruise_s.sum()), time_offset_s=float(dt_used), residual_by_time_offset=dts,
                 duration_s=float(t_img[ok][-1] - t_img[ok][0]), cruise_s=float(c.sum() * 0.5),
                 path_km=path_km, speed_cruise_median=float(np.median(sp[c])) if c.any() else None,
                 agl_cruise_median=float(np.nanmedian(agl[c])) if c.any() else None,
                 agl_cruise_p5_p95=[float(np.nanpercentile(agl[c], 5)), float(np.nanpercentile(agl[c], 95))] if c.any() else None,
                 tilt_cruise_median=float(np.median(tilt[c])) if c.any() else None,
                 tilt_cruise_p95=float(np.percentile(tilt[c], 95)) if c.any() else None,
                 bbox_cruise_latlon=[float(lat_c.min()), float(lon_c.min()), float(lat_c.max()), float(lon_c.max())] if c.any() else None,
                 bbox_cruise_en=[float(enu[c, 0].min()), float(enu[c, 1].min()), float(enu[c, 0].max()), float(enu[c, 1].max())] if c.any() else None,
                 queries_every5=int(len(usable[::5])), query_every=every, queries=int(len(queries)),
                 date_utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime(float(t_img[0]))),
                 seconds=round(time.time() - t0, 1))
        json.dump(S, open(f'{U.DATA}/{seq}/prep_summary.json', 'w'), indent=1)
        with open(f'{U.DATA}/{seq}/queries.csv', 'w') as fq:
            fq.write('frame,time,image_member,east,north,agl\n')
            for i in queries:
                fq.write(f'{i},{t_img[i]:.6f},{imgs[i]},{enu[i, 0]:.3f},{enu[i, 1]:.3f},{agl[i]:.2f}\n')
        print(json.dumps({k: v for k, v in S.items() if k != 'residual_by_time_offset'}))
        print('  residual by time offset:', {k: round(v, 3) for k, v in dts.items()})


if __name__ == '__main__':
    main()
