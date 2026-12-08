"""Argoverse 2 LiDAR dataset as new unique road for the 1,000 km step (docs/baseline_scale.md section 4).

Source: the open S3 bucket of Argoverse (https://argoverse.s3.amazonaws.com, prefix datasets/av2/lidar/), anonymous
HTTPS GET with a plain client name, no registration. Licence: CC BY-NC-SA 4.0 (Argoverse 2 terms of use).

  av2.py index                 list the logs; per log the city (map file name), the poses (city_SE3_egovehicle) and the
                               LiDAR calibration; writes av2/index/*.npz
  av2.py select [--km 330]     logs of new road: per city, logs in name order, 2 m keyframes, the 10 m rule against the
                               kept keyframes of the city (plan1000.unique_mask); a log is taken when at least 80% of
                               its keyframes are new; its new keyframes form the part. Writes av2/select.json and the
                               sequences av2/seq/<seq>.npz (batches of about 10 km per city)
  av2.py fetch --seq S         download the sweeps of the keyframes of one sequence (parallel streams) to av2/raw/S
  av2.py drop --seq S          delete the raw sweeps of S (after its parts are written and checked)

Sensor frame: a sweep (both 32-beam scanners, ego-vehicle frame) is shifted by the up-lidar position of the log's
calibration (translation only), so the origin is at the sensor and z is up (as the car data sets). Pose =
city_SE3_egovehicle times that shift (ground truth: map builder and evaluation only).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

URL = 'https://argoverse.s3.amazonaws.com'
PREFIX = 'datasets/av2/lidar/'
UA = {'User-Agent': 'anonymous-client'}
ROOT = Path('/home/leonard/git/ellipse-recog/data/work/demos/baseline_scale/av2')
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def get(path, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(f'{URL}/{path}', headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:                                       # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def listing(prefix, delimiter='/'):
    out, token = [], None
    while True:
        q = f'?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000'
        if delimiter:
            q += f'&delimiter={delimiter}'
        if token:
            q += f'&continuation-token={urllib.parse.quote(token)}'
        root = ET.fromstring(get(q))
        out += [e.find(f'{NS}Prefix').text for e in root.findall(f'{NS}CommonPrefixes')]
        out += [e.find(f'{NS}Key').text for e in root.findall(f'{NS}Contents')]
        t = root.find(f'{NS}NextContinuationToken')
        if t is None:
            return out
        token = t.text


def feather(b):
    import pyarrow.feather as pf
    return pf.read_table(io.BytesIO(b)).to_pydict()


def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def index_log(log):
    """(log, city, stamps, T (n, 4, 4) city <- sensor) of one log prefix 'datasets/av2/lidar/<split>/<id>/'."""
    keys = listing(log + 'map/', None)
    m = [re.search(r'____([A-Z]+)_city', k) for k in keys]
    city = next((x.group(1) for x in m if x), 'UNK')
    p = feather(get(log + 'city_SE3_egovehicle.feather'))
    c = feather(get(log + 'calibration/egovehicle_SE3_sensor.feather'))
    up = c['sensor_name'].index('up_lidar')
    shift = np.array([c['tx_m'][up], c['ty_m'][up], c['tz_m'][up]])
    n = len(p['timestamp_ns'])
    T = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        T[i, :3, :3] = quat_R(p['qw'][i], p['qx'][i], p['qy'][i], p['qz'][i])
        T[i, :3, 3] = [p['tx_m'][i], p['ty_m'][i], p['tz_m'][i]]
    T[:, :3, 3] += T[:, :3, :3] @ shift
    return log, city, np.asarray(p['timestamp_ns'], np.int64), T, shift


def cmd_index(a):
    (ROOT / 'index').mkdir(parents=True, exist_ok=True)
    logs = []
    for split in ('train', 'val', 'test'):
        f = ROOT / 'index' / f'logs_{split}.json'
        if not f.exists():
            f.write_text(json.dumps(listing(PREFIX + split + '/')))
        logs += json.loads(f.read_text())
    print(len(logs), 'logs', flush=True)
    out = ROOT / 'index' / 'poses.npz'
    done = {}
    if out.exists():
        z = np.load(out, allow_pickle=True)
        done = dict(z['items'].item())
    todo = [x for x in logs if x not in done]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.threads) as ex:
        for k, r in enumerate(ex.map(lambda x: _safe(index_log, x), todo)):
            if r is not None:
                log, city, st, T, sh = r
                done[log] = dict(city=city, stamps=st, T=T.astype(np.float32), shift=sh)
            if (k + 1) % 500 == 0 or k + 1 == len(todo):
                np.savez(out, items=np.array(done, dtype=object))
                print(f'{k + 1}/{len(todo)} logs, {time.perf_counter() - t0:.0f} s', flush=True)


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:                                           # noqa: BLE001
        print('fail', x, repr(e)[:120], flush=True)
        return None


def near_free(P, site, r=10.0):
    """True where no kept keyframe of the city (other logs) lies within r in the horizontal plane."""
    out = np.ones(len(P), bool)
    for i, (x, y) in enumerate(P):
        cx, cy = int(np.floor(x / r)), int(np.floor(y / r))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in site.get((cx + dx, cy + dy), ()):
                    if (q[0] - x) ** 2 + (q[1] - y) ** 2 <= r * r:
                        out[i] = False
                        break
                if not out[i]:
                    break
            if not out[i]:
                break
    return out


def cmd_select(a):
    items = dict(np.load(ROOT / 'index' / 'poses.npz', allow_pickle=True)['items'].item())
    kept, rows, total = {}, [], 0.0
    for log in sorted(items):
        it = items[log]
        T = it['T'].astype(np.float64)
        pos = T[:, :3, 3]
        keep, acc = [0], 0.0
        for i in range(1, len(pos)):
            acc += np.linalg.norm(pos[i] - pos[i - 1])
            if acc >= 2.0:
                keep.append(i)
                acc = 0.0
        kf = np.asarray(keep)
        if len(kf) < 10:
            continue
        step = np.r_[0.0, np.linalg.norm(np.diff(pos[kf], axis=0), axis=1)]
        site = kept.setdefault(it['city'], {})
        new = near_free(pos[kf, :2], site)
        if new.mean() < 0.8:
            continue
        for x, y in pos[kf[new], :2]:
            site.setdefault((int(np.floor(x / 10.0)), int(np.floor(y / 10.0))), []).append((x, y))
        u = float(step[new].sum() / 1e3)
        rows.append(dict(log=log, city=it['city'], frames=kf[new].tolist(), step_m=step[new].tolist(), km=u))
        total += u
        if total >= a.km:
            break
    # sequences: batches of about 10 km per city
    seqs = {}
    for r in rows:
        lst = seqs.setdefault(r['city'], [[]])
        if sum(x['km'] for x in lst[-1]) >= 10.0:
            lst.append([])
        lst[-1].append(r)
    (ROOT / 'seq').mkdir(parents=True, exist_ok=True)
    names = []
    for city, bl in seqs.items():
        for k, b in enumerate(bl):
            name = f'{city}-{k:03d}'
            logs, st, T, step, sh = [], [], [], [], []
            for r in b:
                it = items[r['log']]
                for j, f in enumerate(r['frames']):
                    logs.append(r['log'])
                    st.append(int(it['stamps'][f]))
                    T.append(it['T'][f])
                    sh.append(it['shift'])
                    step.append(r['step_m'][j] if j else 2.0)
            np.savez(ROOT / 'seq' / f'{name}.npz', log=np.array(logs), stamp=np.array(st, np.int64),
                     T=np.array(T, np.float64), step_m=np.array(step),
                     shift=np.array(sh, np.float64))
            names.append(dict(seq=name, city=city, logs=len(b), km=float(sum(x['km'] for x in b)), frames=len(st)))
    (ROOT / 'select.json').write_text(json.dumps(dict(km=total, logs=[r['log'] for r in rows], seqs=names), indent=1))
    print(f'{len(rows)} logs, {total:.1f} km, {len(names)} sequences;',
          {c: round(sum(r['km'] for r in rows if r['city'] == c), 1) for c in seqs}, flush=True)


def raw_path(seq, log, stamp):
    return ROOT / 'raw' / seq / f'{log.rstrip("/").split("/")[-1]}_{stamp}.feather'


def cmd_fetch(a):
    z = np.load(ROOT / 'seq' / f'{a.seq}.npz')
    todo = [(l, int(s)) for l, s in zip(z['log'], z['stamp']) if not raw_path(a.seq, l, s).exists()]
    (ROOT / 'raw' / a.seq).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def one(x):
        log, st = x
        p = raw_path(a.seq, log, st)
        b = get(f'{log}sensors/lidar/{st}.feather')
        tmp = p.with_suffix('.part')
        tmp.write_bytes(b)
        tmp.replace(p)
        return len(b)
    with ThreadPoolExecutor(a.threads) as ex:
        n = sum(ex.map(lambda x: _safe(one, x) or 0, todo))
    ok = np.array([raw_path(a.seq, l, s).exists() for l, s in zip(z['log'], z['stamp'])])
    if not ok.all():                       # sweeps the bucket does not hold (HTTP 404): the frames are dropped
        keep = {k: z[k][ok] for k in z.files}
        np.savez(ROOT / 'seq' / f'{a.seq}.npz', **keep)
        with open(ROOT / 'dropped.txt', 'a') as f:
            f.write(f'{a.seq} {int((~ok).sum())}\n')
    print(f'{a.seq}: {len(todo)} sweeps, {n / 1e9:.2f} GB in {time.perf_counter() - t0:.0f} s, missing {int((~ok).sum())}',
          flush=True)


def cmd_drop(a):
    import shutil
    d = ROOT / 'raw' / a.seq
    if d.exists() and d.parent == ROOT / 'raw':
        shutil.rmtree(d)


def main():
    import urllib.parse  # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['index', 'select', 'fetch', 'drop'])
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--km', type=float, default=330.0)
    ap.add_argument('--seq', default='')
    a = ap.parse_args()
    {'index': cmd_index, 'select': cmd_select, 'fetch': cmd_fetch, 'drop': cmd_drop}[a.cmd](a)


if __name__ == '__main__':
    main()
