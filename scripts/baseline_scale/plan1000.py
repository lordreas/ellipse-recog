"""Joint map to 1,000 km without repeated routes (docs/baseline_scale.md section 4).

  plan1000.py unique        unique-route km per data set and sequence: runs/unique_routes.json (+ table on stdout)
  plan1000.py plan          data/work/demos/baseline_scale/plan_1000.json (steps own, 10, 30, 100, 316[, 1000])

Unique route. The sequences of one site (a place with one ground-truth frame) are taken in a fixed order (name
order); their 2 m keyframes (map builder rule) are walked in time order; a keyframe is new road when no kept new
keyframe of the same site lies within 10 m in the horizontal plane (any heading); it is then kept. Unique km = the
path length of the new keyframes (the step from the previous keyframe). Sites: KITTI one site per sequence (each
sequence has its own frame; overlaps between KITTI drives cannot be seen from the poses), MulRan one per place (DCC,
KAIST, Riverside), NCLT one, Boreas one (one ENU frame), Wild-Places one per forest (K, V), Oxford Spires one per
development site, DigiForests one per plot, Argoverse 2 one per city (city frame).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullscale as F  # noqa: E402

MS, Pa, Dm = F.MS, F.Pa, F.Dm
OUT = F.OUT
R_NEW = 10.0
DATASETS = ('kitti', 'mulran', 'nclt', 'boreas', 'wildplaces', 'spires', 'digiforests')


def site(d, s):
    if d == 'kitti':
        return f'kitti_{s}'
    if d == 'mulran':
        return 'mulran_' + ''.join(c for c in s if not c.isdigit())
    if d == 'wildplaces':
        return f'wildplaces_{s[0]}'
    if d == 'spires':
        return 'spires_' + next(x for x in Pa.SPIRES_SITES if x in s)
    if d == 'digiforests':
        return 'digiforests_' + s.split('_')[0]
    return d


def unique_mask(P, kept, path, tag):
    """New-road flags of the keyframe positions P (K, 2) against the kept new keyframes `kept` (dict cell -> list of
    (x, y, tag, path m)); updates `kept`. A kept keyframe of the same sequence within the last 30 m of path does not
    count (it is the road just driven); a loop of the same sequence does. Grid of 10 m cells, 3 x 3 neighbourhood."""
    new = np.zeros(len(P), bool)
    for i, (x, y) in enumerate(P):
        cx, cy = int(math.floor(x / R_NEW)), int(math.floor(y / R_NEW))
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in kept.get((cx + dx, cy + dy), ()):
                    if q[2] == tag and path[i] - q[3] < 3 * R_NEW:
                        continue
                    if (q[0] - x) ** 2 + (q[1] - y) ** 2 <= R_NEW ** 2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit:
            new[i] = True
            kept.setdefault((cx, cy), []).append((x, y, tag, path[i]))
    return new


def seq_list():
    out = []
    for d in DATASETS:
        for s in sorted(Pa.sequences(d)):
            out.append((d, s))
    return out


def cmd_unique(a):
    kept = {}
    rows = []
    for d, s in seq_list():
        D = Pa.source(d)
        P = D.poses(s)
        kf = F.kf2(d, s)
        xy = P[kf, :2, 3]
        step = np.r_[0.0, np.linalg.norm(np.diff(P[kf, :3, 3], axis=0), axis=1)]
        st = site(d, s)
        new = unique_mask(xy, kept.setdefault(st, {}), np.cumsum(step), f'{d}/{s}')
        rows.append(dict(data=d, seq=s, site=st, keyframes=int(len(kf)), km=float(step.sum() / 1e3),
                         unique_km=float(step[new].sum() / 1e3), unique_kf=int(new.sum())))
        np.save(_umask(d, s), new)
        print(f"{d:12s} {s:40s} {rows[-1]['km']:7.2f} km, unique {rows[-1]['unique_km']:7.2f} km", flush=True)
    (OUT / 'runs').mkdir(parents=True, exist_ok=True)
    (OUT / 'runs' / 'unique_routes.json').write_text(json.dumps(rows, indent=1))
    tot = {}
    for r in rows:
        t = tot.setdefault(r['data'], [0, 0.0, 0.0])
        t[0] += 1
        t[1] += r['km']
        t[2] += r['unique_km']
    for d, (n, km, u) in tot.items():
        print(f'{d}: {n} sequences, {km:.1f} km, unique {u:.1f} km')
    print('all:', round(sum(t[1] for t in tot.values()), 1), 'km, unique', round(sum(t[2] for t in tot.values()), 1))


def _umask(d, s):
    p = OUT / 'unique' / f'{d}_{s}.npy'
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


PLANQ = {'kitti00': ('kitti',), 'dcc02': ('mulran_DCC',), 'nclt0204': ('nclt',)}   # own place: no part of these
STEPS_KM = (10.0, 30.0, 100.0, 316.0, 1000.0)
ORDER = ('mulran', 'nclt', 'kitti', 'boreas', 'wildplaces', 'spires', 'digiforests', 'av2')
MIN_KM = 0.05


def frames_file(d, s, kind):
    """npz with the keyframes of the kind ('unique' | 'repeated') of a sequence and their steps (m)."""
    f = OUT / 'unique' / f'{d}_{s}_{kind}.npz'
    if not f.exists():
        D = Pa.source(d)
        P = D.poses(s)
        kf = F.kf2(d, s)
        step = np.r_[0.0, np.linalg.norm(np.diff(P[kf, :3, 3], axis=0), axis=1)]
        new = np.load(_umask(d, s))
        sel = new if kind == 'unique' else ~new
        np.savez(f, frames=kf[sel], step_m=step[sel])
    return f


def excluded(q, d, s):
    return any(site(d, s).startswith(x) or d == x for x in PLANQ[q])


def place(parts, rng, start_y):
    """Shelf packing of the parts (mapsize.cmd_plan): own yaw per part, 5 km gaps, rows of 200 km."""
    cx, cy, row_h = 0.0, start_y, 0.0
    for p in parts:
        D = Pa.source(p['data'])
        kf = MS.part_frames(p)
        xy = D.poses(p['seq'])[kf, :2, 3] * ([1, -1] if p['mirror'] else [1, 1])
        yaw = float(rng.uniform(0, 2 * math.pi))
        c, sn = math.cos(yaw), math.sin(yaw)
        xr = xy @ np.array([[c, -sn], [sn, c]]).T
        lo, hi = xr.min(0), xr.max(0)
        w, h = hi - lo
        if cx > 0 and cx + w > MS.ROW_WIDTH:
            cx, cy, row_h = 0.0, cy + row_h + MS.GAP, 0.0
        p['yaw'] = yaw
        p['offset'] = [float(round(cx - lo[0])), float(round(cy - lo[1])), 0.0]
        cx, row_h = cx + w + MS.GAP, max(row_h, h)


def cmd_plan(a):
    rows = json.loads((OUT / 'runs' / 'unique_routes.json').read_text())
    old = json.loads((OUT / 'plan_full.json').read_text())
    plan = {}
    for q in PLANQ:
        lists = {}
        for r in rows:
            d, s = r['data'], r['seq']
            if excluded(q, d, s):
                continue
            if r['unique_km'] >= MIN_KM:
                lists.setdefault(d, []).append(dict(data=d, seq=s, mirror=False, kind='unique', kind_frames='unique',
                                                    frames_file=str(frames_file(d, s, 'unique')), km=r['unique_km']))
        uni = []
        ls = [lists[d] for d in ORDER if d in lists]
        while any(ls):
            for l in ls:
                if l:
                    uni.append(l.pop(0))
        mir = [dict(p, mirror=True, kind='mirrored') for p in uni]
        rep = []
        for r in rows:
            d, s = r['data'], r['seq']
            rkm = r['km'] - r['unique_km']
            if excluded(q, d, s) or rkm < MIN_KM:
                continue
            rep.append(dict(data=d, seq=s, mirror=False, kind='repeated', kind_frames='repeated',
                            frames_file=str(frames_file(d, s, 'repeated')), km=rkm))
        rep.sort(key=lambda p: -p['km'])
        parts, total = [], 0.0
        for p in uni + mir:
            p['start_km'] = total
            parts.append(p)
            total += p['km']
        for p in rep:                                # fill to 316 km (flagged); the 1,000 km step is added later
            if total >= STEPS_KM[3]:
                break
            p['start_km'] = total
            parts.append(p)
            total += p['km']
        own_box = old[f'{q}/all']['own_box']
        start_y = max(max(pp['offset'][1] for pp in old[f'{q}/all']['parts']) + 300_000.0, own_box[1][1] + MS.GAP)
        place(parts, np.random.default_rng(20261208), own_box[1][1] + MS.GAP)
        for p in parts:
            p['keyframes'] = int(len(MS.part_frames(p)))
        steps = {}
        for lim in STEPS_KM[:4]:
            use = []
            for p in parts:
                if p['start_km'] >= lim:
                    break
                use.append(dict(p, take_km=min(p['km'], lim - p['start_km'])))
            k = {}
            for p in use:
                k[p['kind']] = k.get(p['kind'], 0.0) + p['take_km']
            steps[f'{lim:g}'] = use
            print(q, f'{lim:g} km:', {x: round(v, 1) for x, v in k.items()}, f'{len(use)} parts', flush=True)
        plan[f'{q}/all'] = dict(own_box=own_box, parts=parts, steps=steps,
                                km_by_kind={st: {x: round(sum(p['take_km'] for p in u if p['kind'] == x), 3)
                                                 for x in ('unique', 'mirrored', 'new', 'repeated')}
                                            for st, u in steps.items()})
        print(q, f'{len(parts)} parts, {total:.1f} km', flush=True)
    (OUT / 'plan_1000.json').write_text(json.dumps(plan, indent=1))


def av2_frames_file(seq):
    f = OUT / 'unique' / f'av2_{seq}_new.npz'
    z = np.load(Pa.source('av2').ROOT / 'seq' / f'{seq}.npz')
    np.savez(f, frames=np.arange(len(z['stamp'])), step_m=z['step_m'])
    return f


def cmd_extend(a):
    """Step 1,000 km: the parts of step 316 (the cut part of step 316 becomes a part of its own, so the earlier steps
    keep their parts), then the mirror images not yet in, the Argoverse 2 sequences that are done (av2_all.log), their
    mirror images, and repeated drives only if the plan is still short (flagged). New parts are placed in a new band."""
    plan = json.loads((OUT / 'plan_1000.json').read_text())
    done = [ln.split()[2] for ln in (OUT / 'logs' / 'av2_all.log').read_text().splitlines() if ln.endswith(' done')]
    rows = {(r['data'], r['seq']): r for r in json.loads((OUT / 'runs' / 'unique_routes.json').read_text())}
    rng = np.random.default_rng(20261209)
    for key, pl in plan.items():
        q = key.split('/')[0]
        parts = pl['parts']
        k316 = len(pl['steps']['316'])
        last = pl['steps']['316'][-1]
        old = parts[:k316]
        if last['take_km'] < last['km'] - 1e-9:          # the cut part of step 316 as its own part
            fr = MS.part_frames(last)
            z = np.load(last['frames_file'])
            sel = np.isin(z['frames'], fr)
            f = Path(last['frames_file']).with_name(Path(last['frames_file']).stem + f'_cut{len(fr)}.npz')
            np.savez(f, frames=z['frames'][sel], step_m=z['step_m'][sel])
            old[-1] = dict(last, frames_file=str(f), km=float(last['take_km']))
            old[-1].pop('take_km')
        have = {(p['frames_file'], p['mirror']) for p in old}
        have_seq = {(p['data'], p['seq']) for p in old if p['mirror']}
        # mirror images of the unique parts (chunks included) that step 316 does not hold yet; a part whose mirror image
        # was cut at 316 km keeps only that cut (the rest of it is not added)
        mir = [dict(p, mirror=True, kind='mirrored') for p in old if p['kind'] == 'unique'
               and (p['frames_file'], True) not in have
               and not any(q['mirror'] and q['frames_file'].startswith(p['frames_file'][:-4] + '_cut') for q in old)]
        new = []
        for s_ in done:
            f = av2_frames_file(s_)
            km = float(np.load(f)['step_m'].sum() / 1e3)
            new.append(dict(data='av2', seq=s_, mirror=False, kind='new', kind_frames='', frames_file=str(f), km=km))
        newm = [dict(p, mirror=True, kind='mirrored_new') for p in new]
        total = sum(p['km'] for p in old)
        add = []
        for p in mir + new + newm:
            p['start_km'] = total
            add.append(p)
            total += p['km']
        if total < 1000.0:
            for (d, sq), r in sorted(rows.items(), key=lambda x: -(x[1]['km'] - x[1]['unique_km'])):
                if total >= 1000.0:
                    break
                if excluded(q, d, sq) or (d, sq, False) in {(p['data'], p['seq'], p['mirror']) for p in old if p['kind'] == 'repeated'}:
                    continue
                rkm = r['km'] - r['unique_km']
                if rkm < MIN_KM:
                    continue
                p = dict(data=d, seq=sq, mirror=False, kind='repeated', kind_frames='repeated',
                         frames_file=str(frames_file(d, sq, 'repeated')), km=rkm, start_km=total)
                add.append(p)
                total += rkm
        y0 = max(pp['offset'][1] for pp in old) + 300_000.0
        place(add, rng, y0)
        for p in add:
            p['keyframes'] = int(len(MS.part_frames(p)))
        parts = old + add
        use = []
        for p in parts:
            if p['start_km'] >= 1000.0:
                break
            use.append(dict(p, take_km=min(p['km'], 1000.0 - p['start_km'])))
        pl['parts'] = parts
        pl['steps']['1000'] = use
        pl['km_by_kind']['1000'] = {x: round(sum(p['take_km'] for p in use if p['kind'] == x), 3)
                                    for x in ('unique', 'mirrored', 'new', 'mirrored_new', 'repeated')}
        print(key, len(use), 'parts at 1000 km:', pl['km_by_kind']['1000'], 'total available', round(total, 1),
              flush=True)
    (OUT / 'plan_1000.json').write_text(json.dumps(plan, indent=1))


MAX_KF = 9000       # parts above this are split into chunks (the engine cache of ours must fit the 10 GB rule)


def cmd_split(a):
    """Parts with more than MAX_KF keyframes become chunks of at most MAX_KF consecutive keyframes (same kind, same
    placement); the steps and their kinds are recomputed. The km of every step stay the same."""
    plan = json.loads((OUT / 'plan_1000.json').read_text())
    for key, pl in plan.items():
        out = []
        for p in pl['parts']:
            if p['keyframes'] <= MAX_KF or not p.get('frames_file'):
                out.append(p)
                continue
            z = np.load(p['frames_file'])
            k = int(math.ceil(len(z['frames']) / MAX_KF))
            cuts = np.array_split(np.arange(len(z['frames'])), k)
            stem = Path(p['frames_file']).stem
            for i, c in enumerate(cuts):
                f = OUT / 'unique' / f'{stem}_c{i + 1}of{k}.npz'
                if not f.exists():
                    np.savez(f, frames=z['frames'][c], step_m=z['step_m'][c])
                q = dict(p, frames_file=str(f), parent_frames_file=p['frames_file'],
                         km=float(z['step_m'][c].sum() / 1e3), keyframes=int(len(c)))
                out.append(q)
        total = 0.0
        for p in out:
            p['start_km'] = total
            total += p['km']
        steps = {}
        for st in pl['steps']:
            lim = float(st)
            use = []
            for p in out:
                if p['start_km'] >= lim - 1e-9:
                    break
                use.append(dict(p, take_km=min(p['km'], lim - p['start_km'])))
            steps[st] = use
        pl['parts'], pl['steps'] = out, steps
        pl['km_by_kind'] = {st: {x: round(sum(p['take_km'] for p in u if p['kind'] == x), 3)
                                 for x in ('unique', 'mirrored', 'new', 'mirrored_new', 'repeated')}
                            for st, u in steps.items()}
        print(key, len(out), 'parts;', {st: len(u) for st, u in steps.items()}, pl['km_by_kind'].get('316'), flush=True)
    (OUT / 'plan_1000.json').write_text(json.dumps(plan, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['unique', 'plan', 'extend', 'split'])
    a = ap.parse_args()
    {'unique': cmd_unique, 'plan': cmd_plan, 'extend': cmd_extend, 'split': cmd_split}[a.cmd](a)


if __name__ == '__main__':
    main()
