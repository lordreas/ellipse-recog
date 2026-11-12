"""Quick look at the engine on the tune part (V1 only): how many candidates are correct (all four map landmarks are
the true nearest map landmarks of the query landmarks, within 0.1 m), their pose errors, whether any group and the
best group are at the true pose (0.25 m, 5 deg). For choosing front-end and engine values on the tune part.
The sets and query frames are those of ``run_engine.py`` (``build_map``, ``build_query``, centring, levelling).

Usage: env -u PYTHONPATH uv run python scripts/vio/probe.py --set hash_radius=0.05 --sets max_range=4.0 thin=0.2
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from run_engine import level  # noqa: E402
from sets import Seq, build_map, build_query  # noqa: E402
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory  # noqa: E402


def overrides(d: dict, kvs: list[str]) -> None:
    for kv in kvs:
        k, v = kv.split('=', 1)
        if k.startswith('extra.'):
            d.setdefault('extra', {})[k[6:]] = json.loads(v)
        else:
            d[k] = json.loads(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/euroc/radius.toml')
    ap.add_argument('--source', default='okvis')
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--sets', nargs='*', default=[])
    ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--map', default='V1_01_easy')
    ap.add_argument('--queries', nargs='*', default=['V1_02_medium', 'V1_03_difficult'])
    ap.add_argument('--emulate-tilt', type=float, default=None,
                    help='MEASUREMENT ONLY of a requested engine option (not a method): with known gravity, drop '
                         'candidates whose 4-point rotation tilts the vertical by more than this many degrees')
    args = ap.parse_args()
    if args.emulate_tilt is not None:
        import math
        from ellipse_recog.core import fits
        orig, cmin = fits.tuple_fit, math.cos(math.radians(args.emulate_tilt))

        def tilted_fit(P, Q, similar):
            R, t, s_, rms = orig(P, Q, similar)
            return R, t, s_, rms.masked_fill(R[:, 2, 2] < cmin, float('inf'))
        fits.tuple_fit = tilted_fit
    limit_gpu_memory(1.8)
    d = tomllib.loads(Path(args.cfg).read_text())
    eng_d, sd = d['engine'], d.get('sets', {})
    eng_d.setdefault('extra', {})
    overrides(eng_d, args.set)
    overrides(sd, args.sets)
    eng_d['accept_count'], eng_d['accept_slope'] = 0.0, 0.0
    eng_d['extra']['keep_votes'] = True
    cfg = config_from_dict(eng_d)
    S = {s: Seq(s, args.source) for s in [args.map] + args.queries}
    m = build_map(S[args.map], sd)
    floor = float(sd.get('cov_floor', 0.0))
    iso = sd.get('cov_mode', 'export') == 'isotropic'
    sig = float(sd.get('cov_sigma', 0.02))
    m.cov = np.broadcast_to(sig ** 2 * np.eye(3), m.cov.shape).copy() if iso else m.cov + floor ** 2 * np.eye(3)
    eng = Engine(m, cfg)
    tree = cKDTree(m.x)
    te_all, re_all, rows, tilt_stats = [], [], [], {}
    for b in args.queries:
        for t_end in S[b].window_ends(float(sd.get('T', 3.0)), 2.0, sd.get('version', 'final'))[::args.every]:
            q = build_query(S[b], t_end, sd, S[args.map])
            if q is None or len(q.set) < 8:
                continue
            Tt = q.true_T
            dd, jj = tree.query(E.apply(Tt, q.set.x))
            fa = float((dd < 0.1).mean())
            x = q.set.x
            cov = np.broadcast_to(sig ** 2 * np.eye(3), q.set.cov.shape).copy() if iso else q.set.cov + floor ** 2 * np.eye(3)
            if cfg.vote_dof == 'gravity':
                L = level(q.T_WS[:3, :3])
                x, cov = x @ L.T, L @ cov @ L.T
                TL = np.eye(4)
                TL[:3, :3] = L.T
                Tt = Tt @ TL
            if sd.get('center', True):
                c = x.mean(0)
                x = x - c
                Tc = np.eye(4)
                Tc[:3, 3] = c
                Tt = Tt @ Tc
            from ellipse_recog.core.types import LandmarkSet
            res = eng.localize(LandmarkSet(x=x, cov=cov))
            v = res.votes
            ncorr, ncand = 0, 0
            if v and len(v.get('t', [])):
                qt, mt = np.asarray(v['q_tuple']), np.asarray(v['m_tuple'])
                corr = ((jj[qt] == mt) & (dd[qt] < 0.1)).all(1)
                ncorr, ncand = int(corr.sum()), len(corr)
                te = np.linalg.norm(np.asarray(v['t']) - Tt[:3, 3], axis=1)
                cc = (np.einsum('kij,ij->k', np.asarray(v['R']), Tt[:3, :3]) - 1) / 2
                re = np.degrees(np.arccos(np.clip(cc, -1, 1)))
                te_all += list(te[corr])
                re_all += list(re[corr])
                if cfg.vote_dof == 'gravity':      # measurement only: tilt of each candidate's rotation
                    Rv = np.asarray(v['R'])
                    tilt = np.degrees(np.arccos(np.clip(Rv[:, 2, 2], -1, 1)))
                    for lim in (5, 10, 20):
                        tilt_stats.setdefault(lim, []).append(((tilt <= lim).mean(), (tilt[corr] <= lim).sum(), corr.sum()))
            ok = False
            if res.R is not None:
                ok = np.linalg.norm(res.t - Tt[:3, 3]) <= 0.25 and E.rot_angle_deg(Tt[:3, :3].T @ res.R) <= 5
            g = res.groups
            any_ok = False
            if g and len(g.get('count', [])):
                for k in range(len(g['count'])):
                    Rg, tg = np.asarray(g['R'][k]), np.asarray(g['t'][k])
                    if np.linalg.norm(tg - Tt[:3, 3]) <= 0.25 and E.rot_angle_deg(Tt[:3, :3].T @ Rg) <= 5:
                        any_ok = True
            rows.append((len(q.set), fa, ncand, ncorr, res.count, ok, sum(res.timing.values()), any_ok))
    r = np.array(rows, dtype=float)
    print(f'map {len(m)} landmarks, {len(m.views or [])} views, {len(eng.map_tuples)} tuples | queries {len(r)}, '
          f'n median {np.median(r[:, 0]):.0f}, found-again(0.1) {r[:, 1].mean():.3f}, candidates median '
          f'{np.median(r[:, 2]):.0f}, correct median {np.median(r[:, 3]):.0f} (mean {r[:, 3].mean():.1f}), '
          f'>=1 correct {np.mean(r[:, 3] > 0):.2f}, best group at truth {r[:, 5].mean():.3f}, any group at truth '
          f'{r[:, 7].mean():.3f}, time median {np.median(r[:, 6]) * 1e3:.0f} ms')
    for lim, st in tilt_stats.items():
        st = np.array(st, dtype=float)
        print(f'  tilt <= {lim} deg keeps {st[:, 0].mean():.3f} of all candidates and {st[:, 1].sum() / max(st[:, 2].sum(), 1):.3f} '
              f'of the correct ones')
    if te_all:
        print('  correct candidates: te p50/p90', np.percentile(te_all, [50, 90]).round(3), 're p50/p90',
              np.percentile(re_all, [50, 90]).round(2))


if __name__ == '__main__':
    main()
