"""Engine value sweep on the TUNE part (choices only on the tuning part). Writes one config per point under
configs/aerial/sweep/ and runs scripts/aerial/run.py for each; prints found / near / wrong place.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/sweep.py \
        --base configs/aerial/e2d_known.toml --variant seg_roof30 --strip 0 --set take=5,8 hash_radius=2,4
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')


def dump_toml(d: dict) -> str:
    def val(v):
        if isinstance(v, bool):
            return 'true' if v else 'false'
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, (list, tuple)):
            return '[' + ', '.join(val(x) for x in v) + ']'
        return repr(v)
    out = []
    for sec in ('run', 'engine'):
        out.append(f'[{sec}]')
        for k, v in d[sec].items():
            if not isinstance(v, dict):
                out.append(f'{k} = {val(v)}')
        out.append('')
    out.append('[engine.extra]')
    for k, v in d['engine'].get('extra', {}).items():
        out.append(f'{k} = {val(v)}')
    return '\n'.join(out) + '\n'


def parse_value(s):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {'true': True, 'false': False}.get(s, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--map', default='msb')
    ap.add_argument('--half', type=float, default=500)
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--backend', default='core')
    ap.add_argument('--map-select', default=None)
    ap.add_argument('--notinmap-radius', type=float, default=0.0)
    ap.add_argument('--set', nargs='*', default=[], help='key=v1,v2 (engine keys; extra.<key> for extra; run.<key>)')
    a = ap.parse_args()
    base = tomllib.load(open(a.base, 'rb'))
    keys, values = [], []
    for s in a.set:
        k, v = s.split('=')
        keys.append(k)
        values.append([parse_value(x) for x in v.split(',')])
    os.makedirs(f'{REPO}/configs/aerial/sweep', exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.base))[0]
    for combo in itertools.product(*values) if keys else [()]:
        d = json.loads(json.dumps(base))
        name = [stem, a.variant, f's{a.strip}', a.map, f'h{int(a.half)}'] + ([a.tag] if a.tag else []) + \
            (['cuda'] if a.backend == 'cuda_tri' else []) + ([f'nim{int(a.notinmap_radius)}'] if a.notinmap_radius else [])
        for k, v in zip(keys, combo):
            if k.startswith('extra.'):
                d['engine'].setdefault('extra', {})[k[6:]] = v
            elif k.startswith('run.'):
                d['run'][k[4:]] = v
            else:
                d['engine'][k] = v
            name.append(f'{k.split(".")[-1]}{v}')
        name = '_'.join(str(x) for x in name).replace('.', 'p')
        cfg = f'{REPO}/configs/aerial/sweep/{name}.toml'
        open(cfg, 'w').write(dump_toml(d))
        rid = f'aerial-tune-{name}'
        cmd = [sys.executable, f'{REPO}/scripts/aerial/run.py', '--run-id', rid, '--map', a.map, '--half', str(a.half),
               '--variant', a.variant, '--config', cfg, '--part', 'tune', '--every', '1', '--strip', str(a.strip),
               '--debug', '0', '--backend', a.backend, '--notinmap-radius', str(a.notinmap_radius)]
        if a.map_select:
            cmd += ['--map-select', a.map_select]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(rid, 'FAILED', r.stderr[-2000:], flush=True)
            continue
        s = json.load(open(f'{WORK}/demos/aerial/results/summary.json'))[rid]
        print(f"{rid}: queries {s['queries']} found {s['found']} (5 m {s['found_5']}, 25 m {s['found_25']}) near "
              f"{s['near']} wrong {s['wrong_place']} refused {s['refused']}; true group top {s['true_group_top']} "
              f"any {s['true_group_any']}; landmarks {s['landmarks_median']:.0f}; candidates {s['candidates_median']:.0f}; "
              f"engine {s['engine_ms_median']:.1f} ms; map {s['map_mb_per_km2']:.3f} MB/km2",
              flush=True)


if __name__ == '__main__':
    main()
