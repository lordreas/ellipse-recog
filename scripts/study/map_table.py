"""Table of the map variants (scale plan section 5, map agent): one row per (run, method).

Columns: map objects and triples (from the engine cache the method used), map memory on the GPU (the engine
cache loaded alone in a fresh process, ``torch.cuda.memory_allocated``; run under the shared GPU lock) and per
km of the map drive,
candidates per query (median and share at the cap, from the debug text), and per set: found (answered and
within 2 m and 5 deg before ICP) in % of all queries of the set with the count, near (answered, not found,
within 15 m), wrong place (answered, more than 15 m off), answers in not-in-map sets, and found after the
common ICP. Ground truth only here (evaluator).

  env -u PYTHONPATH uv run python scripts/study/map_table.py --runs scale-m-stop-span-val scale-m-stop-rand-val \
      --tag gs_val_stop
Output: data/work/demos/scale/map/<tag>_table.csv and <tag>_table.md (also printed).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.core.engine import config_from_dict  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402
from ellipse_recog.methods.ours_engine import engine_cache_path  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'map'
CAP = 400_000
NOT_IN_MAP = ('E', 'FE', 'FN')


def npz_shape(path: Path, name: str) -> tuple:
    with zipfile.ZipFile(path) as z, z.open(f'{name}.npy') as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = read(f)
    return shape


MEASURE = """
import json, sys, torch
sys.path.insert(0, {src!r})
from ellipse_recog.core.engine import Engine, config_from_dict
torch.zeros(1, device='cuda')
torch.cuda.synchronize()
a = torch.cuda.memory_allocated()
e = Engine.load({cache!r}, config_from_dict(json.loads({cfg!r})))
torch.cuda.synchronize()
print(json.dumps(dict(mb=(torch.cuda.memory_allocated() - a) / 2 ** 20)))
"""


def gpu_map_mb(cache: Path, ecfg_dict: dict) -> float:
    """GPU memory of the engine's map structures: one engine cache loaded alone in a fresh process (the runs
    load several methods in one process, so their per-process numbers hold several maps). Cached in a json
    next to the tables."""
    import subprocess
    store = OUT / 'gpu_map_mb.json'
    known = json.loads(store.read_text()) if store.exists() else {}
    if str(cache) in known:
        return known[str(cache)]
    code = MEASURE.format(src=str(REPO / 'src'), cache=str(cache), cfg=json.dumps(ecfg_dict))
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
    mb = json.loads(out.strip().splitlines()[-1])['mb']
    known = json.loads(store.read_text()) if store.exists() else {}
    known[str(cache)] = mb
    store.write_text(json.dumps(known, indent=1))
    return mb


def drive_km(split: str) -> float:
    m = splits_mod.load_map(split)
    d = np.linalg.norm(np.diff(m[['x', 'y']].to_numpy(), axis=0), axis=1)
    return float(d[d < 50].sum() / 1000)


def candidates(run_dir: Path, method: str, uids) -> np.ndarray:
    out = np.full(len(uids), np.nan)
    for i, u in enumerate(uids):
        p = run_dir / 'debug' / method / f'{u}.npz'
        try:
            m = re.search(r'\bcandidates=(\d+)', str(np.load(p)['text']))
        except (OSError, KeyError):
            continue
        if m:
            out[i] = int(m.group(1))
    return out


def rows_for(run: str, alias: dict, gpu: bool = True) -> list[dict]:
    rd = work_root() / 'runs' / run
    man = json.loads((rd / 'manifest.json').read_text())
    d = load_results(rd)
    split = man['run']['map_split']
    km = drive_km(split)
    out = []
    for meth, g in d.groupby('method', sort=False):
        p = man['methods'][meth] if 'methods' in man and meth in man['methods'] else man['run']['methods'][meth]
        mp = man['maps'][meth]
        ecfg = config_from_dict(p.get('engine'))
        cache = engine_cache_path(Path(mp['map_dir']), ecfg, p.get('map_select'))
        n_obj = npz_shape(cache, 'x')[0] if cache.exists() else np.nan
        n_tri = npz_shape(cache, 'tuples')[0] if cache.exists() else np.nan
        te, re_ = g['te'].astype(float), g['re'].astype(float)
        ans = g['est'].notna()
        found = ans & (te <= 2) & (re_ <= 5)
        near = ans & ~found & (te <= 15)
        wrong = ans & (te > 15)
        found_icp = ans & (g['te_icp'].astype(float) <= 2) & (g['re_icp'].astype(float) <= 5) \
            if 'te_icp' in g else pd.Series(False, index=g.index)
        cand = candidates(rd, meth, g['uid'].to_numpy())
        mb = gpu_map_mb(cache, p.get('engine') or {}) if (cache.exists() and gpu) else np.nan
        inmap = ~g['set'].isin(NOT_IN_MAP)
        r = dict(run=run, method=alias.get(meth, meth), map_dir=Path(mp['map_dir']).name,
                 select=json.dumps(p.get('map_select')) if p.get('map_select') else '',
                 objects=n_obj, triples=n_tri, map_mb=mb, mb_per_km=mb / km, drive_km=km,
                 cand_med=np.nanmedian(cand), cand_cap_pct=100 * np.nanmean(cand >= CAP),
                 queries=len(g), inmap=int(inmap.sum()), found=int((found & inmap).sum()),
                 found_pct=100 * (found & inmap).sum() / max(inmap.sum(), 1),
                 found_icp=int((found_icp & inmap).sum()), near=int((near & inmap).sum()),
                 wrong_place=int((wrong & inmap).sum()), notinmap_answered=int((ans & ~inmap).sum()),
                 errors=int((g['status'] == 'error').sum()))
        for s, h in g.groupby('set'):
            f = found[h.index]
            r[f'{s}'] = f'{100 * f.mean():.1f} ({int(f.sum())}/{len(h)})' if s not in NOT_IN_MAP \
                else f'{int(ans[h.index].sum())} answered of {len(h)}'
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--alias', nargs='*', default=[], help='method=name pairs')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--no-gpu', action='store_true', help='skip the map memory (needs the GPU, shared lock)')
    a = ap.parse_args()
    alias = dict(s.split('=', 1) for s in a.alias)
    t = pd.DataFrame([r for run in a.runs for r in rows_for(run, alias, not a.no_gpu)])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f'{a.tag}_table.csv', index=False)
    sets = [c for c in t.columns if re.fullmatch(r'[A-Z]+\d?', c)]
    cols = ['method', 'objects', 'triples', 'map_mb', 'mb_per_km', 'cand_med', 'cand_cap_pct', 'found_pct', 'found',
            'found_icp', 'near', 'wrong_place', 'notinmap_answered', 'errors'] + sets
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.float_format', '{:.1f}'.format):
        print(t[cols].to_string(index=False))
    md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in t.iterrows():
        md.append('| ' + ' | '.join(f'{r[c]:,.0f}' if isinstance(r[c], (int, float, np.integer, np.floating))
                                    and c not in ('mb_per_km', 'found_pct', 'cand_cap_pct')
                                    else (f'{r[c]:.1f}' if isinstance(r[c], (float, np.floating)) else str(r[c]))
                                    for c in cols) + ' |')
    (OUT / f'{a.tag}_table.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
