"""Where does the GPU working memory of one engine query go? Peak per stage, without changing the engine.

Wraps the stage functions the engine calls (lookup, candidate fits, vote bins, regroup, pooled fit, count) and
records torch's peak allocation during each, above the memory allocated before the query (the map). Queries:
the 15 FA queries of the given freeway run with the largest working memory and 60 random ones. Also counted:
the map tuples the lookup examines (``torch_ops.expand``) against the candidates it returns. Used for
docs/scale_plan.md (2026-11-17).
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env -u PYTHONPATH uv run python scripts/boreas/stage_memory.py \
      ours_engine_tri freeway-tri /tmp/stage_tri.json [max_candidates]
"""
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence  # noqa: E402
from ellipse_recog.core import fits, votes  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.eval.runner import load_results, map_workdir  # noqa: E402
from ellipse_recog.gpu import torch_ops, vote_ops  # noqa: E402

name, run_id, out = sys.argv[1], sys.argv[2], sys.argv[3]
p = dict(tomllib.loads((REPO / 'configs/boreas/freeway.toml').read_text())['methods'][name])
m = make_method(p.pop('method'), p)
m.name = name
m.load_map(map_workdir(m, 'freeway', work_root()))
eng = m.engine
if len(sys.argv) > 4:
    eng.opt['max_candidates'] = int(sys.argv[4])

d = load_results(work_root() / 'runs' / run_id)
d = d[(d['method'] == name) & (d['set'] == 'FA')].copy()
d['work'] = d['t_gpu_peak_mb'].astype(float) - d['t_gpu_resident_mb'].astype(float)
top = d.sort_values('work', ascending=False).head(15)
rest = d.drop(top.index).sample(60, random_state=0)
sel = pd.concat([top.assign(pick='top'), rest.assign(pick='random')])

rec = {}
MB = 2 ** 20


def stage(label, fn):
    def wrapped(*a, **k):
        r = rec.setdefault(label, dict(calls=0, peak=0.0, held=0.0))
        rec['between'] = max(rec.get('between', 0.0), torch.cuda.max_memory_allocated() / MB - rec['base'])
        r['held'] = max(r['held'], torch.cuda.memory_allocated() / MB - rec['base'])
        torch.cuda.reset_peak_memory_stats()
        res = fn(*a, **k)
        r['calls'] += 1
        r['peak'] = max(r['peak'], torch.cuda.max_memory_allocated() / MB - rec['base'])
        torch.cuda.reset_peak_memory_stats()
        return res
    return wrapped


_expand = torch_ops.expand


def expand(start, count):
    e, rep = _expand(start, count)
    rec['examined'] = rec.get('examined', 0) + len(e)
    rec['examined_max_chunk'] = max(rec.get('examined_max_chunk', 0), len(e))
    return e, rep


torch_ops.expand = expand
eng.grid.query = stage('lookup', eng.grid.query)
fits.tuple_fit = stage('candidate_fit', fits.tuple_fit)
votes.vote_groups = stage('vote_bins', votes.vote_groups)
votes.regroup = stage('regroup', votes.regroup)
vote_ops.pool_pairs = stage('pool_pairs', vote_ops.pool_pairs)
fits.segment_fit = stage('segment_fit', fits.segment_fit)
vote_ops.match_objects = stage('count', vote_ops.match_objects)

seqs, rows = {}, []
for r in sel.itertuples():
    s = seqs.setdefault(r.sequence, Sequence(r.sequence, require_complete=False))
    lm = m.extract(s.record(int(r.lidar_stamp), with_image=False).frame)
    x = lm.xyz.astype(np.float64)
    torch.cuda.synchronize()
    rec.clear()
    rec['base'] = torch.cuda.memory_allocated() / MB
    torch.cuda.reset_peak_memory_stats()
    res = eng._localize(LandmarkSet(x))
    torch.cuda.synchronize()
    rec['between'] = max(rec.get('between', 0.0), torch.cuda.max_memory_allocated() / MB - rec['base'])
    row = dict(uid=r.uid, pick=r.pick, run_work_mb=r.work, n_objects=len(x), accepted=bool(res.accepted),
               examined=rec.get('examined', 0), examined_max_chunk=rec.get('examined_max_chunk', 0),
               between_mb=rec['between'], **{k: float(v) for k, v in res.stats.items()})
    for k, v in rec.items():
        if isinstance(v, dict):
            row.update({f'{k}_peak_mb': v['peak'], f'{k}_held_mb': v['held'], f'{k}_calls': v['calls']})
    row['total_peak_mb'] = max([row['between_mb']] + [v for k, v in row.items() if k.endswith('_peak_mb')])
    rows.append(row)
    del res
Path(out).write_text(json.dumps(rows))
t = pd.DataFrame(rows)
cols = [c for c in t.columns if c.endswith('_peak_mb')] + ['between_mb']
with pd.option_context('display.width', 250, 'display.max_columns', 60, 'display.float_format', '{:.0f}'.format):
    for pick, g in t.groupby('pick'):
        print(f'== {name} {pick} (n={len(g)}): median / max')
        print(pd.DataFrame({'median': g[cols + ['run_work_mb', 'examined', 'examined_max_chunk', 'probes', 'candidates', 'fits', 'tuples', 'n_objects']].median(),
                            'max': g[cols + ['run_work_mb', 'examined', 'examined_max_chunk', 'probes', 'candidates', 'fits', 'tuples', 'n_objects']].max()}).to_string())
        held = [c for c in t.columns if c.endswith('_held_mb')]
        print(pd.DataFrame({'held median': g[held].median(), 'held max': g[held].max()}).to_string())
        print('lookup calls median', g['lookup_calls'].median(), 'stage with the peak:',
              dict(g[cols].idxmax(axis=1).value_counts()))
