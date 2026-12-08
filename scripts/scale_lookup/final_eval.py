"""Map-size run of the final design (docs/scale_lookup.md section 13): the sub-cell quota table, 256 per sub-cell, with
rule A (own-map statistics of the same engine variant, level 1e-3 on count and lead) and the frozen pair beside it.
Development sets k13, n0526 (the bench's maps) and the test sets t_kitti00, t_dcc02, t_nclt0204 (joint maps of
plan_1000.json). Ground truth: here only. Output: data/work/demos/scale_lookup/final_<group>.json and tables."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_eval as TE  # noqa: E402

B, MN, MZ = TE.B, TE.MN, TE.MZ
PLAN = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'plan_1000.json'


def rows_of(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', default='dev', choices=('dev', 'test'))
    ap.add_argument('--variant', default='member=65536+ccap=256_fin')
    ap.add_argument('--null', default='q256')
    a = ap.parse_args()
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {}
    sets = ('k13', 'n0526') if a.group == 'dev' else ('t_kitti00', 't_dcc02', 't_nclt0204')
    steps = (('own', '10', '30', '100', 'm300', 'x10', 'x30', 'x100') if a.group == 'dev' else
             ('own', 'j10', 'j30', 'j100', 'j316', 'j1000', 'xj10', 'xj30', 'xj100', 'xj316', 'xj1000'))
    recs = []
    print('| set | step | km total / unique / mirrored / repeated | map triples stored | rule | found / near / wrong / '
          'distractor | form 1: place / pose (W) of positives | out-of-map | ms chain median / p90 (front-end + engine) | '
          'GPU GB | layout file GB |')
    print('|' + '---|' * 11)
    for qs in sets:
        q = B.QSETS[qs]
        pair = frozen[q['pair']]
        nf = B.OUT / 'null' / f'{qs}_{a.null}.npz'
        if not nf.exists():
            print(f'{qs}: no rule-A statistics {nf}')
            continue
        tb, tl, nv = TE.levels(nf) if hasattr(TE, 'levels') else _levels(nf)
        okm = TE.MZ.path_km(B.source(qs).poses(q['mseq'])[B.map_frames(qs)]) if not q.get('test') else \
            MZ.path_km(B.source(qs).poses(q['mseq'])[MZ.own_map_frames(q['study'])])
        for st in steps:
            f = B.OUT / 'runs' / qs / st / f'{B.fname(a.variant)}.jsonl'
            if not f.exists():
                continue
            rows = rows_of(f)
            meta = json.loads(f.with_suffix('.meta.json').read_text())
            s, g, has = MN.sg(rows)
            with np.errstate(all='ignore'):
                S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
            out = st.startswith('x')
            core = st.lstrip('xj')
            kinds = plan.get(q['plan'], {}).get('km_by_kind', {}).get(core) if st.lstrip('x').startswith('j') else None
            if kinds:                                  # 'new' / 'mirrored_new' (plan kinds) count as unique / mirrored
                kt = dict(total=sum(kinds.values()), unique=kinds.get('unique', 0) + kinds.get('new', 0),
                          mirrored=kinds.get('mirrored', 0) + kinds.get('mirrored_new', 0),
                          repeated=kinds.get('repeated', 0))
            elif core == 'm300':
                kt = dict(total=300.0, unique=100.0, mirrored=100.0, repeated=100.0)   # mirrored copies twice
            elif core == 'own':
                kt = dict(total=0.0, unique=0.0, mirrored=0.0, repeated=0.0)
            else:
                kt = dict(total=float(core), unique=float(core), mirrored=0.0, repeated=0.0)
            if not out:
                kt = {k: (v + okm if k in ('total', 'unique') else v) for k, v in kt.items()}
            fx = f.with_name(f'{B.fname(a.variant)}ex.jsonl')
            mx = fx.with_suffix('.meta.json')
            if mx.exists():                            # GPU memory of a run that loads the stored table (no build)
                meta = dict(meta, map=dict(meta['map'], gpu_resident_gb=json.loads(mx.read_text())['map']['gpu_resident_gb']))
            if fx.exists():
                rx = rows_of(fx)
                ch = np.array([r.get('chain_s', r['wall_s']) for r in rx]) * 1e3
                fe = np.array([r.get('frontend_s', 0.0) for r in rx]) * 1e3
                tstr = f'{np.median(ch):.1f} / {np.percentile(ch, 90):.1f} ({np.median(fe):.1f} + {np.median(ch - fe):.1f})'
            else:
                tstr = '-'
            lay = sorted((Path(meta['map']['wd']).parent.parent.parent / 'demos' / 'boreas' / 'engine').glob(
                f"{Path(meta['map']['wd']).parent.name}-map-*.layout-subq256e-r0.8.npz"))
            lgb = lay[0].stat().st_size / 1e9 if lay else float('nan')
            stored = int(np.load(lay[0])['M']) if lay else None
            for rule, acc in (('pair', has & (s >= pair['theta']) & (g >= pair['delta'])),
                              ('rule A', has & (S >= 3) & (G >= 3))):
                c = TE.classify(qs, rows, acc, out)
                rec = dict(set=qs if a.group == 'dev' else q.get('study', qs), group=a.group, step=st, rule=rule, km=kt, map_triples=stored,
                           found=None if out else c['found'], near=None if out else c['near'],
                           wrong=None if out else c['wrong'], distractor=None if out else c['distractor'],
                           out_of_map=c['answers'] if out else None, pos_place=c['pos_place'], pos_pose=c['pos_pose'],
                           pos_wrong=c['pos_wrong'], positives=c['positives'], chain_ms=tstr,
                           gpu_gb=meta['map']['gpu_resident_gb'], layout_gb=lgb,
                           levels=[pair['theta'], pair['delta']] if rule == 'pair' else [float(MN.level(tb)),
                                                                                       float(MN.level(tl)), nv])
                recs.append(rec)
                kms = f"{kt['total']:.0f} / {kt['unique']:.0f} / {kt['mirrored']:.0f} / {kt.get('repeated', 0):.0f}"
                print(f"| {rec['set']} | {st} | {kms} | {'' if stored is None else f'{stored / 1e6:.1f} M'} | {rule} | "
                      f"{'' if out else f'''{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}'''} | "
                      f"{'' if out else f'''{c['pos_place']} / {c['pos_pose']} ({c['pos_wrong']}) of {c['positives']}'''} | "
                      f"{c['answers'] if out else ''} | {tstr} | {rec['gpu_gb']:.2f} | {lgb:.2f} |")
    (B.OUT / f'final_{a.group}.json').write_text(json.dumps(recs, indent=1, default=float))


def _levels(f):
    r = MN.file_rule(np.load(f))
    ok = np.isfinite(r['best'])
    return MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok]), int(ok.sum())


if __name__ == '__main__':
    main()
