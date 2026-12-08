"""Tables of section 12 of docs/scale_lookup.md (development query sets; ground truth in the evaluation only): the fixed
quota table against the present sub-cell form (identity), and the lower-memory forms (GPU bytes, time, answers)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

B = A.B
FORMS = [('present: full sub-cell table, read cap 256, f32 descriptors', 'member=65536+ccap=256_subf'),
         ('quota table 256, f32 descriptors', 'member=65536+ccap=256_q256'),
         ('quota table 256, no stored descriptors', 'member=65536+ccap=256_q256n'),
         ('quota table 256, 16-bit descriptors', 'member=65536+ccap=256_q256h'),
         ('quota table 128, f32 descriptors', 'member=65536+ccap=128_q128')]


def meta(qs, st, v):
    f = B.OUT / 'runs' / qs / st / f'{B.fname(v)}.meta.json'
    return json.loads(f.read_text()) if f.exists() else None


def stored(mt, v):
    """Map triples in the layout file of the run's map (the form of the variant)."""
    wd = Path(mt['map']['wd'])
    form = 'subq128e' if '_q128' in v else 'subq256e' if '_q256' in v else 'sub'
    eng = wd.parent.parent.parent / 'demos' / 'boreas' / 'engine'
    fs = sorted(eng.glob(f'{wd.parent.name}-map-*.layout-{form}-r0.8.npz'))
    if not fs:
        return '-'
    z = np.load(fs[0])
    return f"{int(z['M']) / 1e6:.1f} M"


def excl(qs, st, v):
    f = B.OUT / 'runs' / qs / st / f'{B.fname(v)}ex.jsonl'
    if not f.exists():
        return '-'
    w = np.array([json.loads(x)['wall_s'] for x in f.read_text().splitlines() if x.strip()]) * 1e3
    return f'{np.median(w):.1f} / {np.percentile(w, 90):.1f}'


def main():
    for qs, steps in (('k13', ('own', '100', 'x100')), ('n0526', ('own', '100', 'm300', 'x100', 'jm1000'))):
        okm = A.own_km(qs)
        print(f'\n**{qs}**\n')
        print('| form | step (km) | found / near / wrong / distractor or out-of-map | true place first (oracle) | map triples '
              'stored | GPU resident GB | GPU bytes per km | load s | ms median / p90 (exclusive) | ms median (shared) |')
        print('|' + '---|' * 10)
        for name, v in FORMS:
            for st in steps:
                s = A.summary(qs, st, v)
                mt = meta(qs, st, v)
                if s is None or mt is None:
                    continue
                km = okm + 1000.0 if st == 'jm1000' else A.step_km(qs, st, okm)
                xo = st.startswith('x')
                res = f"{s['answers']} out-of-map" if xo else f"{s['found']} / {s['near']} / {s['wrong']} / {s['distractor']}"
                gb = mt['map']['gpu_resident_gb']
                kept = mt.get('kept')
                print(f"| {name} | {st} ({km:.0f}) | {res} | {'' if xo else s['rank0']} | {stored(mt, v)} | "
                      f"{gb:.2f} | {gb * 1e9 / km / 1e6:.1f} MB | {mt['map']['load_s']:.1f} | {excl(qs, st, v)} | "
                      f"{s['ms']:.1f} |")


if __name__ == '__main__':
    main()
