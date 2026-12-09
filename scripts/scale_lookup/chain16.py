"""Full-chain times of the three table forms (docs/scale_lookup.md section 14): the meta files of
scripts/runtime/scale_chain.py under data/work/demos/scale_lookup/chain16/<set>/<step>/<form>.meta.json."""
import json
from pathlib import Path

R = Path('/home/leonard/git/ellipse-recog/data/work/demos/scale_lookup/chain16')
KM = {('k13', 'own'): '1.2', ('k13', '100'): '101', ('n0526', 'own'): '7.5', ('n0526', '100'): '108',
      ('n0526', 'jm300'): '308', ('n0526', 'tj1000'): '1,008'}
print('| set | step (km) | table form | front-end ms | engine ms | total ms | GPU GB (map) | GPU peak GB | answers equal to the '
      'stored run | landmarks equal |')
print('|' + '---|' * 10)
for (qs, st), km in KM.items():
    for form in ('f32', 'x16', 'x8', 'none'):
        f = R / qs / st / f'{form}.meta.json'
        if not f.exists():
            print(f'| {qs} | {st} ({km}) | {form} | missing |')
            continue
        m = json.loads(f.read_text())
        ms = m['ms']
        print(f"| {qs} | {st} ({km}) | {form} | {ms['frontend'][0]:.1f} / {ms['frontend'][1]:.1f} | "
              f"{ms['engine'][0]:.1f} / {ms['engine'][1]:.1f} | **{ms['total'][0]:.1f}** / {ms['total'][1]:.1f} | "
              f"{m['map_gpu_gb']:.2f} | {m['gpu_peak_gb']:.2f} | {m['answers_equal']} of {m['queries']} | "
              f"{m['landmarks_equal']} of {m['queries']} |")
for (qs, st) in KM:
    f = R / qs / st / 'x16.meta.json'
    if f.exists():
        m = json.loads(f.read_text())
        print(qs, st, 'gpu before:', m.get('gpu_before'), 'load:', m.get('load_before'))
