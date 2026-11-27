"""Round 3 of the agent "desc": denser Harris corner sets as map products, without a change under src/.

``register()`` (call it before any other import of the aerial package in the process):
- adds the detectors ``harris05_d30k_ow4``, ``harris05_d60k_ow4``, ``harris05_d100k_ow4`` (the settings of
  ``harris05_d12k_ow4`` with the radius NMS 1.0 / 0.7 / 0.5 m and the density) to the detector table of the process;
- points the AMtown map definition to this study's own product folders (``MapDef.with_dirs``:
  ``desc/r3/amtown/{bigmap,pieces,g2,desc}``), so that the front-end, the pieces and the count sets of the new
  detectors are written and read there and nothing of the shared map folders changes.
The map variants ``d_harris05_d<k>k_ow4_z19`` are in ``configs/aerial/variants.toml``.
"""
from __future__ import annotations

import os

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
BASE = f'{WORK}/demos/aerial/desc/r3'
ROOT = f'{BASE}/amtown'
NMS = {30000: 1.0, 60000: 0.7, 100000: 0.5}
_DONE = []


def register():
    if _DONE:
        return
    from ellipse_recog.aerial import mapdef as MD
    from ellipse_recog.aerial.detectors import DETECTORS
    for name, md0 in list(MD.MAPS.items()):           # every map area: products under desc/r3/<area> (round 4)
        md = md0.with_dirs(f'{BASE}/{name}')
        MD.MAPS[name] = md
        for attr in ('AMTOWN', 'DEFAULT', 'VPAIR', 'HKISLAND', 'HKAIRPORT'):
            if getattr(MD, attr, None) is md0:
                setattr(MD, attr, md)
    fn, kw0 = DETECTORS['harris05_d12k_ow4']
    for d, nms in NMS.items():
        DETECTORS[f'harris05_d{d // 1000}k_ow4'] = (fn, {**kw0, 'nms_m': nms, 'density': float(d)})
    for name in MD.MAPS:
        for sub in ('bigmap', 'pieces', 'g2', 'desc'):
            os.makedirs(f'{BASE}/{name}/{sub}', exist_ok=True)
    _DONE.append(True)
