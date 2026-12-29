"""Processor step before the joint-map runs of the 4-point keys: the 4-point enumeration of every part of the 100 km
map (cached in KA_BIG/enum) and the rows that the stop list keeps (KA_BIG/keep, one bit per enumerated tuple).

  prep_parts.py --qset Q --variant V [--workers W]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'key_ablation'))


def one(arg):
    qs, variant, wd = arg
    import run_final as RF
    import common as C
    key, take, radius, _ = RF.parse_variant(variant)
    RF.setup(qs, key)
    t0 = time.perf_counter()
    if not RF.keep_path(Path(wd), key, take, radius).exists():
        RF.part_table(Path(wd), key, take, radius, C.ecfg_and_rule(qs)[0])
    return f'{Path(wd).parent.name}: {time.perf_counter() - t0:.0f} s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--variant', default='quad_t8_r0.8_c256')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    import maps as MP
    import common as C
    import run_final as RF
    key = RF.parse_variant(a.variant)[0]
    RF.setup(a.qset, key)                      # kappa once, before the workers
    own = C.map_dir(a.qset, 'own')
    todo = [(a.qset, a.variant, str(wd)) for wd in MP.blocks(a.qset, '100') if wd != own]
    print(f'{a.qset} {a.variant}: {len(todo)} parts', flush=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as ex:
        for r in ex.map(one, todo):
            print('  ' + r, flush=True)


if __name__ == '__main__':
    main()
