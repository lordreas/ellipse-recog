"""The engine options of the triples that the kernels (gpu/backend_tri.py) and the CPU engine (cpu/engine.py)
implement; without torch, so that the CPU method can check its configuration on a machine without a GPU."""
from __future__ import annotations


def check_config(cfg) -> dict:
    """The engine options of ``cfg`` (``EngineConfig``) that the kernels implement; anything else raises."""
    from ..core.engine import EXTRA
    opt = {**EXTRA, **cfg.extra}
    need = dict(dim=3, scale='none', vote_scale=False, gate='radius', vote_weight='count', vote_dof='gravity')
    bad = {k: getattr(cfg, k) for k, v in need.items() if getattr(cfg, k) != v}
    if cfg.decision not in ('line', 'nfa'):            # 'nfa': applied by the method (ours_gpu) on the groups
        bad['decision'] = cfg.decision
    if opt['tuple'] != 'triple_gravity':
        bad['extra.tuple'] = opt['tuple']
    if opt['fit'] not in ('full', 'gravity'):        # 'gravity': ablation of docs/proof/ablations_final.md
        bad['extra.fit'] = opt['fit']
    for k in ('vote_max_error', 'soft', 'scale_gate', 'min_ratio'):
        if opt[k]:
            bad[f'extra.{k}'] = opt[k]
    if opt['kind_match']:
        bad['extra.kind_match'] = True
    if not 0 < int(cfg.groups) <= 64:
        bad['groups'] = cfg.groups
    if bad:
        raise NotImplementedError(f'triple kernels: unsupported engine values {bad}')
    return opt
