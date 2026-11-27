"""D4 (agent "desc", docs/sat_desc.md): the piece vote of ``pc_run.py`` with a DESCRIPTOR TEST of the candidates after
the direction test. Script-level copy: nothing under src/ changes; ``pc_run.main`` runs with four functions patched.

Descriptor test of a candidate (query triple ordering, map triple): the heading of the candidate's own triple fit
(``fit4``, the fit of the direction test) selects the rotation bank of the query codes (bank b of R: heading
2 pi b / R, the nearest); each of the three corner pairs gets the cosine of its 8-bit codes (SuperPoint dense
descriptors at 0.5 m, PCA of map descriptors to 32 numbers; ``ds_mapdesc.py``). Rules: ``min`` (every pair >= thr),
``mean`` (the mean of the three >= thr), ``two`` (at least two pairs >= thr). A map corner without a code passes.
The twin bits of orderings that fail are cleared (as ``s2_dir``), so the kept list is the one a lookup with the test
would give. Everything after the test (votes, choice of 512 bins per piece, verification, count) is unchanged.

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_run.py \
        --desc-thr 0.25 --desc-rule min -- --tag ds-... --half 24800 --size 5000 --overlap 200 --B 512 \
        --order stable --strips 0 --config configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml --map-dir harris05_d5k_ow4 \
        --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --pieces 44,45,54,55
Per piece and query, two more arrays in the piece file: ``cand_dironly`` (after the direction test) and
``cand_desc`` (after the descriptor test; = ``candidates_dir`` of pc_run). The truth enters only the oracle numbers
of pc_run, never a step of the method.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('DS_R3'):                            # round 3: denser corner sets in this study's own map folders
    import ds_r3_reg  # noqa: E402
    ds_r3_reg.register()
import ds_lib as D  # noqa: E402
import pc_run  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.gpu import kernels as K  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402
from ellipse_recog.gpu.kernels_tri import PERM3  # noqa: E402

SRC = r'''
// descriptor score of one (slot, map triple row): bank of the fitted heading, cosines of the three corner pairs
__device__ __forceinline__ float ds_score(int slot, i64 row, const int* __restrict__ pool,
                                          const double* __restrict__ xq, const Tup& tup,
                                          const double* __restrict__ xm, const float* __restrict__ qd, int nq,
                                          int nbank, const float* __restrict__ md, int rule, float thr)
{
    double tq[4];
    fit4(slot, row, pool, xq, tup, xm, tq);
    const int t = slot / 6, o = slot % 6;
    int mm[3];
    tri_objs(tup, row, mm);
    const double step = 6.283185307179586 / (double)nbank;
    int b = (int)floor(tq[3] / step + 0.5);
    b %= nbank;
    if (b < 0) b += nbank;
    float smin = 1e30f, ssum = 0.f;
    int npass = 0, nval = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float* m = md + (i64)mm[k] * DSD;
        if (isnan(m[0])) continue;
        const int qv = pool[3 * t + PERM3[o][k]];
        const float* a = qd + ((i64)b * nq + qv) * DSD;
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < DSD; ++d) s += a[d] * m[d];
        ++nval;
        smin = fminf(smin, s);
        ssum += s;
        npass += s >= thr ? 1 : 0;
    }
    if (nval == 0) return 1e30f;
    if (rule == 0) return smin;
    if (rule == 1) return ssum / (float)nval;
    return npass >= (nval < 2 ? nval : 2) ? 1e30f : -1e30f;
}

extern "C" __global__ void ds_desc(i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                   const double* __restrict__ xq, TUP_ARGS, const double* __restrict__ xm,
                                   const float* __restrict__ qd, int nq, int nbank, const float* __restrict__ md,
                                   int rule, float thr, float* __restrict__ score, unsigned char* __restrict__ keep)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff);
    int mask = (int)((c >> 48) & 63);
    const i64 row = c & 0xffffffffLL;
    const float s = ds_score(slot, row, pool, xq, tup, xm, qd, nq, nbank, md, rule, thr);
    score[i] = s;
    const bool ok = s >= thr;
    keep[i] = ok ? 1 : 0;
    if (ok && mask) {
        for (int k = 0; k < 6; ++k)
            if (((mask >> k) & 1) && ds_score(slot - slot % 6 + k, row, pool, xq, tup, xm, qd, nq, nbank, md, rule,
                                              thr) < thr)
                mask &= ~(1 << k);
        cand[i] = (c & LOW48) | ((i64)mask << 48);
    }
}
'''
DIM = 32
CTX = dict(qd=None, nq=0, nbank=0, md=None, thr=0.0, rule=0, last=(-1, -1), frames={}, qcodes=None, mstore=None,
           ms=0.0)
RULES = {'min': 0, 'mean': 1, 'two': 2}


@functools.lru_cache(None)
def _kernel(dim: int = DIM):
    import cupy as cp
    code = K._table('PERM3', PERM3) + f'#define DSD {dim}\n' + KS._CODE + SRC
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false')).get_function('ds_desc')


def _normed(codes: np.ndarray) -> np.ndarray:
    """int8 codes (..., 32) -> unit float32 vectors; a zero code (no descriptor) -> NaN."""
    x = codes.astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    out = x / np.maximum(n, 1e-12)
    out[(n[..., 0] == 0)] = np.nan
    return out


_orig_dir_filter = KS.dir_filter


def dir_filter_desc(cand, pool_, xq, tup, xm, qdir, mdir, period, tol):
    import torch
    cand = _orig_dir_filter(cand, pool_, xq, tup, xm, qdir, mdir, period, tol)
    n = len(cand)
    if CTX['qd'] is None or CTX['md'] is None or not n:
        CTX['last'] = (n, n)
        return cand
    t0 = time.perf_counter()
    keep = torch.empty(n, dtype=torch.uint8, device=cand.device)
    score = torch.empty(n, dtype=torch.float32, device=cand.device)
    import cupy as cp
    args = (cand, K.i32(n), pool_, xq, *tup, xm, CTX['qd'], K.i32(CTX['nq']), K.i32(CTX['nbank']), CTX['md'],
            K.i32(CTX['rule']), np.float32(CTX['thr']), score, keep)
    call = lambda: _kernel(CTX.get('dim', DIM))((K._blocks(n, 128),), (128,),  # noqa: E731
                                               tuple(K._arg(a) for a in args))
    stream = torch.cuda.current_stream()
    if stream.cuda_stream == 0 and cp.cuda.get_current_stream().ptr == 0:
        call()
    else:
        with cp.cuda.Stream.from_external(stream):
            call()
    out = cand[keep.bool()]
    torch.cuda.synchronize()
    CTX['ms'] += (time.perf_counter() - t0) * 1e3
    CTX['last'] = (n, len(out))
    return out


_orig_from_file = PC.PieceEngine.from_file.__func__


def unpack64(c):
    """Packed 64-bit codes (..., 8) uint8 -> unit vectors (..., 64) of +-1/8 (the cosine of two = 1 - 2 h / 64)."""
    return (np.unpackbits(c, axis=-1).astype(np.float32) * 2.0 - 1.0) / 8.0


def from_file_desc(cls, path, cfg, map_select=None, mdir_all=None, mdir_piece=None, count=None, **kw):
    import torch
    pe = _orig_from_file(cls, path, cfg, map_select, mdir_all, mdir_piece, count, **kw)
    if CTX.get('packed') is not None:                  # round 3: packed 64-bit codes in the order of the box landmarks
        CTX['md'] = torch.as_tensor(unpack64(np.asarray(CTX['packed'][pe.gid])), device='cuda').contiguous()
        return pe
    if CTX.get('code'):                                # code-size ablation: codes from the raw descriptors
        import ds_size
        crow = np.asarray(CTX['box2count'][pe.gid])
        pos = np.clip(np.searchsorted(CTX['rawrows'], crow), 0, len(CTX['rawrows']) - 1)
        have = CTX['rawrows'][pos] == crow
        v = np.full((len(crow), CTX['dim']), np.nan, np.float32)
        if have.any():
            v[have] = ds_size.unit(ds_size.transform(np.asarray(CTX['raw'][pos[have]]), CTX['code']))
        CTX['md'] = torch.as_tensor(v, device='cuda').contiguous()
        print(f'piece {pe.p}: {CTX["code"]} codes of {int(have.sum())} of {len(crow)} landmarks', flush=True)
        return pe
    codes = np.asarray(CTX['mstore'][pe.gid])
    miss = int(np.sum(~np.any(codes != 0, 1)))
    CTX['md'] = torch.as_tensor(_normed(codes), device='cuda').contiguous()
    print(f'piece {pe.p}: map codes of {len(codes) - miss} of {len(codes)} landmarks', flush=True)
    return pe


def _qkey(q):
    return hashlib.sha1(np.ascontiguousarray(np.asarray(q, np.float64)[:, :2]).tobytes()).hexdigest()


_orig_queries = pc_run.queries


def queries_desc(*args, **kw):
    Qs = _orig_queries(*args, **kw)
    for st, rows in Qs.items():
        for r in rows:
            CTX['frames'][_qkey(r['q'])] = r['frame']
    return Qs


_orig_run_piece = PC.run_piece


def run_piece_desc(pe, x_np, B, *args, **kw):
    import torch
    fr = CTX['frames'][_qkey(x_np)]
    c = CTX['qcodes'][f'f{fr}']
    if c.shape[1] != len(x_np):
        raise RuntimeError(f'frame {fr}: {c.shape[1]} query codes for {len(x_np)} landmarks')
    if CTX.get('packed') is not None:
        CTX['qd'] = torch.as_tensor(unpack64(c), device='cuda').contiguous()
    elif CTX.get('code'):
        import ds_size
        q = np.stack([ds_size.unit(ds_size.transform(b, CTX['code'])) for b in c])
        CTX['qd'] = torch.as_tensor(np.nan_to_num(q), device='cuda').contiguous()
    else:
        CTX['qd'] = torch.as_tensor(np.nan_to_num(_normed(c)), device='cuda').contiguous()
    CTX['nq'], CTX['nbank'] = c.shape[1], c.shape[0]
    CTX['last'] = (-1, -1)
    CTX['ms'] = 0.0
    out = _orig_run_piece(pe, x_np, B, *args, **kw)
    out['cand_dironly'], out['cand_desc'] = CTX['last']
    out['ms_desc'] = CTX['ms']
    return out


_orig_pack = pc_run.pack


def pack_desc(results, B):
    a = _orig_pack(results, B)
    for k in ('cand_dironly', 'cand_desc', 'ms_desc'):
        a[k] = np.array([r.get(k, -1) for r in results])
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--desc-thr', type=float, default=None, help='threshold on the cosine of the 8-bit codes')
    ap.add_argument('--desc-code', default=None, help='code-size ablation (ds_size.CODES): codes from the raw '
                    'descriptors of desc/size/, threshold at 1/8 of the chance pairs of that code')
    ap.add_argument('--desc-packed', default=None, help='round 3: packed 64-bit map codes (n, 8) uint8 in the order '
                    'of the box landmarks of --map; query codes from --desc-qfile (12, n, 8) per frame')
    ap.add_argument('--desc-rule', default='min', choices=list(RULES))
    ap.add_argument('--desc-R', type=int, default=12)
    ap.add_argument('--desc-set', default='h5k', help='map store of the codes (desc/map/sp50_m32_<set>.npy, rows = '
                    'the box landmarks of the map)')
    ap.add_argument('--desc-qset', default=None, help='query codes (desc/query/sp50_m32_R<R>_<qset>.npz); default '
                    '--desc-set')
    ap.add_argument('--desc-off', action='store_true', help='no descriptor test (identity check of the wrapper)')
    ap.add_argument('--desc-qfile', default=None, help='query codes file (overrides --desc-qset); new flights')
    ap.add_argument('--seq', default=None, help='a development flight (ds_devio): its query reader replaces the '
                    'AMtown01 one; the vote and count corners of --seq-det / --seq-cdet')
    ap.add_argument('--seq-det', default='harris05_d12k_ow4')
    ap.add_argument('--seq-cdet', default='harris05_d12k_ow4')
    a, rest = ap.parse_known_args()
    if rest and rest[0] == '--':
        rest = rest[1:]
    CTX['thr'], CTX['rule'] = a.desc_thr, RULES[a.desc_rule]
    if a.desc_code:
        import ds_size
        CTX['code'] = a.desc_code
        CTX['thr'] = json.load(open(f'{ds_size.SIZE}/thr.json'))[a.desc_code]['thr8']
        CTX['raw'] = np.load(f'{ds_size.SIZE}/raw_h12k.npy', mmap_mode='r')
        CTX['rawrows'] = np.load(f'{ds_size.SIZE}/raw_h12k_rows.npy')
        CTX['box2count'] = np.load(f'{ds_size.SIZE}/box_to_count.npy', mmap_mode='r')
        CTX['dim'] = ds_size.transform(np.zeros((1, 256), np.float32), a.desc_code).shape[1]
    if a.desc_packed:
        CTX['packed'] = np.load(a.desc_packed, mmap_mode='r')
        CTX['dim'] = 64
        if CTX['thr'] is None:
            import ds_size
            CTX['thr'] = json.load(open(f'{ds_size.SIZE}/thr.json'))['bin64']['thr8']
    CTX['mstore'] = None if a.desc_code or a.desc_packed else np.load(f'{D.DESC}/map/sp50_m32_{a.desc_set}.npy', mmap_mode='r')
    CTX['qcodes'] = dict(np.load(a.desc_qfile)) if a.desc_packed else \
        dict(np.load(f'{D.DESC}/size/raw_query_R12_h12k.npz')) if a.desc_code else dict(np.load(a.desc_qfile or f'{D.DESC}/query/sp50_m32_R{a.desc_R}_{a.desc_qset or a.desc_set}.npz'))
    global _orig_queries
    if a.seq:                                          # a development flight: its query reader (ds_devio)
        import ds_devio
        _orig_queries = ds_devio.engine_queries(ds_devio.make_seq(a.seq), a.seq_det, a.seq_cdet)
        if '--area' in rest and rest[rest.index('--area') + 1] != 'amtown':
            pc_run.EXTERNAL_QUERIES = True             # another map area: the flight supplies the queries (dv_run)
    if not a.desc_off:
        KS.dir_filter = dir_filter_desc
        PC.PieceEngine.from_file = classmethod(from_file_desc)
    PC.run_piece = run_piece_desc
    pc_run.queries = queries_desc
    pc_run.pack = pack_desc
    sys.argv = [sys.argv[0]] + rest
    tag = rest[rest.index('--tag') + 1]
    os.makedirs(f'{pc_run.OUT}/pieces_runs/{tag}', exist_ok=True)
    json.dump(dict(desc_thr=CTX['thr'], desc_code=a.desc_code, desc_packed=a.desc_packed, desc_rule=a.desc_rule, desc_R=a.desc_R, desc_set=a.desc_set,
                   desc_qset=a.desc_qset or a.desc_set, desc_qfile=a.desc_qfile, seq=a.seq, seq_det=a.seq_det,
                   seq_cdet=a.seq_cdet,
                   desc_off=a.desc_off, model='SuperPoint dense, 0.5 m, PCA of map descriptors to 32, 8-bit codes',
                   args=rest), open(f'{pc_run.OUT}/pieces_runs/{tag}/desc.json', 'w'), indent=1)
    pc_run.main()


if __name__ == '__main__':
    main()
