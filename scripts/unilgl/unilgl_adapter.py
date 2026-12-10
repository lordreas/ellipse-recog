"""UniLGL (Shen et al., IEEE T-RO 2026, arXiv 2507.12194) as a baseline: one LiDAR scan in, one map entry and a pose
with 6 degrees of freedom out (docs/baseline_unilgl.md).

Upstream: github.com/shenhm516/UniLGL at 5ef85a8 (no licence file; the data repository states CC BY-NC 4.0), unpacked
under data/work/envs/unilgl/code/src (scripts/unilgl/setup_env.sh). Runs in the environment data/work/envs/unilgl/venv
(torch 2.9.1, the C++ module ``pcd_utils`` of the repository). Imported from the clone, unchanged: the network
(``model/lidar_dual_vit.py`` ``LDModel_CLS`` with ``model/dino.py``) and the C++ functions ``voxel_filter``,
``getBEV``, ``filter_matches`` and ``localization_gnc_3d_with_all_2d_matches``. Weights: the released
``checkpoint_epoch_19.pth.tar`` (trained by the authors on MCD, Snail and Garden; not on KITTI, MulRan or NCLT),
loaded as ``eval.py`` does (``cls_token_proj=False``, ``strict=True``). Nothing is trained.

Pipeline (the authors' evaluation, ``eval.py`` -> ``eval_utils/utils_3dof.py``, ``utils_6dof.py``; the images as
``dataset/gen_bev.py`` makes them):

- Input: the scan (N, 4) = x, y, z (sensor frame, z up, as the stored baselines get it) and intensity times the sensor
  factor of ``INTENSITY`` (a free choice, made on development data). Crop |x|, |y|, |z| < 40 m (``pc_range``).
- Cloud of the pose step: ``voxel_filter`` 0.1 m, then the LAZ round trip of ``save_pcd_laz`` / ``load_pcd_laz``
  (coordinates rounded to 0.1 mm from the minimum, intensity cast to uint16), emulated in NumPy (``laz_roundtrip``;
  checked bit for bit against laspy by ``check.py laz``).
- Images: ``voxel_filter`` 0.4 m of the 0.1 m cloud, ``getBEV`` (pc_range 40 m, 0.4 m, blur 25, median 3, 0.995 of
  ``gen_bev.py`` / ``eval.py``): a 201 x 201 point-count image and a 201 x 201 intensity image (uint8). Network input:
  both / 256, each repeated to three channels (``InferDataset.__getitem__``).
- Network: global descriptor = the class token (384-D, unit length); local features = the token maps of both images
  (2 x 384 x 28 x 28), upsampled by ``interpolate`` (bicubic grid sample to 201 x 201, unit length per pixel).
- Retrieval: the map entry with the smallest L2 distance of the global descriptors (``faiss.IndexFlatL2`` top 1); here
  the largest dot product (the same order for unit vectors). Only the first candidate is checked (the authors'
  ``test_predictions`` uses ``predictions[query_id][0]``).
- Pose: for each image (count, intensity), every query pixel > 0 is matched to its nearest map-entry pixel > 0 by the
  squared L2 distance of the local features (``faiss.GpuIndexFlatL2``; here an exhaustive torch search, the same
  distance), kept if the distance is at most 0.2 (``filter_matches``); the matched cells give 3-D points (count image:
  the point nearest 0.5 m above the ground plane z = 0 in a 3 x 3 cell window; intensity image: the brightest point),
  and GNC-TLS (100 iterations, 1.0 m, inlier weight > 0.5) gives T_entry_query (``localization_gnc_3d_with_all_2d_
  matches``; Patchwork++ off, as ``eval.py``). Answer: T_map_query = T_map_entry @ T_entry_query.
- Scores: ``sim`` = dot product of the global descriptors of the query and the first candidate; ``inliers`` = number of
  GNC inliers. The decision score is chosen on development data (docs/baseline_unilgl.md section 3).

Deviations from the upstream code, each recorded in the document:
- faiss is not installed (conda only); its two exhaustive searches are torch matrix products (same distances).
- The map stores the global descriptors only. The first candidate's images and 0.1 m cloud are made again from its raw
  scan at query time (the same deterministic functions as the map builder), as the authors' evaluation runs the network
  again on the candidate's stored images. The timing runs (``run_unilgl.py time``) read them from a stored map form in
  host memory instead.
"""
from __future__ import annotations

import functools
import os
import sys
import time
from pathlib import Path

import numpy as np

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
ENV = MAIN / 'data' / 'work' / 'envs' / 'unilgl'
COMMIT = '5ef85a8c3ec028edf3eca28d8e48c146c70df48a'
UPSTREAM = Path(os.environ.get('UNILGL_SRC', ENV / 'code' / 'src' / f'UniLGL-{COMMIT}'))
CKPT = Path(os.environ.get('UNILGL_CKPT', ENV / 'ckpt' / 'checkpoint_epoch_19.pth.tar'))
CKPT_MD5 = '8290e35f6a6d854e5cd2396fe23e7650'          # DR-NTU (Data) page of the release

GEN = dict(pc_range=40.0, res=0.4, blur_size=25, median_size=3, high_intensity_threshold=0.995)   # eval.py, gen_bev.py
PCD_VOXEL = 0.1                 # gen_bev.save_bev_and_pcd: the stored (LAZ) cloud
LAZ_SCALE = 0.1 * 0.001         # laz_utils.save_pcd_laz(res=0.1): 0.1 mm
MATCH_THR = 0.2                 # utils_6dof.test_predictions: threshold=0.2
GNC = dict(voxel_num=201, voxel_size=0.4, search_range=1, x_max_ind=100, gnc_max_iter=100, gnc_threshold=1.0,
           gnc_inlier_ratio=0.5)  # do_localization_all_gnc_faiss_gpu (panoramic scanner: x_max_ind 100)

# Intensity factor per sensor (free choice, development data only; docs/baseline_unilgl.md section 2). Candidates:
# KITTI reflectance (0-0.99): 255 (the 0-255 range of the authors' sensors) or 1 (as stored); MulRan OS1-64 intensity
# (median 125-250, up to 4,500): 1 (raw, as the authors' Ouster of MCD-OS, capped at 255 in getBEV) or 1/8; NCLT
# HDL-32E intensity (uint8, 0-255): 1. The frozen values are in configs/lidar_benchmarks/unilgl_frozen.json.
INTENSITY_CANDIDATES = {'kitti': (255.0, 1.0), 'mulran': (1.0, 0.125), 'nclt': (1.0,)}


def _upstream():
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


# ---- pre-processing ------------------------------------------------------------------------------------------------
def crop(p4: np.ndarray, r: float = GEN['pc_range']) -> np.ndarray:
    """gen_bev.transform_merged_to_body: |x|, |y|, |z| < pc_range."""
    p4 = np.asarray(p4, np.float32)
    keep = (np.abs(p4[:, 0]) < r) & (np.abs(p4[:, 1]) < r) & (np.abs(p4[:, 2]) < r)
    return np.ascontiguousarray(p4[keep])


def laz_roundtrip(ds: np.ndarray) -> np.ndarray:
    """save_pcd_laz then load_pcd_laz (laspy 2.6.1): the header offsets are the float32 minimum, so laspy subtracts in
    float32, x_int = round((x - min) / scale); read back x = x_int * scale + min (float64) -> float32; intensity cast to
    uint16 -> float32."""
    if not len(ds):
        return np.zeros((0, 4), np.float32)
    off = ds[:, :3].min(0)                                             # float32, as header.offsets = np.min(...)
    scale = np.float64(LAZ_SCALE)
    q = np.round((ds[:, :3] - off) / scale)
    xyz = (q * scale + off.astype(np.float64)).astype(np.float32)
    inten = ds[:, 3].astype(np.uint16).astype(np.float32)
    return np.ascontiguousarray(np.column_stack((xyz, inten)))


def prep(p4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One scan (N, 4) -> (images (2, 201, 201) uint8: count, intensity; cloud of the pose step (M, 4) float32)."""
    from pcd_utils import getBEV, voxel_filter
    pts = crop(p4)
    ds = np.ascontiguousarray(voxel_filter(pts, PCD_VOXEL), np.float32)
    ds1 = np.ascontiguousarray(voxel_filter(ds, GEN['res']), np.float32)
    img, img_int = getBEV(ds1, **GEN)
    return np.stack([np.asarray(img), np.asarray(img_int)]), laz_roundtrip(ds)


def net_input(imgs: np.ndarray):
    """(B, 2, 201, 201) uint8 -> (B, 6, 201, 201) float32 on the GPU: count / 256 x 3, intensity / 256 x 3."""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(imgs)).cuda().float() / 256.0
    return torch.cat([x[:, :1].expand(-1, 3, -1, -1), x[:, 1:2].expand(-1, 3, -1, -1)], 1).contiguous()


# ---- network ---------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def load_network(weights: str = 'release', seed: int = 0):
    """LDModel_CLS as eval.py; ``weights='random'``: the same network with a seeded random initialisation (dry runs
    before the checkpoint is on disk; no result of such a run is a result of the method)."""
    import torch
    _upstream()
    from model.lidar_dual_vit import LDModel_CLS
    torch.manual_seed(seed)
    # vit_pretrain=None: eval.py first loads the DINO weights, then the checkpoint replaces every parameter (strict)
    net = LDModel_CLS(cls_token_proj=False, with_cp=False, vit_pretrain=None)
    if weights == 'release':
        if not CKPT.exists():
            raise FileNotFoundError(f'{CKPT}: the released checkpoint is not on disk (docs/baseline_unilgl.md)')
        ck = torch.load(CKPT, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['state_dict'], strict=True)
    elif weights != 'random':
        raise ValueError(weights)
    return net.cuda().eval()


def describe(x, weights: str = 'release', local: bool = False):
    """Global descriptors (B, 384) and, with ``local``, the token maps (B, 2, 384, 28, 28)."""
    import torch
    with torch.no_grad():
        _, loc, glob = load_network(weights)(x, return_local_feats=local)
    return glob, loc


def interpolate(token_map):
    """eval_utils/utils.py ``interpolate`` (copied: that module imports faiss)."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        B = token_map.shape[0]
        aff = torch.zeros(B, 2, 3).to(token_map.device)
        aff[:, 0, 0] = 1
        aff[:, 1, 1] = 1
        grid = F.affine_grid(aff, torch.Size((B, token_map.shape[1], 201, 201)), align_corners=True).type(token_map.type())
        token_map = F.grid_sample(token_map, grid, align_corners=True, mode='bicubic')
        token_map = F.normalize(token_map, dim=1)
    return token_map


# ---- pose ------------------------------------------------------------------------------------------------------------
def match_pixels(q_img, d_img, q_feat, d_feat, thr: float = MATCH_THR):
    """do_feature_matching_faiss_gpu (k = 1, no ratio test): pixels > 0 of both images, nearest map-entry pixel by
    the squared L2 distance of the local features, then the upstream ``filter_matches`` (distance <= thr)."""
    import torch
    from pcd_utils import filter_matches
    dpos = torch.nonzero(d_img > 0, as_tuple=True)
    qpos = torch.nonzero(q_img > 0, as_tuple=True)
    if len(dpos[0]) == 0 or len(qpos[0]) == 0:
        return np.zeros((0, 2), np.int64), np.zeros((0, 2), np.int64)
    dq, dd = q_feat[qpos], d_feat[dpos]                                # (nq, C), (nd, C)
    nd2 = (dd * dd).sum(1)[None]
    dmin, imin = [], []
    for a in range(0, len(dq), 4096):                                  # rows in blocks (GPU memory)
        b = dq[a:a + 4096]
        D = (b * b).sum(1, keepdim=True) + nd2 - 2.0 * b @ dd.T          # faiss L2: |x|^2 + |y|^2 - 2xy
        v, i = torch.min(D, dim=1)
        dmin.append(v)
        imin.append(i)
    dmin, imin = torch.cat(dmin), torch.cat(imin)
    Dn = dmin[:, None].float().cpu().numpy()
    In = imin[:, None].to(torch.int32).cpu().numpy()
    qp = (qpos[0].cpu().numpy(), qpos[1].cpu().numpy())
    dp = (dpos[0].cpu().numpy(), dpos[1].cpu().numpy())
    qm, dm = filter_matches(Dn, In, qp, dp, thr, False, 0.9, False, 1.0)
    return np.asarray(qm), np.asarray(dm)


def solve(q_pcd, d_pcd, m_lidar, m_int):
    """localization_gnc_3d_with_all_2d_matches as utils_6dof (ground plane z = 0, normal z; Patchwork++ off)."""
    from pcd_utils import localization_gnc_3d_with_all_2d_matches
    z3, n3 = np.zeros(3, np.float32), np.array([0, 0, 1], np.float32)
    g = GNC
    R, t, inl, _, _, ratio, t_match, t_solve = localization_gnc_3d_with_all_2d_matches(
        np.ascontiguousarray(q_pcd, np.float32), np.ascontiguousarray(d_pcd, np.float32),
        np.ascontiguousarray(m_lidar[0], np.int32).reshape(-1, 2), np.ascontiguousarray(m_lidar[1], np.int32).reshape(-1, 2),
        np.ascontiguousarray(m_int[0], np.int32).reshape(-1, 2), np.ascontiguousarray(m_int[1], np.int32).reshape(-1, 2),
        g['voxel_num'], g['voxel_size'], g['search_range'], g['x_max_ind'], g['x_max_ind'], g['gnc_max_iter'],
        g['gnc_threshold'], z3, n3, z3, n3, g['gnc_inlier_ratio'], True)
    if R is None or t is None or np.all(np.asarray(R) == 0):          # fewer than 3 matches (utils_6dof: H = None)
        return None, 0, 0.0
    R, t = np.asarray(R, np.float64), np.asarray(t, np.float64).reshape(3)
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = R, t
    return H, len(inl), float(ratio)


class UniLGL:
    """Map = global descriptors of the map entries (with their poses); query = retrieval of the first candidate and
    the pose against it. ``entry_scan(c)`` gives the raw (N, 4) scan of map entry c (the caller's reader)."""
    name = 'unilgl'

    def __init__(self, scale: float, weights: str = 'release', log_top: int = 5, entry_scale: float | None = None):
        """``scale``: intensity factor of the query sensor; ``entry_scale``: of the map sensor (default: the same)."""
        self.scale, self.weights, self.log_top = float(scale), weights, log_top
        self.entry_scale = float(scale if entry_scale is None else entry_scale)

    def scaled(self, p4, scale: float | None = None):
        p = np.array(p4, np.float32, copy=True)
        p[:, 3] *= self.scale if scale is None else scale
        return p

    def embed(self, scans, batch: int = 16):
        """Global descriptors of raw scans (iterable), (n, 384) float32."""
        out, imgs = [], []

        def flush():
            g, _ = describe(net_input(np.stack(imgs)), self.weights)
            out.append(g.float().cpu().numpy())
            imgs.clear()
        for p in scans:
            imgs.append(prep(self.scaled(p))[0])
            if len(imgs) == batch:
                flush()
        if imgs:
            flush()
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)

    def load(self, G: np.ndarray, poses: np.ndarray, entry_scan, entry_data=None):
        """G (n, 384), poses (n, 4, 4); ``entry_data(c)`` (optional): stored (images, cloud) of entry c."""
        import torch
        self.G = torch.from_numpy(np.ascontiguousarray(G, np.float32)).cuda()
        self.poses = poses
        self.entry_scan, self.entry_data = entry_scan, entry_data
        load_network(self.weights)

    def query(self, p4, n: int | None = None) -> dict:
        """Answer of one raw scan against the first n map entries (all: None)."""
        import torch
        n = len(self.G) if n is None else int(n)
        if n <= 0:                                  # no map entry yet (loop closure): no answer, as lc.Table.query
            return dict(T=None, score=None, cand=[])
        t0 = time.perf_counter()
        qi, qp = prep(self.scaled(p4))
        t1 = time.perf_counter()
        xq = net_input(qi[None])
        gq, lq = describe(xq, self.weights, local=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        sims = self.G[:n] @ gq[0]
        k = min(max(self.log_top, 1), n)
        top = torch.topk(sims, k)
        order = top.indices.cpu().numpy()
        c = int(order[0])
        sim = float(top.values[0])
        t3 = time.perf_counter()
        if self.entry_data is not None:
            di, dp = self.entry_data(c)
        else:
            di, dp = prep(self.scaled(self.entry_scan(c), self.entry_scale))
        t4 = time.perf_counter()
        xd = net_input(di[None])
        _, ld = describe(xd, self.weights, local=True)
        torch.cuda.synchronize()
        t4b = time.perf_counter()
        feat = interpolate(torch.cat((lq, ld), 0).flatten(0, 1)).permute(0, 2, 3, 1)
        m_l = match_pixels(xq[0, 0], xd[0, 0], feat[0], feat[2])
        m_i = match_pixels(xq[0, 3], xd[0, 3], feat[1], feat[3])
        torch.cuda.synchronize()
        t5 = time.perf_counter()
        H, ninl, ratio = solve(qp, dp, m_l, m_i)
        t6 = time.perf_counter()
        T = None if H is None else self.poses[c] @ H
        return dict(T=T, score=None, cand=[int(x) for x in order], sim=sim, inliers=int(ninl), inlier_ratio=ratio,
                    n_match_lidar=int(len(m_l[0])), n_match_int=int(len(m_i[0])),
                    t_desc=t2 - t0, t_retr=t3 - t2, t_pose=t6 - t3,
                    t=dict(images=t1 - t0, network=t2 - t1, retrieval=t3 - t2, entry=t4 - t3, network_entry=t4b - t4,
                           match=t5 - t4b, solver=t6 - t5, total=t6 - t0))
