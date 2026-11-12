import math

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


def _pose(rng, yaw=None):
    R = Rotation.from_euler('zyx', [rng.uniform(-np.pi, np.pi) if yaw is None else yaw, rng.normal(0, .02),
                                    rng.normal(0, .02)]).as_matrix()
    return R, rng.uniform(-50, 50, 3) * [1, 1, 0.02]


def test_distinct_votes_count_pairs_once_and_offset_grid_joins_a_split_cluster():
    from ellipse_recog.gpu import vote_ops as V
    dev = torch.device('cuda')
    # 6 hypotheses on both sides of the x border at 3 m; hypotheses 0 and 1 are the same pair
    t = torch.tensor([[2.9, 1, 0], [2.9, 1, 0], [2.8, 1, 0], [3.1, 1, 0], [3.2, 1, 0], [3.05, 1, 0]],
                     dtype=torch.float64, device=dev)
    yaw = torch.zeros(6, dtype=torch.float64, device=dev) + 0.01
    pair = torch.tensor([7, 7, 8, 9, 10, 11], device=dev)
    inv, votes, center = V.distinct_votes(t, yaw, pair, 3.0, math.radians(10), 0.0)
    assert sorted(votes.tolist()) == [2, 3]                     # split by the border, pair 7 once
    grids = [V.distinct_votes(t, yaw, pair, 3.0, math.radians(10), s) for s in (0.0, 0.5)]
    gid, gv = V.select_groups(grids, 4, 3.0, math.radians(10))
    assert gv.tolist()[0] == 5 and (gid == 0).all()             # whole in the offset grid
    assert len(gv) == 1                                         # the two halves overlap it: suppressed


def test_pool_pairs_mutual_best_support():
    from ellipse_recog.gpu import vote_ops as V
    dev = torch.device('cuda')
    gid = torch.tensor([0, 0, 0], device=dev)
    qv = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4], [0, 5, 6, 7]], device=dev)
    mv = torch.tensor([[10, 11, 12, 13], [10, 11, 12, 14], [20, 15, 16, 17]], device=dev)
    g, q, m, s = V.pool_pairs(gid, qv, mv, 8, 30)
    got = {(int(a), int(b)): int(c) for a, b, c in zip(q, m, s)}
    assert got[(0, 10)] == 2 and (0, 20) not in got             # query 0 keeps its best-supported map object
    assert got[(1, 11)] == 2 and got[(5, 15)] == 1
    assert len(set(m.tolist())) == len(m)                       # one-to-one


def test_fit_segments_and_seed_recover_poses_with_outliers():
    from ellipse_recog.gpu import vote_ops as V
    dev = torch.device('cuda')
    rng = np.random.default_rng(1)
    src, dst, seg, poses = [], [], [], []
    for k in range(3):
        R, t = _pose(rng)
        s = rng.uniform(-60, 60, (40, 3))
        d = s @ R.T + t + rng.normal(0, .05, s.shape)
        d[:4] += rng.uniform(20, 40, (4, 3))                     # gross outliers
        src.append(s), dst.append(d), seg.append(np.full(40, k)), poses.append((R, t))
    src, dst = (torch.as_tensor(np.concatenate(v), device=dev) for v in (src, dst))
    seg = torch.as_tensor(np.concatenate(seg), device=dev)
    w = torch.ones(len(seg), dtype=torch.float64, device=dev)
    # members: per group, a rough pose (wrong) and a near-correct one
    Rm, tm, gm = [], [], []
    for k, (R, t) in enumerate(poses):
        for dyaw, dt in ((0.3, 5.0), (0.004, 0.2)):
            Rm.append(Rotation.from_euler('z', dyaw).as_matrix() @ R), tm.append(t + dt), gm.append(k)
    Rm, tm = torch.as_tensor(np.array(Rm), device=dev), torch.as_tensor(np.array(tm), device=dev)
    Rs, ts = V.seed_poses(torch.as_tensor(gm, device=dev), Rm, tm, seg, src, dst, w, 3, 2.0)
    ok = V.residuals(Rs, ts, seg, src, dst) <= 2.0
    R, t, n = V.fit_segments(src[ok], dst[ok], w[ok], seg[ok], 3)
    for k, (Rt, tt) in enumerate(poses):
        assert int(n[k]) == 36
        assert np.degrees(np.arccos(np.clip((np.trace(R[k].cpu().numpy().T @ Rt) - 1) / 2, -1, 1))) < 0.1
        assert np.linalg.norm(t[k].cpu().numpy() - tt) < 0.1


def test_match_objects_agrees_with_a_kd_tree():
    from ellipse_recog.gpu import vote_ops as V
    from ellipse_recog.gpu.torch_ops import ObjectGrid
    dev = torch.device('cuda')
    rng = np.random.default_rng(2)
    xy = rng.uniform(-100, 100, (3000, 3)) * [1, 1, 0.03]
    grid = ObjectGrid(xy, 0.8)
    q = rng.uniform(-40, 40, (150, 3)) * [1, 1, 0.03]
    poses = [_pose(rng) for _ in range(4)]
    R = torch.as_tensor(np.array([p[0] for p in poses]), device=dev)
    t = torch.as_tensor(np.array([p[1] for p in poses]), device=dev)
    pose, qi, mi, _ = V.match_objects(grid, R, t, torch.as_tensor(q, device=dev))
    tree = cKDTree(xy)
    for k, (Rk, tk) in enumerate(poses):
        d, nn = tree.query(q @ Rk.T + tk)
        ok = np.flatnonzero(d <= 0.8)
        ok = ok[np.argsort(d[ok], kind='stable')]
        _, first = np.unique(nn[ok], return_index=True)
        ref = set(zip(ok[first].tolist(), nn[ok[first]].tolist()))
        got = set(zip(qi[pose == k].tolist(), mi[pose == k].tolist()))
        assert got == ref


def test_vote_first_finds_the_pose_and_rejects_an_absent_query():
    from ellipse_recog.methods.ours import _map_rule_pool
    from ellipse_recog.methods.ours_vote import VoteFirst, decide
    from ellipse_recog.tuplehash.descriptors import Descriptor
    from ellipse_recog.tuplehash.index import SpatialConfig, SpatialIndex
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(0, 400, (4000, 2)), rng.uniform(0, 3, 4000)]
    cfg = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25,
                        min_span=4, max_span=40, min_extra=4, min_fraction=0.15)
    desc = Descriptor('frame', 3, 4)
    index = SpatialIndex.build(xy, np.zeros((len(xy), 1)), desc, cfg, 'geometry', record_bytes_per_point=4000)
    eng = VoteFirst(index, cfg)
    pool = _map_rule_pool(1024)
    params = dict(accept_count=20.0, accept_slope=0.16, min_votes=1)
    # in map: 120 map objects around (200, 200) seen from a sensor pose, 70% re-detected, plus clutter
    R, t = _pose(rng)
    t = np.array([200.0, 200.0, 0.0])
    near = xy[np.linalg.norm(xy[:, :2] - t[:2], axis=1) < 45]
    near = near[rng.random(len(near)) < 0.7]
    local = (near - t) @ R + rng.normal(0, 0.08, near.shape)
    local = np.r_[local, rng.uniform(-45, 45, (30, 3)) * [1, 1, 0.05]]
    res = eng.run(local, pool(local, None, desc, cfg, 'geometry'))
    best, _ = decide(res, params)
    assert best is not None
    assert np.linalg.norm(res['t'][best] - t) < 0.3
    # absent: a random scene
    other = np.c_[rng.uniform(-45, 45, (len(local), 2)), rng.uniform(0, 3, len(local))]
    res = eng.run(other, pool(other, None, desc, cfg, 'geometry'))
    assert decide(res, params)[0] is None


def test_ours_vote_shares_the_map_of_ours():
    from ellipse_recog.api import make_method
    from ellipse_recog.eval.runner import map_workdir
    from pathlib import Path
    p = dict(landmarks='objects', feature='geom', record_bytes_per_point=4000, map_tuples='keyframe', query_pool='map_rule')
    a, b = make_method('ours', p), make_method('ours_vote', {**p, 'vote': {'groups': 4}})
    assert a.map_key() == b.map_key()
    assert map_workdir(a, 'outbound', Path('/w')) == map_workdir(b, 'outbound', Path('/w'))
    with pytest.raises(ValueError):
        make_method('ours_vote', {**p, 'vote': {'no_such_parameter': 1}})


def test_vote_first_without_candidates_gives_no_groups():
    from ellipse_recog.methods.ours import _map_rule_pool
    from ellipse_recog.methods.ours_vote import VoteFirst, decide
    from ellipse_recog.tuplehash.descriptors import Descriptor
    from ellipse_recog.tuplehash.index import SpatialConfig, SpatialIndex
    rng = np.random.default_rng(4)
    xy = np.c_[rng.uniform(0, 200, (500, 2)), rng.uniform(0, 3, 500)]
    cfg = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25,
                        min_span=4, max_span=40, min_extra=4, min_fraction=0.15)
    desc = Descriptor('frame', 3, 4)
    eng = VoteFirst(SpatialIndex.build(xy, np.zeros((len(xy), 1)), desc, cfg, 'geometry'), cfg)
    far = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [100, 100, 0], [50, 50, 1.0]])   # spans too large: no tuple
    for q in (far, far[:0]):
        res = eng.run(q, _map_rule_pool(1024)(q, None, desc, cfg, 'geometry'))
        assert res['groups'] == 0 and decide(res, dict(accept_count=20, accept_slope=0.16))[0] is None
    q = xy[:12] + 1000.0                                                # tuples exist, nothing in the map there
    res = eng.run(q, _map_rule_pool(1024)(q, None, desc, cfg, 'geometry'))
    assert decide(res, dict(accept_count=20, accept_slope=0.16))[0] is None


def test_feature_agreement_and_weighted_votes():
    from ellipse_recog.gpu import vote_ops as V
    dev = torch.device('cuda')
    fq = torch.tensor([[1.0, 0, 0], [0.6, 0.8, 0], [0, 0, 0]], device=dev)
    fm = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev)
    cos, ratio = V.pair_similarity(fq, torch.tensor([1.0, 2.0, 3.0], device=dev), fm, torch.tensor([2.0, 2.0], device=dev),
                                   torch.tensor([0, 1, 2]), torch.tensor([0, 1, 1]))
    np.testing.assert_allclose(cos.cpu().numpy(), [1.0, 0.8, 1.0], atol=1e-6)    # missing feature: no evidence
    np.testing.assert_allclose(ratio.cpu().numpy(), [0.5, 1.0, 2 / 3], atol=1e-6)
    t = torch.zeros(4, 3, dtype=torch.float64, device=dev)
    yaw = torch.zeros(4, dtype=torch.float64, device=dev)
    pair = torch.tensor([1, 1, 2, 3], device=dev)
    w = torch.tensor([0.2, 0.9, 0.5, 0.0], dtype=torch.float64, device=dev)
    _, votes, _ = V.distinct_votes(t, yaw, pair, 3.0, math.radians(10), 0.0, w)
    np.testing.assert_allclose(votes.cpu().numpy(), [1.4])                         # pair 1 votes with its largest weight
