import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _scene(rng):
    xy = np.c_[rng.uniform(0, 300, (800, 2)), rng.uniform(0, 3, 800)]          # about the density of the object map
    R = Rotation.from_euler('zyx', [0.7, 0.01, -0.01]).as_matrix()
    t = np.array([150.0, 150.0, 0.2])
    near = xy[np.linalg.norm(xy[:, :2] - t[:2], axis=1) < 80]
    near = near[rng.random(len(near)) < 0.7]                       # 70% of the map objects re-detected
    local = (near - t) @ R + rng.normal(0, 0.08, near.shape)
    local = np.r_[local, np.c_[rng.uniform(-80, 80, (30, 2)), rng.uniform(0, 3, 30)]]   # clutter
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return xy, local, T


def test_seeded_verification_accepts_a_nearby_seed_and_rejects_a_wrong_one():
    from ellipse_recog.methods.ours_two_stage import VERIFY_DEFAULTS, verify_seed
    # 3 deg of yaw error moves objects at 60 m by 3 m: the 4 m pass converges in 4 of 5 random scenes
    # (scene 0 does not); scene 1 is one that converges
    rng = np.random.default_rng(1)
    xy, x, T = _scene(rng)
    tree = cKDTree(xy)
    line = VERIFY_DEFAULTS['accept_count'] + VERIFY_DEFAULTS['accept_slope'] * len(x)
    seed = T.copy()                                                # 2 m and 3 deg off, no roll or pitch
    seed[:3, :3] = Rotation.from_euler('z', 3, degrees=True).as_matrix() @ Rotation.from_euler('z', 0.7).as_matrix()
    seed[:3, 3] += [1.6, 1.2, 0.0]
    count, out = verify_seed(x, seed, tree, xy)
    assert count >= line
    assert np.linalg.norm(out[:3, 3] - T[:3, 3]) < 0.2
    wrong = T.copy()
    wrong[:3, 3] += [60.0, -40.0, 0.0]
    count, _ = verify_seed(x, wrong, tree, xy)
    assert count < line


def test_two_stage_names_the_maps_of_its_sub_methods():
    pytest.importorskip('torch')
    from pathlib import Path
    from ellipse_recog.api import make_method
    from ellipse_recog.eval.runner import map_workdir
    s1 = dict(landmarks='objects', feature='geom', record_bytes_per_point=4000, map_tuples='keyframe',
              query_pool='map_rule', gpu={'decision': 'vote'})
    m = make_method('ours_two_stage', {'stage1': s1, 'stage2': {'top_k': 50}})
    wd = map_workdir(m, 'outbound', Path('/w'))
    subs = m._sub_folders(wd)
    assert subs[0] == map_workdir(make_method('ours', {k: v for k, v in s1.items() if k != 'gpu'}), 'outbound', Path('/w'))
    assert subs[1] == map_workdir(make_method('bevplace', {'top_k': 50}), 'outbound', Path('/w'))
    assert wd.name.startswith('ours_two_stage-')
