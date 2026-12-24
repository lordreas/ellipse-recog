"""vote_ops.match_objects on a grid with more than 2^20 = 1,048,576 entries (bit width of the packed grid entry).

Until 2026-12-24 the entry had 20 bits: a match to an entry at or above 2^20 returned another object. Map: 2^20 + 3
objects; 2^20 of them at one point (one cell), 3 targets 50 m away, so the targets take the last grid entries.
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.gpu import vote_ops as V  # noqa: E402
from ellipse_recog.gpu.torch_ops import ObjectGrid  # noqa: E402


def test_match_objects_above_2_pow_20_entries():
    n_fill = 1 << 20
    targets = np.array([[50.0, 0.0, 0.0], [54.0, 0.0, 1.0], [58.0, 3.0, 0.0]])
    xyz = np.concatenate([np.zeros((n_fill, 3)), targets])
    grid = ObjectGrid(xyz, radius=1.0)
    assert len(grid.x) > 1 << 20
    dev = grid.x.device
    q = torch.as_tensor(targets + [0.1, -0.2, 0.05], dtype=torch.float64, device=dev)
    R = torch.eye(3, dtype=torch.float64, device=dev)[None].repeat(2, 1, 1)
    t = torch.zeros(2, 3, dtype=torch.float64, device=dev)
    t[1, 0] = 0.3                                            # second pose: still within the radius of the targets
    pose, qi, mid, d2 = V.match_objects(grid, R, t, q)
    assert len(pose) == 6
    assert pose.tolist() == [0, 0, 0, 1, 1, 1]
    np.testing.assert_array_equal(mid.cpu().numpy(), n_fill + qi.cpu().numpy())
    expect = np.array([0.1 ** 2 + 0.2 ** 2 + 0.05 ** 2, 0.4 ** 2 + 0.2 ** 2 + 0.05 ** 2])
    np.testing.assert_allclose(d2.cpu().numpy(), np.repeat(expect, 3), atol=1e-5)
