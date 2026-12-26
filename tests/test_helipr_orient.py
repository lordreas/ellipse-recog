"""The HeLiPR truth-orientation option (docs/proof/heldout_orient.md): off by default and then bit-equal to the
stored truth as the loader reads it; on, every truth rotation right-multiplied by the C of the sequence."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402


def _fake(tmp_path, monkeypatch):
    seq = 'fake01'
    root = tmp_path / 'helipr'
    sc = root / seq / Dm.Helipr.SCANS
    sc.mkdir(parents=True)
    (root / seq / 'LiDAR_GT').mkdir(parents=True)
    rng = np.random.default_rng(0)
    t0 = 1689519044573583606
    gt_st = t0 + np.arange(20, dtype=np.int64) * 100_000_000
    scan_st = np.r_[gt_st[:10], gt_st[10:] + 37_000_000]       # half the scans need interpolation
    for st in scan_st:
        np.zeros(5, Dm.Helipr.DT).tofile(sc / f'{st}.bin')
    q = Rotation.from_euler('ZYX', rng.normal(0, 0.3, (20, 3))).as_quat()
    xyz = np.cumsum(rng.normal(0, 1, (20, 3)), 0)
    with open(root / seq / Dm.Helipr.TRUTH, 'w') as f:
        for k in range(20):
            f.write(f'{gt_st[k]} ' + ' '.join(f'{v:.17g}' for v in (*xyz[k], *q[k])) + '\n')
    monkeypatch.setattr(Dm, 'OUT', tmp_path / 'out')
    orient = tmp_path / 'orient'
    orient.mkdir()
    C = Rotation.from_euler('ZYX', [0.3, -3.5, 0.2], degrees=True).as_matrix()
    Cf = Rotation.from_euler('ZYX', [0.1, 1.6, 1.7], degrees=True).as_matrix()
    (orient / f'{seq}.json').write_text(json.dumps(dict(C=C.tolist(), C_flip=Cf.tolist())))
    return seq, root, orient, C, Cf


def _make(root, odir, **kw):
    D = Dm.Helipr(**kw)
    D.ROOT = root
    D.ORIENT_DIR = odir
    return D


def test_off_is_bit_equal(tmp_path, monkeypatch):
    seq, root, orient, _, _ = _fake(tmp_path, monkeypatch)
    monkeypatch.delenv('HELIPR_ORIENT', raising=False)
    D = _make(root, orient)
    assert D.orient == 'off'
    T = D.poses(seq)
    ref = D.frames(seq)['T']                    # the loader before the option: poses() returned frames()['T']
    assert T.dtype == ref.dtype and T.shape == ref.shape
    assert T.tobytes() == ref.tobytes()
    for v in ('0', 'off'):
        monkeypatch.setenv('HELIPR_ORIENT', v)
        assert _make(root, orient).poses(seq).tobytes() == ref.tobytes()
    assert _make(root, orient, orient=False).poses(seq).tobytes() == ref.tobytes()


def test_const_right_multiplies(tmp_path, monkeypatch):
    seq, root, orient, C, _ = _fake(tmp_path, monkeypatch)
    monkeypatch.setenv('HELIPR_ORIENT', '1')
    assert _make(root, orient).orient == 'const'
    monkeypatch.setenv('HELIPR_ORIENT', 'const')
    D = _make(root, orient)
    ref = _make(root, orient, orient=False).poses(seq)
    T = D.poses(seq)
    assert np.array_equal(T[:, :3, 3], ref[:, :3, 3])
    assert np.allclose(T[:, :3, :3], ref[:, :3, :3] @ C, atol=1e-12)
    assert np.array_equal(D.frames(seq)['T'], ref)  # the cached frames stay the stored truth
    assert np.array_equal(D.sampled(seq), _make(root, orient, orient=False).sampled(seq))


def test_flip_negates_pitch_then_right_multiplies(tmp_path, monkeypatch):
    seq, root, orient, _, Cf = _fake(tmp_path, monkeypatch)
    monkeypatch.setenv('HELIPR_ORIENT', 'flip')
    D = _make(root, orient)
    ref = _make(root, orient, orient='off').poses(seq)
    T = D.poses(seq)
    e = Rotation.from_matrix(ref[:, :3, :3]).as_euler('ZYX')
    e[:, 1] *= -1
    want = Rotation.from_euler('ZYX', e).as_matrix() @ Cf
    assert np.array_equal(T[:, :3, 3], ref[:, :3, 3])
    assert np.allclose(T[:, :3, :3], want, atol=1e-12)
    # undo: times Cf^T, negate pitch again -> the stored rotation
    back = Rotation.from_matrix(T[:, :3, :3] @ Cf.T).as_euler('ZYX')
    back[:, 1] *= -1
    assert np.allclose(Rotation.from_euler('ZYX', back).as_matrix(), ref[:, :3, :3], atol=1e-9)
    assert np.array_equal(D.frames(seq)['T'], ref)


def test_bad_value(monkeypatch):
    monkeypatch.setenv('HELIPR_ORIENT', 'yes')
    import pytest
    with pytest.raises(ValueError):
        Dm.Helipr()
