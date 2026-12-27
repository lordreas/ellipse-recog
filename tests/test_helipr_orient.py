"""The HeLiPR truth-orientation option (docs/proof/heldout_orient.md; red-team review section 5): off by default and
then bit-equal to the stored truth as the loader reads it; 'rule': exactly what heldout_orient.py decide wrote
(<seq>_mode.json: outcome flip / correct, C = Rz(yaw) Ry(pitch), roll 0), nothing else."""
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
    C = Dm.orient_matrix(-3.5, 0.3)
    return seq, root, orient, C


def _mode(orient, seq, outcome, pitch=-3.5, yaw=0.3, C=None):
    C = Dm.orient_matrix(pitch, yaw) if C is None else C
    (orient / f'{seq}_mode.json').write_text(json.dumps(dict(outcome=outcome, C_pitch_deg=pitch, C_yaw_deg=yaw,
                                                               C_roll_deg=0.0, C=np.asarray(C).tolist())))
    return C


def _make(root, odir, **kw):
    D = Dm.Helipr(**kw)
    D.ROOT = root
    D.ORIENT_DIR = odir
    return D


def test_off_is_bit_equal(tmp_path, monkeypatch):
    seq, root, orient, _ = _fake(tmp_path, monkeypatch)
    _mode(orient, seq, 'flip')                      # a decision on disk changes nothing while the option is off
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


def test_rule_correct_right_multiplies(tmp_path, monkeypatch):
    seq, root, orient, _ = _fake(tmp_path, monkeypatch)
    C = _mode(orient, seq, 'correct')
    monkeypatch.setenv('HELIPR_ORIENT', 'rule')
    D = _make(root, orient)
    ref = _make(root, orient, orient='off').poses(seq)
    T = D.poses(seq)
    assert np.array_equal(T[:, :3, 3], ref[:, :3, 3])
    assert np.allclose(T[:, :3, :3], ref[:, :3, :3] @ C, atol=1e-12)
    want = Rotation.from_euler('ZYX', [0.3, -3.5, 0.0], degrees=True).as_matrix()
    assert np.allclose(C, want, atol=1e-14)          # roll 0, pitch and yaw from the named fields
    assert np.array_equal(D.frames(seq)['T'], ref)  # the cached frames stay the stored truth
    assert np.array_equal(D.sampled(seq), _make(root, orient, orient='off').sampled(seq))


def test_rule_flip_negates_pitch_then_right_multiplies(tmp_path, monkeypatch):
    seq, root, orient, _ = _fake(tmp_path, monkeypatch)
    C = _mode(orient, seq, 'flip', pitch=1.6, yaw=0.1)
    D = _make(root, orient, orient='rule')
    ref = _make(root, orient, orient='off').poses(seq)
    T = D.poses(seq)
    e = Rotation.from_matrix(ref[:, :3, :3]).as_euler('ZYX')
    e[:, 1] *= -1
    want = Rotation.from_euler('ZYX', e).as_matrix() @ C
    assert np.array_equal(T[:, :3, 3], ref[:, :3, 3])
    assert np.allclose(T[:, :3, :3], want, atol=1e-12)
    back = Rotation.from_matrix(T[:, :3, :3] @ C.T).as_euler('ZYX')
    back[:, 1] *= -1
    assert np.allclose(Rotation.from_euler('ZYX', back).as_matrix(), ref[:, :3, :3], atol=1e-9)
    assert np.array_equal(D.frames(seq)['T'], ref)


def test_rule_refuses_stop_missing_and_mismatch(tmp_path, monkeypatch):
    import pytest
    seq, root, orient, _ = _fake(tmp_path, monkeypatch)
    D = _make(root, orient, orient='rule')
    with pytest.raises(FileNotFoundError):
        D.poses(seq)
    _mode(orient, seq, 'stop')
    with pytest.raises(ValueError):
        _make(root, orient, orient='rule').poses(seq)
    _mode(orient, seq, 'correct', C=Dm.rot_zyx(np.radians(0.3), np.radians(-3.5), np.radians(0.8)))  # roll in C
    with pytest.raises(ValueError):
        _make(root, orient, orient='rule').poses(seq)


def test_numpy_euler_matches_scipy():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.5, (50, 3))
    R = Rotation.from_euler('ZYX', e).as_matrix()
    assert np.allclose(Dm.rot_zyx(e[:, 0], e[:, 1], e[:, 2]), R, atol=1e-13)
    y, p, r = Dm.zyx_angles(R)
    assert np.allclose(np.column_stack([y, p, r]), Rotation.from_matrix(R).as_euler('ZYX'), atol=1e-12)
    f = e.copy()
    f[:, 1] *= -1
    assert np.allclose(Dm.negate_pitch(R), Rotation.from_euler('ZYX', f).as_matrix(), atol=1e-12)


def test_bad_value(monkeypatch):
    import pytest
    for v in ('yes', '1', 'const', 'flip'):
        monkeypatch.setenv('HELIPR_ORIENT', v)
        with pytest.raises(ValueError):
            Dm.Helipr()


def _rates(v):
    return [dict(value=x, ci=[x - 0.05, x + 0.05]) for x in v]


def test_decide_outcome():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'proof'))
    import heldout_orient as O
    e_m, e_c = dict(value=1.8, ci=[1.5, 2.0]), dict(value=0.1, ci=[-0.2, 0.4])
    f = O.decide_outcome
    assert f(1000, 900, _rates([0.94, -0.98, 1.0]), _rates([1.0, 0.98, 1.0]), e_m, 1.6)[0] == 'flip'
    assert f(1000, 900, _rates([0.94, -0.98, 1.0]), _rates([1.0, 0.3, 1.0]), e_m, 1.6)[0] == 'stop'   # flip fails
    assert f(1000, 900, _rates([0.94, -0.98, 1.0]), _rates([1.0, 0.98, 1.0]), e_c, 1.6)[0] == 'stop'  # elevation
    assert f(1000, 900, _rates([0.94, -0.98, 1.0]), _rates([1.0, 0.98, 1.0]), e_c, 0.3)[0] == 'flip'  # e not used
    assert f(1000, 900, _rates([0.94, 0.97, 1.0]), None, e_c, 1.6)[0] == 'correct'
    assert f(1000, 900, _rates([0.94, 0.97, 1.0]), None, e_m, 1.6)[0] == 'stop'
    assert f(1000, 900, _rates([0.3, 0.97, 1.0]), None, e_c, 1.6)[0] == 'stop'    # mirrored roll fails "correct"
    assert f(1000, 900, _rates([0.94, 0.1, 1.0]), None, e_c, 1.6)[0] == 'stop'
    assert f(1000, 299, _rates([0.94, 0.97, 1.0]), None, e_c, 1.6)[0] == 'stop'   # minimum pair count
    assert f(1000, 400, _rates([0.94, 0.97, 1.0]), None, e_c, 1.6)[0] == 'stop'   # kept share below one half
    assert O.check_pass(dict(share_within_0p3m_median=0.4, abs_dz_m_median_by_baseline={'45-60': 3.0}),
                        dict(share_within_0p3m_median=0.9, abs_dz_m_median_by_baseline={'45-60': 0.2}))[0]
    assert not O.check_pass(dict(share_within_0p3m_median=0.9, abs_dz_m_median_by_baseline={'45-60': 0.2}),
                            dict(share_within_0p3m_median=0.8, abs_dz_m_median_by_baseline={'45-60': 0.1}))[0]
    assert not O.check_pass(dict(share_within_0p3m_median=0.4, abs_dz_m_median_by_baseline={}),
                            dict(share_within_0p3m_median=0.9, abs_dz_m_median_by_baseline={'45-60': 0.2}))[0]


def test_town_guard(tmp_path, monkeypatch):
    import hashlib
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'proof'))
    import heldout_orient as O
    seq, root, orient, _ = _fake(tmp_path, monkeypatch)
    monkeypatch.setattr(Dm.Helipr, 'ROOT', root)
    O.town_guard('sample_x')                     # the sample needs nothing
    monkeypatch.delenv('HELDOUT_RECORD', raising=False)
    with pytest.raises(SystemExit):
        O.town_guard(seq)
    rec = tmp_path / 'rec.txt'
    rec.write_text('start\n')
    monkeypatch.setenv('HELDOUT_RECORD', str(rec))
    with pytest.raises(SystemExit):
        O.town_guard(seq)
    f = root / seq / Dm.Helipr.TRUTH
    rec.write_text(f'sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n')
    O.town_guard(seq)
    f.write_text(f.read_text() + '\n')          # the file changed after the record
    with pytest.raises(SystemExit):
        O.town_guard(seq)
