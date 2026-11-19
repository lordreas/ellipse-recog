"""Oxford Spires reader (docs/extractor_planes.md): binary PCD layout of the raw Hesai QT64 clouds."""
import numpy as np
import pytest

from ellipse_recog.spires import PCD_DTYPE, T_BASE_LIDAR, read_pcd


def pcd_bytes(a: np.ndarray, fields='x y z _ intensity _ timestamp ring _') -> bytes:
    head = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
            f'FIELDS {fields}\nSIZE 4 4 4 1 4 1 8 2 1\nTYPE F F F U F U F U U\nCOUNT 1 1 1 4 1 4 1 1 14\n'
            f'WIDTH {len(a)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n')
    return head.encode() + a.tobytes()


def test_read_pcd_layout():
    assert PCD_DTYPE.itemsize == 48
    a = np.zeros(5, PCD_DTYPE)
    a['x'], a['y'], a['z'] = np.arange(5), -np.arange(5), 2.0
    a['t'] = 1710755382.8 + np.linspace(0, 0.1, 5)
    a['ring'] = [0, 10, 20, 30, 63]
    b = read_pcd(pcd_bytes(a))
    assert np.array_equal(b['x'], a['x']) and np.array_equal(b['ring'], a['ring'])
    assert np.allclose(b['t'], a['t'])
    with pytest.raises(ValueError):
        read_pcd(pcd_bytes(a, fields='x y z _ intensity _ t ring _'))


def test_base_frame():
    """calibration/README.md: T_base_lidar = translation (0, 0, 0.124), quaternion (0, 0, 1, 0)."""
    assert np.allclose(T_BASE_LIDAR[:3, :3], np.diag([-1.0, -1.0, 1.0]))
    assert np.allclose(T_BASE_LIDAR[:3, 3], [0, 0, 0.124])
