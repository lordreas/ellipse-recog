"""OKVIS2-X configuration of one LaMAria sequence (pinhole ASL form), written from the sequence's pinhole calibration.

  okvis_config.py <sequence> [--split training] [--mode vio|lc] [--out FILE]

mode vio: no loop closures (the landmarks and poses our retrieval reads); mode lc: OKVIS's own loop closures on (the
baseline). Cameras: the two undistorted grayscale images (pinhole, no distortion; T_SC = T_b_s of the calibration, the
body frame is the IMU frame, quaternion order x, y, z, w). IMU noise values and front-end values: those of the OKVIS2-X
outdoor configuration config/tumvi/okvis2-outdoors.yaml (a consumer IMU, outdoor scenes), saturation and gravity from
the calibration file; no CNN (the build has none). Estimator values: config/euroc/okvis2-export.yaml, with the drift
budget of the outdoor configuration (5%).

Accelerometer bias. The IMU file of the ASL form holds raw samples (tools/vrs_to_asl_folder.py of the data set writes
accel_msec2 without the factory rectification); in quiet windows their magnitude is about 10.1 m/s2. The initial
accelerometer bias a0 of the configuration is therefore estimated from the sequence's own IMU file (no ground truth):
windows of 0.5 s with a mean gyro magnitude below 0.12 rad/s and an accelerometer standard deviation below 0.35 m/s2
per axis; the bias b minimises (|mean acc - b| - g)^2 over these windows. --acc-bias zero writes a0 = 0.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))   # data and outputs
DATA = MAIN / 'data' / 'datasets' / 'lamaria'
WORK = MAIN / 'data' / 'work' / 'demos' / 'lamaria'


def seq_dir(seq: str, split: str = 'training') -> Path:
    return DATA / split / seq


def asl_dir(seq: str, split: str = 'training') -> Path:
    return seq_dir(seq, split) / 'asl_folder' / seq / 'aria'


def calibration(seq: str, split: str = 'training') -> dict:
    return json.loads((seq_dir(seq, split) / 'pinhole_calibrations' / f'{seq}.json').read_text())


def T_of(entry: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(entry['qvec']).as_matrix()
    T[:3, 3] = entry['tvec']
    return T


def acc_bias(seq: str, split: str = 'training', g: float = 9.806):
    """Accelerometer bias from the quiet windows of the sequence (module text): (bias (3,), windows, residual rms)."""
    from scipy.optimize import least_squares
    a = np.loadtxt(asl_dir(seq, split) / 'imu0' / 'data.csv', delimiter=',')
    w = 500
    k = len(a) // w
    gy = np.linalg.norm(a[:k * w, 1:4].reshape(k, w, 3), axis=2).mean(1)
    ac = a[:k * w, 4:7].reshape(k, w, 3)
    m, sd = ac.mean(1), ac.std(1).max(1)
    q = (gy < 0.12) & (sd < 0.35)
    if q.sum() < 10:
        return np.zeros(3), int(q.sum()), float('nan')
    r = least_squares(lambda b: np.linalg.norm(m[q] - b, axis=1) - g, np.zeros(3))
    return r.x, int(q.sum()), float(np.sqrt((r.fun ** 2).mean()))


def rows(T: np.ndarray, indent: str) -> str:
    return (',\n' + indent).join(', '.join(f'{v:.12g}' for v in r) for r in T)


def text(seq: str, split: str, mode: str, bias: str = 'auto', cameras=('cam0', 'cam1'), acc_scale: float = 1.0) -> str:
    c = calibration(seq, split)
    b, nb, rb = acc_bias(seq, split, c['imu0']['gravity_magnitude']) if bias == 'auto' else (np.zeros(3), 0, 0.0)
    cams = []
    for k in cameras:
        e = c[k]
        assert e['model'] == 'PINHOLE', e['model']
        fx, fy, cx, cy = e['params']
        w, h = e['resolution']['width'], e['resolution']['height']
        cams.append(f"""     - {{T_SC:
        [ {rows(T_of(e['T_b_s']), '          ')}],
        image_dimension: [{w}, {h}],
        distortion_coefficients: [0.0, 0.0, 0.0, 0.0],
        distortion_type: radialtangential,
        focal_length: [{fx:.12g}, {fy:.12g}],
        principal_point: [{cx:.12g}, {cy:.12g}],
        cam_model: pinhole,
        camera_type: gray,
        mapping: false,
        mapping_rectification: true,
        slam_use: okvis}}""")
    imu = c['imu0']
    assert np.allclose(T_of(imu['T_b_s']), np.eye(4)), 'the body frame must be the IMU frame'
    lc = 'true' if mode == 'lc' else 'false'
    return f"""%YAML:1.0
# OKVIS2-X on LaMAria {split}/{seq}, mode {mode} (written by scripts/lamaria/okvis_config.py; do not edit)
# accelerometer bias a0: {bias}; quiet windows {nb}, residual rms {rb:.4f} m/s2
cameras:
{chr(10).join(cams)}

camera_parameters:
    timestamp_tolerance: 0.005
    sync_cameras: [{', '.join(str(i) for i in range(len(cams)))}]
    image_delay: 0.0
    online_calibration:
        do_extrinsics: false
        do_extrinsics_final_ba: false
        sigma_r: 0.01
        sigma_alpha: 0.1
        sigma_r_final_ba: 0.03
        sigma_alpha_final_ba: 0.3
    deep_stereo_indices: [0,1]
    fov_scale: 1.0

imu_parameters:
    use: true
    a_max: {imu['acc_saturation_max']:.6g}
    g_max: {imu['gyro_saturation_max']:.6g}
    sigma_g_c: 0.0016
    sigma_a_c: 0.028
    sigma_bg: 0.03
    sigma_ba: 0.1
    sigma_gw_c: 0.00022
    sigma_aw_c: 0.002
    g: {imu['gravity_magnitude']:.6g}
    g0: [ 0.0, 0.0, 0.0 ]
    a0: [ {b[0]:.5f}, {b[1]:.5f}, {b[2]:.5f} ]
    s_a: [ {acc_scale:.6g}, {acc_scale:.6g}, {acc_scale:.6g} ]
    T_BS:
        [1.0000, 0.0000, 0.0000, 0.0000,
         0.0000, 1.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 1.0000, 0.0000,
         0.0000, 0.0000, 0.0000, 1.0000]

frontend_parameters:
    detection_threshold: 34.0
    absolute_threshold: 10.0
    matching_threshold: 60.0
    octaves: 0
    max_num_keypoints: 1000
    keyframe_overlap: 0.62
    use_cnn: false
    parallelise_detection: true
    num_matching_threads: 4

estimator_parameters:
    num_keyframes: 5
    num_loop_closure_frames: 5
    num_imu_frames: 3
    do_loop_closures: {lc}
    do_final_ba: false
    enforce_realtime: false
    realtime_min_iterations: 3
    realtime_max_iterations: 10
    realtime_time_limit: 0.035
    realtime_num_threads: 3
    full_graph_iterations: 15
    full_graph_num_threads: 3
    p_dbow: 0.4
    drift_percentage_heuristic: 5.0

output_parameters:
    display_topview: false
    display_matches: false
    display_overhead: false
    enable_submapping: false
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--split', default='training')
    ap.add_argument('--mode', default='vio', choices=['vio', 'lc'])
    ap.add_argument('--acc-bias', default='auto', choices=['auto', 'zero'])
    ap.add_argument('--cameras', default='cam0,cam1', help='diagnosis: a subset, e.g. cam1')
    ap.add_argument('--acc-scale', type=float, default=1.0, help='diagnosis: scale of the accelerometer samples')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    out = a.out or WORK / 'okvis' / a.seq / a.mode / 'okvis.yaml'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text(a.seq, a.split, a.mode, a.acc_bias, tuple(a.cameras.split(',')), a.acc_scale))
    print(out)


if __name__ == '__main__':
    main()
