"""OKVIS2-X configurations of the comparison with the colleague's Aria configuration (docs/lamaria_colcfg.md).

  colcfg_config.py <sequence> <C1|C2|C3|C4> --out FILE

Source: data/work/demos/lamaria_colcfg/okvis_colleague_aria.yaml (verbatim copy of the colleague's file; not edited).
  C1: his file. Changes: display_matches false; the camera block written again with the sequence's own intrinsics
      and image size (identical to his on the device of sequence_2_11; the device of sequence_1_19, R_10_hard and
      sequence_1_20 has other intrinsics and image sizes, so his values cannot be used there), his active T_SC on
      every sequence, and the keys the binary needs (KEYS_ADDED).
  C2: C1 with our extrinsics (T_b_s of the sequence's calibration; on the first device these are his commented-out
      values), online calibration as in C1.
  C3: C1 with online calibration off (his extrinsics fixed; also off in the final BA).
  C4: ours (okvis_config.py, mode lc) with only his IMU values (imu_parameters of his file, a0 zero).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import okvis_config as K  # noqa: E402

COL = K.MAIN / 'data' / 'work' / 'demos' / 'lamaria_colcfg'
SRC = COL / 'okvis_colleague_aria.yaml'

HIS_T_SC = [np.array([[0.978789098283265, 0.204422851999772, 0.0135350900297133, 0.0153907721316816],
                      [0.0667975510262283, -0.25597849848619, -0.964371865770489, -0.107295999621384],
                      [-0.193674955166463, 0.944820779774151, -0.264203909600584, 0.0747787239328068],
                      [0, 0, 0, 1]]),
            np.array([[0.986836875197611, 0.023138794348759, -0.160054921655975, -0.00324602508333671],
                      [0.0239070472544728, -0.999710049673774, 0.00287570388498186, -0.0024164847014796],
                      [-0.159941973358424, -0.00666429121118947, -0.987103921773623, -0.00489096889871455],
                      [0, 0, 0, 1]])]

# keys not in his file that the binary needs (each one recorded in docs/lamaria_colcfg.md)
KEYS_ADDED = {'camera': ['cam_model: pinhole'], 'imu_parameters': ['s_a: [1.0, 1.0, 1.0]'],
              'output_parameters': ['display_topview: false', 'enable_submapping: false']}


def sub1(pat: str, rep: str, s: str) -> str:
    out, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (pat, n)
    return out


def rows17(T: np.ndarray) -> str:
    return ',\n       '.join(', '.join(f'{v:.17g}' for v in r) for r in T)


def camera_block(seq: str, ours: bool) -> str:
    c = K.calibration(seq)
    cams = []
    for i, k in enumerate(('cam0', 'cam1')):
        e = c[k]
        fx, fy, cx, cy = e['params']
        w, h = e['resolution']['width'], e['resolution']['height']
        T = K.T_of(e['T_b_s']) if ours else HIS_T_SC[i]
        extra = ''.join(f',\n      {x}' for x in KEYS_ADDED['camera'])
        cams.append(f"""  - {{T_SC:
      [{rows17(T)}],
      image_dimension: [{w}, {h}],
      distortion_coefficients: [0.0, 0.0, 0.0, 0.0],
      distortion_type: radialtangential,
      focal_length: [{fx:.16g}, {fy:.16g}],
      principal_point: [{cx:.16g}, {cy:.16g}],
      camera_type: gray{extra},
      slam_use: okvis}}""")
    return 'cameras:\n' + '\n'.join(cams) + '\n'


def his(seq: str, cfg: str) -> str:
    s = SRC.read_text()
    i, j = s.index('cameras:'), s.index('# additional camera parameters')
    s = s[:i] + camera_block(seq, ours=(cfg == 'C2')) + '\n' + s[j:]
    s = sub1(r'^(\s*display_matches:\s*)true', r'\1false', s)
    s = sub1(r'^(\s*g0:.*\n)', r'\1  ' + KEYS_ADDED['imu_parameters'][0] + '   # added (required by the binary)\n', s)
    s = sub1(r'^(\s*display_overhead:.*\n)',
             r'\1' + ''.join(f'  {x}   # added (required by the binary)\n' for x in KEYS_ADDED['output_parameters']), s)
    if cfg == 'C3':
        s = sub1(r'^(\s*do_extrinsics:\s*)true', r'\1false', s)
        s = sub1(r'^(\s*do_extrinsics_final_ba:\s*)true', r'\1false', s)
    head = f'# {cfg} on LaMAria training/{seq} (written by scripts/lamaria/colcfg_config.py from {SRC.name}; do not edit)\n'
    return s.replace('%YAML:1.0\n', '%YAML:1.0\n' + head, 1)


def his_imu() -> dict:
    s = SRC.read_text()
    blk = s[s.index('imu_parameters:'):s.index('# frontend')]
    out = {}
    for k in ('a_max', 'g_max', 'sigma_g_c', 'sigma_a_c', 'sigma_bg', 'sigma_ba', 'sigma_gw_c', 'sigma_aw_c', 'g'):
        out[k] = re.search(rf'^\s*{k}:\s*([-0-9.eE]+)', blk, re.M).group(1)
    return out


def c4(seq: str) -> str:
    s = K.text(seq, 'training', 'lc', bias='zero')
    for k, v in his_imu().items():
        s = sub1(rf'^(    {k}:\s*)[-0-9.eE]+\s*$', rf'\g<1>{v}', s)
    return s.replace('(written by scripts/lamaria/okvis_config.py; do not edit)',
                     '(C4: okvis_config.py with the IMU values of the colleague, written by colcfg_config.py)', 1)


# GNSS rows (docs/lamaria_gnssokvis.md): G0 = C1 run with the GNSS build (GPS off; reproduction check), G1 / G2 = C1 with
# the GPS back-end on (fixes written by gnss_prep.py in the "cartesian" format; G1 sigma from the accuracy column, G2
# fixed sigma). Antenna lever arm r_SA zero. robust_gps_init true and yaw_error_threshold 1.0 as in OKVIS2-X's
# config/gvins/okvis2.yaml (the low-grade receiver example). G3 = G2 (same fixes and sigma) with robust_gps_init false.
GPS_BLOCK = '''
gps_parameters:   # added by colcfg_config.py (GNSS rows)
  data_type: cartesian
  r_SA: [0.0, 0.0, 0.0]
  yaw_error_threshold: 1.0
  robust_gps_init: true
'''


def text(seq: str, cfg: str) -> str:
    if cfg in ('G0', 'G1', 'G2', 'G3') or cfg[:2] in ('G4', 'G5'):   # G4*, G5*: map-vote positions (vote_prep.py)
        s = his(seq, 'C1').replace('# C1 on LaMAria', f'# {cfg} (= C1{"" if cfg == "G0" else " + GNSS"}) on LaMAria', 1)
        if cfg == 'G0':
            return s
        g = GPS_BLOCK if cfg != 'G3' else GPS_BLOCK.replace('robust_gps_init: true', 'robust_gps_init: false')
        return s.rstrip('\n') + '\n' + g
    return c4(seq) if cfg == 'C4' else his(seq, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('cfg')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text(a.seq, a.cfg))
    print(a.out)


if __name__ == '__main__':
    main()
