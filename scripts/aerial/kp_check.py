"""Check of kp_learned.py: the keypoint coordinate range of each learned detector on one drone image (pixels)."""
import glob
import os
import sys

import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kp_learned import IMG, Detector  # noqa: E402

png = sorted(glob.glob(f'{IMG}/drone/*.png'))[0]
img = cv2.imread(png)
for n in sys.argv[1:] or ['dedode2', 'aliked', 'disk', 'xfeat']:
    d = Detector(n, torch.device('cuda'))
    xy, s = d(img)
    print(n, img.shape, xy.shape, xy.min(0) if len(xy) else None, xy.max(0) if len(xy) else None, s[:3], flush=True)
