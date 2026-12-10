# Validation of the BEVPlace++ forest trainings (written by bev_forest_train.py summary)

| run | set | start | lr | epochs done | epoch 0 | best epoch | best recall@1 | last | GPU min |
|---|---|---|---|---|---|---|---|---|---|
| df_kitti_1e-4 | df | kitti | 0.0001 | 40 | 82.51 (151 of 183) | 20 | 96.17 | 93.99 | 37 |
| df_kitti_1e-5 | df | kitti | 1e-05 | 40 | 82.51 (151 of 183) | 6 | 95.08 | 93.44 | 39 |
| df_random_1e-4 | df | random | 0.0001 | 40 | 79.23 (145 of 183) | 39 | 88.52 | 88.52 | 37 |
| wp_kitti_1e-4 | wp | kitti | 0.0001 | 40 | 36.13 (3966 of 10978) | 39 | 93.80 | 92.77 | 117 |
| wp_kitti_1e-5 | wp | kitti | 1e-05 | 40 | 36.13 (3966 of 10978) | 39 | 89.52 | 86.03 | 117 |
| wp_random_1e-4 | wp | random | 0.0001 | 40 | 24.73 (2715 of 10978) | 39 | 87.56 | 84.76 | 116 |

Choice per set (highest recall@1; a tie goes to the earlier epoch, then to the run name in order):

- df: run df_kitti_1e-4, epoch 20, recall@1 96.17
- wp: run wp_kitti_1e-4, epoch 39, recall@1 93.80
