# Image check of the best hypotheses of the geometric vote (agent "imgcheck", night 2026-11-23)

Brief: `data/work/demos/_status/brief_imgcheck.md`; rules `agent_rules_v4.md`. Progress file:
`data/work/demos/_status/imgcheck.md`. Run ids and files: `ic-`. Tune part only (204 queries); no report run.

The retrieval stays hash lookup and vote counting. The image check only scores the hypotheses (poses) that the vote
returns (the pieces agent's hypothesis files `pc-hyp-*.npz`: per query the 100 best groups by count, merged within
5 m and 10 deg). It never searches the map. It is a separate variant, reported next to the geometry-only decision.

## 1. Method

- **Drone side.** The levelled drone image at 0.25 m per pixel with the measured height above ground (cache
  `cache/img025/drone`, the image of the front-end). Strip queries: either the middle image only, or all images of the
  strip warped into the pixel grid of the middle image with the image-to-image motion of the front-end
  (`queries.chain_to`, no ground truth; option `--mosaic`).
- **Satellite side.** For a hypothesis (heading h, position t) every drone pixel q goes to the map point
  `p = R(h) q + t`; the zoom-19 tiles of the larger map (`maps/google_sat/19`) are read at p plus the georeference
  shift of the map (`sat/sat_shift.json`, the same constant that was subtracted from the map landmarks), so that the
  crop is the one of the map the engine used. ENU to tile pixels is one affine map per hypothesis (exact at three
  points; checked against `satellite.raster`: 0.09 grey levels mean difference, `tests/test_imgcheck.py`).
- **Score** (`src/ellipse_recog/aerial/imgcheck.py`). Both images in grey at 0.5 m (area resampling), Gaussian blur
  1 pixel, Sobel gradients. Three complex gradient fields: `ngc` (signed gradient), `goc` (doubled angle, magnitude
  weighted: a contrast inversion does not change it), `gou` (doubled angle, magnitude saturated at the 75th
  percentile of the image). Masked normalised correlation over all shifts up to 16 m (FFT). Per field: `peak` = the
  largest correlation within 3 m of the hypothesis; `z` = (peak - mean) / standard deviation of the correlation at
  shifts of 6-16 m (the same crop at other shifts is the reference). Strips with `--mosaic`: the fields of each image
  are computed in its own valid area and summed; the correlation is the joint normalised correlation of all images
  with one common shift.
- **Rule.** Among the N first hypotheses by count, take the one with the best image score; accept it if its score is
  above a threshold. Thresholds are fitted on one half of the tune queries (even query index) and applied to the
  other half (odd), and the reverse. Two calibrations: the brief's maximum rule (the largest score of a chosen
  wrong place on the half, queries whose true hypothesis is absent included) and the tail rule of section 2 (the
  frozen one).
- **Labels** (evaluation only): true within 10 m and 5 deg of the truth, wrong place beyond 50 m (truth: the
  `queries.npz` of the pieces run). Not-in-map control: the same queries with every hypothesis within 50 m of the truth
  removed, the first N of the rest; every acceptance is false.

## 2. Frozen rule (named 2026-11-23 21:15, before any run at 625 or 2,460 km2; not changed after)

Many score and rule variants were tried on the tune part (three fields and their mean, peak against z, the maximum
rule, the maximum rule with the not-in-map controls, a gap rule, the tail rule at three probabilities; section 3). The
field mean and the tail rule were chosen on the whole tune part after these counts were seen; only the thresholds
come from the other half. The frozen rule:

- **Score:** `mean_z` = the mean of the z values of `ngc`, `goc`, `gou` (0.5 m, blur 1 pixel, peak within 3 m, ring
  6-16 m, no rotation search). Strip queries: the middle image only (the strip mosaic is a check, section 4).
- **N = 100** first hypotheses by count. Reason: the true hypothesis falls in rank when the map grows; N = 100 keeps
  it in the list more often than N = 20, and N = 20 and N = 100 both have 0 wrong places and 0 not-in-map acceptances
  on tune at 100 km2. Cost 2.8 s per query (100 hypotheses, one thread).
- **Threshold:** the exponential tail of the scores of all wrong hypotheses (beyond 50 m), fitted above their 99th
  percentile, for a false-acceptance probability of 1e-3 per query with N wrong hypotheses:
  `thr = u + beta ln(N 0.01 / 1e-3)`. Fitted on all 204 tune queries of 100 km2: **single images 5.057, strips 4.813**
  (N = 100; u = 3.255 / 3.228, beta = 0.261 / 0.229, 20,143 / 20,191 wrong hypotheses). These numbers stay fixed for
  625 km2, 2,460 km2 and the report part. Tune counts use the half thresholds (other half): single 4.965 (even rows)
  / 5.081 (odd rows), strips 4.959 / 4.834.

## 3. Results at 100 km2 (tune part, 204 queries; hypotheses `pc-hyp-pc-tune-B5km-single-dir-g512-s{0,3}`)

Frozen rule (per-query files `results/ic-tune-B5km-single-dir-g512-s{0,3}-grad05-mean_z-tail0.001-n{5,20,100}.csv`;
each half counted with the threshold fitted on the other half). Geometry only = the decision of the same pieces run
(`results/pc-tune-B5km-single-dir-g512-s{0,3}.csv`).

| Query | N | Geometry: found (true group first) | True hypothesis in N | True scores above the best wrong of its query | Lowest true / highest wrong score | Found (even + odd) | Near | Wrong place | Not-in-map control accepted |
|---|---|---|---|---|---|---|---|---|---|
| single image | 5 | 66 (137) | 146 | 146 | 5.09 / 4.03 | 73 + 73 = **146** | 1 | **0** | **0** / 204 |
| single image | 20 | 66 (137) | 158 | 158 | 5.09 / 4.12 | 80 + 78 = **158** | 1 | **0** | **0** / 204 |
| single image | 100 | 66 (137) | 163 | 163 | 4.87 / 4.74 | 81 + 81 = **162** | 1 | **0** | **0** / 204 |
| strip of 7 (middle image) | 5 | 92 (131) | 136 | 136 | 5.28 / 4.06 | 67 + 69 = **136** | 1 | **0** | **0** / 204 |
| strip of 7 (middle image) | 20 | 92 (131) | 145 | 144 | 2.00 / 4.09 | 71 + 72 = **143** | 1 | **0** | **0** / 204 |
| strip of 7 (middle image) | 100 | 92 (131) | 145 | 144 | 2.00 / 4.48 | 71 + 72 = **143** | 1 | **0** | **0** / 204 |

- Every query that the geometry finds is also found by the image check (66 of 66, 92 of 92). The image check adds
  96 single images and 51 strips at N = 100.
- The image check finds almost every query whose true hypothesis is among the N. It misses 1 single image and
  2 strips at N = 100. The remaining loss is before the image check: the true hypothesis is not among the first 100
  in 41 single-image and 59 strip queries.
- The near answer is frame 12891 (single and strip). The engine's first group is at 1.6 m and 7.1 deg (strip 2.1 m,
  8.9 deg), image score 9.8 / 7.3. The heading is outside the 5 deg of "found"; the place is right.
- Found answers keep the error of the vote hypothesis: 1.17 m median (single), 1.33 m (strips), at most 5.3 m and
  4.8 deg. The shift at the peak of the correlation is not used to refine the pose.
- Figure `data/work/demos/aerial/fig/night/ic_sep_100km2.png`: best true score against best wrong score per query
  (N = 100, both query types).

Variants tried on the same scores (N = 100; counts with the threshold of the other half; "maximum" = the brief's rule):

| Score | Rule | Single: found / near / wrong / not-in-map accepted | Strips: found / near / wrong / not-in-map accepted |
|---|---|---|---|
| ngc_z | maximum of the chosen wrong (brief) | 163 / 1 / 1 / 15 | 143 / 1 / 1 / 2 |
| ngc_z | maximum incl. not-in-map controls | 161 / 1 / 0 / 2 | 143 / 1 / 1 / 2 |
| ngc_z | gap to another place, maximum | 163 / 1 / 1 / 21 | 143 / 1 / 2 / 5 |
| ngc_z | tail 1e-2 | 161 / 1 / 0 / 3 | 143 / 1 / 0 / 1 |
| ngc_z | tail 1e-3 | 161 / 1 / 0 / 0 | 142 / 1 / 0 / 0 |
| ngc_z | tail 1e-4 | 159 / 1 / 0 / 0 | 140 / 1 / 0 / 0 |
| ngc_peak | maximum of the chosen wrong (brief) | 162 / 2 / 1 / 6 | 144 / 1 / 2 / 7 |
| ngc_peak | maximum incl. not-in-map controls | 161 / 1 / 0 / 1 | 143 / 1 / 0 / 1 |
| goc_z | maximum of the chosen wrong (brief) | 162 / 1 / 1 / 8 | 141 / 1 / 3 / 13 |
| goc_z | maximum incl. not-in-map controls | 159 / 1 / 0 / 1 | 140 / 1 / 0 / 3 |
| goc_z | gap to another place, maximum | 159 / 1 / 1 / 9 | 141 / 1 / 2 / 13 |
| goc_z | tail 1e-2 | 159 / 1 / 0 / 0 | 141 / 1 / 0 / 5 |
| goc_z | tail 1e-3 | 159 / 1 / 0 / 0 | 139 / 1 / 0 / 0 |
| goc_z | tail 1e-4 | 157 / 1 / 0 / 0 | 137 / 1 / 0 / 0 |
| goc_peak | maximum of the chosen wrong (brief) | 160 / 2 / 1 / 3 | 138 / 1 / 1 / 3 |
| goc_peak | maximum incl. not-in-map controls | 159 / 2 / 0 / 1 | 138 / 0 / 0 / 1 |
| gou_z | maximum of the chosen wrong (brief) | 163 / 1 / 3 / 19 | 143 / 1 / 2 / 8 |
| gou_z | maximum incl. not-in-map controls | 162 / 1 / 0 / 1 | 141 / 1 / 1 / 3 |
| gou_z | gap to another place, maximum | 162 / 1 / 5 / 29 | 141 / 1 / 3 / 13 |
| gou_z | tail 1e-2 | 162 / 1 / 0 / 0 | 143 / 1 / 1 / 2 |
| gou_z | tail 1e-3 | 159 / 1 / 0 / 0 | 140 / 1 / 0 / 0 |
| gou_z | tail 1e-4 | 156 / 1 / 0 / 0 | 138 / 1 / 0 / 0 |
| gou_peak | maximum of the chosen wrong (brief) | 160 / 2 / 3 / 8 | 142 / 1 / 1 / 2 |
| gou_peak | maximum incl. not-in-map controls | 160 / 1 / 3 / 7 | 142 / 1 / 0 / 1 |
| mean_z | maximum of the chosen wrong (brief) | 163 / 1 / 1 / 7 | 144 / 2 / 1 / 5 |
| mean_z | maximum incl. not-in-map controls | 163 / 1 / 0 / 2 | 143 / 1 / 1 / 2 |
| mean_z | tail 1e-2 | 163 / 1 / 0 / 2 | 143 / 1 / 1 / 1 |
| **mean_z** | **tail 1e-3 (frozen)** | **162 / 1 / 0 / 0** | **143 / 1 / 0 / 0** |
| mean_z | tail 1e-4 | 161 / 1 / 0 / 0 | 141 / 1 / 0 / 0 |

- The **maximum rule** of the brief leaves 1-3 wrong places and 2-29 not-in-map acceptances on the counted half.
  The reason is statistical. The threshold is the largest of about 20 chosen wrong scores of one half (the queries
  whose true hypothesis is absent). The not-in-map control has 102 such draws per half, so the largest of them is
  likely to be above the threshold. Adding the controls of the calibration half (`-cn`) lowers the acceptances to
  1-3; a margin above the maximum is needed.
- The **tail rule** models the scores of single wrong hypotheses (about 10,000 per half; exponential above the 99th
  percentile: u = 3.25, mean excess 0.26 for `mean_z`). It sets the threshold for a stated false-acceptance
  probability per query. With 1e-3 it gives 0 wrong and 0 not-in-map acceptances for every field; 1e-4 loses 1-3
  found queries more.
- `mean_z` finds as many as or more than the best single field in the tail rows.
- The **gap rule** (best score minus the best score at another place) is worse: a true place with a low score also
  has a small gap.

## 4. Checks at 100 km2: strip mosaic and hard cases (tune)

**Strip mosaic** (`--mosaic`, run `ic-tune-B5km-single-dir-g512-s3-grad05mos`; not part of the frozen rule). All 7
images of the strip in the grid of the middle image, joint correlation. With its own tail thresholds (1e-3, other
half): found 136 / 143 / 143 at N = 5 / 20 / 100, 0 wrong place, 0 not-in-map acceptances: the same queries as with the
middle image alone. The true score rises a little (median 14.4 -> 15.0; higher in 103 of 145 queries), the best wrong
score does not (median 3.30 -> 3.24). Cost 34.7 ms against 27.4 ms per hypothesis. Result: no gain in counts; the
middle image is enough.

**Hard cases** (frozen rule, N = 100; pictures checked by eye on this machine only):

- The misses with the true hypothesis among the 100 are pose errors of the hypothesis, not image failures: single
  frame 6066 (true hypothesis at 2.4 m and 3.9 deg, rank 34; score 4.87 against the threshold 4.97; garden and trees
  changed since the satellite image, and the crop is visibly turned), strips 766 (5.6 m, 1.1 deg; score 4.08) and
  12741 (5.8 m, 3.2 deg; score 2.00: the road in the crop is about 6 m off). The peak search covers 3 m and no
  rotation. A search over heading and a larger shift could recover them (at most 1 + 2 queries here); not done.
- The highest wrong scores: 4.74 (single frame 1716, a village image against a bare slope with dark dots 2.1 km
  away) and 4.48 (strip frame 1116). They are the noise tail of the correlation (no similar structure by eye), below
  the threshold by 0.3.
