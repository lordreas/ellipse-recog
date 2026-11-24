# Image check of the best hypotheses of the geometric vote (agent "imgcheck", night 2026-11-23)

Brief: `data/work/demos/_status/brief_imgcheck.md`; rules `agent_rules_v4.md`. Progress file:
`data/work/demos/_status/imgcheck.md`. Run ids and files: `ic-`. Tune part only (204 queries); no report run.

The retrieval stays hash lookup and vote counting. The image check only scores the hypotheses (poses) that the vote
returns (the pieces agent's hypothesis files `pc-hyp-*.npz`: per query the 100 best groups by count, merged within
5 m and 10 deg). It never searches the map. It is a separate variant, reported next to the geometry-only decision.

**Summary (tune part).** A gradient correlation between the drone image and the satellite crop at the hypothesis pose
(no learned model, no GPU needed) accepts the true hypothesis whenever the vote puts it among the first N, and
accepts no wrong place, at 100, 625 and 2,460 km2 with thresholds frozen at 100 km2:

| Map (tune) | Query | N | Geometry only: found | True in N | Image check: found | Wrong place | Control queries accepted |
|---|---|---|---|---|---|---|---|
| 100 km2 | single / strip | 100 | 66 / 92 | 163 / 145 | 162 / 143 | 0 / 0 | 0 / 0 (own control) |
| 625 km2, first pass | single / strip | 100 | 28 / 64 | 151 / 143 | 151 / 143 | 0 / 0 | 0 / 1 |
| 625 km2, second pass | single / strip | 300 | 21 / 19 | 162 / 168 | 162 / 168 | 0 / 0 | 0 / 0 |
| 2,460 km2, first pass | single / strip | 100 | 21 / 43 | 143 / 135 | 143 / 135 | 0 / 0 | 0 / 0 |
| 2,460 km2, first pass | single / strip | 300 | 21 / 43 | 148 / 138 | 148 / 138 | 0 / 0 | 0 / 1 |
| 2,460 km2, first pass | single | 1,000 | 21 | 153 | 153 | 0 | 0 |

The two control acceptances are village streets in the same direction as the query's street (strips 5866 and
5966); a RoMa v2 second stage (frozen, section 8) refuses both and costs 0-7 true acceptances per row. Near answers
(1 per row, frame 12891, heading 7-9 deg from the truth) are not counted as found or wrong.

**Report part** (203 queries, run once with the fixed protocol of section 12; section 13), gradient rule, N = 100 / 300:

| Map | Query | Geometry only: found | True in N | Image check: found | Wrong place | Control queries accepted |
|---|---|---|---|---|---|---|
| 100 km2 | single image | 39 | 97 / 97 | 94 / 94 | 0 / 0 | 0 / 0 |
| 625 km2 | single image | 10 | 90 / 96 | 88 / 92 | 0 / 0 | 0 / 0 |
| 2,460 km2 | single image | 8 | 93 / 97 | 93 / 97 | 0 / 0 | 0 / 0 |
| 100 km2 | strip of 7 | 60 | 128 / 129 | 113 / 113 | 0 / 0 | 0 / 0 |
| 625 km2 | strip of 7 | 12 | 115 / 122 | 112 / 116 | 0 / 0 | 0 / 0 |
| 2,460 km2 | strip of 7 | 5 | 109 / 117 | 107 / 113 | 0 / 0 | 0 / 0 |

The misses with the true hypothesis among the N are pose errors of the vote hypothesis (2.4-9.2 m), more frequent
in the report strips than on tune.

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

## 5. 625 km2 with the frozen rule and the thresholds of 100 km2 unchanged (tune part)

Hypothesis files of the pieces agent (25 pieces of 5 km, direction on, 512 bins): the per-piece variant
`pc-hyp-pc-tune-B12.5km-P5-dir-g512-s{0,3}` (main result) and the global-choose variant `...-g512gc-s{0,3}`
(comparison); their not-in-map controls `...-s{0,3}-nim` (the map without the piece of the flight area: every
hypothesis is wrong). Thresholds: the frozen ones (single 5.057, strips 4.813 at N = 100; 4.275 / 4.126 at N = 5,
4.637 / 4.443 at N = 20). Files `results/ic-tune-B12.5km-P5-dir-g512[gc]-s{0,3}[-nim]-grad05-mean_z-thrall-n{5,20,100}.csv`
(`-thrhalf`: the half thresholds of 100 km2; same counts in every row).

| Hypotheses | Query | N | Geometry: found (true first) | True in N | Found | Near | Wrong place | Own not-in-map control accepted | Pieces agent's not-in-map control accepted |
|---|---|---|---|---|---|---|---|---|---|
| per piece | single image | 5 | 28 (109) | 129 | **129** | 0 | **0** | 0 / 204 | 0 / 204 |
| per piece | single image | 20 | 28 (109) | 146 | **146** | 1 | **0** | 0 / 204 | 0 / 204 |
| per piece | single image | 100 | 28 (109) | 151 | **151** | 1 | **0** | **0** / 204 | **0** / 204 |
| per piece | strip of 7 | 5 | 64 (118) | 128 | **128** | 0 | **0** | 0 / 204 | 0 / 204 |
| per piece | strip of 7 | 20 | 64 (118) | 136 | **136** | 1 | **0** | 0 / 204 | 0 / 204 |
| per piece | strip of 7 | 100 | 64 (118) | 143 | **143** | 1 | **0** | **1** / 204 | **1** / 204 |
| global choose | single image | 5 | 41 (108) | 128 | 128 | 1 | 0 | 0 / 204 | 0 / 204 |
| global choose | single image | 20 | 41 (108) | 132 | 132 | 1 | 0 | 0 / 204 | 0 / 204 |
| global choose | single image | 100 | 41 (108) | 142 | 141 | 1 | 0 | 0 / 204 | 0 / 204 |
| global choose | strip of 7 | 5 | 74 (103) | 111 | 111 | 1 | 0 | 0 / 204 | 0 / 204 |
| global choose | strip of 7 | 20 | 74 (103) | 116 | 116 | 1 | 0 | 0 / 204 | 0 / 204 |
| global choose | strip of 7 | 100 | 74 (103) | 120 | 120 | 1 | 0 | 0 / 204 | 0 / 204 |

- **The thresholds hold.** With the per-piece hypotheses the image check finds every query whose true hypothesis is
  among the N (151 single images and 143 strips at N = 100, against 28 and 64 found by the geometry alone), with 0
  wrong places.
- **One false acceptance in the strip controls** (the same hypothesis in both controls): strip frame 5866, a
  hypothesis 12.5 km away (rank 43 by count in the in-map list, 39 in the pieces agent's control), mean z 5.25
  against the strip threshold 4.81 (the single-image threshold 5.06 is also below it). By eye: a village street in
  the same direction with houses on both sides; the road edges and the roof rows give the correlation. In the in-map
  run the true hypothesis of this query scores 18.3 and is chosen, so the in-map count is not affected. The strip
  mosaic lowers the score of this hypothesis to 4.86 (true 17.9): not a clear separation either. At N = 5 and 20 it is
  not in the list (largest control score 3.80 and 4.13).
- **The tail of the wrong scores does not move with the map size** (mean z, all wrong hypotheses of a run, N = 100):

| Run | Wrong hypotheses | 99th percentile u | Mean excess beta | 99.9th percentile | Largest | Threshold the run would fit itself | Wrong hypotheses above 5.057 / 4.813 |
|---|---|---|---|---|---|---|---|
| 100 km2 single | 20,143 | 3.25 | 0.261 | 3.83 | 4.74 | 5.06 | 0 / 0 |
| 100 km2 strips | 20,191 | 3.23 | 0.229 | 3.77 | 4.48 | 4.81 | 0 / 0 |
| 625 km2 per piece, single | 20,227 | 3.10 | 0.252 | 3.63 | 4.32 | 4.84 | 0 / 0 |
| 625 km2 per piece, strips | 20,223 | 3.11 | 0.295 | 3.83 | 5.25 | 5.15 | 1 / 1 |
| 625 km2 per piece, single, pieces control | 20,400 | 3.08 | 0.238 | 3.60 | 4.32 | 4.72 | 0 / 0 |
| 625 km2 per piece, strips, pieces control | 20,400 | 3.06 | 0.289 | 3.78 | 5.25 | 5.05 | 1 / 1 |
| 625 km2 global choose, single | 20,241 | 3.16 | 0.275 | 3.79 | 4.49 | 5.07 | 0 / 0 |
| 625 km2 global choose, strips | 20,264 | 3.17 | 0.255 | 3.79 | 4.28 | 4.93 | 0 / 0 |
| 625 km2 global choose, single, pieces control | 20,400 | 3.15 | 0.279 | 3.80 | 4.49 | 5.07 | 0 / 0 |
| 625 km2 global choose, strips, pieces control | 20,400 | 3.15 | 0.261 | 3.80 | 4.28 | 4.95 | 0 / 0 |

  The only wrong scores above a frozen threshold are the frame-5866 hypothesis (in both per-piece strip files). Without
  it the largest wrong score of all 625 km2 runs is 4.50. The image score of one hypothesis depends on the drone image and on the satellite crop
  only, not on the map size; what grows with the map is the chance that a structured look-alike (a street in the
  same direction) is among the N hypotheses. One such case in about 180,000 wrong hypotheses at 625 km2.
- **N = 20 against N = 100 at 625 km2** (per piece): N = 20 loses 5 single images (146 against 151) and 7 strips (136
  against 143) and has no false acceptance; N = 100 costs 5 times more time.

### 5.1 625 km2, second pass of the pieces agent (dense count set; strips with query cap 4,096)

Lists `pc-hyp1000-pc-tune-B12.5km-P5-dircd12k-g512-s0` (single images) and `...-dircd12kq4k-g512-s3` (strips) with
their controls `-nim`, scored with the GPU scorer at N = 300 (the first 300 of the 1,000-lists); thresholds unchanged
(the frozen N = 100 values at every N). Files `results/ic-h1000-tune-B12.5km-P5-dircd12k[q4k]-g512-s{0,3}[-nim]-gpu05-mean_z-thrall100-n{100,300}.csv`.

| Query | N | Geometry found | True in N (oracle) | Found | Near | Wrong place | Own control accepted | Pieces agent's control accepted | With the RoMa stage: found / wrong / control accepted |
|---|---|---|---|---|---|---|---|---|---|
| single image | 100 | 21 | 154 | **154** | 1 | **0** | 0 | 0 | 148 / 0 / 0 |
| single image | 300 | 21 | 162 | **162** | 1 | **0** | 0 | 0 | 156 / 0 / 0 |
| strip of 7 | 100 | 19 | 162 | **162** | 0 | **0** | 0 | 0 | 162 / 0 / 0 |
| strip of 7 | 300 | 19 | 168 | **168** | 1 | **0** | 0 | 0 | 168 / 0 / 0 |

- Found = true in N in every row, 0 wrong places, 0 control acceptances (204 queries x 4 controls). The tail formula
  thresholds for N = 300 (5.34 / 5.07) would lose 1 single image and 1 strip.
- Tail of the wrong scores at N = 300 (about 61,000 wrong hypotheses per run): u 2.92-3.06, beta 0.24-0.27, largest
  4.66 (single), 4.39 (strips); no wrong hypothesis above a frozen threshold.
- RoMa stage: 6 single images refused at both N (frames where RoMa finds no matches), no strip refused (smallest n3
  of a true strip acceptance 25); the 408 control look-alikes have n3 6 at most.
- The first RoMa pass on these lists reused the outputs of the 2,460 km2 lists for 393 pairs with equal names (the
  pair name had no run key); those results were discarded, the files of that pass removed, and the stage was run
  again with a run key in every pair name (`ic_roma_h1000.sh`). The numbers above are from the second run.

### 5.2 Look-ahead (tune): 625 km2, single images, lookup tolerance 2.5 m, dense count set

A look ahead at a candidate list of the pieces agent, not part of the report variant:
`bash scripts/aerial/ic_protocol.sh tune-B12.5km-P5-dircd12k-h25-g512-s0` (control `...-s0-nim`), table
`imgcheck/protocol_tune-B12.5km-P5-dircd12k-h25-g512-s0.md`.

| Query | N | Geometry found | True in N (oracle) | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted |
|---|---|---|---|---|---|
| single image | 100 | 24 | 162 | 160 / 0 / 0 / 0 (0) | 154 / 0 / 0 / 0 |
| single image | 300 | 24 | 167 | 165 / 1 / 0 / 0 (0) | 160 / 1 / 0 / 0 |

Against the 2 m tolerance list of section 5.1 (154 / 162 found): 6 / 3 more found, 0 wrong, 0 control acceptances.

## 6. 2,460 km2 with the frozen rule and the thresholds of 100 km2 unchanged (tune part)

Hypothesis files of the pieces agent: 100 pieces of 5 km with 200 m overlap, direction on, 512 bins per piece, the
100 best merged hypotheses by count (`pc-hyp-pc-tune-B24.8km-P5o200-dir-g512-s{0,3}`). Control: the 4 pieces of the
flight area left out (2,360 km2 of map; no other piece holds a landmark within 3.8 km of the flight box;
`...-s{0,3}-nim`). Files `results/ic-tune-B24.8km-P5o200-dir-g512-s{0,3}[-nim]-grad05-mean_z-thrall-n{5,20,100}.csv`
(`-thrhalf`: the half thresholds; same counts in every row).

| Query | N | Geometry: found (true first) | True in N (pieces agent's oracle) | Found | Near | Wrong place | Own control accepted | Pieces agent's control accepted |
|---|---|---|---|---|---|---|---|---|
| single image | 5 | 21 (93) | 104 | **104** | 0 | **0** | 0 / 204 | **0** / 204 |
| single image | 20 | 21 (93) | 122 | **122** | 1 | **0** | 0 / 204 | **0** / 204 |
| single image | 100 | 21 (93) | 143 | **143** | 1 | **0** | 0 / 204 | **0** / 204 |
| strip of 7 | 5 | 43 (115) | 121 | **121** | 0 | **0** | 0 / 204 | **0** / 204 |
| strip of 7 | 20 | 43 (115) | 126 | **126** | 0 | **0** | 0 / 204 | **0** / 204 |
| strip of 7 | 100 | 43 (115) | 135 | **135** | 1 | **0** | 0 / 204 | **0** / 204 |

- **Found = true in N in every row:** the image check accepts the true hypothesis of every query in which the vote
  puts it among the first N, and accepts nothing else (0 wrong places, 0 acceptances in 4 x 204 control queries).
  Against the geometry-only rule: 143 against 21 single images, 135 against 43 strips (N = 100).
- The near answer is frame 12891 again (heading 7-9 deg off, the place right).
- Figure `data/work/demos/aerial/fig/night/ic_sep_2460km2.png`: best true score against best wrong score per query
  (N = 100, single images and strips; threshold line 5.06).
- **Tail of the wrong scores** (mean z, all wrong hypotheses, N = 100) against 100 and 625 km2:

| Run | Wrong hypotheses | 99th percentile u | Mean excess beta | 99.9th percentile | Largest | Threshold the run would fit itself | Above the frozen thresholds |
|---|---|---|---|---|---|---|---|
| 100 km2 single / strips | 20,143 / 20,191 | 3.25 / 3.23 | 0.261 / 0.229 | 3.83 / 3.77 | 4.74 / 4.48 | 5.06 / 4.81 | 0 / 0 |
| 625 km2 per piece single / strips | 20,227 / 20,223 | 3.10 / 3.11 | 0.252 / 0.295 | 3.63 / 3.83 | 4.32 / 5.25 | 4.84 / 5.15 | 0 / 1 |
| 2,460 km2 single / strips | 20,252 / 20,250 | 3.11 / 3.09 | 0.248 / 0.254 | 3.68 / 3.64 | 4.39 / 4.43 | 4.82 / 4.85 | 0 / 0 |
| 2,460 km2 control single / strips | 20,400 / 20,400 | 3.11 / 3.08 | 0.247 / 0.255 | 3.68 / 3.64 | 4.39 / 4.43 | 4.81 / 4.84 | 0 / 0 |

  The tail does not grow with the map: the largest wrong score at 2,460 km2 is 4.39 / 4.43, 0.67 / 0.38 below the
  frozen thresholds. The frame-5866 look-alike of 625 km2 is not among the 100 hypotheses of that strip at 2,460 km2.
- **N:** N = 20 loses 21 single images and 9 strips against N = 100 (122 / 126 against 143 / 135), with no false
  acceptance in either.
- Time at 2,460 km2: 27.5-28.4 ms per hypothesis, 2.8 s per query at N = 100 (one thread, under load); host peak
  157 MB.

### 6.1 Longer lists at 2,460 km2 (first pass, 1,000 hypotheses per query; GPU scorer)

Lists `pc-hyp1000-pc-tune-B24.8km-P5o200-dir-g512-s{0,3}[-nim]` (the first 100 are the lists of section 6). Scores
with the GPU scorer (section 7): single images and their control at N = 1,000, strips and their control at N = 300
(the lead limited N to 300 to keep the GPU free for the pieces agent). Thresholds unchanged: the frozen N = 100
values (single 5.057, strips 4.813) at every N. The tail rule was calibrated for 1e-3 false acceptances per query
with 100 wrong hypotheses; with N wrong hypotheses the expected rate is N / 100 x 1e-3 per query, i.e. 0.2 / 0.6 / 2.0
per 204 control queries at N = 100 / 300 / 1,000. For information: the tail formula at that N (same u and beta)
would give 5.34 / 5.66 (single, N = 300 / 1,000) and 5.07 (strips, N = 300). Files
`results/ic-h1000-tune-B24.8km-P5o200-dir-g512-s{0,3}[-nim]-gpu05-mean_z-thrall100-n{100,300,1000}.csv`
(`-thrformula`: the formula thresholds).

| Query | N | True in N (oracle) | Found | Near | Wrong place | Own control accepted | Pieces agent's control accepted | With the RoMa stage: found / wrong / control accepted |
|---|---|---|---|---|---|---|---|---|
| single image | 100 | 143 | **143** | 1 | **0** | 0 | 0 | 139 / 0 / 0 |
| single image | 300 | 148 | **148** | 1 | **0** | 0 | 0 | 144 / 0 / 0 |
| single image | 1,000 | 153 | **153** | 1 | **0** | 0 | 0 | not run |
| strip of 7 | 100 | 135 | **135** | 1 | **0** | 0 | 0 | 132 / 0 / 0 |
| strip of 7 | 300 | 138 | **138** | 1 | **0** | **1** | **1** | 135 / 0 / **0** |

- **Found = true in N at every N**, with 0 wrong places. N = 300 adds 5 single images and 3 strips, N = 1,000 another
  5 single images.
- **One control acceptance at N = 300** (strips; the same hypothesis in both controls): strip frame 5966, a
  hypothesis 17.5 km away at rank 269-276 by count, mean z 5.02 against 4.81. The tail formula threshold for N = 300
  (5.07) would refuse it; the frozen N = 100 threshold does not. The RoMa stage refuses it (n3 = 0). In the in-map run
  the true hypothesis of 5966 scores 15.2 and is chosen.
- **Single images at N = 1,000:** 0 control acceptances among 204,000 wrong hypotheses (largest mean z 4.60, model
  expectation 2.0 acceptances). Strips at N = 300: 61,200 wrong hypotheses, largest 5.02 (frame 5966), then below 4.8.
- **Tail** (all wrong hypotheses of the run): single N = 1,000: u 3.09, beta 0.255, largest 4.60; strips N = 300:
  u 3.11, beta 0.257, largest 5.02. The same as at N = 100 and at 100 km2.
- **RoMa stage** (n3 > 16, frozen): keeps 139 / 144 single images and 132 / 135 strips at N = 100 / 300 (the losses
  are the frames of section 8), refuses the 5966 control acceptance, and lets no look-alike through (largest n3 of the
  408 control look-alikes at N = 300: 1 single, 6 strips). 214 ms per pair here (GPU shared).
- Time with the GPU scorer: 3.6 ms per hypothesis (3.6 s per query at N = 1,000, 1.1 s at N = 300).
- **Model against observation over all pieces-agent controls of the night** (every hypothesis wrong): the frozen
  thresholds were set so that one wrong hypothesis exceeds them with a probability of 1e-5. Single images: 306,000
  control hypotheses (625 km2 per piece and global choose at N = 100, 2,460 km2 at N = 1,000, 625 km2 second pass at
  N = 300), 3.1 expected above 5.057, 0 observed. Strips: 163,200 (the same runs, 2,460 km2 and the second pass at
  N = 300), 1.6 expected above 4.813, 2 observed (frames 5866 and 5966, both strips of village streets).

### 6.2 2,460 km2, second pass (dense count set), single images (tune; the protocol of section 12)

`bash scripts/aerial/ic_protocol.sh tune-B24.8km-P5o200-dircd12k-g512-s0` (control `...-s0-nim`); table
`imgcheck/protocol_tune-B24.8km-P5o200-dircd12k-g512-s0.md`. No second-pass strips at 2,460 km2 on tune.

| Query | N | Geometry found | True in N (oracle) | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted |
|---|---|---|---|---|---|
| single image | 100 | 20 | 140 | 140 / 0 / 0 / 0 (0) | 135 / 0 / 0 / 0 |
| single image | 300 | 20 | 151 | 151 / 1 / 0 / 0 (0) | 146 / 1 / 0 / 0 |

Found = true in N again; 0 wrong, 0 of 204 control queries accepted; the 204 control look-alikes have n3 8 at most.

### 6.3 Look-ahead (tune): 2,460 km2, single images, lookup tolerance 2.5 m, count order and binomial-tail order

Tune look-ahead lists of the pieces agent, not part of the report variant. Gradient rule with the frozen N = 100
threshold (5.057) at N = 100, 300 and 1,000 (for information: the tail formula threshold would be 5.344 at N = 300
and 5.658 at N = 1,000); RoMa stage on the acceptances. Scores of the first 1,000 hypotheses of the list and of its
control (`ic_runs_gpu.sh gpu05 1000`, `ic_transfer.sh` with `NS="100 300 1000"`, `ic_roma_h1000.sh`,
`IC_NS="100 300 1000" ic_protocol.py`).

Count order, 2.5 m (`tune-B24.8km-P5o200-dircd12k-h25-g512-s0`, control `-s0-nim`):

| Query | N | Geometry found | True in N (oracle) | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted |
|---|---|---|---|---|---|
| single image | 100 | 18 | 143 | 142 / 0 / 0 / 0 (0) | 138 / 0 / 0 / 0 |
| single image | 300 | 18 | 154 | 152 / 0 / 0 / 0 (0) | 148 / 0 / 0 / 0 |
| single image | 1,000 | 18 | 162 | 160 / 1 / 0 / 1 (1) | 154 / 1 / 0 / 0 |

- The control acceptance at N = 1,000: frame 6091, a hypothesis 23.9 km away at rank 809-813, mean z 5.12 (above
  5.057, below the N = 1,000 formula threshold 5.658; the tail model expects 2.0 such acceptances per 204 queries
  at N = 1,000 with the N = 100 threshold). RoMa refuses it (n3 = 0). In the in-map run the true hypothesis of 6091
  scores 15.7 and is chosen.
- With the formula thresholds: 142 / 151 / 159 found, 0 control acceptances.

Binomial-tail order (the same hypotheses ordered by the binomial tail of the count at each group's place;
`...-s0-ordnfa`, controls `...-s0-nim-ordnfa`; truth and geometry count of the base runs):

| List | N | Geometry found | True in N (oracle) | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted |
|---|---|---|---|---|---|
| 2.5 m, tail order | 100 | 18 | 158 | 156 / 0 / 0 / 0 (0) | 150 / 0 / 0 / 0 |
| 2.5 m, tail order | 300 | 18 | 166 | 164 / 1 / 0 / 0 (0) | 158 / 1 / 0 / 0 |
| 2.5 m, tail order | 1,000 | 18 | 174 | 172 / 1 / 0 / 0 (0) | 167 / 1 / 0 / 0 |
| 2 m, tail order | 100 | 20 | 152 | 152 / 1 / **1** / 1 (1) | 146 / 1 / 0 / 0 |
| 2 m, tail order | 300 | 20 | 162 | 162 / 1 / **1** / 1 (1) | 156 / 1 / 0 / 0 |
| 2 m, tail order | 1,000 | 20 | 168 | 168 / 1 / **1** / 1 (1) | 162 / 1 / 0 / 0 |

- The tail order puts more true hypotheses into the first N (2.5 m: 158 / 166 / 174 against 143 / 154 / 162), and
  the image check finds them (156 / 164 / 172).
- **The first in-map wrong place of the gradient rule on tune** (2 m, tail order, all N): frame 12141 (single image)
  has no true hypothesis in the list; a hypothesis 23.3 km away at rank 22 scores 5.138 against 5.057 and is
  accepted (the same hypothesis in the control). The tail formula thresholds for N = 300 and 1,000 (5.344 / 5.658)
  refuse it; the RoMa stage refuses it. The 2.5 m tail-order list does not accept it.
- With the formula thresholds: 2.5 m tail order 156 / 163 / 171 found, 2 m tail order 152 / 161 / 166, 0 wrong and
  0 control acceptances at N = 300 and 1,000.
- A bug of the GPU tile cache appeared on the first tail-order list: the eviction changed the dictionary while
  iterating when the least recently used entry was a missing tile (exception, no wrong value). Fixed (commit after
  aa92dd1) and the list was scored again; the runs before had not raised it, so their values are unaffected.

## 7. Cost

- **Time per hypothesis** (one thread, `nice 10`, under load; three other agents on the machine): 27.4-27.6 ms at
  100 km2, 20.0-23.2 ms at 625 km2, 27.5-28.4 ms at 2,460 km2 (median of the runs). Steps (median of 200 hypotheses at 625 km2): satellite
  crop from the tiles 5.2 ms (JPEG decode and one affine warp), area resampling to 0.5 m 3.6 ms, gradient fields
  1.6 ms, six FFTs for the correlation 10.5 ms; total 21.7 ms. Per query: N = 100 2.0-2.8 s, N = 20 0.4-0.6 s
  (scales with N; the template FFT once per query is about 20 ms). The strip mosaic: 34.7 ms per hypothesis.
- **GPU:** none. **Host memory:** 156-158 MB peak per run (one drone image, one crop and at most 256 decoded tiles
  of 192 KB in the cache).
- **GPU batch scorer** (`imgcheck.GpuScorer`, `ic_score.py --gpu`, `scripts/aerial/ic_runs_gpu.sh`; written for the
  1,000-lists): the same score in batches of 50 hypotheses on the GPU. Tiles are decoded on the CPU as before (colour
  JPEG, then grey; two threads) and kept in a GPU cache of 20,000 tiles; the crop is a bilinear gather from that
  cache (position rounded to 1/32 pixel and the value to grey levels, as OpenCV does for 8-bit images; OpenCV's
  fixed-point weights are not reproduced bit for bit); blur, Sobel, fields and the FFT correlation as on the CPU.
  Check on the 2,460 km2 single-image file (20,400 hypotheses; `scripts/aerial/ic_compare.py`, run
  `ic-scores-tune-B24.8km-P5o200-dir-g512-s0-gpu05`): mean z differs by at most 0.020 (99th percentile 0.007,
  median 0.001); the accept decision and the chosen hypothesis of the frozen rule are identical in all 204 queries
  at N = 5, 20 and 100 (104, 123, 144 accepted on both). Time 3.0 ms per hypothesis (0.3 s per query of 100,
  3.3 s per query of 1,000; two threads, GPU shared with other agents), GPU peak 4.25 GB (limit 6 GB).
- **Per km2 of map:** the image check reads the satellite tiles at query time, so the tiles are part of the map:
  zoom 19 as stored, 9.7 GB for the 731,025 tiles of the +-25 km box (about 3.9 MB per km2, against 0.88 MB per km2
  for the landmark map). Nothing is precomputed per km2. Grey at 0.5 m (what the score uses) would be 4 MB per km2
  raw; a compressed copy at that resolution was not measured.

## 8. Second stage with a dense learned matcher (RoMa v2; a separate option, the gradient rule stays as frozen)

Approved by the lead on 2026-11-23 after the look-alike of 625 km2 (section 5). **Matcher:** RoMa v2 (code MIT;
DINOv3 backbone under the DINOv3 licence, weights in the RoMa v2 checkpoint `romav2.0.1.pt`), the existing
environment `data/work/envs/romav2` used read-only, no download, setting `base` (640 x 640), bidirectional, 5,000
sampled matches; GPU through `gpu_lock.sh shared`, limit 6 GB (peak 3.3 GB). No image left the machine.
**Pair:** image A = the drone image of the query (strips: the middle image, as in the gradient rule), image B = the
colour satellite crop on the drone grid at the hypothesis pose, 16 m margin. **Score** `n3`: the number of sampled
matches with certainty >= 0.5 whose position in B is within 3 m of the position the hypothesis predicts
(`scripts/aerial/ic_roma_{prep,pairs,eval}.py`; per pair `imgcheck/roma/out/<pair>.npz`, scores
`imgcheck/roma/scores.csv`).

**Tune pairs** (1,415): positives = the accepted true hypotheses of the frozen gradient rule (N = 100) at 100 km2
and 625 km2 per piece (162 + 143 + 151 + 143 = 599); negatives = the look-alikes: per control query the wrong
hypothesis with the best gradient score among the first 100 (own control at 100 km2, the pieces agent's control at
625 km2; 4 x 204 = 816). The negatives are not accepted by the gradient rule except frame 5866; they are its
hardest wrong candidates.

| Score | Positives: 1st pct / 5th pct / median | Look-alikes: median / 99th pct / largest | Positives at or below the largest look-alike |
|---|---|---|---|
| n3 (matches within 3 m of the hypothesis) | 0 / 111 / 3,156 | 0 / 6.7 / 16 | 16 of 599 |
| share3 (n3 / confident matches) | 0 / - / 0.853 | 0 / - / 0.094 | 12 of 599 |
| mean certainty (no geometry) | 0.050 / - / 0.664 | 0.030 / - / 0.800 | 589 of 599 |
| matches within 3 m of their median shift | 1.96 / - / 3,357 | 0 / - / 1,312 | 65 of 599 |

- The certainty alone does not separate: RoMa matches fields and orchards of a wrong place with certainty up to 0.8,
  but the matches do not agree with the hypothesis. Agreement with the hypothesis (`n3`) separates: look-alikes 0
  median, 16 at most; true places 3,156 median.
- **Threshold on one half, counted on the other** (largest look-alike `n3` of the half: even 16, odd 10): positives
  kept 584 of 599, look-alikes accepted 1 of 816 (`n625s0_010091_021`, n3 16, above the odd-half threshold 10).
- **Frame 5866** (the 625 km2 strip look-alike, gradient score 5.25): `n3` = 0, mean certainty 0.07: refused.
- **Losses:** RoMa finds (almost) no matches in 10 true queries (frames 1966, 2091, 2116, 9691, 10266, 10291, 10441,
  12066, 12116, 12291; 16 of the 599 positive pairs; mean certainty 0.02-0.25) although the gradient score of the
  same pairs is 5.1-16.6. The gradient check and the matcher fail on different images.
- **Time:** 119 ms per pair median (163 ms at the 90th percentile; RTX 5090 shared with other agents, under load);
  only the accepted hypothesis of a query is matched, so at most one pair per query.

**Frozen second stage (named 2026-11-23 22:28, commit 09aa14d, before the pairs of 2,460 km2 were matched):** accept the hypothesis of
the frozen gradient rule only if `n3 > 16` (16 = the largest `n3` of the 816 tune look-alikes). On tune it keeps 583
of 599 true acceptances (100 km2: 155 of 162 single, 141 of 143 strips; 625 km2: 146 of 151, 141 of 143) and would
refuse the frame-5866 look-alike.

**2,460 km2 with the frozen second stage** (pairs `imgcheck/roma/pairs_2460.csv`, scores `scores_2460.csv`): every
hypothesis the gradient rule accepts (N = 100) and, as a test of the threshold, the look-alike of every control query.

| Query | Gradient rule: found / near / wrong | After the second stage: found / near / wrong | Refused true acceptances (frames) | Control look-alikes above 16 (largest n3) |
|---|---|---|---|---|
| single image | 143 / 1 / 0 | **139** / 1 / **0** | 4 (2091, 9691, 10266, 10291) | 0 of 204 (14) |
| strip of 7 | 135 / 1 / 0 | **132** / 1 / **0** | 3 (1916, 2116, 12116) | 0 of 204 (13) |

- The refused true acceptances are the frames where RoMa finds no matches on tune too (mean certainty 0.02-0.19);
  their gradient scores are 5.1-16.8.
- The second stage costs 3% of the found queries here and refused nothing wrong, because the gradient rule accepted
  nothing wrong at 2,460 km2. Its use is as a guard against structured look-alikes like frame 5866 at 625 km2.
  Time 122 ms per pair (one pair per accepted query), GPU peak 3.3 GB.

## 9. Analysis: heading and shift search on the pose-error misses (not part of any rule)

`scripts/aerial/ic_refine.py`, output `data/work/demos/aerial/imgcheck/refine.csv`. For the true (or near) hypothesis
of every query that the frozen rule misses or answers "near" (all map sizes): the mean z with heading offsets of
-6..6 deg (step 1.5 deg) and a peak radius of 3 m or 6 m. For the noise: the same search on the 2,079 wrong
hypotheses of every 10th tune query at 100 km2 (single images). The pose of a result is never changed.

| Query | Hypothesis error | Threshold | Score of the frozen rule | Heading search, 3 m (best offset) | Heading search, 6 m (best offset) |
|---|---|---|---|---|---|
| single 6066 (missed at 100 km2 and 625 km2 global choose) | 2.4 m, 3.9 deg | 4.96 | 4.87 | 16.45 (-4.5 deg) | 17.79 (-4.5 deg) |
| strip 766 (missed at 100 km2) | 5.6 m, 1.1 deg | 4.96 | 4.08 | 7.27 (+3.0 deg) | 12.55 (+1.5 deg) |
| strip 12741 (missed at 100 km2) | 5.8 m, 3.2 deg | 4.83 | 2.00 | 6.43 (-6.0 deg) | 11.98 (-3.0 deg) |
| single 12891 (near at every size) | 1.6 m, 7.1 deg | 5.06 | 9.81 | 11.33 (+1.5 deg) | 11.99 (+1.5 deg) |
| strip 12891 (near at every size) | 2.1 m, 8.9 deg | 4.81 | 7.33 | 11.13 (+3.0 deg) | 12.17 (+3.0 deg) |

| Wrong hypotheses (2,079) | 99th percentile | 99.9th percentile | Largest | Tail threshold of this sample (1e-3, N = 100) |
|---|---|---|---|---|
| frozen score (no search) | 3.39 | 3.72 | 4.03 | 4.45 |
| heading search, 3 m | 3.62 | 4.03 | 4.34 | 5.22 |
| heading search, 6 m | 4.07 | 4.43 | 4.60 | 5.17 |

- The three misses are pose errors of the vote hypothesis. A heading search with a 6 m peak radius raises their
  scores to 12.0-17.8, far above the thresholds. The noise rises less: the 99th percentile of the wrong scores
  moves up by 0.23 (heading search) and 0.68 (heading search and 6 m). The sample of 2,079 is small for a tail fit;
  its threshold for the frozen score (4.45) is lower than the one fitted on all 20,143 (5.06).
- At 625 km2 per piece and at 2,460 km2 there are no misses with the true hypothesis among the 100 (found = true in
  N), so the search would gain only the 100 km2 cases and 6066 at 625 km2 global choose.
- Frame 12891 is near, not found, at every size because the hypothesis heading is 7-9 deg from the truth. The image
  agrees best with the hypothesis heading turned by only +1.5 to +3 deg, not by the 7-9 deg to the truth. This
  points to an error of the truth heading of this frame (it is not checked further).
- Cost: 9 headings and two peak radii make the score about 9 times slower (about 250 ms per hypothesis). It could be
  run only on the few best hypotheses by plain score. Not done; it would need its own frozen threshold.

### 9.1 Candidate rule for a later run: a second look (tune lists only; not applied to any report list)

Asked by the lead after the report strips (section 13) showed misses from pose errors. Rule: stage 1 = the frozen
rule; if it accepts nothing, every hypothesis among the first N with a first score between 2.5 and the frozen
threshold gets a second look (mean z, best over heading offsets -6..6 deg in steps of 1.5 deg, peak radius 6 m, ring
9-16 m; GPU scorer); the best second-look score is accepted above a threshold from the same tail rule (1e-3 per query)
fitted to the second-look scores of the wrong gated hypotheses, with M = the mean number of gated wrong hypotheses
per query in place of N. Thresholds (all four tune lists of the form; halves give 5.05-6.08): single images 5.335
(N = 100) / 5.509 (N = 300), strips 5.644 / 5.655. Lists: the second-pass tune lists at 100 km2 (`pc-hyp-pc-tune-B5km-single-dircd12k[q4k]-g512-s{0,3}`, N = 100 only)
and 625 km2 (section 5.1, N = 100 and 300), with the pieces agent's 625 km2 controls. Script `scripts/aerial/ic_second.py`
(`score`, `rule`), `scripts/aerial/ic_second_runs.sh` (refuses report files); output `imgcheck/second_look.csv`.

| List (tune) | N | True in N | Found by the frozen rule | Found with the second look | Near (frozen / second look) | Wrong | Own control accepted | Pieces control accepted | Second looks per query | ms per second look |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 km2 single | 100 | 163 | 162 | 163 | 1 / 3 | 0 | 0 | - | 10.2 | 20.6 |
| 625 km2 single | 100 | 154 | 154 | 154 | 1 / 3 | 0 | 0 | 0 | 5.9 | 19.0 |
| 625 km2 single | 300 | 162 | 162 | 162 | 1 / 4 | 0 | 0 | 0 | 19.9 | 19.0 |
| 100 km2 strips | 100 | 164 | 164 | 164 | 0 / 1 | 0 | **1** | - | 9.0 | 24.3 |
| 625 km2 strips | 100 | 162 | 162 | 162 | 0 / 0 | 0 | **1** | 0 | 4.7 | 10.1 |
| 625 km2 strips | 300 | 168 | 168 | 168 | 1 / 1 | 0 | **1** | 0 | 15.3 | 10.1 |

- The tune lists of the second pass have almost no pose-error misses (the frozen rule already finds 162 of 163 and
  all others), so the second look gains 1 query (frame 6066, 100 km2). The report strips, where the misses are, may
  not be used to judge it.
- The extra near answers are right places with the hypothesis heading 5-6.4 deg off the truth (frames 1841, 10416,
  12141; the best heading offset -4.5 to -6 deg). The second look keeps the hypothesis pose; with the heading of the
  best offset as the answer they would be found (not done: the answer is the vote pose).
- One own-control acceptance in both strip lists: strip frame 5591, a hypothesis 1,041 m away, first score 4.30,
  second look 5.82 (offset -1.5 deg). The wider search lifts a look-alike above its threshold; the pieces controls
  have none.
- Extra time: 5-20 second looks per query at 10-24 ms each (GPU, shared): 0.05-0.5 s per query.

## 10. Commands (from the worktree root; `R=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results`)

    # gradient scores of a hypothesis file (one thread, 4 GB, no GPU); then the frozen rule
    bash scripts/aerial/ic_runs.sh grad05 tune-B5km-single-dir-g512-s0 tune-B5km-single-dir-g512-s3
    env -u PYTHONPATH uv run python scripts/aerial/ic_eval.py --scores ic-scores-tune-B5km-single-dir-g512-s0-grad05.npz \
        ic-scores-tune-B5km-single-dir-g512-s3-grad05.npz --field mean --stat z --tail 1e-3     # 100 km2, fits the thresholds
    # variants of section 3: --field ngc|goc|gou|mean --stat z|peak [--cal-nim] [--gap] [--tail 1e-2|1e-3|1e-4]
    bash scripts/aerial/ic_runs.sh grad05 tune-B12.5km-P5-dir-g512-s0 tune-B12.5km-P5-dir-g512-s0-nim ...   # 625 / 2,460 km2
    bash scripts/aerial/ic_transfer.sh tune-B12.5km-P5-dir-g512-s0 tune-B24.8km-P5o200-dir-g512-s0 ...       # frozen thresholds
    env -u PYTHONPATH uv run python scripts/aerial/ic_table.py <ic-run> ...          # tables; --tail <ic-run> ...: tails
    env -u PYTHONPATH uv run python scripts/aerial/ic_plot.py --csv ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001-n100.csv \
        ic-tune-B5km-single-dir-g512-s3-grad05-mean_z-tail0.001-n100.csv --labels "single images" "strips of 7 (middle image)" \
        --out data/work/demos/aerial/fig/night/ic_sep_100km2.png
    IC_ARGS=--mosaic bash scripts/aerial/ic_runs.sh grad05mos tune-B5km-single-dir-g512-s3         # strip mosaic check
    # RoMa second stage
    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_roma_prep.py
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/ic_roma_pairs.py \
        data/work/demos/aerial/imgcheck/roma/pairs.txt data/work/demos/aerial/imgcheck/roma/out 5000 6
    env -u PYTHONPATH uv run python scripts/aerial/ic_roma_eval.py                    # tune separation and halves
    # 2,460 km2 (100-lists): pairs of the acceptances and the control look-alikes, then the frozen threshold
    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_roma_prep.py --tag _2460 \
        --set a2460s0 ic-tune-B24.8km-P5o200-dir-g512-s0-grad05-mean_z-thrall-n100.csv ic-scores-tune-B24.8km-P5o200-dir-g512-s0-grad05.npz accepted 1 \
        --set a2460s3 ic-tune-B24.8km-P5o200-dir-g512-s3-grad05-mean_z-thrall-n100.csv ic-scores-tune-B24.8km-P5o200-dir-g512-s3-grad05.npz accepted 1 \
        --set n2460s0 ic-tune-B24.8km-P5o200-dir-g512-s0-nim-grad05-mean_z-thrall-n100.csv ic-scores-tune-B24.8km-P5o200-dir-g512-s0-nim-grad05.npz chosen 0 \
        --set n2460s3 ic-tune-B24.8km-P5o200-dir-g512-s3-nim-grad05-mean_z-thrall-n100.csv ic-scores-tune-B24.8km-P5o200-dir-g512-s3-nim-grad05.npz chosen 0
    (ic_roma_pairs.py on data/work/demos/aerial/imgcheck/roma/pairs_2460.txt as above)
    env -u PYTHONPATH uv run python scripts/aerial/ic_roma_eval.py --tag _2460 --apply n3 16
    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_refine.py   # section 9
    # long lists (sections 5.1, 6.1): GPU scorer, the frozen N = 100 thresholds at N = 100 / 300 [/ 1,000], RoMa stage
    bash scripts/aerial/ic_runs_gpu.sh gpu05 300 hyp1000-pc-tune-B24.8km-P5o200-dir-g512-s3     # one file at a time
    TAG=gpu05 NS="100 300" MODES="all100 formula" bash scripts/aerial/ic_transfer.sh h1000-tune-B24.8km-P5o200-dir-g512-s3
    TAG=gpu05 NS="100 300" bash scripts/aerial/ic_roma_h1000.sh tune-B24.8km-P5o200-dir-g512-s0 tune-B24.8km-P5o200-dir-g512-s3
    env -u PYTHONPATH uv run python scripts/aerial/ic_compare.py ic-scores-tune-B24.8km-P5o200-dir-g512-s0-grad05.npz \
        ic-scores-tune-B24.8km-P5o200-dir-g512-s0-gpu05.npz --thr-from ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001.json
    # (the first RoMa run of the 2,460 km2 long lists was made with PFX= (no run key); repeat it with PFX= to get the same names)

The satellite crops of the RoMa pairs (`imgcheck/roma/img`, 3.9 GB) were deleted after the matches were stored;
`ic_roma_prep.py` writes them again. `ic_runs.sh` and `ic_transfer.sh` use the absolute data paths; the main repository's `gpu_lock.sh` holds the shared lock
(the worktree copy would lock a file inside the worktree).

## 11. Open decisions for the user

- Whether the image check becomes part of the method (a separate variant next to the geometry-only result, as
  approved), with the frozen rule of section 2 and N = 100 (N = 20 is 5 times cheaper and lost 21 single images
  and 9 strips at 2,460 km2).
- Longer lists (N = 300, 1,000): they add 3-8 found queries; with the N = 100 threshold kept, the expected false
  acceptances grow with N (0.6 per 204 queries at N = 300, 2.0 at N = 1,000); one occurred (strip 5966 at N = 300).
  The tail formula gives the threshold for a fixed rate at any N (5.34 / 5.07 at N = 300) and would refuse it; using
  it is a change of the frozen thresholds and was not done.
- Whether the RoMa second stage is used: it guards against structured look-alikes (frame 5866) and costs about 3%
  of the found queries (images where RoMa finds no matches) and a GPU model.
- Storage: the image check needs the satellite imagery at query time (3.9 MB per km2 as zoom-19 tiles).

## 12. Fixed protocol for the report part (set by the lead on 2026-11-24 before any report list existed)

One run per map size (100, 625, 2,460 km2) and query form (single images, strips of 7), second-pass variant of the
pieces agent (direction, dense count set, strips with query cap 4,096), each with its control by omission. Nothing is
chosen on the report part: the score (`mean_z`), the thresholds (5.057 single images, 4.813 strips), N (100 and 300)
and the RoMa stage (n3 > 16) are those of the tune part. If something technical fails, it is fixed and the same thing
is run again.

    bash scripts/aerial/ic_protocol.sh <id>      # list results/pc-hyp1000-pc-<id>.npz and its control <id>-nim

Steps: GPU scores of the first 300 hypotheses of the list and of the control (one file at a time, a pause between);
the gradient rule at N = 100 and 300 (`ic_transfer.sh`, mode `all100`); the RoMa stage on every acceptance and on the
look-alike of every control query (`ic_roma_h1000.sh`, run key in every pair name); the table
`imgcheck/protocol_<id>.md` (`ic_protocol.py`): for (a) N = 100, (b) N = 300, (c) N = 100 with RoMa, (d) N = 300 with
RoMa: found, near, wrong place, control accepted (own control in brackets), next to the geometry-only count of the
pieces run and the true hypothesis in N. Per-query files: `results/ic-h1000-<id>[-nim]-gpu05-mean_z-thrall100-n{100,300}.csv`,
scores `results/ic-scores-h1000-<id>[-nim]-gpu05.npz`, RoMa `imgcheck/roma/scores_h1000_<id>.csv`. Checked on the
625 km2 second-pass tune lists (the table reproduces section 5.1).

## 13. Report part (203 queries; run once with the protocol of section 12, nothing changed after)

| Map | Query | N | Geometry found | True in N | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted |
|---|---|---|---|---|---|---|
| 100 km2 | single image | 100 | 39 | 97 | 94 / 0 / 0 / 0 (0) | 89 / 0 / 0 / 0 |
| 100 km2 | single image | 300 | 39 | 97 | 94 / 0 / 0 / 0 (0) | 89 / 0 / 0 / 0 |
| 625 km2 | single image | 100 | 10 | 90 | 88 / 0 / 0 / 0 (0) | 83 / 0 / 0 / 0 |
| 625 km2 | single image | 300 | 10 | 96 | 92 / 0 / 0 / 0 (0) | 87 / 0 / 0 / 0 |
| 2,460 km2 | single image | 100 | 8 | 93 | 93 / 0 / 0 / 0 (0) | 88 / 0 / 0 / 0 |
| 2,460 km2 | single image | 300 | 8 | 97 | 97 / 0 / 0 / 0 (0) | 92 / 0 / 0 / 0 |
| 100 km2 | strip of 7 | 100 | 60 | 128 | 113 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 |
| 100 km2 | strip of 7 | 300 | 60 | 129 | 113 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 |
| 625 km2 | strip of 7 | 100 | 12 | 115 | 112 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 |
| 625 km2 | strip of 7 | 300 | 12 | 122 | 116 / 0 / 0 / 0 (0) | 110 / 0 / 0 / 0 |
| 2,460 km2 | strip of 7 | 100 | 5 | 109 | 107 / 0 / 0 / 0 (0) | 102 / 0 / 0 / 0 |
| 2,460 km2 | strip of 7 | 300 | 5 | 117 | 113 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 |

- 100 km2 single images (`report-B5km-single-dircd12k-g512-s0`, control `...-nimmap-g512-s0`: the map without the
  landmarks within 150 m of the flight box): the 3 queries with the true hypothesis among the N but not found are
  pose-error hypotheses as on tune (frame 8191: 2.4 m, 4.9 deg, score 3.76; 11041: 5.7 m, 0.8 deg, 3.12; 11091:
  4.8 m, 3.5 deg, 3.78; threshold 5.057). Diagnosis only.
- 625 km2 single images (`report-B12.5km-P5-dircd12k-g512-s0`, control `...-s0-nim`): the misses are the same kind
  (N = 100: frames 8191, 2.4 m, 4.9 deg, 3.76, and 8841, 3.0 m, 1.5 deg, 4.29; N = 300 also 11041, 4.3 m, 3.32, and
  11091, 4.8 m, 3.78). The 203 control look-alikes have n3 = 0.
- 2,460 km2 single images (`report-B24.8km-P5o200-dircd12k-g512-s0`, control `...-s0-nim`): found = true in N
  (93 / 97); control look-alikes n3 12 at most.
- 100 km2 strips (`report-B5km-single-dircd12kq4k-g512-s3`, control `...-nimmap-g512-s3`): 15 (N = 100) and 16
  (N = 300) queries with the true hypothesis among the N are not found. They are pose errors of the strip
  hypotheses: 13 of the 15 lie 4.2-9.2 m from the truth, beyond the 3 m peak radius (scores 2.3-4.8 against 4.813).
  The best-scoring true hypothesis is more than 4 m off in 12% of the report strip queries (more than 6 m: 6%),
  against 1% (0%) in the tune strips of the 625 km2 second pass; report single images 5% (0%). The heading and 6 m
  shift search of section 9 addresses this kind of miss; it is not part of the frozen rule.
- 625 km2 strips (`report-B12.5km-P5-dircd12kq4k-g512-s3`, control `...-s3-nim`): the misses are pose-error true
  hypotheses too (N = 100: frames 8116, 8491, 10966; N = 300 also 8091, 10991, 11016; 4.1-6.5 m off, scores
  2.3-4.7); control look-alikes n3 2 at most.
- 2,460 km2 strips (`report-B24.8km-P5o200-dircd12kq4k-g512-s3`, control `...-s3-nim`): misses from pose errors
  (N = 100: frames 8491, 5.4 m, 4.72, and 10966, 8.4 m, 2.62; N = 300 also 2866, 7.4 m, 3.84, and 8116, 4.7 m, 3.60).
  The look-alike of control query 11391 (gradient score 3.72, not accepted by the gradient rule) has n3 = 18, the
  first look-alike above the frozen RoMa threshold 16 in about 3,700 scored; it changes no count, because the RoMa
  stage runs only on gradient acceptances.
- **Over the report part:** 0 wrong places and 0 of 6 x 203 control queries accepted with the gradient rule at
  N = 100 and 300; the RoMa stage refuses no wrong answer (there is none) and costs 5-6 true acceptances per row.

## 14. Report part, variant 2 (declared by the lead at 03:25-03:40, before any of its report numbers existed)

Variant 2: the hypothesis lists ordered by the binomial tail at each group's place (`-ordnfa`); single images with
lookup tolerance 2.5 m, strips unchanged (2 m, cap 4,096). Headline N = 300, with N = 100 and 1,000 next to it;
gradient thresholds unchanged (5.057 / 4.813); RoMa stage n3 > 16 as the separate option. Run with
`NMAX=1000 NS="100 300 1000" bash scripts/aerial/ic_protocol.sh <id> <control id>`; tables
`imgcheck/protocol_<id>.md`; acceptances listed with `scripts/aerial/ic_accepts.py`. Geometry count: the pieces
run of the same lists in count order (the tail-order lists have no run file of their own). Variant 1 (count order,
section 13) at N = 100 / 300 in the last column.

| Map | Query | N | Geometry found | True in N | Gradient: found / near / wrong / control accepted (own control) | With RoMa n3 > 16: found / near / wrong / control accepted | Variant 1 (N = 100 / 300): found of true in N |
|---|---|---|---|---|---|---|---|
| 100 km2 | single image | 100 | 35 | 107 | 102 / 0 / 0 / 0 (0) | 95 / 0 / 0 / 0 | 94 of 97 / 94 of 97 |
| 100 km2 | single image | **300** | 35 | 109 | **102 / 0 / 0 / 0 (0)** | 95 / 0 / 0 / 0 | |
| 100 km2 | single image | 1,000 | 35 | 109 | 102 / 0 / **1** / 0 (1) | 95 / 0 / 0 / 0 | |
| 625 km2 | single image | 100 | 8 | 104 | 101 / 0 / 0 / 0 (0) | 96 / 0 / 0 / 0 | 88 of 90 / 92 of 96 |
| 625 km2 | single image | **300** | 8 | 108 | **105 / 0 / 0 / 0 (0)** | 100 / 0 / 0 / 0 | |
| 625 km2 | single image | 1,000 | 8 | 118 | 111 / 0 / 0 / 0 (0) | 104 / 0 / 0 / 0 | |
| 2,460 km2 | single image | 100 | 5 | 94 | 94 / 0 / 0 / 0 (0) | 89 / 0 / 0 / 0 | 93 of 93 / 97 of 97 |
| 2,460 km2 | single image | **300** | 5 | 100 | **99 / 0 / 0 / 0 (0)** | 94 / 0 / 0 / 0 | |
| 2,460 km2 | single image | 1,000 | 5 | 109 | 107 / 0 / 0 / 0 (0) | 102 / 0 / 0 / 0 | |
| 100 km2 | strip of 7 | 100 | 60 | 128 | 113 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 | 113 of 128 / 113 of 129 |
| 100 km2 | strip of 7 | **300** | 60 | 129 | **113 / 0 / 0 / 0 (0)** | 107 / 0 / 0 / 0 | |
| 100 km2 | strip of 7 | 1,000 | 60 | 130 | 114 / 0 / 0 / 0 (0) | 107 / 0 / 0 / 0 | |
| 625 km2 | strip of 7 | 100 | 12 | 110 | 107 / 0 / 0 / 0 (0) | 103 / 0 / 0 / 0 | 112 of 115 / 116 of 122 |
| 625 km2 | strip of 7 | **300** | 12 | 118 | **113 / 0 / 0 / 1 (0)** | 107 / 0 / 0 / 0 | |
| 625 km2 | strip of 7 | 1,000 | 12 | 133 | 120 / 0 / 0 / 1 (1) | 114 / 0 / 0 / 0 | |
| 2,460 km2 | strip of 7 | 100 | 5 | 94 | 93 / 0 / 0 / 0 (0) | 90 / 0 / 0 / 0 | 107 of 109 / 113 of 117 |
| 2,460 km2 | strip of 7 | **300** | 5 | 108 | **104 / 0 / 0 / 0 (0)** | 99 / 0 / 0 / 0 | |
| 2,460 km2 | strip of 7 | 1,000 | 5 | 118 | 113 / 0 / **1** / 1 (1) | 107 / 0 / 0 / 0 | |

Every wrong place and control acceptance of variant 2 (all refused by the RoMa stage, n3 <= 16):

- 100 km2 single images, N = 1,000, in-map wrong place: frame 8891, hypothesis rank 462, mean z 5.234 (threshold
  5.057), 5.0 km from the truth (E 799, N 5,171 m); the true hypothesis of 8891 is not among the 1,000. RoMa n3 = 0.
  (The same hypothesis is the own-control acceptance at N = 1,000; the pieces control accepts nothing.)
- 625 km2 strips, N = 300 and 1,000, control: frame 8216, hypothesis rank 294 of the control list, mean z 5.014
  (threshold 4.813), 12.9 km from the truth (E -10,561, N -6,045 m). RoMa n3 = 0. In the in-map list the same
  hypothesis is at rank 307 (own control at N = 1,000); the true hypothesis of 8216 is chosen there.
- 2,460 km2 strips, N = 1,000, in-map wrong place and control: frame 3491, hypothesis rank 646 (in-map) / 634
  (control), mean z 4.824 (threshold 4.813), 16.6 km from the truth (E -16,080, N 422 m). RoMa n3 = 0.
- Not accepted by the gradient rule, but above the RoMa threshold: the look-alike of control query 11416 (2,460 km2
  single images, rank 998, mean z 4.11) has n3 = 17 (and in variant 1 the look-alike of 11391, n3 = 18); RoMa
  alone would not be a safe rule.

Reading (no change made after these numbers):

- At the headline N = 300, variant 2 has 0 wrong places and 0 control acceptances for single images at all three
  map sizes, and 1 control acceptance for the strips at 625 km2 (frame 8216).
- Single images gain from the tail order and the 2.5 m tolerance: 102 / 105 / 99 found at N = 300 against 94 / 92 /
  97 in variant 1 (100 / 625 / 2,460 km2). Strips lose at 2,460 km2 (104 against 113): fewer true hypotheses in the
  first 300 (108 against 117).
- Single images lose nothing at N = 300 against N = 100 at 100 km2 and gain 4-5 at 625 and 2,460 km2; strips at
  625 km2 lose 3 against variant 1 (113 against 116).
- The wrong places and control acceptances of variant 2 lie 0.01-0.20 above the threshold, all at N = 300 or
  1,000, where the N = 100 threshold allows about 0.6 and 2 false acceptances per 203 queries and list (section
  6.1). The tail-formula thresholds for N = 300 / 1,000 (single 5.344 / 5.658, strips 5.065 / 5.34) would refuse
  all of them. The RoMa stage refuses all of them.
