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
  above a threshold. Threshold of a half: the largest score of a chosen wrong place (beyond 50 m) on that half
  (queries whose true hypothesis is absent included), applied to the other half (even query index -> odd, and back).
- **Labels** (evaluation only): true within 10 m and 5 deg of the truth, wrong place beyond 50 m (truth: the
  `queries.npz` of the pieces run). Not-in-map control: the same queries with every hypothesis within 50 m of the truth
  removed, the first N of the rest; every acceptance is false.

## 2. Frozen rule (named 2026-11-23 22:00, before any run at 625 or 2,460 km2; not changed after)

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
