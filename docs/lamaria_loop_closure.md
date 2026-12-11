# LaMAria: geometry-based loop closure against the loop closure of OKVIS2-X

Agent "lamaria", 2026-12-11, branch `next/lamaria`. Brief: `data/work/demos/_status/brief_lamaria.md`. This document
holds the set-up, the definitions, the tables and what did not run. Every number of a table is recomputed by
`scripts/lamaria/evaluate.py table` from the per-query files `data/work/demos/lamaria/eval/<method>/<unit>.jsonl`.

## 1. Question and user decisions

How good is the retrieval of this repository (the one engine, fed with OKVIS2-X landmarks) as a loop closure on
LaMAria (Aria glasses), against the loop closure of OKVIS2-X itself? User decisions (2026-12-11): simple set-up;
loop closure = query against the past of the same run; also across runs of the same area, but only for the
precision-recall curves and the analysis; found = 0.5 m and 2 deg; causal only; the headline is loop detection
inside a run at the fixed setting of each method, with zero false answers as the target ("reliably and without FP
detect loops"); the end-to-end replacement of the OKVIS loop closure is a design note only (section 9).

## 2. Data, runs and split

- Sequences (LaMAria training split, pinhole ASL form): two grayscale global-shutter cameras, 20 Hz, optical axes
  75 deg apart; right IMU = body frame S. Pseudo ground truth: poses of camera 0, turned into IMU poses by
  `common.truth_imu`. City sequences and R_11-R_13 share one survey frame; R_01-R_10 have local frames.
- Odometry state: OKVIS2-X in mode `vio` (no loop closure), configuration of `okvis_config.py` (tumvi outdoor values),
  the same state for both methods.
- Split (fixed by the brief): development sequence_2_11, R_05_medium, sequence_1_19, R_11_5cp, R_12_10cp; report
  R_10_hard, R_13_15cp, sequence_1_20, R_01_easy, sequence_4_10, sequence_3_17, sequence_4_11. Report sequences
  were locked until the freeze commit.

## 3. Protocol

- Queries: the selected keyframes of the query run, at most one per second (a keyframe is selected when it lies at
  least 1 s after the previous selected one), with a truth pose.
- Within a run (headline): map = every landmark of the same run last seen at least 60 s before the query, at its
  last causal estimate. References of query i: the keyframes of the run with a truth position within 2 m of the
  query and at least 60 s older. A query with a reference is a positive; all other queries are negatives.
- Across runs (curves and analysis only): map = the whole run of the other sequence; references = its keyframes
  within 2 m.
- Control: every query run against the whole run of a sequence of another area (every answer is false).
- Labels: found = within 0.5 m and 2 deg of the expected answer of at least one reference; near = not found and
  within 2 m and 10 deg of one; wrong = every other answer, also every answer to a negative. Strict false answers =
  near + wrong; answers at a wrong place = wrong.
- Expected answer of reference j (ours): T_WS^map(t_j) T_GS^map(t_j)^-1 T_GS^q(t_i), the IMU pose in the map frame.
  OKVIS2-X: its relative pose T_Sold_Snew against T_GS^map(t_old)^-1 T_GS^q(t_new). No scale correction; a
  truth-scaled diagnosis is labelled ORACLE.

## 4. ORACLE found-again (stage B)

(filled below)

## 5. Baseline: the loop closure of OKVIS2-X (stage C)

(filled below)

## 6. Ours (stage D)

(filled below)

## 7. Tables

(filled below)

## 8. What did not run, deviations

(filled below)

## 9. End to end (design only, stage E; not implemented)

Goal (user): the accepted answers of ours replace the DBoW step of the OKVIS2-X loop closure; everything after it
stays OKVIS.

- **Where.** `okvis_frontend/src/Frontend.cpp`, block `/*LOOP CLOSURES*/` of `dataAssociationAndInitialization`
  (about lines 850-970 of the submodule): today `getFilteredDBoWResult` gives the candidate keyframes, each is
  verified by `verifyRecognisedPlace` (BRISK 3D-2D RANSAC, refinement, 6 x 6 information H) and handed to
  `estimator.attemptLoopClosure(StateId old, StateId new, T_Sold_Snew, H, skipFullGraphOptimisation,
  drift_percentage_heuristic)`; on success `estimator.addLoopClosureFrame(old, landmarks, skip)` brings the old
  landmarks back and `matchToMap` re-matches them. The replacement swaps only the candidate source and the relative
  pose: at a keyframe (the queries of this study are keyframes) the front-end hands the causal snapshot (landmark ids,
  positions, observation counts; the same data the export app writes) to the engine; the engine answers with the IMU
  pose in W of the map or with no answer (map-null rule at its fixed setting).
- **Which old keyframe.** The answer is a pose against map landmarks, not against one keyframe. Attach it to the map
  keyframe whose view holds the most landmarks matched by the count check (core/lmrules test2 assignment at the
  pick, offsets within 0.3 m), and among equals the oldest one (the native rule matches the oldest keyframe). The
  relative pose is T_Sold_Snew = T_WS(old)^-1 T_ans, both in the current estimate of W (the old keyframe's pose as
  the estimator holds it now, the answer through the map landmarks of that view: the same frame).
- **Information matrix.** Two forms to compare. (a) From the matched landmark pairs: H = sum J^T J / sigma^2 of the
  point-to-point residuals of the pairs over the 6 pose parameters, sigma from the found-again statistics by range
  (0.1-0.2 m within 5 m), roll and pitch observable from the pairs and from gravity; the drift budget of
  `attemptLoopClosure` (5% of the distance travelled) stays as it is. (b) OKVIS-native: run `verifyRecognisedPlace`
  on the chosen old keyframe with our pose as the start (its RANSAC is replaced by our pose; its refinement and H
  are kept). Form (b) is the smaller change but needs BRISK matches at the old keyframe; form (a) uses only the
  geometry and is the true replacement.
- **Landmark merge.** The count-check pairs are pairs of OKVIS landmark ids (query landmark, map landmark): they can
  be given to `addLoopClosureFrame` / `matchToMap` as the matches, instead of the re-matching by projection.
- **What to measure** (on the same sequences, same configuration; within a run only): number of closures applied,
  each labelled with the protocol's limits (`lc_check.py`: the closure's keyframe at least 60 s older within 2 m in
  the truth), causal and final ATE against the `vio` run and against the native `lc` run, the distance between two
  visits of a place after closure (revisit pairs of `traj_check.py`), and the run time per keyframe of the engine
  call. A false closure is the failure that matters (user: no false positives): any closure at a wrong place is
  reported on its own.
