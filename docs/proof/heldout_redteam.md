# Held-out test on HeLiPR: critical review before the first Town read (2026-12-27)

Scope: [heldout_protocol.md](heldout_protocol.md) (version 1, commit 35916a04), [heldout_loader.md](heldout_loader.md),
[heldout_orient.md](heldout_orient.md), `scripts/proof/heldout_{chain.sh,eval.py,orient.py,truth.py,loader.py}`, class
`Helipr` in `scripts/lidar_benchmarks/data.py`, `git diff 35916a04 HEAD -- src scripts configs` (head 6c459797), and
the truth-rotation rule proposed by the main session (five points; not logged). Read only. No Town file was read. No
chain step was run. Checks made here: file reads, two JSON reads (`mulran_xs/thresholds.json`, `intervals_neg/a5.json`,
the three car count files), `du` of stored key-frame clouds. Statements about a crash come from reading the code, not
from a run.

Severity: S1 = the run is not valid as a pre-registered test, or will fail, until fixed. S2 = the result stands, a
claim made from it does not. S3 = repeat risk or a fair-reviewer remark. Sections 1-3: findings. Section 4: checked
and found sound. Section 5: proposed log entry.

## 1. Findings that block the run (S1)

| # | Where | Attack | Fix |
|---|---|---|---|
| 1 | `heldout_chain.sh` 58 (`step` logs the exit code and goes on), 255-258 (tables step has no condition); `segmap/chain.sh`, `mapclosures/chain.sh`, `unilgl/chain.sh` (end with `echo`, exit 0 with failed jobs); `heldout_eval.py` 272-293, 654 (missing rows are listed, only `ours_uf` is required) | Ours is scored while a baseline row is missing; the baseline is then repaired with the result of ours known. Protocol 8 ("rows are scored only after every row is written") is not enforced by any line of code. | Step 9 runs only when a list of every expected row file (18 run folders: 2 of ours, 16 baseline rows; parts own / control / other; expected query counts) is complete; the evaluator refuses when `missing` is not empty. A row given up is named in section 10 before step 9. |
| 2 | `heldout_orient.py` 653-673 (commands `estimate`, `check`, `ratetest`, `figure`; no decision); `data.py` 280 (mode from the environment), 286-291 and 383-389 (applies the Kabsch `C` / `C_flip` with its roll); `heldout_chain.sh` 53, 115-128 (the mode is not set, not recorded); `heldout_eval.py` 97-101, 716-719 (one output path) | The rule exists as text in three versions (orient.md 9, the five-point proposal, the code). Mode, constants and "roll 0" are applied by hand after Town scans and truth were read. `HELIPR_ORIENT` is taken from the shell without a trace. A second run in another mode skips every existing output (maps, map-only files, SegMap target maps have no mode in their path) and mixes two truths. | A command `decide` writes `<seq>_mode.json` (mode, C with roll 0, every test number, pass / stop). The chain runs it after step 3, commits it, exports the mode from the file, records it, and gives each mode its own output root. The loader reads the constant from that file only. |
| 3 | `heldout_orient.py` 670-672 against `heldout_chain.sh` 115-128 | The orientation script reads Town scans and truth outside the chain (`HELDOUT_ORIENT_TOWN_OK=1`), before the chain records the SHA-256 of archives and truth files. The first Town read is then not the recorded one. | The orientation steps run only inside the chain, after `record`. |
| 4 | Protocol 189-194 against 6-7 | "Faults that may be repaired" include "landmarks per view" and "the map-only statistics" of Town01. Sections 3 and 4 (scan frame, de-skew, point removal, keyframe and query spacing, control queries) are not in the "never changed" list. A low landmark count on the new scanner can be called a fault and repaired in the loader (levelling, de-skew, another filter) before any answer is read. | Fault = the loader delivers something other than what sections 3-5 state (format, stamps, frame, units), a crash, or a memory stop. A landmark count or a map-only statistic is a result. Sections 3 and 4 join the "never changed" list. |
| 5 | `heldout_chain.sh` 49-52 against protocol 30-33; `lc.py` 26; `heldout_eval.py` 77, 403-406 | Outside the diff gate and the dirty-tree refusal: six frozen JSON files (`segmap_frozen`, `segmap_native_frozen`, `segmap_same_frozen`, `mapclosures_native_frozen`, `mapclosures_same_frozen`, `unilgl_j10_frozen`), `scripts/spires_baselines/` (adapters of Scan Context, BEVPlace++, EgoNN), `lc_eval.py`, `data.py` (`keyframes`), the scoring modules (`truth_fix`, `truth_score`, `intervals_and_negatives`, `falloff_f`, `paper_tables/tables.py`), the evaluator itself, `mulran_xs/thresholds.json` and the four bound files (in `data/work`, not in git). The evaluator overwrites `heldout_result.md` and `result.json` on every call. A threshold or a scoring line can change after the rows exist, and no check fails. | `FROZEN` takes `configs/lidar_benchmarks`, `scripts/spires_baselines`, `scripts/lidar_benchmarks`, `scripts/proof`, `scripts/paper_tables`. The record step stores the SHA-256 of `thresholds.json`, of the bound files and of the baseline weights. The evaluator refuses a dirty tree, prints its commit and the hashes, and writes result files named by its commit. |
| 6 | `mapclosures/chain.sh` 26-30 (a job is `run_mc.py $1`; the extra arguments reach `plan` only); `run_mc.py` 199, 110-115; `lc.py` 357-360; `heldout_chain.sh` 252-253 | Every MapClosures feature job calls `odometry_path`, which raises without `--odo`. The plan lines carry no `--odo`; the native call passes none at all. Both MapClosures rows fail. With finding 1 the tables are still made. The repair is in a frozen path and is not a data-set entry. loader.md 4: SegMap, MapClosures, the same-data runner and the ImLPR rows step were never run end to end. | One dry run of the complete chain on the sample (map and queries from the sample, scratch root, no scoring) before the first Town read; every step must write its row file. The needed change of `mapclosures/chain.sh` is logged now as an allowed change. |
| 7 | Protocol 168-183; `heldout_eval.py` 79-83, 358-396 | No primary result is named. The evaluator gives 4 rows of ours, 2 truths (4 with two rotation modes), 3 direction splits, 16 baseline rows and 2 verdict rules: more than 380 verdicts. The paper can choose row, truth and verdict after the run. | One primary row of ours, one primary truth, one measure for found answers and one for false answers are named before the first Town read. All other cells are secondary and are called so. |

## 2. Findings that weaken a claim (S2)

| # | Where | Attack | Fix |
|---|---|---|---|
| 8 | `configs/lidar_benchmarks/unified.toml` 64 (`vote_dof = "gravity"`); `lc.py` 542-551 (map from truth poses); `xs.py` 223, `lc.py` 87, `run_segmap.py` 145, 230, 353, `run_unilgl.py` 183 (baseline answers and maps use the truth poses of the map) | The truth is edited in the direction that helps ours most. With the stored rotation the map of ours stands 3-5 deg off the vertical of the scans (loader.md 3: 3.2 deg median), so the stored run is a tilt test of ours (tilt_test.md: 2-13 % lost within 2 deg; 5 deg not measured, review F10). Retrieval baselines take the map pose and a relative pose; they lose only the angle class, and mostly on turned revisits (constant part, derived here: 2 x 4 deg x sin(heading difference / 2), so up to 8 deg against the 5 deg class). Rule point 5 reports only ours on the stored rotation, so no table shows whether the ranking depends on the edit. | Every row of every method under both rotations (the pose-free caches are shared: landmark files, descriptors, key-frame clouds, odometry). One sentence in the paper states the expected direction of the effect. One class column without roll and pitch (2 m, heading 5 deg) in both tables. |
| 9 | Rule points 1-4; `heldout_orient.py` 64-67, 284-286, 428, 614-621 | (i) The "correct" branch tests the pitch slope only; a mirrored roll passes. (ii) The slope is an ordinary regression of truth on GICP; GICP noise pulls it to 0 (sample: roll +0.87 to +0.94 at correlation 0.83-0.90). In slow alleys the pairs with a step below 2 m drop out and the pitch motion is small: a correct file can fall below +0.5 and stop the run. No pair count, no interval. (iii) The elevation slope needs road grade; the sample has -0.5 to +1.1 deg (p10 / p90); on a flat route it is noise. (iv) Pairs are kept by agreement with the truth; the kept share has no limit. (v) "Stop" has no stated consequence: the author decides after Town data. (vi) The chosen mode is not tested on other data; `check` (503-594) has no pass rule. (vii) "Pitch and yaw from the motion estimate" names no number: Kabsch -4.12 deg or straight pairs -4.29 deg (orient.md 3.1). | Section 5, lines T2-T5: all three slopes in both branches, block-bootstrap interval wholly on one side, minimum pairs and kept share, elevation slope used only above a grade spread, the constant from named JSON fields, `check` as pass rule, stop = protocol version 1 runs unchanged. |
| 10 | Thresholds of the rule (-0.5, +0.5, 1) | Chosen after one sample of another place. | Sound if stated as what they are: the midpoints between the model values (+1 / -1 for a rate, 0 / 2 for the elevation slope; orient.md 8). The sample values (-0.98, 1.79) were not used to place them. The entry says so. |
| 11 | Protocol 62-67; `data.py` 293-294; review F6 | All control queries cross a scanner type: OS2-128 scans on an OS1-64 map of another city, and the reverse. Town01 and Town02 may share the route, so the count of out-of-map queries can be near zero. The false-answer evidence then rests on easy negatives only, which is the attack of review F6. | The cut-map check of `scripts/proof/cut_map.py` (seed 20261226, stretches of 200 m and 500 m, at most 40 % removed) on Town01 is added as the same-scanner hard negative. A bound is compared only for a line with at least 300 queries. |
| 12 | `heldout_eval.py` 432-444; `a5.json` (car control 0 of 16,758, upper end 0.22 per mille; outside the map 1 of 26,916, 0.21 per mille) | The rule compares a point rate with the upper end of another sample. With about 1,140 control queries (820 + 322): k = 0 passes, but the own upper bound is 2.6 per mille, 12 times the car bound, and a true rate of five times the car bound gives k = 0 with probability 0.28. k = 1 is called "above" although the exact two-sample test gives p = 0.064. With n = 0 the cell prints "0 / 0" and passes. | One-sided Fisher test at 5 % against the car line for "does not carry over"; for k = 0 the text "below 3 / n; the car rate is not confirmed". No statement for n below 300. |
| 13 | `heldout_eval.py` 443 against protocol 180-182 | The protocol promises a bound for wrong answers; no car line exists; the evaluator prints "no car line". | Bound fixed now from the stored rows: 1 wrong answer in 100,036 car queries, upper 95 % end 0.047 per mille; same test as finding 12. |
| 14 | `heldout_eval.py` 410-418, 435-444 | "Found share against the range of the six car sets": the range is 17.3-84.5 % (single scan; `paper_tables/tables.json`). It follows the share of revisits per set and, on MulRan, the session offsets of the stored truth. No held-out result can fall below it for a reason of the method. | Compared instead: recall of form (a) by pose and the found share of the band 0-5 m against the lowest car set; stated as a description, not as a test. |
| 15 | `01_protocol.md` 204-205; `thresholds.json` (`segmap_native`, `segmap_j10`: -inf; BEVPlace++ 58, EgoNN 99, UniLGL 508 / 1079, MapClosures 5 / 4 inliers); `heldout_eval.py` 186-187, 354-355 | The Sejong rule gives values from Riverside01 -> 03 (113 revisits, OS1-64). Inlier counts grow with point density; the OS2-128 has twice the rings. Ours sets its thresholds from the Town01 map. The verdict "ahead" is then taken at stale baseline thresholds. | The paired verdict at three operating points of each baseline: Sejong rule, oracle threshold (R100), no threshold. "Ahead" is written only if it holds at all three. |
| 16 | Protocol 154; `riv.py` 47-51; loader.md 5 item 8; `heldout_eval.py` 82-83 | Two ImLPR rows (k = 8, k = 15) without a rule which one is compared; the second row is in no code (`BASES`, `thresholds.json`, chain 239-245). | Both rows are computed. Every comparison uses the row with the higher R100 (b) for ImLPR. Both use the MulRan threshold. |
| 17 | `segmap_core.py` 59-63 against its own comment | The MulRan values were made by two rules: cut 0.73 m above the ground, and a step that gives the KITTI point count per scan. The copy (-1.63 m, step 3) breaks both on HeLiPR: measured height 1.86 m (loader.md 3), 114,537 points per scan (loader.md 1) against about 39,000 on MulRan (65,536 less the 40 % without return, loader.md 5 item 5). By the rules: -1.86 m and step 9. SegMap gets three times its design input. | The values follow the two rules with the sample numbers (-1.86 m, 9), or the MulRan copy is kept and named a copy with the density stated. Decided before the first Town read. |
| 18 | Protocol 11-12, 205-213 | One map session, one query session, one city: a single case. The block bootstrap gives the spread over places of this pair, not over data sets. "Held-out evidence" cannot carry "the rates hold on unseen data". | Fixed wording per outcome (section 5, line C1). |
| 19 | `CLAUDE.md` (history made linear 2026-12-08), `01_protocol.md` 264-265 | The pre-registration lives in a private repository whose history was rewritten twice. A reviewer cannot verify "committed before". | Before the first Town read the run commit id goes to a third party (public remote, time-stamp service, or mail to a co-author). Author's action. |

## 3. Repeat risks and inconsistencies (S3)

| # | Where | What | Fix |
|---|---|---|---|
| 20 | `xs.py` 194-198; `heldout_chain.sh` 56, 217; loader.md 6 | STD at 1 m entries: NCLT (6,749 key frames) passed 10 GB. Town01 is taken as 10,000 entries with denser scans. The 2 m rule names NCLT and Sejong only. The repair is a frozen-path edit chosen after a kill. | Rule now: STD map entries every 2 m when the map has more than 6,000 entries at 1 m (count from the truth). Logged as allowed change. |
| 21 | `xs.py` 39-41, 202, 250; `heldout_chain.sh` 47, 76, 95-111; loader.md 8 | Key-frame clouds of STD / BTC go to `lidar_benchmarks/helipr_kf` on the repository disk, not to `helipr_xs`. No link is made. Stored MulRan clouds: 0.99-1.36 MB each (Sejong01 18,189 files, 17.9 GB). About 18,000 key frames: 18-25 GB or more. The chain asks for 3 GB. The 25 GB estimate omits them; with two rotation modes the T9 need is roughly 60-70 GB (not measured) of 101 GB free. | `helipr_kf` linked to the T9; repository limit 10 GB; T9 limit 80 GB. |
| 22 | `heldout_chain.sh` 153-158; `heldout_truth.py` 73-76, 83-88; `heldout_eval.py` 656-657 | Session check: a part that dies or a read error on the NAS (status `error ...`) is merged as it is; the merged file blocks a redo; a missing file drops the corrected column without a message. | `merge` refuses unless every planned frame is present and no status starts with `error`; the evaluator refuses without the file. |
| 23 | `heldout_loader.py` 218-244; `heldout_chain.sh` 143-145 | The Town loader check writes numbers and never fails. Whether a number is a fault is judged by eye. | Pass rule for the frame check: share at the truth above both alternatives; stamps: 0 scans dropped inside the truth span. Else stop before step 4. |
| 24 | Protocol 178; `heldout_chain.sh` 57; `heldout_eval.py` 639-641 | Run time "full chain, exclusive GPU lock" is promised; the chain runs under the shared lock and the evaluator prints wall times of the rows. | Struck from the held-out result, or one timing step defined now (400 spread queries, exclusive lock, after the rows, answers not scored). |
| 25 | Protocol 122-123 against `truth_fix.py` 176-177 | "Start: the stored truth only" - with a rotation mode the session check starts from the changed rotation. | Text: start = the poses of the mode; one session check per mode. |
| 26 | `data.py` 303-305; orient.md 10 | `frames.npz` caches the truth with no link to the file hash. The page says the rotations were "updated correctly" in 2023-08; the release on the NAS is not known. | The chain refuses if a Town `frames.npz` exists before step 1. The dataset authors are asked about the pitch with the sample numbers before the run. |
| 27 | Texts | Protocol 28-29 "run commit = protocol commit + the loader commits only" (chain, evaluator and orientation commits exist). Protocol 53 `.tar.gz` (is `.tar.xz`), 54 `global_Ouster_gt.txt` (not in the sample; check 5.2 is skipped without a log entry). Protocol 61 "a map keyframe within 5 m" against `xs_eval.py` 58-61 (map entries at 1 m). Protocol 213 "820 control queries" (the other-place control adds about 322). loader.md 130 (two bullets merged into one broken line; "the chain stops at the tables step" is no longer true). Chain header 25-26 and loader.md 8 "key-frame clouds" under `helipr_xs` (finding 21). `heldout_orient.py` 5 "with the stored truth and with the truth times C" (the code runs three modes). | Corrected in the log entry (line D1) and in loader.md. |

## 4. Checked and found sound

- Truth does not reach a query: ours, the accumulated window (`lc.py` 598-669), STD / BTC key frames (`xs.py` 70-95),
  SegMap and UniLGL query windows use scans and odometry only. Truth poses enter map builders, `score_rows`, the
  session check and the orientation script. `run_unilgl.py` 183 uses truth on the map side and in the oracle form
  `j10gt`, which the chain does not call.
- Query and keyframe lists do not depend on the rotation mode: `keyframes` and `sampled` use positions only
  (`data.py` 401-416), and no mode changes a position (375-390). Rows of two modes pair one to one.
- Mode `off` returns the stored array itself (`data.py` 380-381).
- Frozen-path diff since 35916a04: lookup entries and one new phase per runner; no existing value changed. The values
  it adds are choices and must be logged: EgoNN ground -0.9, SegMap ground / step / `ADD_M`, ImLPR k and range 200 m.
- Control parts: the chain writes what the protocol says (every 10th Town02 query on DCC01; every 10th DCC02 query on
  Town01, `xs.py` 240-243). Any answer of a non-own row counts as false (`paper_tables/tables.py` 37-44), also when
  the two local frames give a small distance by chance.
- `thresholds.json` holds all 16 baseline keys of the evaluator; the four a5 lines it reads exist with `two`, `F`, `hi`.
- Out-of-map counts: chain step 5 and the evaluator use the same rule (3-D distance to 2 m keyframes) and the
  evaluator compares the two counts.
- Scoring rules are imported, not copied; the evaluator reproduces the stored Sejong numbers (loader.md 8; not re-run).
- `map_null.raw_fn` (771) refuses a map whose keyframe poses differ from the loader poses. It guards the modes
  `final_accr` and `f3_accr` only.
- No de-skew, file stamp as reference time: the same input for every method. At 8.6 m/s the sweep spans 0.9 m; this
  is inside the 2 m class for all methods alike.
- `GRID_ZMIN = -1.2 m` with the sensor at 1.86 m cuts 0.66 m above the ground: the ground is out, as on MulRan.
- Car row on the OS2-128: with the sensor at 1.86 m the upper beam (+11.4 deg, loader.md 1) reaches the top of the
  2-5 m corner band from 16 m range. Fewer high points near the car than on a wider scanner; not a void test. Protocol 9 already says that front-end and method cannot be told
  apart; line C4 adds the counts that let a reader judge it.
- Position of the truth: belongs to the Ouster origin within 0.1 m (orient.md 3.6); a lever arm turned by twice the
  pitch error stays below 0.2 m.

## 5. Proposed log entry for protocol section 10 (one entry; proposal for the author, not written into the protocol)

Marks: (a) needed for a valid run, (b) advisable, (c) optional. `<...>` = the author fills in.

"<date>: changes before any Town file was read. Commit <id>.

Truth rotation (replaces the last CHOICE of section 5).
- T1 (a) Reason: on the sample the pitch rate of the truth is the negative of the pitch rate of the scans (slope
  -0.98), and the stored rotation is 3-5.6 deg off the scan frame (heldout_orient.md). No method answer was used.
- T2 (a) Per sequence, inside the chain, after the record step and the loader checks, from scans and truth only:
  `heldout_orient.py estimate`, `ratetest`, `decide` at commit <id>. Numbers: rate slopes s_x, s_y, s_z (truth on
  GICP, pairs i, i + 5) and elevation slope e (truth only). Each with a 95 % interval (2,000 draws of 10 s blocks,
  seed 20261226). Data rule: at least 300 kept pairs and at least half of all pairs kept; e is used only if the
  grade spread (p90 - p10) is at least 0.5 deg.
- T3 (a) Mirrored: interval of s_y below -0.5 and (if used) interval of e above 1. The ZYX pitch of each truth
  rotation is negated; then the intervals of all three slopes must lie above +0.5. Correct: intervals of s_x, s_y,
  s_z above +0.5 and (if used) interval of e below 1. Any other case: stop. The limits are the midpoints of the
  model values (+1 / -1; 0 / 2), not fitted to the sample.
- T4 (a) Constant: after T3 each rotation is right-multiplied by C = Rz(yaw) Ry(pitch), with pitch and yaw the
  second and third value of `C_flip_roll_pitch_yaw_deg` (mirrored) or `C_roll_pitch_yaw_deg` (correct) of
  `estimate`; roll 0 (not determined: bootstrap sd 1.2-8.9 deg on the sample). Positions never change. Mode, C and
  all numbers go to `docs/proof/heldout_orient/<seq>_mode.json`, committed before the session check. The loader
  reads only this file; the chain records the mode.
- T5 (a) Test on other data: `heldout_orient.py check` per sequence. Pass: with the chosen mode the median share
  within 0.3 m is not lower, and the median |dz| at 45-60 m not higher, than with the stored rotation. Else stop.
- T6 (a) Stop: no rotation is changed. The run goes on as protocol version 1 (stored rotation only). The paper
  reports the stop and its numbers.
- T7 (a) Two runs, each in its own output root: rule mode (headline) and stored rotation. Each has its own map,
  map-only steps and session check (start: the poses of the mode). Ours: both runs in full.
- T8 (b) Every baseline row in both runs. Shared between the runs: landmark files, descriptors, key-frame clouds,
  odometry.
- T9 (b) One more class column in every table of both runs: answer within 2 m and 5 deg of heading (no roll, no
  pitch).
- T10 (b) The paper states: the change helps ours more than the retrieval baselines, because the map of ours is
  built from truth poses and the vote takes the vertical as known. The dataset authors are told of the sample
  result before the run. A corrected file released by them before the first Town read replaces the rule.

Rules of the run (section 8).
- R1 (a) Step 9 runs only when every expected row file exists with its expected query count (list written by the
  chain before step 7). The evaluator refuses with a missing row. A row given up is named here before step 9.
- R2 (a) Fault = the loader does not deliver what sections 3-5 state, a crash, or a memory stop. Landmark counts and
  map-only statistics are results. Sections 3 and 4 never change.
- R3 (a) Allowed changes in frozen paths, fixed now: `mapclosures/chain.sh` passes `--odo` to its jobs; STD map
  entries every 2 m when the map has more than 6,000 entries at 1 m. No other.
- R4 (a) Frozen list of the chain: also `configs/lidar_benchmarks`, `scripts/spires_baselines`,
  `scripts/lidar_benchmarks`, `scripts/proof`, `scripts/paper_tables`. The record step stores the SHA-256 of
  `mulran_xs/thresholds.json`, `a5.json`, `tables.json`, `car.json`, `odoa.json` and of the baseline weights. The
  evaluator refuses a dirty tree and writes result files named by its commit. A second scoring is logged here.
- R5 (a) Before the first Town read the complete chain runs once on the sample (scratch root; no scoring). Every
  step must write its row file.
- R6 (a) The orientation script reads Town only inside the chain. The chain refuses if a Town `frames.npz` exists
  before step 1.
- R7 (a) Session check: the merge refuses unless every planned frame is present and no status is an error.
- R8 (b) Loader check on Town, pass rule: frame-check share at the truth above the turned and the mirrored form;
  no scan dropped inside the truth span. Else stop before the session check.
- R9 (b) `helipr_kf` on the T9; limits 10 GB (repository disk) and 80 GB (T9).
- R10 (b) The id of the run commit is given to a third party before the first Town read: <where>.

Results and claims (section 7).
- C1 (a) Primary result: row <`ours_ufa3`, the final design; the author confirms>, rule-mode rotation, total (no
  direction split). Found: recall of form (a) by pose. False: wrong + control answers. Everything else is secondary.
  Wording fixed now: "one held-out pair; the rates of the car sets were / were not contradicted". Not written: that
  the rates hold on unseen data.
- C2 (a) Points the protocol left open: as set in `heldout_eval.py` at commit <id>, section "Open points" (ten
  points), with the changes of C3.
- C3 (b) Bounds. Control, out-of-map and wrong answers: one-sided Fisher test at 5 % against the car line (wrong:
  1 of 100,036). "Does not carry over" only if p < 0.05. For k = 0: "below 3 / n (95 %); the car rate is not
  confirmed". No statement for a line with fewer than 300 queries. Found: form (a) by pose and the band 0-5 m
  beside the lowest car set, as a description.
- C4 (b) Reported before scoring, from scans only: landmarks per query (objects, corners) and the share of queries
  below 10 landmarks, beside the same numbers of the six car sets.
- C5 (b) Hard negatives of the same scanner: the cut-map check of `scripts/proof/cut_map.py` on Town01 (seed
  20261226, stretches 200 m and 500 m, at most 40 % removed), ours, both query forms, after the main rows.
- C6 (c) Run time: not part of the held-out result. Or: 400 spread queries, exclusive lock, after the rows;
  answers not scored.

Baselines (section 6).
- B1 (a) Values added with the loader, logged as CHOICE: EgoNN ground cut -0.9 m; SegMap `ADD_M` 1.0 m; MapClosures
  as its MulRan rows; UniLGL intensity factor 1/8; thresholds of `segmap_native` and `segmap_j10`: none (the MulRan
  across-session value).
- B2 (b) SegMap ground and step by the two rules that gave the MulRan values, with the sample numbers: -1.86 m,
  step 9. [Or: the MulRan copy -1.63 m, step 3, with the point count per scan stated.]
- B3 (b) ImLPR: rows k = 8 (paper) and k = 15 (authors' script). Every comparison uses the row with the higher
  R100 (b). Both use the MulRan threshold.
- B4 (b) Verdict ours against a baseline at three operating points of the baseline: Sejong rule, oracle threshold,
  no threshold. "Ahead" only if ahead at all three.
- B5 (b) UniLGL: median and 99 % value of the intensity of the sample against MulRan DCC01, measured before the
  first Town read. The factor 1/8 stays if the medians agree within a factor 2; else the factor that makes them
  equal.
- B6 (c) Row D of the car tables (map procedure on the baseline's own score) for the table baselines.

Texts.
- D1 (a) Section 2: run commit = protocol commit + loader, chain, evaluator and orientation commits; frozen paths
  as R4. Section 3: archive `Ouster.tar.xz`; check 5.2 runs only if both global files exist, else logged here.
  Section 3: positive = map entry (1 m) within 5 m. Section 5.3: start as T7. Section 9: about 820 + 320 control
  queries."
