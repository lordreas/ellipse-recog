# Four offline checks asked by the critique of the paper outline (2026-12-25)

Question: four checks that a reviewer asked for, made from stored rows only. No GPU job, no engine run, no raw scan
read, nothing in `src/` and no stored row or table changed. Every number below is counted again by the scripts of
this document; where a document gives another number, both are given.

Commands (each one reproduces its tables; output also in `data/work/demos/proof/critique/*.json`):

```
env -u PYTHONPATH uv run python scripts/proof/crit_f.py sweep     # check 1, tables 1.1-1.4
env -u PYTHONPATH uv run python scripts/proof/crit_f.py margin    # check 1, tables 1.5-1.7
env -u PYTHONPATH uv run python scripts/proof/crit_rate.py        # check 2, table 2.1 and figs/critique_rate.png
env -u PYTHONPATH uv run python scripts/proof/crit_near.py        # check 3, tables 3.1-3.6
```

## Terms

- **Two-test rule** (frozen design): answer if S >= 3 and G >= 3. S = -log10 of the tail probability of the count s
  of the pick under the map's wrong-place counts; G = the same for the lead g over the best other place more than
  5 m away ([map_null.md](../map_null.md) sections 13, 15). **eps**: the nominal level of each test; S >= -log10 eps
  and G >= -log10 eps. The frozen eps is 1e-3.
- **Third test F**: F >= level, F = -log10[q (1 - ln q)], q = P_b(s) P_o(o), o = the count over the query objects
  only ([map_null.md](../map_null.md) section 17). Adopted level 3.7.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer. The 2 m is the 3D position error (the rows store `te` = norm of the 3D
  difference; checked: equal to the norm of the horizontal and the height error on every near answer, difference 0).
  **False answer**: a wrong answer or any answer to a control query.
- **Control query**: a query against the map of another place. **Out-of-map query**: the truth is far from every map
  keyframe (car: more than 50 m single scan, 120 m accumulated; Road Trip: more than 200 m).
- **Accumulated query**: the scan plus earlier scans of the last 60 m by odometry. **Stored odometry**: the odometry
  of the stored rows. **A odometry (repair A)**: the repaired odometry of [odo_fix.md](../odo_fix.md).
- **Development data** ([final_design_f.md](../final_design_f.md) section 1, [fp_audit.md](../fp_audit.md) section 1):
  KITTI loop closure 03, 04, 07, 09, 10, 13, 15, 16, 18; MulRan Riverside03 (loop closure and against Riverside01);
  NCLT 2012-05-26 and 2012-08-20 against 2012-01-15; Road Trip city route and short road. **Locked data**: all
  other sets, among them all six car test sets and the Road Trip freeway, farm and three loops.
- **Place**: false answers whose true positions are linked by less than 50 m (single linkage). **Interval by
  places**: exact (Clopper-Pearson) 95 % interval on k / deff events in n / deff decisions, deff = sum(size^2) /
  sum(size) over the places ([tail_diagnostics_proof.md](tail_diagnostics_proof.md), code of `tail_proof.py`).
- **Direction** (Road Trip only): same or opposite heading to the map drive at the nearest map keyframe. Road Trip
  numbers are per direction only.

## Check 1. Sensitivity of the third test F

**Question.** How do the rows change when the level of F moves from 3.0 to 4.5 (S and G fixed at 3)? How far is each
false answer from the level? At which level is each stored false answer removed, and at what price?

**Method.** The rows of `data/work/demos/final_f/rows/` hold S, G and F of every query that the two-test rule
answered (F only removes answers, so a level only needs these rows). For each level an answer is kept if F >= level.
Development car drives: the audit's development rows (`scripts/fp_audit/fp_table.sets()`, single scan only; F
written again from S and O). Hard queries: the 7 rows of `final_f/tables/hard.json` (the only hard queries that pass
S and G).

**Table 1.1. Development data**: found / near / wrong / refused (control answers in brackets) per F level.

| Set | no F | 3.0 | 3.1 | 3.2 | 3.3 | 3.4 | 3.5 | 3.6 | 3.7 | 3.8 | 3.9 | 4.0 | 4.1 | 4.2 | 4.3 | 4.4 | 4.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RT short road (dev), same, single | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 |
| RT short road (dev), opposite, single | 628 / 1 / 1 / 915 | 628 / 0 / 0 / 917 | 628 / 0 / 0 / 917 | 628 / 0 / 0 / 917 | 628 / 0 / 0 / 917 | 627 / 0 / 0 / 918 | 627 / 0 / 0 / 918 | 626 / 0 / 0 / 919 | 626 / 0 / 0 / 919 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 | 624 / 0 / 0 / 921 |
| RT city route (dev), same, single | 20520 / 6 / 8 / 7814 | 20517 / 6 / 2 / 7823 | 20516 / 5 / 2 / 7825 | 20515 / 5 / 2 / 7826 | 20514 / 5 / 2 / 7827 | 20513 / 5 / 1 / 7829 | 20512 / 3 / 0 / 7833 | 20510 / 3 / 0 / 7835 | 20510 / 3 / 0 / 7835 | 20510 / 3 / 0 / 7835 | 20503 / 3 / 0 / 7842 | 20503 / 3 / 0 / 7842 | 20501 / 3 / 0 / 7844 | 20498 / 3 / 0 / 7847 | 20494 / 3 / 0 / 7851 | 20492 / 3 / 0 / 7853 | 20484 / 3 / 0 / 7861 |
| RT city route (dev), opposite, single | 2612 / 0 / 1 / 5184 | 2612 / 0 / 0 / 5185 | 2612 / 0 / 0 / 5185 | 2612 / 0 / 0 / 5185 | 2612 / 0 / 0 / 5185 | 2611 / 0 / 0 / 5186 | 2611 / 0 / 0 / 5186 | 2611 / 0 / 0 / 5186 | 2611 / 0 / 0 / 5186 | 2611 / 0 / 0 / 5186 | 2610 / 0 / 0 / 5187 | 2609 / 0 / 0 / 5188 | 2608 / 0 / 0 / 5189 | 2606 / 0 / 0 / 5191 | 2606 / 0 / 0 / 5191 | 2606 / 0 / 0 / 5191 | 2606 / 0 / 0 / 5191 |
| RT short road (dev), same, accumulated (A) | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 |
| RT short road (dev), opposite, accumulated (A) | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 |
| RT city route (dev), same, accumulated (A) | 21983 / 5 / 5 / 6355 | 21983 / 5 / 1 / 6359 | 21983 / 5 / 1 / 6359 | 21983 / 5 / 1 / 6359 | 21982 / 5 / 1 / 6360 | 21982 / 5 / 1 / 6360 | 21982 / 5 / 1 / 6360 | 21982 / 5 / 0 / 6361 | 21982 / 5 / 0 / 6361 | 21982 / 5 / 0 / 6361 | 21982 / 5 / 0 / 6361 | 21982 / 5 / 0 / 6361 | 21982 / 5 / 0 / 6361 | 21981 / 5 / 0 / 6362 | 21980 / 5 / 0 / 6363 | 21978 / 5 / 0 / 6365 | 21978 / 5 / 0 / 6365 |
| RT city route (dev), opposite, accumulated (A) | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 | 3109 / 2 / 0 / 4686 |
| dev_kitti (single) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) | 1660 / 0 / 0 / 12019 (0) |
| dev_mulran_lc (single) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2014 / 0 / 0 / 3287 (0) | 2013 / 0 / 0 / 3288 (0) | 2013 / 0 / 0 / 3288 (0) | 2010 / 0 / 0 / 3291 (0) | 2010 / 0 / 0 / 3291 (0) |
| dev_mulran_xs (single) | 1530 / 969 / 0 / 2802 (0) | 1504 / 949 / 0 / 2848 (0) | 1490 / 946 / 0 / 2865 (0) | 1479 / 940 / 0 / 2882 (0) | 1461 / 929 / 0 / 2911 (0) | 1450 / 918 / 0 / 2933 (0) | 1434 / 912 / 0 / 2955 (0) | 1414 / 899 / 0 / 2988 (0) | 1391 / 890 / 0 / 3020 (0) | 1372 / 872 / 0 / 3057 (0) | 1351 / 858 / 0 / 3092 (0) | 1333 / 843 / 0 / 3125 (0) | 1315 / 817 / 0 / 3169 (0) | 1285 / 804 / 0 / 3212 (0) | 1261 / 793 / 0 / 3247 (0) | 1237 / 773 / 0 / 3291 (0) | 1203 / 754 / 0 / 3344 (0) |
| dev_nclt (single) | 8127 / 7 / 0 / 2878 (0) | 8067 / 7 / 0 / 2938 (0) | 8055 / 6 / 0 / 2951 (0) | 8038 / 6 / 0 / 2968 (0) | 8018 / 6 / 0 / 2988 (0) | 7999 / 5 / 0 / 3008 (0) | 7960 / 5 / 0 / 3047 (0) | 7926 / 5 / 0 / 3081 (0) | 7892 / 5 / 0 / 3115 (0) | 7843 / 4 / 0 / 3165 (0) | 7799 / 4 / 0 / 3209 (0) | 7745 / 4 / 0 / 3263 (0) | 7697 / 4 / 0 / 3311 (0) | 7634 / 3 / 0 / 3375 (0) | 7564 / 3 / 0 / 3445 (0) | 7502 / 3 / 0 / 3507 (0) | 7422 / 2 / 0 / 3588 (0) |

**Table 1.2. Locked data** (not used for the choice of the level).

| Set | no F | 3.0 | 3.1 | 3.2 | 3.3 | 3.4 | 3.5 | 3.6 | 3.7 | 3.8 | 3.9 | 4.0 | 4.1 | 4.2 | 4.3 | 4.4 | 4.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI global localisation, single | 2466 / 0 / 0 / 4669 (0) | 2466 / 0 / 0 / 4669 (0) | 2466 / 0 / 0 / 4669 (0) | 2466 / 0 / 0 / 4669 (0) | 2466 / 0 / 0 / 4669 (0) | 2466 / 0 / 0 / 4669 (0) | 2465 / 0 / 0 / 4670 (0) | 2465 / 0 / 0 / 4670 (0) | 2465 / 0 / 0 / 4670 (0) | 2464 / 0 / 0 / 4671 (0) | 2462 / 0 / 0 / 4673 (0) | 2460 / 0 / 0 / 4675 (0) | 2460 / 0 / 0 / 4675 (0) | 2460 / 0 / 0 / 4675 (0) | 2459 / 0 / 0 / 4676 (0) | 2459 / 0 / 0 / 4676 (0) | 2458 / 0 / 0 / 4677 (0) |
| KITTI global localisation, accumulated | 2709 / 14 / 0 / 4412 (0) | 2709 / 13 / 0 / 4413 (0) | 2709 / 13 / 0 / 4413 (0) | 2709 / 13 / 0 / 4413 (0) | 2709 / 13 / 0 / 4413 (0) | 2709 / 13 / 0 / 4413 (0) | 2708 / 13 / 0 / 4414 (0) | 2708 / 13 / 0 / 4414 (0) | 2708 / 13 / 0 / 4414 (0) | 2708 / 13 / 0 / 4414 (0) | 2707 / 13 / 0 / 4415 (0) | 2707 / 13 / 0 / 4415 (0) | 2707 / 13 / 0 / 4415 (0) | 2704 / 13 / 0 / 4418 (0) | 2704 / 13 / 0 / 4418 (0) | 2704 / 13 / 0 / 4418 (0) | 2703 / 13 / 0 / 4419 (0) |
| KITTI loop closure, single | 2958 / 0 / 0 / 14177 (0) | 2958 / 0 / 0 / 14177 (0) | 2958 / 0 / 0 / 14177 (0) | 2958 / 0 / 0 / 14177 (0) | 2958 / 0 / 0 / 14177 (0) | 2958 / 0 / 0 / 14177 (0) | 2957 / 0 / 0 / 14178 (0) | 2957 / 0 / 0 / 14178 (0) | 2956 / 0 / 0 / 14179 (0) | 2956 / 0 / 0 / 14179 (0) | 2955 / 0 / 0 / 14180 (0) | 2954 / 0 / 0 / 14181 (0) | 2952 / 0 / 0 / 14183 (0) | 2947 / 0 / 0 / 14188 (0) | 2947 / 0 / 0 / 14188 (0) | 2946 / 0 / 0 / 14189 (0) | 2946 / 0 / 0 / 14189 (0) |
| KITTI loop closure, accumulated | 3282 / 15 / 1 / 13837 (0) | 3282 / 15 / 1 / 13837 (0) | 3282 / 15 / 1 / 13837 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3282 / 15 / 0 / 13838 (0) | 3281 / 15 / 0 / 13839 (0) | 3280 / 15 / 0 / 13840 (0) | 3279 / 15 / 0 / 13841 (0) | 3278 / 15 / 0 / 13842 (0) | 3278 / 15 / 0 / 13842 (0) | 3276 / 15 / 0 / 13844 (0) |
| MulRan loop closure, single | 9890 / 27 / 1 / 11503 (0) | 9889 / 27 / 1 / 11504 (0) | 9889 / 27 / 1 / 11504 (0) | 9887 / 27 / 1 / 11506 (0) | 9887 / 27 / 1 / 11506 (0) | 9887 / 27 / 1 / 11506 (0) | 9886 / 27 / 1 / 11507 (0) | 9883 / 27 / 1 / 11510 (0) | 9882 / 27 / 1 / 11511 (0) | 9879 / 27 / 0 / 11515 (0) | 9876 / 27 / 0 / 11518 (0) | 9873 / 27 / 0 / 11521 (0) | 9869 / 27 / 0 / 11525 (0) | 9868 / 27 / 0 / 11526 (0) | 9864 / 27 / 0 / 11530 (0) | 9862 / 27 / 0 / 11532 (0) | 9858 / 27 / 0 / 11536 (0) |
| MulRan loop closure, accumulated | 10057 / 121 / 0 / 11243 (0) | 10052 / 121 / 0 / 11248 (0) | 10050 / 121 / 0 / 11250 (0) | 10047 / 121 / 0 / 11253 (0) | 10045 / 121 / 0 / 11255 (0) | 10043 / 121 / 0 / 11257 (0) | 10041 / 121 / 0 / 11259 (0) | 10036 / 121 / 0 / 11264 (0) | 10035 / 121 / 0 / 11265 (0) | 10033 / 121 / 0 / 11267 (0) | 10028 / 121 / 0 / 11272 (0) | 10028 / 121 / 0 / 11272 (0) | 10025 / 121 / 0 / 11275 (0) | 10022 / 121 / 0 / 11278 (0) | 10020 / 121 / 0 / 11280 (0) | 10012 / 121 / 0 / 11288 (0) | 10006 / 121 / 0 / 11294 (0) |
| MulRan across sessions, single | 2886 / 3422 / 0 / 1832 (0) | 2885 / 3418 / 0 / 1837 (0) | 2885 / 3418 / 0 / 1837 (0) | 2885 / 3416 / 0 / 1839 (0) | 2885 / 3416 / 0 / 1839 (0) | 2883 / 3414 / 0 / 1843 (0) | 2881 / 3411 / 0 / 1848 (0) | 2881 / 3408 / 0 / 1851 (0) | 2881 / 3408 / 0 / 1851 (0) | 2880 / 3406 / 0 / 1854 (0) | 2878 / 3404 / 0 / 1858 (0) | 2878 / 3400 / 0 / 1862 (0) | 2875 / 3398 / 0 / 1867 (0) | 2871 / 3393 / 0 / 1876 (0) | 2870 / 3387 / 0 / 1883 (0) | 2864 / 3380 / 0 / 1896 (0) | 2860 / 3373 / 0 / 1907 (0) |
| MulRan across sessions, accumulated | 2861 / 3488 / 0 / 1791 (0) | 2859 / 3488 / 0 / 1793 (0) | 2858 / 3488 / 0 / 1794 (0) | 2857 / 3488 / 0 / 1795 (0) | 2857 / 3488 / 0 / 1795 (0) | 2856 / 3485 / 0 / 1799 (0) | 2855 / 3484 / 0 / 1801 (0) | 2852 / 3481 / 0 / 1807 (0) | 2848 / 3480 / 0 / 1812 (0) | 2847 / 3475 / 0 / 1818 (0) | 2842 / 3470 / 0 / 1828 (0) | 2839 / 3467 / 0 / 1834 (0) | 2829 / 3461 / 0 / 1850 (0) | 2823 / 3453 / 0 / 1864 (0) | 2813 / 3449 / 0 / 1878 (0) | 2797 / 3442 / 0 / 1901 (0) | 2784 / 3438 / 0 / 1918 (0) |
| NCLT, single | 20858 / 268 / 0 / 6844 (0) | 20754 / 265 / 0 / 6951 (0) | 20728 / 264 / 0 / 6978 (0) | 20703 / 264 / 0 / 7003 (0) | 20655 / 264 / 0 / 7051 (0) | 20601 / 264 / 0 / 7105 (0) | 20556 / 263 / 0 / 7151 (0) | 20475 / 257 / 0 / 7238 (0) | 20383 / 250 / 0 / 7337 (0) | 20279 / 246 / 0 / 7445 (0) | 20178 / 243 / 0 / 7549 (0) | 20061 / 240 / 0 / 7669 (0) | 19920 / 236 / 0 / 7814 (0) | 19798 / 229 / 0 / 7943 (0) | 19649 / 224 / 0 / 8097 (0) | 19475 / 220 / 0 / 8275 (0) | 19313 / 218 / 0 / 8439 (0) |
| NCLT, accumulated | 22105 / 1567 / 0 / 4298 (0) | 22041 / 1561 / 0 / 4368 (0) | 22024 / 1559 / 0 / 4387 (0) | 22007 / 1556 / 0 / 4407 (0) | 21983 / 1552 / 0 / 4435 (0) | 21947 / 1544 / 0 / 4479 (0) | 21908 / 1541 / 0 / 4521 (0) | 21866 / 1534 / 0 / 4570 (0) | 21814 / 1526 / 0 / 4630 (0) | 21756 / 1519 / 0 / 4695 (0) | 21696 / 1510 / 0 / 4764 (0) | 21623 / 1496 / 0 / 4851 (0) | 21551 / 1483 / 0 / 4936 (0) | 21468 / 1471 / 0 / 5031 (0) | 21363 / 1457 / 0 / 5150 (0) | 21243 / 1445 / 0 / 5282 (0) | 21133 / 1434 / 0 / 5403 (0) |
| MulRan Sejong, single | 9579 / 1942 / 0 / 6714 (0) | 9579 / 1941 / 0 / 6715 (0) | 9579 / 1941 / 0 / 6715 (0) | 9578 / 1941 / 0 / 6716 (0) | 9578 / 1939 / 0 / 6718 (0) | 9576 / 1939 / 0 / 6720 (0) | 9572 / 1938 / 0 / 6725 (0) | 9568 / 1935 / 0 / 6732 (0) | 9555 / 1934 / 0 / 6746 (0) | 9538 / 1931 / 0 / 6766 (0) | 9523 / 1927 / 0 / 6785 (0) | 9504 / 1920 / 0 / 6811 (0) | 9469 / 1913 / 0 / 6853 (0) | 9443 / 1905 / 0 / 6887 (0) | 9414 / 1895 / 0 / 6926 (0) | 9357 / 1882 / 0 / 6996 (0) | 9302 / 1868 / 0 / 7065 (0) |
| MulRan Sejong, accumulated | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10413 / 2107 / 0 / 5715 (0) | 10410 / 2106 / 0 / 5719 (0) | 10402 / 2103 / 0 / 5730 (0) | 10389 / 2100 / 0 / 5746 (0) | 10370 / 2097 / 0 / 5768 (0) | 10355 / 2096 / 0 / 5784 (0) | 10326 / 2092 / 0 / 5817 (0) | 10298 / 2086 / 0 / 5851 (0) | 10270 / 2080 / 0 / 5885 (0) | 10238 / 2075 / 0 / 5922 (0) | 10203 / 2066 / 0 / 5966 (0) |
| RT loop 2024-12-04, same, single | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 | 4849 / 0 / 0 / 2777 |
| RT loop 2024-12-04, opposite, single | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| RT farm, same, single | 13688 / 0 / 0 / 3573 | 13688 / 0 / 0 / 3573 | 13688 / 0 / 0 / 3573 | 13688 / 0 / 0 / 3573 | 13688 / 0 / 0 / 3573 | 13686 / 0 / 0 / 3575 | 13686 / 0 / 0 / 3575 | 13686 / 0 / 0 / 3575 | 13685 / 0 / 0 / 3576 | 13685 / 0 / 0 / 3576 | 13683 / 0 / 0 / 3578 | 13683 / 0 / 0 / 3578 | 13682 / 0 / 0 / 3579 | 13681 / 0 / 0 / 3580 | 13675 / 0 / 0 / 3586 | 13672 / 0 / 0 / 3589 | 13670 / 0 / 0 / 3591 |
| RT farm, opposite, single | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 |
| RT freeway, same, single | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 | 8932 / 0 / 0 / 534 |
| RT freeway, opposite, single | 1568 / 0 / 0 / 7862 | 1568 / 0 / 0 / 7862 | 1568 / 0 / 0 / 7862 | 1566 / 0 / 0 / 7864 | 1566 / 0 / 0 / 7864 | 1565 / 0 / 0 / 7865 | 1565 / 0 / 0 / 7865 | 1565 / 0 / 0 / 7865 | 1564 / 0 / 0 / 7866 | 1563 / 0 / 0 / 7867 | 1562 / 0 / 0 / 7868 | 1562 / 0 / 0 / 7868 | 1562 / 0 / 0 / 7868 | 1562 / 0 / 0 / 7868 | 1561 / 0 / 0 / 7869 | 1560 / 0 / 0 / 7870 | 1560 / 0 / 0 / 7870 |
| RT loop 2025-07-18, same, single | 9108 / 1404 / 0 / 677 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9107 / 1404 / 0 / 678 | 9105 / 1403 / 0 / 681 | 9105 / 1403 / 0 / 681 | 9104 / 1403 / 0 / 682 |
| RT loop 2025-08-06, same, single | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 | 8311 / 1153 / 0 / 46 |
| RT loop 2025-08-06, opposite, single | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 |
| RT loop 2024-12-04, same, accumulated (A) | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 | 5141 / 26 / 0 / 2459 |
| RT loop 2024-12-04, opposite, accumulated (A) | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| RT farm, same, accumulated (A) | 13928 / 28 / 0 / 3305 | 13928 / 28 / 0 / 3305 | 13928 / 28 / 0 / 3305 | 13928 / 28 / 0 / 3305 | 13928 / 28 / 0 / 3305 | 13928 / 28 / 0 / 3305 | 13926 / 28 / 0 / 3307 | 13925 / 28 / 0 / 3308 | 13925 / 28 / 0 / 3308 | 13923 / 28 / 0 / 3310 | 13921 / 28 / 0 / 3312 | 13918 / 28 / 0 / 3315 | 13916 / 28 / 0 / 3317 | 13910 / 28 / 0 / 3323 | 13909 / 28 / 0 / 3324 | 13908 / 28 / 0 / 3325 | 13902 / 28 / 0 / 3331 |
| RT farm, opposite, accumulated (A) | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 |
| RT freeway, same, accumulated (A) | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9354 / 34 / 0 / 78 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 | 9353 / 34 / 0 / 79 |
| RT freeway, opposite, accumulated (A) | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3943 / 4 / 0 / 5483 | 3941 / 4 / 0 / 5485 | 3941 / 4 / 0 / 5485 | 3941 / 4 / 0 / 5485 | 3941 / 4 / 0 / 5485 | 3940 / 4 / 0 / 5486 | 3940 / 4 / 0 / 5486 | 3938 / 4 / 0 / 5488 | 3938 / 4 / 0 / 5488 | 3938 / 4 / 0 / 5488 |
| RT loop 2025-07-18, same, accumulated (A) | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 | 9348 / 1506 / 0 / 335 |
| RT loop 2025-08-06, same, accumulated (A) | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 | 5551 / 762 / 0 / 0 |
| RT loop 2025-08-06, opposite, accumulated (A) | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 |

At 3.7 every cell of tables 1.1 and 1.2 equals [final_design_f.md](../final_design_f.md) sections 3 and 5 and the
development counts of [fp_audit.md](../fp_audit.md) section 6 (MulRan across sessions 1,530 to 1,391; NCLT 8,127 to
7,892). The development car drives have no accumulated row with an object count (the audit made its accumulated
samples on the city route and the short road only).

**Table 1.3. Out-of-map and control lines of final_design_f.md section 4**: false answers per F level, and the F of
each false answer of the two-test rule. Lines without an object count are left out: farm on the freeway map and the
joint maps (0 false answers with two tests, so 0 at every level).

| Line | part | n | no F | 3.0 | 3.1 | 3.2 | 3.3 | 3.4 | 3.5 | 3.6 | 3.7 | 3.8 | 3.9 | 4.0 | 4.1 | 4.2 | 4.3 | 4.4 | 4.5 | F of the false answers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Car control (six sets), single | locked | 16758 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| Car outside the map (six sets), single | locked | 26916 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3.73 |
| Car control (six sets), accumulated | locked | 16758 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| Car outside the map (six sets), accumulated | locked | 13645 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| RT city route > 200 m, single | dev | 10066 | 9 | 2 | 2 | 2 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2.34, 2.40, 2.43, 2.54, 2.58, 2.78, 2.93, 3.35, 3.41 |
| RT city route > 200 m, accumulated (A) | dev | 10066 | 5 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2.20, 2.38, 2.46, 2.54, 3.59 |
| Hard queries, six car sets (12,000) | locked | - | 6 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 2.30, 3.76, 4.04, 4.24, 4.33, 6.12 |
| Hard queries, Road Trip (5,000) | locked | - | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 6.53 |

**Table 1.4. Every false answer of the two-test rule in the rows of tables 1.1 and 1.2, with its F** (it is removed
at every level above its F).

| Row group | part | query | F | removed at levels above |
|---|---|---|---|---|
| RT city route (dev), same, accumulated (A) | dev | RT acc A 2024-12-03-13-34 / 4132 | 3.59 | 3.59 |
| RT city route (dev), same, single | dev | RT single 2024-12-03-13-13 / 861 | 3.41 | 3.41 |
| RT city route (dev), same, single | dev | RT single 2024-12-03-13-13 / 863 | 3.35 | 3.35 |
| RT city route (dev), opposite, single | dev | RT single 2024-12-10-12-56 / 704 | 2.93 | 2.93 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-56 / 1 | 2.78 | 2.78 |
| RT short road (dev), opposite, single | dev | RT single 2024-12-04-15-10 / 85 | 2.62 | 2.62 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-38 / 814 | 2.58 | 2.58 |
| RT city route (dev), same, accumulated (A) | dev | RT acc A 2024-12-10-12-38 / 5180 | 2.54 | 2.54 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-07 / 831 | 2.54 | 2.54 |
| RT city route (dev), same, accumulated (A) | dev | RT acc A 2024-12-10-12-38 / 5156 | 2.46 | 2.46 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-07 / 851 | 2.43 | 2.43 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-07 / 1113 | 2.40 | 2.40 |
| RT city route (dev), same, accumulated (A) | dev | RT acc A 2024-12-10-12-07 / 6029 | 2.38 | 2.38 |
| RT city route (dev), same, single | dev | RT single 2024-12-10-12-56 / 897 | 2.34 | 2.34 |
| RT city route (dev), same, accumulated (A) | dev | RT acc A 2024-12-10-12-07 / 6941 | 2.20 | 2.20 |
| MulRan loop closure, single | locked | mlc single DCC03 / 2795 | 3.73 | 3.73 |
| KITTI loop closure, accumulated | locked | klc accumulated 08 / 913 | 3.18 | 3.18 |

**Table 1.5. The 20 stored false answers of the two-test design** ([fp_audit.md](../fp_audit.md) section 2, stored
odometry for rows 13-20). Rows 13-20 have their object count in the audit's accumulated samples only (city route and
loop 2024-12-04); F is written again from their S and O.

| # | set | row | query | answer to truth (m) | S | G | F | source |
|---|---|---|---|---|---|---|---|---|
| 1 | mlc | single | DCC03 / 2795 | 197.4 | 3.40 | 3.25 | 3.73 | final_f car row |
| 2 | klc | accumulated | 08 / 913 | 68.2 | 3.61 | 3.95 | 3.18 | final_f car row |
| 3 | rt_glen | single | 2024-12-03-13-13 / 861 | 2855.9 | 4.39 | 6.70 | 3.41 | final_f rt single |
| 4 | rt_glen | single | 2024-12-03-13-13 / 863 | 2871.5 | 4.22 | 3.46 | 3.35 | final_f rt single |
| 5 | rt_glen | single | 2024-12-10-12-07 / 831 | 2733.9 | 3.45 | 3.10 | 2.54 | final_f rt single |
| 6 | rt_glen | single | 2024-12-10-12-07 / 851 | 2856.5 | 3.34 | 3.19 | 2.43 | final_f rt single |
| 7 | rt_glen | single | 2024-12-10-12-07 / 1113 | 3737.6 | 3.30 | 4.09 | 2.40 | final_f rt single |
| 8 | rt_glen | single | 2024-12-10-12-38 / 814 | 2723.0 | 3.45 | 3.99 | 2.58 | final_f rt single |
| 9 | rt_glen | single | 2024-12-10-12-56 / 1 | 5540.3 | 3.05 | 3.26 | 2.78 | final_f rt single |
| 10 | rt_glen | single | 2024-12-10-12-56 / 704 | 2824.8 | 3.91 | 3.19 | 2.93 | final_f rt single |
| 11 | rt_glen | single | 2024-12-10-12-56 / 897 | 811.8 | 3.14 | 3.63 | 2.34 | final_f rt single |
| 12 | rt_short | single | 2024-12-04-15-10 / 85 | 16.4 | 3.58 | 3.53 | 2.62 | final_f rt single |
| 13 | rt_glen | acc | 2024-12-03-13-13 / 6756 | 2856.0 | 4.00 | 3.95 | 3.16 | audit accumulated sample (stored odometry) |
| 14 | rt_glen | acc | 2024-12-10-12-07 / 6941 | 3984.7 | 3.03 | 3.44 | 2.14 | audit accumulated sample (stored odometry) |
| 15 | rt_glen | acc | 2024-12-10-12-07 / 7354 | 3998.2 | 3.43 | 3.31 | 2.67 | audit accumulated sample (stored odometry) |
| 16 | rt_glen | acc | 2024-12-10-12-38 / 3960 | 1841.6 | 3.63 | 4.43 | 2.69 | audit accumulated sample (stored odometry) |
| 17 | rt_glen | acc | 2024-12-10-12-38 / 5156 | 2726.5 | 3.36 | 4.55 | 2.44 | audit accumulated sample (stored odometry) |
| 18 | rt_glen | acc | 2024-12-10-12-38 / 5180 | 2777.5 | 3.24 | 4.58 | 2.46 | audit accumulated sample (stored odometry) |
| 19 | rt_l1204 | acc | 2024-12-04-11-56 / 3752 | 16.2 | 6.78 | 3.67 | 19.98 | audit accumulated sample (stored odometry) |
| 20 | rt_l1204 | acc | 2024-12-04-12-08 / 3381 | 15.6 | 6.66 | 4.42 | 23.59 | audit accumulated sample (stored odometry) |

**Table 1.6. False answers of the two-test rule with the A odometry** (Road Trip accumulated; all on the city route,
development data).

| query | answer to truth (m) | truth to map (m) | S | G | F |
|---|---|---|---|---|---|
| 2024-12-03-13-34 / 4132 | 821 | 600 | 3.92 | 4.11 | 3.59 |
| 2024-12-10-12-38 / 5180 | 2778 | 1508 | 3.34 | 4.58 | 2.54 |
| 2024-12-10-12-38 / 5156 | 2726 | 1456 | 3.37 | 4.63 | 2.46 |
| 2024-12-10-12-07 / 6029 | 2853 | 1584 | 3.19 | 3.19 | 2.38 |
| 2024-12-10-12-07 / 6941 | 3985 | 2787 | 3.09 | 3.52 | 2.20 |

**Table 1.7. Margin view**: the stored false answers removed at each level (numbers of table 1.5), the A-odometry
false answers removed (table 1.6), and the found answers lost on the locked data against the two-test rule (found
answers of the two-test rule in the header).

| F level | stored false answers removed (# of fp_audit section 2) | A false answers removed (of 5) | kgl single (2466) | kgl accumulated (2709) | klc single (2958) | klc accumulated (3282) | mlc single (9890) | mlc accumulated (10057) | mxs single (2886) | mxs accumulated (2861) | nclt single (20858) | nclt accumulated (22105) | sejong single (9579) | sejong accumulated (10413) | RT single locked (46525) | RT acc A locked (47311) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.0 | 13: 5,6,7,8,9,10,11,12,14,15,16,17,18 | 4 | 0 | 0 | 0 | 0 | 1 | 5 | 1 | 2 | 104 | 64 | 0 | 0 | 1 | 0 |
| 3.1 | 13: 5,6,7,8,9,10,11,12,14,15,16,17,18 | 4 | 0 | 0 | 0 | 0 | 1 | 7 | 1 | 3 | 130 | 81 | 0 | 0 | 1 | 0 |
| 3.2 | 15: 2,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 4 | 0 | 0 | 0 | 0 | 3 | 10 | 1 | 4 | 155 | 98 | 1 | 0 | 3 | 0 |
| 3.3 | 15: 2,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 4 | 0 | 0 | 0 | 0 | 3 | 12 | 1 | 4 | 203 | 122 | 1 | 0 | 3 | 0 |
| 3.4 | 16: 2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 4 | 0 | 0 | 0 | 0 | 3 | 14 | 3 | 5 | 257 | 158 | 3 | 0 | 6 | 0 |
| 3.5 | 17: 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 4 | 1 | 1 | 1 | 0 | 4 | 16 | 5 | 6 | 302 | 197 | 7 | 0 | 6 | 2 |
| 3.6 | 17: 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 1 | 1 | 1 | 0 | 7 | 21 | 5 | 9 | 383 | 239 | 11 | 3 | 6 | 3 |
| 3.7 | 17: 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 1 | 1 | 2 | 0 | 8 | 22 | 5 | 13 | 475 | 291 | 24 | 11 | 8 | 5 |
| 3.8 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 2 | 1 | 2 | 0 | 11 | 24 | 6 | 14 | 579 | 349 | 41 | 24 | 9 | 7 |
| 3.9 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 4 | 2 | 3 | 0 | 14 | 29 | 8 | 19 | 680 | 409 | 56 | 43 | 12 | 10 |
| 4.0 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 6 | 2 | 4 | 1 | 17 | 29 | 8 | 22 | 797 | 482 | 75 | 58 | 12 | 13 |
| 4.1 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 6 | 2 | 6 | 2 | 21 | 32 | 11 | 32 | 938 | 554 | 110 | 87 | 13 | 16 |
| 4.2 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 6 | 5 | 11 | 3 | 22 | 35 | 15 | 38 | 1060 | 637 | 136 | 115 | 14 | 22 |
| 4.3 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 7 | 5 | 11 | 4 | 26 | 37 | 16 | 48 | 1209 | 742 | 165 | 143 | 23 | 25 |
| 4.4 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 7 | 5 | 12 | 4 | 28 | 45 | 22 | 64 | 1383 | 862 | 222 | 175 | 27 | 26 |
| 4.5 | 18: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 | 5 | 8 | 6 | 12 | 6 | 32 | 51 | 26 | 77 | 1545 | 972 | 277 | 210 | 30 | 32 |

**Reading.**

- Price on the locked data from 3.0 to 4.5 (found answers lost against the two-test rule, table 1.7): KITTI 0-12
  per row, MulRan loop closure 1-32 (single) and 5-51 (accumulated), MulRan across sessions 1-26 and 2-77, Sejong
  0-277 and 0-210, Road Trip 1-30 (single scan) and 0-32 (accumulated, A) of about 47,000. NCLT is the steep set:
  104 to 1,545 (single scan, 0.5 % to 7.4 %) and 64 to 972 (accumulated). Sejong single scan loses 24 at 3.7 and 41
  at 3.8.
- Locked data: two false answers of the two-test rule. KITTI 08 / 913 (accumulated) has F 3.18, 0.52 below the
  level. MulRan DCC03 / 2795 (single scan) has F 3.73, 0.03 above the level; a level of 3.8 removes it, at a price
  of 104 more found answers on NCLT single scan (475 to 579), 58 accumulated, 17 and 13 on Sejong, 8 on the other
  car rows and 3 on the Road Trip.
- Development data with the stored odometry: the largest F of a false answer is 3.41 (city route 2024-12-03-13-13
  / 861; the level of the choice is 3.41 + 0.3). With the A odometry, which came after the choice, a new development
  false answer has F 3.59 (city route 2024-12-03-13-34 / 4132, 600 m from the map): 0.11 below the level. The rule
  of the choice ("largest development false answer plus 0.3") applied to the development data with the A odometry
  gives 3.89, rounded 3.9. This is a fact about the margin, not a proposal; the level was fixed before the A rows
  existed.
- Rows 19-20 (loop 2024-12-04, stored odometry) have F 20.0 and 23.6: no level of F removes them; repair A does.
- Hard queries: 5 of the 6 car false answers have F 3.76-6.12; they need levels 3.8 (1), 4.1 (2), 4.3 (3), 4.4 (4)
  and above 6.1 to go. The Road Trip one has F 6.53.

**Counts that differ from a document.**

- [final_design_f.md](../final_design_f.md) section 6: "F removes 14 of the 20". With the stored odometry, F >= 3.7
  removes 17 of 20 (rows 2-18; F of rows 13-18 is 2.14-3.16, table 1.5). The document counts rows 13, 15 and 16 as
  removed by repair A (the two tests refuse them with the A odometry) and does not count them for F. Both counts
  hold; they differ in which odometry rows 13-18 use.
- [final_design_f.md](../final_design_f.md) section 7: "The car sets mix development and locked sequences ... on the
  development part alone, single scan: MulRan across sessions 1,530 to 1,391, NCLT 8,127 to 7,892". The rows of the
  car test sets hold no development drive (KITTI 00, 02, 05, 06, 08; MulRan DCC03, KAIST01-03, Riverside02 and DCC02,
  Riverside02; NCLT six sessions, none of 2012-05-26 or 2012-08-20; Sejong). The two development numbers are right
  (table 1.1), but they come from the separate development drives of the audit (Riverside03 against Riverside01;
  NCLT 2012-05-26 and 2012-08-20), not from a part of the car test sets.

## Check 2. Measured rate against the nominal level

**Question.** For each group of out-of-map queries, how does the measured false-answer rate compare with the
nominal level eps?

**Method.** Out-of-map rows of `/media/leonard/T9/ellipse-recog/calibration/rows` and the hard-query rows (S and G
written again from the 50 stored hypotheses, as in `tail_proof.py hard`); Road Trip city route accumulated: the
stored-odometry rows of the audit and the A-odometry rows of `final_f` (truth positions from the stored row of the
same drive and stamp). Decision: two-test rule at each eps; places and interval by the code of `tail_proof.py`.

Levels: the stored rows hold the scores S and G, not decisions, so every level can be applied; the stored
diagnostics use 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4 and 1e-4 (`tail_proof.LEV`); all five asked levels exist. The
third test exists only at eps 1e-3 and only where object counts exist: the car rows and the Road Trip single scan
hold an object count only for the queries the two-test rule answered at 1e-3, and the hard queries only for the 7
that pass S and G. The farm-on-freeway and joint-map lines have no object count.

**Table 2.1.** Cells: false answers (places): rate [95 % interval by places]. "Decisions" counts rows; "distinct
scans" counts different query scans (the joint maps run each scan against 3 or 5 map sizes; 1,955 hard car queries
repeat a scan against another map).

| Group | query | decisions | distinct scans | eps 0.1 | eps 0.03 | eps 0.01 | eps 0.003 | eps 0.001 | three tests at 1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| Car control (six sets) | single | 16758 | 16758 | 39 (21 pl): 0.0023 [0.0013, 0.0039] | 5 (4 pl): 0.0003 [7.3e-05, 0.0008] | 1 (1 pl): 6e-05 [1.5e-06, 0.00033] | 0 (0 pl): 0 [0, 0.00022] | 0 (0 pl): 0 [0, 0.00022] | 0 (0 pl): 0 [0, 0.00022] |
| Car outside the map (six sets) | single | 26916 | 26916 | 432 (83 pl): 0.016 [0.011, 0.022] | 69 (35 pl): 0.0026 [0.0014, 0.0042] | 13 (9 pl): 0.00048 [0.00016, 0.0011] | 1 (1 pl): 3.7e-05 [9.4e-07, 0.00021] | 1 (1 pl): 3.7e-05 [9.4e-07, 0.00021] | 1 (1 pl): 3.7e-05 [9.4e-07, 0.00021] |
| RT city route > 200 m | single | 10066 | 10066 | 531 (57 pl): 0.053 [0.032, 0.081] | 137 (40 pl): 0.014 [0.0065, 0.025] | 42 (19 pl): 0.0042 [0.0015, 0.0092] | 16 (9 pl): 0.0016 [0.00053, 0.0037] | 9 (5 pl): 0.00089 [0.00022, 0.0024] | 0 (0 pl): 0 [0, 0.00037] |
| RT farm on the freeway map > 200 m | single | 5448 | 5448 | 0 (0 pl): 0 [0, 0.00068] | 0 (0 pl): 0 [0, 0.00068] | 0 (0 pl): 0 [0, 0.00068] | 0 (0 pl): 0 [0, 0.00068] | 0 (0 pl): 0 [0, 0.00068] | no rows |
| Joint maps without the own map, development | single | 6000 | 2000 | 185 (10 pl): 0.031 [0.0029, 0.12] | 50 (12 pl): 0.0083 [0.0034, 0.017] | 13 (7 pl): 0.0022 [0.00056, 0.0057] | 3 (3 pl): 0.0005 [0.0001, 0.0015] | 0 (0 pl): 0 [0, 0.00061] | no rows |
| Joint maps without the own map, test | single | 15000 | 3000 | 139 (12 pl): 0.0093 [0.0024, 0.024] | 35 (11 pl): 0.0023 [0.00075, 0.0055] | 12 (9 pl): 0.0008 [0.00033, 0.0016] | 3 (3 pl): 0.0002 [4.1e-05, 0.00058] | 0 (0 pl): 0 [0, 0.00025] | no rows |
| Hard queries, six car sets | single | 12000 | 10045 | 538 (101 pl): 0.045 [0.03, 0.064] | 142 (48 pl): 0.012 [0.0068, 0.019] | 43 (19 pl): 0.0036 [0.0016, 0.0069] | 13 (7 pl): 0.0011 [0.00036, 0.0025] | 6 (3 pl): 0.0005 [8.6e-05, 0.0016] | 5 (2 pl): 0.00042 [4.7e-05, 0.0015] |
| Hard queries, Road Trip (five routes) | single | 5000 | 5000 | 115 (68 pl): 0.023 [0.016, 0.031] | 14 (11 pl): 0.0028 [0.0013, 0.0052] | 6 (5 pl): 0.0012 [0.00036, 0.0029] | 3 (3 pl): 0.0006 [0.00012, 0.0018] | 1 (1 pl): 0.0002 [5.1e-06, 0.0011] | 1 (1 pl): 0.0002 [5.1e-06, 0.0011] |
| Car control (six sets) | accumulated | 16758 | 16758 | 63 (26 pl): 0.0038 [0.0018, 0.0068] | 2 (2 pl): 0.00012 [1.4e-05, 0.00043] | 0 (0 pl): 0 [0, 0.00022] | 0 (0 pl): 0 [0, 0.00022] | 0 (0 pl): 0 [0, 0.00022] | 0 (0 pl): 0 [0, 0.00022] |
| Car outside the map (six sets) | accumulated | 13645 | 13645 | 110 (18 pl): 0.0081 [0.0035, 0.016] | 16 (10 pl): 0.0012 [0.00045, 0.0025] | 1 (1 pl): 7.3e-05 [1.9e-06, 0.00041] | 0 (0 pl): 0 [0, 0.00027] | 0 (0 pl): 0 [0, 0.00027] | 0 (0 pl): 0 [0, 0.00027] |
| RT city route > 200 m (stored odometry) | accumulated | 10066 | 10066 | 728 (41 pl): 0.072 [0.04, 0.12] | 195 (53 pl): 0.019 [0.011, 0.032] | 71 (33 pl): 0.0071 [0.0033, 0.013] | 22 (12 pl): 0.0022 [0.00085, 0.0046] | 6 (6 pl): 0.0006 [0.00022, 0.0013] | no rows |
| RT city route > 200 m (A odometry) | accumulated | 10066 | 10066 | 711 (47 pl): 0.071 [0.041, 0.11] | 210 (56 pl): 0.021 [0.012, 0.034] | 68 (32 pl): 0.0068 [0.0032, 0.013] | 23 (12 pl): 0.0023 [0.001, 0.0045] | 5 (5 pl): 0.0005 [0.00016, 0.0012] | 0 (0 pl): 0 [0, 0.00037] |

Figure: [figs/critique_rate.png](figs/critique_rate.png) (filled circles: single scan; open squares: accumulated;
down triangles: lines with 0 false answers, plotted at the upper end of the interval; small horizontal shifts keep
the bars apart).

**Reading.**

- At every eps and on every line the point rate is at or below eps. The largest ratio is the city route single scan
  at 1e-3: 9 of 10,066, 0.89 eps, upper end by places 2.4 eps. The accumulated city route is close as well: 0.6 eps
  (stored odometry) and 0.5 eps (A) at 1e-3, 0.72 and 0.71 eps at 0.1, 0.65 and 0.70 eps at 0.03 (195 and
  210 of 10,066; `data/work/demos/proof/critique/rate.json`).
- The upper end by places is above eps on: the city route single scan at 3e-3 (1.2 eps) and 1e-3 (2.4 eps); the
  city route accumulated from 0.03 to 1e-3 (1.07-1.5 eps, both odometries); the hard car queries at 1e-3 (1.6 eps);
  the hard Road Trip queries at 1e-3 (1.1 eps); the joint development maps at 0.1 (1.2 eps). So "at or below eps" is
  shown for the point values; with 95 % confidence by places it is not shown on these lines.
- The car control and car outside-the-map lines are 6-250 times below eps at every level where they have false
  answers; the joint maps 3-15 times; the farm line has none.
- Three tests at 1e-3: 0 false answers on the city route (single and accumulated with A), 1 on the car lines
  (MulRan DCC03), 5 on the hard car queries (2 places) and 1 on the hard Road Trip queries. F is not a rate; this
  column is the measured count, not a nominal comparison.
- All numbers of the two-test rule reproduce [calibration.md](../calibration.md) and
  [tail_diagnostics_proof.md](tail_diagnostics_proof.md) section 3 (for example city route 0.001: 9 in 5 places,
  [0.22, 2.4]e-3; hard car queries 6 in 3 places, [0.09, 1.6]e-3; accumulated city route with the stored odometry 6
  and with A 5). New here: the accumulated city route at all five levels with places, and the distinct scans of the
  hard car queries (10,045 of 12,000).

## Check 3. Near answers on the Road Trip

**Question.** What are the near answers made of, and what causes them on the two loops of 2025?

**Method.** Stored answer pose and truth pose of every answered Road Trip query (`fp_audit/frames.pkl`): horizontal
error, height error (answer minus truth) and angle error. Map drive truth: the keyframe poses of each map
(`landmarks.npz`), nearest keyframe in the horizontal plane. A odometry rows hold only te (3D) and re; their truth
position comes from the stored row of the same drive and stamp. Window offsets of the stored odometry:
`fp_audit/odo_windows.pkl`.

Count check: single scan, same direction, near answers 1,404 (loop 2025-07-18) and 1,153 (loop 2025-08-06), plus 6 on
the city route with two tests (3 with F): 2,560 with F, as the critique says. Accumulated with the A odometry, same
direction, all routes: 2,366 (two tests; F removes none of them).

**Table 3.1. Single scan, near answers** (median / 90 % value; truth height columns: median [10 %, 90 %]).

| Route | Direction | near | horizontal error (m) | height error, answer - truth (m) | absolute height error (m) | angle error (deg) | yaw error (deg) | found with horizontal error only | truth height, query - map keyframe (m) | same, found answers (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| rt_short | opposite | 1 | 7.47 / 7.47 | -0.06 / -0.06 | 0.06 / 0.06 | 0.62 / 0.62 | 0.04 / 0.04 | 0 | 0.35 [0.35, 0.35] | 0.05 [-0.08, 0.26] |
| rt_glen | same | 6 | 2.33 / 2.92 | -0.20 / 1.30 | 0.24 / 2.43 | 2.86 / 4.55 | 1.47 / 4.01 | 2 | 0.08 [0.04, 0.18] | 0.11 [0.02, 0.19] |
| rt_l0718 | same | 1404 | 0.97 / 1.28 | 2.02 / 2.67 | 2.22 / 2.67 | 0.11 / 0.31 | 0.03 / 0.07 | 1404 | -2.02 [-2.68, 2.20] | 0.04 [-0.88, 0.74] |
| rt_l0806 | same | 1153 | 1.21 / 3.48 | -1.90 / 2.60 | 2.19 / 3.00 | 0.11 / 0.27 | 0.04 / 0.10 | 799 | 1.88 [-2.62, 2.97] | 0.01 [-0.18, 0.55] |
| rt_l0806 | opposite | 4 | 2.97 / 3.24 | -3.57 / -2.35 | 3.57 / 3.80 | 0.08 / 0.12 | 0.06 / 0.11 | 1 | 3.55 [1.45, 3.76] | 0.01 [-0.14, 0.07] |

**Table 3.2. Accumulated, stored odometry, near answers.**

| Route | Direction | near | horizontal error (m) | height error, answer - truth (m) | absolute height error (m) | angle error (deg) | yaw error (deg) | found with horizontal error only | truth height, query - map keyframe (m) | same, found answers (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| rt_short | same | 5 | 3.59 / 4.09 | -0.03 / 0.02 | 0.04 / 0.07 | 1.15 / 1.19 | 1.07 / 1.09 | 0 | 0.07 [0.06, 0.10] | 0.03 [-0.04, 0.08] |
| rt_glen | same | 8 | 2.21 / 3.00 | -0.32 / -0.12 | 0.32 / 0.46 | 0.56 / 0.81 | 0.48 / 0.71 | 0 | 0.06 [0.06, 0.09] | 0.11 [0.02, 0.19] |
| rt_glen | opposite | 1 | 2.38 / 2.38 | -0.04 / -0.04 | 0.04 / 0.04 | 0.98 / 0.98 | 0.96 / 0.96 | 0 | 0.10 [0.10, 0.10] | 0.06 [-0.07, 0.12] |
| rt_l1204 | same | 328 | 2.56 / 3.49 | -0.02 / 0.05 | 0.04 / 0.12 | 0.09 / 0.28 | 0.04 / 0.15 | 1 | 0.02 [-0.04, 0.05] | -0.00 [-0.05, 0.06] |
| rt_farm | same | 70 | 2.61 / 3.72 | -0.12 / -0.06 | 0.12 / 0.19 | 0.71 / 1.46 | 0.68 / 1.43 | 0 | 0.05 [0.00, 0.10] | 0.04 [-0.02, 0.10] |
| rt_l0718 | same | 1516 | 0.98 / 1.41 | 1.98 / 2.66 | 2.21 / 2.66 | 0.31 / 0.89 | 0.05 / 0.17 | 1501 | -1.94 [-2.67, 2.21] | 0.04 [-0.89, 0.72] |
| rt_l0806 | same | 1156 | 1.35 / 3.62 | -1.84 / 2.61 | 2.20 / 3.03 | 0.37 / 0.82 | 0.05 / 0.13 | 770 | 1.83 [-2.62, 2.97] | 0.01 [-0.18, 0.58] |
| rt_l0806 | opposite | 4 | 3.00 / 3.23 | -3.70 / -2.35 | 3.70 / 3.94 | 0.25 / 0.32 | 0.04 / 0.07 | 1 | 3.55 [1.45, 3.76] | 0.01 [-0.14, 0.07] |
| rt_freeway | same | 518 | 2.71 / 3.04 | 0.05 / 0.14 | 0.06 / 0.14 | 0.11 / 0.28 | 0.06 / 0.19 | 2 | -0.01 [-0.13, 0.06] | -0.04 [-0.13, 0.05] |
| rt_freeway | opposite | 23 | 2.72 / 2.87 | 0.08 / 0.14 | 0.11 / 0.14 | 0.17 / 0.47 | 0.05 / 0.44 | 0 | -0.07 [-0.98, 0.04] | -0.03 [-0.28, 0.16] |

**Table 3.3. Single scan, per drive of the two loops of 2025.**

| Route | Direction | row | drive | found | near | median truth height, query - map (m) | median height error of the near answers (m) |
|---|---|---|---|---|---|---|---|
| rt_l0718 | same | single scan | 2025-07-18-10-33 | 2572 | 81 | -0.02 | 2.20 |
| rt_l0718 | same | single scan | 2025-07-18-11-00 | 2530 | 70 | 0.02 | 2.17 |
| rt_l0718 | same | single scan | 2025-07-18-11-25 | 2201 | 435 | 0.04 | -2.01 |
| rt_l0718 | same | single scan | 2025-07-18-11-53 | 1805 | 818 | 0.20 | 2.48 |
| rt_l0806 | same | single scan | 2025-08-06-07-05 | 1422 | 122 | 0.03 | -1.80 |
| rt_l0806 | same | single scan | 2025-08-06-07-41 | 1308 | 272 | 0.25 | -2.00 |
| rt_l0806 | same | single scan | 2025-08-06-08-35 | 1240 | 347 | 0.10 | -2.63 |
| rt_l0806 | same | single scan | 2025-08-06-10-48 | 1586 | 0 | -0.01 | - |
| rt_l0806 | same | single scan | 2025-08-06-11-32 | 1161 | 412 | -0.05 | 2.31 |
| rt_l0806 | same | single scan | 2025-08-06-12-20 | 1594 | 0 | -0.06 | - |

**Table 3.4. Single scan, loops of 2025: what the other drives say at the place of each near answer.**

| Route | near answers | with other drives within 3 m | median absolute truth height difference, near drive - map (m) | median absolute difference, other drives - map (m) | near answers where all other drives agree with the map (< 0.5 m) | where all other drives differ (> 1 m) | places of the near answers (50 m groups) per drive |
|---|---|---|---|---|---|---|---|
| rt_l0718 | 1404 | 1367 | 2.25 | 0.26 | 506 | 229 | 10-33: 4, 11-00: 8, 11-25: 5, 11-53: 6 |
| rt_l0806 | 1153 | 1076 | 2.12 | 0.68 | 163 | 111 | 07-05: 3, 07-41: 3, 08-35: 3, 11-32: 3 |

**Table 3.5. Accumulated, A odometry, near answers** (te = 3D position error; "near share by window views": near
answers of all answered queries, grouped by the number of keyframes in the 60 m window).

| Route | Direction | near (A) | te median / 90 % (m) | re median / 90 % (deg) | truth height, query - map keyframe, median (m) | near (A) that are near with the stored odometry | near (A) found with the stored odometry | near share by window views: 1-3 / 4-5 / 6-7 |
|---|---|---|---|---|---|---|---|---|
| rt_short | same | 5 | 3.44 / 3.99 | 1.28 / 1.32 | 0.07 | 5 | 0 | 0 of 24 / 0 of 105 / 5 of 676 |
| rt_glen | same | 5 | 2.11 / 2.36 | 0.56 / 1.19 | 0.07 | 3 | 2 | 0 of 3436 / 2 of 8503 / 3 of 10054 |
| rt_glen | opposite | 2 | 2.24 / 2.25 | 1.26 / 1.47 | 0.06 | 1 | 1 | 1 of 889 / 0 of 852 / 1 of 1370 |
| rt_l1204 | same | 26 | 2.92 / 4.30 | 1.23 / 2.21 | -0.05 | 19 | 3 | 0 of 23 / 0 of 130 / 26 of 5014 |
| rt_farm | same | 28 | 2.40 / 4.06 | 0.86 / 1.61 | 0.05 | 3 | 15 | 0 of 64 / 0 of 2223 / 28 of 11669 |
| rt_l0718 | same | 1506 | 2.40 / 2.83 | 0.13 / 0.41 | -2.03 | 1436 | 25 | 213 of 1799 / 680 of 5212 / 613 of 3843 |
| rt_l0806 | same | 762 | 2.76 / 4.86 | 0.16 / 0.46 | 2.09 | 704 | 56 | 101 of 1235 / 497 of 3721 / 164 of 1357 |
| rt_l0806 | opposite | 4 | 3.64 / 4.68 | 0.09 / 0.15 | 3.55 | 4 | 0 | 0 of 9 / 4 of 16 / 0 of 0 |
| rt_freeway | same | 34 | 2.85 / 4.05 | 0.69 / 1.40 | 0.04 | 25 | 9 | 0 of 83 / 3 of 2235 / 31 of 7070 |
| rt_freeway | opposite | 4 | 2.38 / 2.65 | 0.36 / 0.39 | 0.02 | 3 | 0 | 0 of 62 / 0 of 1041 / 4 of 2844 |

te minus the absolute truth height difference (median / 90 %): loop 2025-07-18 0.18 / 0.38 m, loop 2025-08-06 0.46 /
2.31 m (same direction); on the other routes 2.0-3.4 m (their near answers are horizontal errors).

**Table 3.6. Accumulated, stored odometry: windows of the near and found answers** (view offset: largest distance,
relative to the query scan, between an earlier scan of the window placed by the odometry and by the truth; bad
window: offset above 2 m).

| Route | Direction | label | answers | bad windows | median view offset (m) | median path ratio odometry / truth | median window length by truth (m) |
|---|---|---|---|---|---|---|---|
| rt_l0718 | same | near | 1516 | 21 | 0.73 | 0.989 | 51.3 |
| rt_l0718 | same | found | 9290 | 179 | 0.56 | 0.992 | 51.3 |
| rt_l0806 | same | near | 1156 | 110 | 0.93 | 0.997 | 50.6 |
| rt_l0806 | same | found | 8338 | 287 | 0.74 | 0.996 | 50.7 |
| rt_l1204 | same | near | 328 | 325 | 2.55 | 0.954 | 53.8 |
| rt_l1204 | same | found | 4732 | 369 | 0.07 | 1.000 | 51.3 |
| rt_freeway | same | near | 518 | 514 | 2.70 | 0.951 | 53.7 |
| rt_freeway | same | found | 8843 | 1567 | 0.13 | 1.000 | 51.7 |
| rt_farm | same | near | 70 | 70 | 4.08 | 0.928 | 54.3 |
| rt_farm | same | found | 12996 | 1684 | 0.23 | 0.997 | 51.1 |

**Reading.**

- On the two loops of 2025 the near answers are height errors. Single scan: horizontal error median 0.97 m (loop
  2025-07-18) and 1.21 m (loop 2025-08-06), angle error 0.11 deg, height error 2.2 m (absolute, median). With the
  horizontal error only, 1,404 of 1,404 (loop 2025-07-18) and 799 of 1,153 (loop 2025-08-06) would be found.
- The height error of the answer is the truth height difference between the query drive and the map drive at the
  same place, with the opposite sign: correlation -0.999 (loop 2025-07-18) and -0.997 (loop 2025-08-06). So the
  answer sits at the height of the map drive. At the found answers of the same routes the two truths agree (median
  0.04 and 0.01 m).
- The truths of two drives on the same road cannot both be right where they are 2 m apart in height. Table 3.4: at
  most near answers the other query drives agree with the map drive better than the near drive does (median
  absolute difference 0.26 m against 2.25 m on loop 2025-07-18; 0.68 against 2.12 m on loop 2025-08-06); at 229 and
  111 near answers all other drives differ from the map drive as well. So the height of the truth is off by about
  2 m on stretches of single drives, sometimes of the map drive. The stretches are local: over all found and near
  answers of a drive the median truth height difference is -0.06 to 0.25 m (table 3.3), and the near answers of a
  drive fall into 3-8 places. Which truth is right at a given place cannot be
  decided from the rows (no independent height reference).
- The accumulated query on the two loops of 2025: the cause recorded as "another cause, not studied"
  ([fp_audit.md](../fp_audit.md) 10.1) is the same height difference. With the stored odometry, the error components
  equal those of the single scan (table 3.2; correlation -0.999 / -0.995) and the windows are good (21 of 1,516 and
  110 of 1,156 bad windows; median view offset 0.73 and 0.93 m, as for the found answers, 0.56 and 0.74 m). With the
  A odometry, te exceeds the truth height difference by a median 0.18 m (loop 2025-07-18) and 0.46 m (loop
  2025-08-06); 1,436 of 1,506 and 704 of 762 near answers were near with the stored odometry as well. The near share
  does not fall with a longer window (loop 2025-07-18: 12 %, 13 %, 16 % for 1-3, 4-5, 6-7 keyframes).
- On the loop 2024-12-04, the freeway and the farm the accumulated near answers (stored odometry) are horizontal
  errors (2.6-2.7 m median, height below 0.13 m) with bad windows (325 of 328, 514 of 518, 70 of 70): the odometry
  cause of fp_audit.md 10.1, removed mostly by repair A (table 3.5: 26, 34, 28 left).
- Count that differs: fp_audit.md 10.1 gives "loop 2025-08-06 110 of 1,160" near answers with a bad window; the
  1,160 counts both directions (1,156 same + 4 opposite); in the same direction it is 110 of 1,156.
- Not decidable without new runs: which drive's truth height is right at each place; whether the 354 near answers
  of loop 2025-08-06 that stay near by the horizontal error alone (horizontal error 90 % value 3.5 m) have another
  cause; the answer pose of the A-odometry rows (not stored, so their height and horizontal parts cannot be split;
  only te and the truth difference are compared above). The odometry time-ratio counts
  (`data/work/demos/final_f/odo_ratio/`) exist for KITTI 06 only (1,099 steps, 0 above 3, 0 below 1/3); there are
  none for the Road Trip drives.

## Check 4. Dense check of the stored false answers

**Question.** Is there a dense (point-cloud) check at the answered pose of the 20 stored false answers of the
two-test design, and what did it give?

**Method.** [fp_audit.md](../fp_audit.md) read in full; its work files (`data/work/demos/fp_audit/`) and figures
(`docs/figures/fp_audit/`) listed.

**Result.** A dense check exists for 1 of the 20: row 1, MulRan DCC03 / 2795 (fp_audit.md 10.2,
`fp_audit/dcc03_check.json`). GICP of the query scan to map scans 976 and 2608, started at the answered pose:
fitness (share of query points with a map point within 0.5 m) 0.26 and 0.26 at the start, 0.40 and 0.40 after
registration, which moves 1.2 m and 6 deg (the registration to scan 2608 did not converge). Reference values of
[mulran_truth_check.md](../mulran_truth_check.md): found answers across MulRan sessions 0.80-0.87, scans that do not
fit 0.16-0.18. The query scan fits its true neighbour scan 2794 with 0.92. So the answered place fits only partly.

The other 19 have no dense check at the answered pose:
- Rows 3-18 (city route, short road): top-view figures of the matched landmarks only (`rt_glen_*.png`,
  `rt_short_*.png`).
- Rows 19-20 (loop 2024-12-04, accumulated): the odometry steps against the truth and the single-scan answers of the
  same scans (found, error below 0.12 m); no registration of the accumulated window at the answer; the GICP fitness
  of the odometry was not stored.
- Row 2 (KITTI 08 / 913): none.

Plan (not run):
1. Scans: the 19 query scans (rows 19-20: the window scans) and, per answer, the 2-3 map scans nearest to the
   answered pose; as reference 20 found answers and 20 refused out-of-map queries of the same maps.
2. Score: GICP fitness (share of query points with a map point within 0.5 m) at the answered pose and after GICP
   started there, with the registration shift (m, deg), as in `scripts/fp_audit/dcc03_check.py`.
3. Reading: compare each fitness with the found and refused references of its own dataset; no level is set from it.
4. Cost: about 60 query scans and 120 map scans from the NAS (Boreas 2-4 MB per scan, about 0.5 GB at the measured
   3 MB/s: 3-5 min), GICP below 1 s per pair on the processor: under 30 min, no GPU.
5. Evaluator side only: methods do no dense registration (CLAUDE.md), so the result enters no row and no rule.

## What was not possible

- Development car drives: no accumulated row with an object count, so the F sweep of the accumulated row is on the
  locked car sets and the Road Trip development routes only.
- Three tests at eps other than 1e-3: no object counts for the queries the two-test rule refused at 1e-3.
- Road Trip loop 2025-08-06 accumulated with the A odometry: 4 of 6 drives (as in final_design_f.md).
- Accumulated car rows with repair A: not finished (final_design_f.md section 8); not used.
- Check 3: the answer pose of the A-odometry rows is not stored; no independent height reference for the truth.
- Check 4: the dense check of the 19 answers was not run (no scan read from the NAS by this task).
