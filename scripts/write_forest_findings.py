"""Concise findings linked to the full, reproducible result tables."""
import json
from pathlib import Path
p=Path('data/benchmarks/forest');s=json.loads((p/'summary.json').read_text())
methods=[('edges3_3d_metric/feature','Triangle edges'),('edges4_3d_metric/feature','Tetrahedron edges'),('frame4_3d_metric/feature','Four-point frame'),('frame5_3d_metric/feature','Five-point frame'),('feature_first_validated','Feature-first baseline')]
lines=['# Forest benchmark: findings','',
'All evaluations below use cylinder/sphere forests with persistent random RGB surface patches. At 32,768 map points and a 500 ms decision budget, each condition has 24 positive + 24 absent queries across three held-out forests. Cells show **correct / positive (false accepts)**. Acceptance thresholds and the feature-first bandwidth variant are chosen on a separate validation forest.','',
'| Method | Standard | Independent resampling | Higher feature noise |','|---|---:|---:|---:|']
for method,label in methods:
    values=[]
    for condition in ['standard','resampled','feature_noise']:
        r=next(r for r in s if r['method']==method and r['condition']==condition and r['trees']==64 and r['budget_ms']==500)
        values.append(f"{r['correct']}/{r['positives']} ({r['false_accepts']} FP)")
    lines.append('| '+label+' | '+' | '.join(values)+' |')
lines+=['',
'The standard condition uses 4 cm positional noise and RGB noise 0.03. Higher feature noise uses 0.15. Independent resampling keeps the same surface texture; standard queries observe stored landmarks with position noise and dropout.','',
'## What the comparison establishes','',
'- **Tuple repeatability is a central obstacle.** Independent surface resampling nearly eliminates tuple-index localization. Feature-first matching does not require the same tuple to have been stored. This is a strong indication, not an isolation of every failure stage.',
'- **The coordinate-frame descriptor has no established general advantage.** Four-point frames and tetrahedral edge lengths perform similarly under the common scheduler. Five points help some settings but do not fix resampling.',
'- **Feature selection is mixed.** At 500 ms, four-point feature selection solves 13/24 with no false accepts; five-point feature selection solves 7/24 with two false accepts.',
'- **The stronger baseline matters.** The final feature-first matcher retrieves complete feature balls lazily and caches them, extends correspondences using pairwise geometric consistency, and verifies in batches of up to eight. Fixed 0.08 versus noise-aware feature bandwidth is selected on validation only.',
'- **Do not use the original eager baseline to infer a noisy-feature advantage.** It fetched every query point\'s candidates upfront, sometimes returning over 50 million correspondences and taking more than seven seconds. Those original rows remain in raw data for audit but are excluded from final comparisons.',
'- **Native BTC/STD do not provide a meaningful SOTA ranking on this scene.** Their released cores produce no correct localizations in this cohort. STD usually extracts zero triangles; BTC extracts descriptors but does not recover correct poses. BTC passes an identical-cloud identity check. Their geometry-derived features do not exploit the random RGB textures, and these smooth primitives differ from real LiDAR structure.',
'- **C2O is still partial.** The advertised repository contains only a README. The implemented control reproduces tetrahedron construction inside our index/queue, and solves 5/24 standard queries without false accepts. It is not the full published search algorithm.','',
'## Next','',
'1. Use the lazy feature-first matcher as the baseline to beat. Measure and improve stable surface-keypoint repeatability under independent resampling before adding more tuple dimensions.',
'2. If repeatability improves, test whether feature ambiguity can guide a hybrid between feature-first matching and tuple retrieval. Select settings on validation forests and test on new worlds.',
'3. Increase the independent negative cohort before claiming a fixed low false-accept rate. Full C2O retrieval and a suitably tuned native baseline on realistic surface scans remain open work.','',
'## Artifacts','',
'- [Full operating points](report.md)',
'- [Protocol and reproduction](../../../docs/forest_benchmark.md)',
'- [Precision–recall curves](figures/02_forest_precision_recall.png)',
'- [Descriptor comparison](figures/01_matched_descriptors.png)',
'- [Noise, resampling and repetition](figures/04_forest_stress.png)',
'- [Selection and priority](figures/06_feature_selection_and_priority.png)',
'- [Map-size scaling](figures/08_map_size_scaling.png)',
'- [Index costs and peak process memory](figures/05_index_resources.png)',
'- [Supplemental 2D projection](../forest_2d/report.md)',
'- [Lazy baseline ablation and selected bandwidths](feature_baseline_selection.json)',
'- [Eager versus lazy lookup audit](figures/09_lazy_feature_baseline_audit.png)',
'- [Download plots, reports, raw results and source snapshot](forest_results.zip)','',
'The original 3D study contains 4,224 controlled runs and 576 native queries; the lazy baseline follow-up contains 1,600 runs including its validation and 2D subsets. The 2D projection study contains 528 controlled runs. Projection discards depth and increases overlap, so those results are kept separate. Native late outputs are excluded by completion time, not interrupted. Controlled deadlines are cooperative; completed in-budget decisions are retained even if the function returns later. See raw overruns. These are small synthetic experiments, not a SOTA or novelty claim.','']
(p/'README.md').write_text('\n'.join(lines))
