"""Supplemental projection diagnostic; do not pool with 3D primary results."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from report_forest_study import load,select,stats,operating_threshold,save,feature_baseline

root=Path('data/benchmarks')
for name in ('forest_2d','forest_2d_validation'):
    if not (root/name/'complete.json').exists():raise RuntimeError('Wait for 2D study completion')
r=load(root/'forest_2d/results.csv');v=load(root/'forest_2d_validation/results.csv')
r,v=feature_baseline(r,v,'forest_2d','forest_2d_validation')
summaries=[]
for m in sorted({x['method'] for x in r}):
    for b in (100.,500.):
        threshold=operating_threshold(select(v,method=m,budget_ms=b))
        summaries.append(dict(method=m,budget_ms=b,**stats(select(r,method=m,budget_ms=b),threshold)))
(root/'forest_2d/summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(bottom=.22)
for ax,b in zip(axs,(100.,500.)):
    methods=['edges3_2d_metric/feature','edges4_2d_metric/feature','frame4_2d_metric/feature','frame5_2d_metric/feature','feature_first_validated']
    vals=[next(x for x in summaries if x['method']==m and x['budget_ms']==b) for m in methods]
    ax.bar(range(5),[100*x['recall'] for x in vals],color=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#8c564b'])
    for i,x in enumerate(vals):ax.text(i,100*x['recall']+2,f"FP={x['false_accepts']}",ha='center',fontsize=9)
    ax.set_xticks(range(5),['Triangle','Quad edges','Frame 4','Frame 5','Feature-first'],rotation=25,ha='right')
    ax.set_ylim(0,110);ax.set_ylabel('Recall (%)');ax.set_title(f'{b:g} ms · 12 positive + 12 absent queries')
fig.suptitle('2D x/z projection of the same forest family · 8,192 map points')
fig.text(.05,.02,'Projection discards depth and increases overlap. This is a separate diagnostic, not a controlled change of descriptor dimension alone.',fontsize=9)
save(fig,'07_2d_projection_diagnostic')
lines=['# 2D forest projection diagnostic','','Same cylinder/sphere family, projected onto x/z before SE(2). Three test seeds, four positive and four absent queries each; separate validation seed. Projection increases overlap and discards depth, so these results do not isolate dimension alone.','',
       '| Method | Budget ms | Correct / positive | False accepts |','|---|---:|---:|---:|']
for x in summaries:lines.append(f"| {x['method']} | {x['budget_ms']:g} | {x['correct']}/{x['positives']} | {x['false_accepts']} |")
(root/'forest_2d/report.md').write_text('\n'.join(lines)+'\n')
print('Wrote supplemental 2D report')
