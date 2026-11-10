"""Plots for scheduling and its matched feature-priority control."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_spatial_study import load,select,metric,curves,legend

ROOT=Path('data/benchmarks/spatial_scheduling');CONTROL=Path('data/benchmarks/spatial_queue_control')
OUT=Path('data/benchmarks/spatial_compute/figures')


def save(fig,name):
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    for p in (ROOT,CONTROL):
        if not (p/'complete.json').exists():raise RuntimeError('Wait for complete studies')
    rows=load(ROOT/'results.csv');control=load(CONTROL/'results.csv')
    labels={'exhaustive':'Exhaustive per tuple','feature_rank':'Feature-ranked per tuple','feature_vote':'Feature voting',
            'queue_geometry8':'Geometry queue (8 checks)','queue_feature4':'Feature queue (4 checks)',
            'queue_feature16':'Feature queue (16 checks)','queue_feature8':'Feature queue (8 checks)'}
    colors={'exhaustive':'#d5892e','feature_rank':'#9c5aac','feature_vote':'#3678c6',
            'queue_geometry8':'#738097','queue_feature4':'#008c82','queue_feature16':'#d85270','queue_feature8':'#008c82'}
    summaries=[]
    for study,data in [('scheduling',rows),('matched_control',control)]:
        keys=['points','selection','noise','method','budget_ms']
        for values in sorted({tuple(r[k] for k in keys) for r in data}):
            key=dict(zip(keys,values));summaries.append(dict(study=study,**key,**metric(select(data,**key))))
    (ROOT/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    for noise in (.04,.08):
        fig,axs=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(bottom=.18,hspace=.4)
        for i,n in enumerate((4,5)):
            for j,selection in enumerate(('geometry','features')):
                part=select(rows,points=n,selection=selection,noise=noise)
                series=[(labels[m],dict(method=m),colors[m]) for m in ('exhaustive','feature_rank','feature_vote','queue_geometry8','queue_feature4','queue_feature16')]
                curves(axs[i,j],part,series,f'{n} points · {selection} selection')
        fig.suptitle(f'3D scheduling · 100k points · position noise {noise:g} m · 12 positive queries/setting')
        legend(fig,axs[0,0]);save(fig,f'06_scheduling_noise_{noise:g}')
    fig,axs=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(bottom=.23)
    for ax,n in zip(axs,(4,5)):
        series=[]
        for selection,m,c in [('geometry','queue_geometry8','#738097'),('geometry','queue_feature8','#3678c6'),
                               ('features','queue_geometry8','#d5892e'),('features','queue_feature8','#008c82')]:
            label=f'{selection.capitalize()} selection + '+('feature priority' if 'feature' in m else 'geometry priority')
            series.append((label,dict(selection=selection,method=m),c))
        curves(ax,select(control,points=n),series,f'{n} points · same work quantum = 8')
    fig.suptitle('Matched control: feature selection and feature priority · 3D · 100k points · noise 0.08 m')
    legend(fig,axs[0],2);save(fig,'07_matched_feature_priority_control')
    lines=['# Scheduling follow-up','',
        'Same uniform 3D maps and queries as the descriptor study: seeds 410/420, 100k points, 12 positive + 4 absent queries per setting. All compared methods rerun in each scheduling session.','',
        'Per-tuple feature ranking still exhausts the current tuple. The new queue retains complete ball results across tuples, verifies a bounded batch, and then samples another tuple. After sampling, it drains the remaining queue until acceptance/deadline. This is not a top-k retrieval cap: unchecked candidates remain eligible.','',
        'Geometry priority uses normalized hash distance. Feature priority uses aligned feature similarity, with hash distance breaking ties. The exploration compares work quanta 4/16 against geometry quantum 8; that comparison alone does not isolate weights. The separate matched control uses quantum 8 for both priorities and also ablates feature-based selection.','',
        '## Matched control at 500 ms','',
        '| Points | Selection | Priority | Correct / positive | Recall | False accepts |','|---:|---|---|---:|---:|---:|']
    for r in summaries:
        if r['study']=='matched_control' and r['budget_ms']==500:
            lines.append(f"| {int(r['points'])} | {r['selection']} | {r['method']} | {r['correct']} / {r['positives']} | {100*r['recall']:.1f}% | {r['false_accepts']} |")
    lines+=['','The queue test is restricted to uniform maps. It does not fix the false-location problem on repeated geometry: the final verifier still uses only additional-point geometry. Full released BTC/C2O systems and large independent test cohorts remain outside this pilot.','']
    (ROOT/'report.md').write_text('\n'.join(lines))
    print('Wrote scheduling plots and report')

if __name__=='__main__':main()
