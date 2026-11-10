"""Generate static comparisons and an explicit protocol/results report."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from final_plot_style import COLORS,INK,MUTED

ROOT=Path('data/benchmarks/spatial_compute');OUT=ROOT/'figures'


def load(path):
    rows=list(csv.DictReader(path.open()))
    for r in rows:
        for k,v in r.items():
            if v in ('True','False'):r[k]=v=='True'
            elif v=='':r[k]=None
            else:
                try:r[k]=float(v)
                except (ValueError,TypeError):pass
    return rows


def select(rows,**kw):return [r for r in rows if all(r.get(k)==v for k,v in kw.items())]


def metric(rows):
    pos=[r for r in rows if r['positive']];accepted=[r for r in rows if r['accepted']]
    tp=sum(r['correct'] for r in pos)
    return dict(positives=len(pos),negatives=len(rows)-len(pos),correct=tp,
        recall=tp/len(pos) if pos else None,precision=tp/len(accepted) if accepted else None,
        false_accepts=len(accepted)-tp,absent_accepts=sum(not r['positive'] for r in accepted),
        median_ms=float(np.median([r.get('elapsed_s',r.get('elapsed_ms',0)/1000)*1000 for r in rows])),
        p95_overrun_ms=float(np.quantile([r.get('overrun_s',r.get('overrun_ms',0)/1000)*1000 for r in rows],.95)))


def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)


def curves(ax,rows,series,title):
    budgets=sorted({r['budget_ms'] for r in rows})
    for label,filters,color in series:
        ys=[]
        for b in budgets:
            part=select(rows,budget_ms=b,**filters)
            ys.append(100*metric(part)['recall'] if part else np.nan)
        ax.plot(budgets,ys,'o-',color=color,label=label,lw=2)
    ax.set_xscale('log');ax.set_xticks(budgets,[f'{b:g}' for b in budgets]);ax.set_ylim(-2,103)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(title);ax.set_xlabel('Wall-clock budget (ms)');ax.set_ylabel('Correct localization recall (%)');ax.grid(alpha=.3)


def legend(fig,ax,ncol=3):
    h,l=ax.get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=ncol,frameon=False,fontsize=9)


def main():
    if not (ROOT/'complete.json').exists():raise RuntimeError('Benchmark not complete')
    rows=load(ROOT/'results.csv');legacy=load(Path('data/benchmarks/compute_2d/results.csv'))
    summaries=[]
    keys=['dimension','layout','size','noise','label','budget_ms']
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        selectors=dict(zip(keys,key));summaries.append(dict(**selectors,**metric(select(rows,**selectors))))
    (ROOT/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    fig,axs=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(bottom=.16,hspace=.4)
    for i,noise in enumerate((.04,.08)):
        for j,size in enumerate((100000,1000000)):
            curves(axs[i,j],select(legacy,size=size,noise=noise),[
                ('Exhaustive verification',dict(method='astrometry'),COLORS['astrometry']),
                ('Geometry voting',dict(method='geometry'),COLORS['geometry']),
                ('Feature voting',dict(method='voting'),COLORS['voting']),
                ('Feature selection + voting',dict(method='selection'),COLORS['selection'])],f'{size:,} points · position noise {noise:g} m')
    fig.suptitle('Existing 2D pipeline under actual deadlines (18 positive queries per setting)');legend(fig,axs[0,0],2);save(fig,'01_existing_2d_deadlines')
    fig,axs=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(bottom=.18,hspace=.4)
    for i,noise in enumerate((.04,.08)):
        for j,d in enumerate((2,3)):
            desc=f'frame4_{d}d_metric'
            series=[('Exhaustive',dict(label=desc+'/exhaustive'),'#d5892e'),
                ('Geometry voting',dict(label=desc+'/geometry_vote'),'#738097'),
                ('Feature voting',dict(label=desc+'/feature_vote'),'#3678c6'),
                ('Feature-ranked verification',dict(label=desc+'/feature_rank'),'#9c5aac'),
                ('Feature selection + voting',dict(label='feature_selection/feature_vote'),'#008c82'),
                ('Feature selection + ranking',dict(label='feature_selection/feature_rank'),'#d85270')]
            curves(axs[i,j],select(rows,dimension=d,layout='uniform',size=100000,noise=noise),series,f'{d}D · four-point metric frame · noise {noise:g} m')
    fig.suptitle('Same pipeline in 2D / 3D · 100k map points');legend(fig,axs[0,0]);save(fig,'02_shared_pipeline_deadlines')
    fig,axs=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(bottom=.18,hspace=.4)
    for i,noise in enumerate((.04,.08)):
        for j,d in enumerate((2,3)):
            ax=axs[i,j]
            part=select(rows,dimension=d,layout='uniform',noise=noise,budget_ms=100.)
            sizes=sorted({r['size'] for r in part})
            series=[('Four-point exhaustive',f'frame4_{d}d_metric/exhaustive','#d5892e'),
                    ('Four-point feature voting',f'frame4_{d}d_metric/feature_vote','#3678c6'),
                    ('Feature selection + voting','feature_selection/feature_vote','#008c82'),
                    ('Five-point exhaustive',f'frame5_{d}d_metric/exhaustive','#9c5aac'),
                    ('Triangle + feature gate','BTC-inspired triangle+features','#738097')]
            for label,key,color in series:
                ys=[100*metric(select(part,size=n,label=key))['recall'] for n in sizes]
                ax.plot(sizes,ys,'o-',color=color,label=label,lw=2)
            ax.set_xscale('log');ax.set_xticks(sizes,[f'{n/1000:g}k' for n in sizes])
            ax.xaxis.set_minor_locator(NullLocator());ax.set_ylim(-2,103);ax.grid(alpha=.3)
            ax.set_title(f'{d}D · position noise {noise:g} m');ax.set_xlabel('Map points')
            ax.set_ylabel('Correct localization recall (%)')
    fig.suptitle('Map size at fixed 100 ms · shared pipeline · 12 positive queries/setting')
    legend(fig,axs[0,0]);save(fig,'08_map_size_at_fixed_compute')
    fig,axs=plt.subplots(1,2,figsize=(13,5));fig.subplots_adjust(bottom=.30)
    for ax,d in zip(axs,(2,3)):
        part=select(rows,dimension=d,layout='uniform',size=100000,noise=.08,budget_ms=100.,selection='geometry')
        descs=list(dict.fromkeys(r['descriptor'] for r in part if r['method']=='exhaustive'));descs.sort()
        for j,method in enumerate(('exhaustive','feature_rank')):
            values=[100*metric(select(part,descriptor=desc,method=method))['recall'] for desc in descs]
            ax.bar(np.arange(len(descs))+.35*j,values,.35,label=method,color=['#d5892e','#9c5aac'][j])
        ax.set_xticks(np.arange(len(descs))+.175,[s.replace(f'_{d}d','').replace('_','\n') for s in descs],fontsize=9)
        ax.set_ylim(0,103);ax.set_title(f'{d}D · 100 ms · noise 0.08 m');ax.set_ylabel('Recall (%)')
    fig.suptitle('Descriptor comparison · equal stored-record byte ceilings');legend(fig,axs[0],2);save(fig,'03_descriptors_at_fixed_compute')
    for d in (2,3):
        labels=[f'frame4_{d}d_metric/exhaustive',f'frame4_{d}d_metric/feature_rank','feature_selection/feature_rank',
                f'frame5_{d}d_metric/feature_rank','BTC-inspired triangle+features','feature-correspondence RANSAC']
        if d==3: labels.append('C2O-inspired regular tetrahedra')
        fig,axs=plt.subplots(1,2,figsize=(13,6));fig.subplots_adjust(left=.29,right=.95,wspace=.35,bottom=.14)
        for ax,key in zip(axs,('recall','precision')):
            values=np.full((len(labels),3),np.nan)
            for i,label in enumerate(labels):
                for j,layout in enumerate(('uniform','surfaces','repeated')):
                    part=select(rows,dimension=d,size=100000,noise=.08,budget_ms=100.,label=label,layout=layout)
                    if part:
                        value=metric(part)[key];values[i,j]=np.nan if value is None else 100*value
            im=ax.imshow(values,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
            for i in range(len(labels)):
                for j in range(3):ax.text(j,i,'—' if np.isnan(values[i,j]) else f'{values[i,j]:.0f}',ha='center',va='center',color='white' if values[i,j]>65 else INK)
            ax.set_xticks(range(3),['Uniform','Surfaces','Repeated']);ax.set_yticks(range(len(labels)),[l.replace(f'_{d}d_metric','').replace('/',' / ') for l in labels] if key=='recall' else [])
            ax.set_title(key.capitalize()+' (%)')
        fig.suptitle(f'{d}D layout stress + baseline mechanisms · 100 ms · 100k points · noise 0.08 m')
        fig.text(.05,.04,'C2O/BTC rows are adaptations, not upstream systems. Repeated motifs share geometry but have independent RGB. Precision is undefined with no accepts.',fontsize=9)
        save(fig,f'04_{d}d_layouts_and_baselines')
    audit_path=ROOT/'retrieval_audit.json'
    if audit_path.exists():
        audit=json.loads(audit_path.read_text());fig,axs=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(bottom=.24,hspace=.4)
        for j,d in enumerate((2,3)):
            part=[r for r in audit if r['dimension']==d and r['noise']==.08];descs=sorted({r['descriptor'] for r in part})
            vals=[np.mean([r['distractor_rows'] for r in part if r['descriptor']==desc]) for desc in descs]
            axs[0,j].bar(range(len(descs)),vals,color='#738097');axs[0,j].set_yscale('log');axs[0,j].set_title(f'{d}D · mean distractor rows / tuple');axs[0,j].set_xticks([])
            vals=[100*np.mean([r['correct_correspondence_retrieved'] for r in part if r['descriptor']==desc]) for desc in descs]
            axs[1,j].bar(range(len(descs)),vals,color='#008c82');axs[1,j].set_ylim(0,103);axs[1,j].set_title('Correct tuple correspondence retrieved (%)')
            axs[1,j].set_xticks(range(len(descs)),[s.replace(f'_{d}d','').replace('_','\n') for s in descs],fontsize=9)
        fig.suptitle('Uncensored descriptor retrieval audit · 100k points · 40 independent pairs per descriptor · noise 0.08 m')
        fig.text(.05,.05,'Same physical tuple is guaranteed present; selection repeatability is excluded. Distractor rows include nearby overlapping tuples. Mean candidate counts are not time-censored.',fontsize=9)
        save(fig,'05_uncensored_hash_collisions')
    lines=['# Compute-constrained 2D / 3D QPI study','',
        'Pilot results: 12 positive + 4 absent queries per shared-pipeline setting across two maps; overlapping crops. Existing 2D deadline study: 18 positive + 15 absent queries across three saved maps. These sample sizes do not establish a production false-accept rate.','',
        'All queries have real wall-clock deadlines. Preparation, ordering, feature scoring, pose fitting and verification are charged. Offline trees are excluded. Native KD-tree calls can overrun; late decisions are rejected. Figures show recall at fixed acceptance settings, not PR-calibrated guarantees.','',
        'The generic evaluator is a new shared implementation, not a numerically identical port of every legacy optimization. It uses at least six AND 50% nonseed matches, plus a fixed approximate log-likelihood threshold. The Poisson background model is only justified for uniform data; structured layouts deliberately test its limits.','',
        'Scale-normalized hash radii are divided by the actual query base length. Radii are calibrated on independent noisy/clean tuple pairs, targeting 99% conditional retrieval; held-out audit rates are recorded. Calibration does not guarantee tuple selection/storage repeatability.','',
        'Stored descriptor + tuple-index records have the same 192 bytes/map-point ceiling. This does not equalize total KD-tree/process memory. Five-point records therefore get fewer stored tuples. Feature RANSAC uses a separate feature tree and no geometric tuple retrieval; its bandwidth is the known RGB noise (0.03), radius is 0.09 RMS/channel. Other feature kernels retain bandwidth 0.08.','',
        'Literature controls: C2O-inspired = six tetrahedral edge lengths + near-regular local selection + exhaustive verification; BTC-inspired = triangle edge lengths + supplied RGB compatibility gate + verification. Neither reproduces the paper’s full extraction/indexing/verification system. Full upstream comparisons and stronger descriptors remain necessary for a novelty claim.','',
        'Repeated-layout maps repeat geometry with independent colors. A wrong source location may be geometrically indistinguishable; geometry-only failure there is not evidence of a software bug. Absent queries in this pilot are independent random point neighborhoods.','',
        '## Selected measured operating points','',
        '| D | Layout | Method | Budget ms | Recall | Precision | False accepts |','|---|---|---|---:|---:|---:|---:|']
    for r in summaries:
        d=int(r['dimension'])
        if r['size']==100000 and r['noise']==.08 and r['budget_ms']==100 and r['label'] in (f'frame4_{d}d_metric/exhaustive',f'frame4_{d}d_metric/feature_rank','feature_selection/feature_rank',f'frame5_{d}d_metric/feature_rank','BTC-inspired triangle+features','C2O-inspired regular tetrahedra','feature-correspondence RANSAC'):
            precision='—' if r['precision'] is None else f"{100*r['precision']:.1f}%"
            lines.append(f"| {d} | {r['layout']} | {r['label']} | 100 | {100*r['recall']:.1f}% | {precision} | {r['false_accepts']} |")
    lines+=['','## Figures','']
    for path in sorted(OUT.glob('*.png')):lines += [f'[{path.stem}](figures/{path.name})','']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
    print('Wrote figures and report:',ROOT)

if __name__=='__main__':main()
