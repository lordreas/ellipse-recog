"""Forest-only precision/recall, compute and descriptor comparisons."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('data/benchmarks/forest');OUT=ROOT/'figures'


def load(path):
    if not path.exists():return []
    rows=list(csv.DictReader(path.open()))
    for r in rows:
        for k,v in r.items():
            if v in ('True','False'):r[k]=v=='True'
            else:
                try:r[k]=float(v) if v else None
                except ValueError:pass
    return rows


def select(rows,**kw):return [r for r in rows if all(r.get(k)==v for k,v in kw.items())]


def qualified(rows,budget):
    return [dict(r,budget_ms=budget,score=r['score'] if r['elapsed_s']<=budget/1000 else 0.) for r in rows]


def stats(rows,threshold):
    accepted=[r for r in rows if r['score']>=threshold and r['score']>0]
    correct=sum(r['correct'] for r in accepted);pos=sum(r['positive'] for r in rows)
    wrong=len(accepted)-correct;absent=sum(not r['positive'] for r in accepted)
    return dict(correct=int(correct),positives=int(pos),negatives=len(rows)-int(pos),false_accepts=int(wrong),
                absent_accepts=int(absent),recall=correct/max(1,pos),precision=correct/len(accepted) if accepted else None,
                threshold=threshold,median_ms=float(np.median([r['elapsed_s']*1000 for r in rows])))


def operating_threshold(rows):
    # Frozen using validation forests, including wrong locations on positives.
    return max(.1,max((r['score']+1e-8 for r in rows if not r['correct']),default=0))


def feature_baseline(rows,validation,study='forest',validation_study='forest_validation_final'):
    folder=ROOT.parent/'forest_feature_first_v2'
    if not (folder/'complete.json').exists():raise RuntimeError('Wait for lazy feature baseline')
    followup=load(folder/'results.csv');selected=[]
    rows=[r for r in rows if r['method']!='prerejective_RGB']
    validation=[r for r in validation if r['method']!='prerejective_RGB']
    conditions=sorted({r['condition'] for r in rows});budgets=sorted({r['budget_ms'] for r in rows})
    for condition in conditions:
        for budget in budgets:
            choices=[]
            for method in ('lazy_fixed_bandwidth','lazy_noise_bandwidth'):
                val=select(followup,study=validation_study,condition=condition,budget_ms=budget,method=method)
                threshold=operating_threshold(val);score=stats(val,threshold)
                choices.append((score['correct'],method=='lazy_noise_bandwidth',method,threshold))
            _,_,method,threshold=max(choices)
            selected.append(dict(condition=condition,budget_ms=budget,variant=method,threshold=threshold))
            rows.extend(dict(r,method='feature_first_validated') for r in select(followup,study=study,condition=condition,budget_ms=budget,method=method))
            validation.extend(dict(r,method='feature_first_validated') for r in select(followup,study=validation_study,condition=condition,budget_ms=budget,method=method))
    (ROOT.parent/study/'feature_baseline_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    return rows,validation


def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    for name in ('forest','forest_validation_final','forest_native','forest_native_validation_final'):
        if not (ROOT.parent/name/'complete.json').exists():
            raise RuntimeError(f'Wait for {name} to complete')
    rows=load(ROOT/'results.csv');validation=load(ROOT.parent/'forest_validation_final/results.csv')
    rows,validation=feature_baseline(rows,validation)
    native=load(ROOT.parent/'forest_native/results.csv');native_validation=load(ROOT.parent/'forest_native_validation_final/results.csv')
    if not rows:raise RuntimeError('No forest measurements')
    budgets=sorted({r['budget_ms'] for r in rows});thresholds={}
    for m in sorted({r['method'] for r in rows}):
        for condition in sorted({r['condition'] for r in rows}):
            for b in budgets:thresholds[m,condition,b]=operating_threshold(select(validation,method=m,condition=condition,budget_ms=b))
    native_rows=[]
    for m in sorted({r['method'] for r in native}):
        for condition in sorted({r['condition'] for r in native}):
            for b in budgets:
                thresholds[m,condition,b]=operating_threshold(qualified(select(native_validation,method=m,condition=condition),b))
                native_rows.extend(qualified(select(native,method=m,condition=condition),b))
    summaries=[]
    for source,data in [('controlled',rows),('released_core',native_rows)]:
        for key in sorted({(r['trees'],r['condition'],r['method'],r['budget_ms']) for r in data}):
            n,condition,m,b=key;v=select(data,trees=n,condition=condition,method=m,budget_ms=b)
            summaries.append(dict(source=source,trees=n,condition=condition,method=m,budget_ms=b,
                                  **stats(v,thresholds[m,condition,b])))
    (ROOT/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (ROOT/'thresholds.json').write_text(json.dumps([dict(method=m,condition=c,budget_ms=b,threshold=t) for (m,c,b),t in thresholds.items()],indent=2)+'\n')
    sizes=sorted({r['trees'] for r in rows});colors=plt.get_cmap('tab10')
    fig,axs=plt.subplots(1,len(sizes),figsize=(6*len(sizes),5),squeeze=False)
    for ax,n in zip(axs[0],sizes):
        for j,desc in enumerate(('edges3','edges4','frame4','frame5')):
            for priority,style in [('geometry','--'),('feature','-')]:
                m=f'{desc}_3d_metric/{priority}'
                values=[stats(select(rows,trees=n,condition='standard',method=m,budget_ms=b),thresholds[m,'standard',b])['recall']*100 for b in budgets]
                ax.plot(budgets,values,style+'o',color=colors(j),label=f'{desc} · {priority}')
        ax.set_title(f'{int(n)*512:,} map points');ax.set_ylim(-2,102);ax.set_xlabel('Budget (ms)');ax.set_ylabel('Recall (%)');ax.grid(alpha=.25)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,fontsize=8)
    fig.subplots_adjust(bottom=.22);fig.suptitle('Descriptor comparison · same queue, RGB verification and validation thresholds')
    save(fig,'01_matched_descriptors')
    fig,axs=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(bottom=.25)
    series=[('edges3_3d_metric/feature','Triangle'),('edges4_3d_metric/feature','Tetra edges'),
            ('frame4_3d_metric/feature','Frame 4'),('frame5_3d_metric/feature','Frame 5'),
            ('feature_first_validated','Feature-first')]
    for ax,b in zip(axs,(min(budgets),max(budgets))):
        for i,(m,label) in enumerate(series):
            y=[100*stats(select(rows,trees=n,condition='standard',method=m,budget_ms=b),thresholds[m,'standard',b])['recall'] for n in sizes]
            ax.plot([n*512 for n in sizes],y,'o-',color=colors(i),label=label)
        ax.set_xticks([n*512 for n in sizes],[f'{int(n)*512:,}' for n in sizes]);ax.set_ylim(-2,102)
        ax.set_title(f'{b:g} ms per query');ax.set_xlabel('Map points');ax.set_ylabel('Recall (%)');ax.grid(alpha=.25)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=5,fontsize=9)
    fig.suptitle('Forest map-size scaling · feature priority · held-out validation thresholds')
    save(fig,'08_map_size_scaling')
    fig,axs=plt.subplots(1,len(sizes),figsize=(6*len(sizes),5),squeeze=False)
    methods=['edges3_3d_metric/feature','edges4_3d_metric/feature','frame4_3d_metric/feature','frame5_3d_metric/feature',
             'C2O-construction/common-queue','feature_first_validated','btc_released_core','std_released_core']
    for ax,n in zip(axs[0],sizes):
        for j,m in enumerate(methods):
            v=select(rows+native_rows,trees=n,condition='standard',method=m,budget_ms=max(budgets))
            if not v:continue
            points=[stats(v,t) for t in sorted({r['score'] for r in v if r['score']>0},reverse=True)]
            if points:ax.plot([p['recall'] for p in points],[p['precision'] for p in points],'.-',color=colors(j),label=m)
            else:ax.plot([],[],color=colors(j),label=m+' (no candidates)')
        ax.set_xlim(-.02,1.02);ax.set_ylim(-.02,1.02);ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.grid(alpha=.25);ax.set_title(f'{int(n)*512:,} points · {max(budgets):g} ms')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,fontsize=8);fig.subplots_adjust(bottom=.3)
    fig.suptitle('Held-out forest PR · native cores retain their own features and scoring');save(fig,'02_forest_precision_recall')
    fig,axs=plt.subplots(1,2,figsize=(13,5));fig.subplots_adjust(bottom=.33,wspace=.3)
    for ax,b in zip(axs,(min(budgets),max(budgets))):
        values=[];false=[]
        for m in methods:
            v=select(rows+native_rows,trees=max(sizes),condition='standard',method=m,budget_ms=b)
            item=stats(v,thresholds[m,'standard',b]);values.append(100*item['recall']);false.append(item['false_accepts'])
        ax.bar(range(len(methods)),values,color=[colors(i) for i in range(len(methods))])
        for i,(value,fp) in enumerate(zip(values,false)):ax.text(i,value+2,f'FP={fp}',ha='center',fontsize=8)
        ax.set_xticks(range(len(methods)),['Triangle','Tetra edges','Frame 4','Frame 5','C2O\nconstruction','Feature-first','BTC core','STD core'],rotation=45,ha='right')
        ax.set_ylim(0,110);ax.set_ylabel('Recall (%)');ax.set_title(f'{int(max(sizes))*512:,} map points · {b:g} ms')
    fig.suptitle('Forest strategies · thresholds frozen on a separate validation forest')
    save(fig,'03_strategies_at_fixed_compute')
    fig,axs=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(bottom=.23)
    for ax,k in zip(axs,(4,5)):
        for m,label,color in [(f'frame{k}_3d_metric/geometry','Spatial selection / geometry priority','#738097'),
                              (f'frame{k}_3d_metric/feature','Spatial selection / feature priority','#3678c6'),
                              (f'frame{k}_feature_selection','Feature selection / feature priority','#008c82')]:
            values=[100*stats(select(rows,trees=max(sizes),condition='standard',method=m,budget_ms=b),thresholds[m,'standard',b])['recall'] for b in budgets]
            ax.plot(budgets,values,'o-',label=label,color=color)
        ax.set_title(f'{k} points · {int(max(sizes))*512:,} map points');ax.set_ylim(-2,102)
        ax.set_xlabel('Budget (ms)');ax.set_ylabel('Recall (%)');ax.grid(alpha=.25)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=1,fontsize=9)
    fig.suptitle('Neighbor selection versus candidate priority · common RGB verification')
    save(fig,'06_feature_selection_and_priority')
    conditions=['standard','position_noise','feature_noise','resampled','repeated']
    fig,axs=plt.subplots(1,2,figsize=(14,6));fig.subplots_adjust(left=.2,bottom=.2,wspace=.35)
    for ax,metric in zip(axs,('recall','precision')):
        values=np.full((len(methods),len(conditions)),np.nan)
        for i,m in enumerate(methods):
            for j,c in enumerate(conditions):
                v=select(rows+native_rows,trees=max(sizes),condition=c,method=m,budget_ms=max(budgets))
                if v:
                    item=stats(v,thresholds[m,c,max(budgets)])[metric]
                    if item is not None:values[i,j]=item*100
        ax.imshow(values,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
        for i in range(len(methods)):
            for j in range(len(conditions)):
                ax.text(j,i,'—' if np.isnan(values[i,j]) else f'{values[i,j]:.0f}',ha='center',va='center',color='white' if values[i,j]>65 else 'black')
        ax.set_xticks(range(len(conditions)),['Standard','Position\nnoise','Feature\nnoise','Resampled','Repeated'])
        ax.set_yticks(range(len(methods)),['Triangle + features','Tetra edges + features','Frame 4 + features','Frame 5 + features','C2O construction','Feature-first','BTC core','STD core'] if metric=='recall' else [])
        ax.set_title(metric.capitalize()+' (%)')
    fig.suptitle(f'Forest stress tests · {int(max(sizes))*512:,} map points · {max(budgets):g} ms')
    fig.text(.05,.04,'— = no accepted predictions (precision), or method not run. C2O construction is tested only in the standard condition.',fontsize=9)
    save(fig,'04_forest_stress')
    memory_path=ROOT/'memory.json'
    if memory_path.exists():
        memory=json.loads(memory_path.read_text());fig,axs=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(bottom=.22)
        labels=[v['method'] for v in memory]
        axs[0].bar(labels,[v['build_seconds'] for v in memory],color='#3678c6');axs[0].set_ylabel('Offline build time (s)')
        axs[1].bar(labels,[v['peak_rss_kb']/1024 for v in memory],color='#008c82');axs[1].set_ylabel('Peak process RSS (MiB)')
        for ax in axs:ax.tick_params(axis='x',rotation=35)
        fig.suptitle('Isolated index builds · 32,768 forest points · includes interpreter and temporary allocations')
        save(fig,'05_index_resources')
    lines=['# Forest results','',
           'All rows use cylinder/sphere forests with persistent random RGB surface patches. Queries span multiple trees. See [protocol](../../../docs/forest_benchmark.md).','',
           'Acceptance thresholds were selected on seed 7201, taking the largest incorrect validation score plus a small margin (minimum 0.1), then frozen. Zero validation errors on this small cohort is not a statistical false-accept guarantee. The PR curves sweep held-out scores descriptively; they do not retune the reported operating points.','',
           'Controlled methods share RGB additional-point verification and the same queue. Native BTC/STD use their own extraction, matching, plane verification and refinement; BTC does not consume RGB. Native late outputs are excluded by measured completion time, not interrupted. The feature-first baseline uses lazy exact-ball retrieval; fixed versus noise-aware bandwidth is selected on validation only. The earlier eager implementation remains in raw results but is excluded from these comparisons.','',
           '| Trees | Condition | Method | Budget ms | Correct / positive | Precision | False accepts |',
           '|---:|---|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['budget_ms']!=max(budgets):continue
        precision='—' if r['precision'] is None else f"{100*r['precision']:.1f}%"
        lines.append(f"| {int(r['trees'])} | {r['condition']} | {r['method']} | {r['budget_ms']:g} | {r['correct']}/{r['positives']} | {precision} | {r['false_accepts']} |")
    lines+=['','C2O-construction is a published construction reproduced inside our matcher, not full C2O. Its advertised public code repository contained only a README. Published-system results on this artificial forest do not establish SOTA performance on real LiDAR scenes.','',
            'Native descriptor counts, raw confidence, actual completion times, map-tile duplication and peak RSS are retained in [native measurements](../forest_native/results.csv).','']
    (ROOT/'report.md').write_text('\n'.join(lines))
    print('Wrote forest results/plots',flush=True)

if __name__=='__main__':main()
