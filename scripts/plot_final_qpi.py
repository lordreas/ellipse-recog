"""Export final ablation figures and aggregate measured operating points."""
import argparse
import csv
import json
from pathlib import Path

from final_plot_style import OUT, COLORS, LABELS, INK, MUTED, heading, save
import matplotlib.pyplot as plt
import numpy as np
from run_final_qpi import METHODS, SIZES, POSITION_NOISE, FEATURE_NOISE

MARKERS = {"astrometry":"D","geometry":"o","voting":"^","selection":"s"}
ROOT=OUT.parent


def summarize(rows):
    keys=sorted({(r["group"],int(r["map_size"]),float(r["position_noise"]),
                 float(r["feature_noise"]),r["policy"],r["method"]) for r in rows})
    summaries=[]
    for group,size,position,feature,policy,method in keys:
        part=[r for r in rows if (r["group"],int(r["map_size"]),float(r["position_noise"]),
              float(r["feature_noise"]),r["policy"],r["method"])==(group,size,position,feature,policy,method)]
        positives=[r for r in part if r["positive"]=="True"]
        negatives=[r for r in part if r["positive"]=="False"]
        accepted=[r for r in part if r["accepted"]=="True"]
        tp=sum(r["correct"]=="True" for r in positives)
        by_seed=[np.mean([r["correct"]=="True" for r in positives if r["seed"]==seed])
                 for seed in sorted({r["seed"] for r in positives})]
        summaries.append(dict(group=group,map_size=size,position_noise=position,feature_noise=feature,
            policy=policy,method=method,positives=len(positives),negatives=len(negatives),
            correct=tp,recall=tp/len(positives),precision=tp/len(accepted) if accepted else None,
            false_accepts=len(accepted)-tp,negative_accepts=sum(r["accepted"]=="True" for r in negatives),
            seed_min=float(min(by_seed)),seed_max=float(max(by_seed)),
            median_ms=float(np.median([float(r["seconds"]) for r in part]))*1000,
            mean_ms=float(np.mean([float(r["seconds"]) for r in part]))*1000,
            mean_samples=float(np.mean([float(r["samples"]) for r in part])),
            mean_candidates=float(np.mean([float(r["ball_candidates"]) for r in part])),
            mean_verified=float(np.mean([float(r["verification_count"]) for r in part])),
            mean_stored_quads=float(np.mean([float(r["stored_quads"]) for r in part]))))
    return summaries


def draw_curve(ax, part, xkey, metric, band=False):
    for method in METHODS:
        group=sorted((r for r in part if r["method"]==method),key=lambda r:r[xkey])
        x=np.array([r[xkey] for r in group])
        y=np.array([r[metric] for r in group])
        if metric=="recall": y*=100
        ax.plot(x,y,color=COLORS[method],marker=MARKERS[method],ms=5.5,lw=2,
                label=LABELS[method],zorder=5 if method=="selection" else 3)
        if band:
            ax.fill_between(x,[100*r["seed_min"] for r in group],[100*r["seed_max"] for r in group],
                            color=COLORS[method],alpha=.07,lw=0)
    ax.grid()
    ax.set_axisbelow(True)
    if metric=="recall": ax.set_ylim(-2,103)
    else: ax.set_yscale("log")


def ablation(summary, group, name, title, subtitle, panels, xkey, xlabels, values):
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharex="col")
    fig.subplots_adjust(left=.075,right=.97,bottom=.22,top=.76,hspace=.17,wspace=.18)
    heading(fig,"Measured ablation",title,subtitle)
    for col,(panel,filter_fn) in enumerate(panels):
        part=[r for r in summary if r["group"]==group and filter_fn(r)]
        draw_curve(axes[0,col],part,xkey,"recall",band=True)
        draw_curve(axes[1,col],part,xkey,"median_ms")
        axes[0,col].set_title(panel,loc="left",weight="bold")
        axes[1,col].set_xlabel(xlabels)
        if xkey=="map_size":
            axes[1,col].set_xscale("log")
            axes[1,col].set_xticks(values,["1k","10k","100k","1m"])
        elif xkey=="feature_noise":
            axes[1,col].set_xscale("symlog",linthresh=.03)
            axes[1,col].set_xlim(-.002,1.05)
            axes[1,col].set_xticks(values,[f"{v:g}" for v in values])
        else:
            axes[1,col].set_xticks(values,[f"{v:g}" for v in values])
    axes[0,0].set_ylabel("Verified localization recall (%)")
    axes[1,0].set_ylabel("Median query time (ms, log scale)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.105),ncol=4,frameon=False,fontsize=10)
    fig.text(.075,.067,"8 query quads maximum · 60 positive + 15 absent queries · success ≤0.5 m AND 5° · bands = range across three maps, not confidence intervals",
             fontsize=9,color=MUTED)
    fig.text(.075,.036,"*2D Astrometry-inspired QPI retrieval + exhaustive hypothesis verification; not the upstream sky solver. Timings use actual early exit and exclude offline indexing.",
             fontsize=9,color=MUTED)
    save(fig,name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    if not (ROOT/"complete.json").exists() and not args.allow_partial:
        raise RuntimeError("Wait for all benchmark seeds before publishing final plots")
    rows=list(csv.DictReader((ROOT/"results.csv").open()))
    config=json.loads((ROOT/"config.json").read_text())
    expected_seeds=set(map(str,config["base"]["seeds"]))
    nqueries=config["base"]["positive_queries"]+config["base"]["negative_queries"]
    if not args.allow_partial:
        for group,expected in [("map_size",8),("position_noise",12),("feature_noise",14)]:
            part=[r for r in rows if r["group"]==group]
            assert len(part)==expected*len(METHODS)*len(expected_seeds)*nqueries
            assert {r["seed"] for r in part}==expected_seeds
    summary=summarize(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (OUT/"measurements.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)
    ablation(summary,"map_size","ablation_01_map_size","Scaling to a million map points",
        "Fixed point density and query area; larger maps add distractors. Smaller indices are exact subsets of the largest index.",
        [(f"Position noise {p:g} m · hash radius {2*p:g}",lambda r,p=p:r["position_noise"]==p) for p in (.04,.08)],
        "map_size","Number of map points",SIZES)
    ablation(summary,"position_noise","ablation_02_position_noise","What happens as position measurements get noisier?",
        "100k map points · feature noise 0.03/channel · left isolates noise; right also adapts the search and verification radii.",
        [("Fixed radii: hash 0.08 / verify 0.16 m",lambda r:r["policy"]=="fixed"),
         ("Noise-aware radii: hash max(0.02, 2σ) / verify max(0.04, 4σ) m",lambda r:r["policy"]=="adaptive")],
        "position_noise","Position noise σ per axis (m)",POSITION_NOISE)
    ablation(summary,"feature_noise","ablation_03_feature_noise","Noisy features do not automatically become geometry-only",
        "100k map points · selection weight λ=16 and vote bandwidth 0.08 stay fixed · map features remain noise-free.",
        [(f"Position noise {p:g} m · hash radius {2*p:g}",lambda r,p=p:r["position_noise"]==p) for p in (.04,.08)],
        "feature_noise","Feature noise σ per RGB channel (clipped to [0,1]; symlog axis)",FEATURE_NOISE)
    fig,axes=plt.subplots(1,3,figsize=(17,5.8))
    fig.subplots_adjust(left=.055,right=.97,bottom=.25,top=.76,wspace=.22)
    heading(fig,"Results at a glance","Four methods, three sources of difficulty",
            "Verified recall at an eight-quad budget. Features influence hypothesis ranking and, in the final method, which quads are constructed.")
    specs=[("map_size","map_size",lambda r:r["position_noise"]==.08,"Map points"),
           ("position_noise","position_noise",lambda r:r["policy"]=="adaptive","Position noise σ (m)"),
           ("feature_noise","feature_noise",lambda r:r["position_noise"]==.08,"Feature noise σ")]
    for ax,(group,key,predicate,label) in zip(axes,specs):
        part=[r for r in summary if r["group"]==group and predicate(r)]
        draw_curve(ax,part,key,"recall")
        ax.set_xlabel(label)
        if key=="map_size":
            ax.set_xscale("log");ax.set_xticks(SIZES,["1k","10k","100k","1m"])
        if key=="feature_noise":
            ax.set_xscale("symlog",linthresh=.03);ax.set_xticks([0,.03,.12,.5,1],["0",".03",".12",".5","1"])
    axes[0].set_ylabel("Verified localization recall (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.13),
               ncol=4,frameon=False,fontsize=11)
    fig.text(.055,.065,"Map/feature panels use position noise 0.08 m; position panel uses noise-aware radii. Noise-free maps; 10% query dropout. All acceptances check additional points.",
             fontsize=10,color=MUTED)
    fig.text(.055,.025,"*Astrometry.net-style is our 2D QPI + exhaustive geometric verification baseline, not an upstream Astrometry.net benchmark.",fontsize=10,color=MUTED)
    save(fig,"ablation_00_overview")
    captions={
        "ablation_00_overview":"Three primary recall curves for the four methods. The detailed figures also include actual early-exit query latency.",
        "ablation_01_map_size":"Nested maps at fixed density; extra points add hash collisions without changing the stored local tuples. 3m stored quads in each largest index; smaller subset counts are recorded in measurements.csv.",
        "ablation_02_position_noise":"Left: fixed hash, fit and verification radii. Right: radii grow with position noise. The right panel measures a coupled noise-and-search-cost regime, not noise alone.",
        "ablation_03_feature_noise":"Only query RGB noise changes; maps, positions, stored indices and thresholds are held fixed. Geometry-only results are reused because their inputs do not depend on RGB noise. There is no automatic fallback or bandwidth retuning."
    }
    (OUT/"ablation_captions.json").write_text(json.dumps(captions,indent=2)+"\n")
    print("Wrote final ablation figures; measured points:",len(summary))


if __name__=="__main__":
    main()
