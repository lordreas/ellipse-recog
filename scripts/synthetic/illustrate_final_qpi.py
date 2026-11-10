"""Generate a worked, data-backed visual explanation of the retained QPI method."""
from dataclasses import asdict
from itertools import combinations
import json
import math
from pathlib import Path

from final_plot_style import OUT, INK, MUTED, GOOD, BAD, heading, save
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.benchmark import BenchmarkConfig, make_queries, nested_map
from ellipse_recog.synthetic.qpi import (QuadIndex, VotingConfig, GaussianFeatureKernel, PoseVotes,
    canonical_quad_batch, quad_query_variants, sample_query_quads, wrap_angle)
from ellipse_recog.synthetic.verification import GeometryVerifier, VerificationConfig


CAPTIONS = {}


def finish(fig, name, caption):
    CAPTIONS[name] = caption
    save(fig, name)


def transform(xy, pose):
    t = pose[2]
    rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return xy @ rotation.T + pose[:2]


def fit(source, target):
    s, t = source-source.mean(0), target-target.mean(0)
    angle = np.arctan2(np.sum(s[:, 0]*t[:, 1]-s[:, 1]*t[:, 0]), np.sum(s*t))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pose = np.r_[target.mean(0)-source.mean(0) @ rotation.T, angle]
    residual = float(np.sqrt(np.mean(np.sum((transform(source, pose)-target)**2, axis=1))))
    return pose, residual


def neighbor_data(xy, features, anchor):
    distance = np.linalg.norm(xy-xy[anchor], axis=1)
    ids = np.argsort(distance, kind="stable")
    ids = ids[ids != anchor][:12]
    ids = ids[distance[ids] <= 2]
    geometry = distance[ids]**2
    appearance = 16*np.mean((features[ids]-features[anchor])**2, axis=1)
    rank = np.argsort(geometry+appearance, kind="stable")
    return ids, geometry, appearance, rank


def trace_quad(index, query, quad, config, sample=0):
    hashes, orders = quad_query_variants(query.xy[quad], config.position_noise_std_m,
                                         radius=config.hash_radius)
    hits = index.tree.query_ball_point(hashes, config.hash_radius)
    records = []
    kernel = GaussianFeatureKernel(config.feature_bandwidth)
    for variant, (order, rows) in enumerate(zip(orders, hits)):
        qv = quad[order]
        for row in rows:
            mv = index.tuples[row]
            pose, rms = fit(query.xy[qv], index.xy[mv])
            if rms <= config.fit_rms_m:
                weight = float(kernel(query.features[qv], index.features[mv][None])[0])
                records.append(dict(row=int(row), qv=qv, mv=mv, pose=pose, rms=rms, weight=weight,
                    variant=variant, sample=sample,
                    true=bool(np.array_equal(query.source_ids[qv], mv))))
    return hashes, orders, hits, records


def example():
    config = VotingConfig(selection="joint_distance", neighbors=12, selection_radius_m=2,
                          selection_feature_scale_m=4, index_quads_per_point=3)
    base = BenchmarkConfig(map_sizes=(1000, 10000), positive_queries=50, negative_queries=1,
                           voting=config)
    xy, features = nested_map(base, 311)
    index = QuadIndex.build(xy, features, config)
    queries = make_queries(xy, features, base, 311, calibration=False)
    for qid, query in enumerate(queries[:-1]):
        stream = int(np.random.SeedSequence([311, 3, qid]).generate_state(1)[0])
        quads, _ = sample_query_quads(query.xy, config, 8, stream, query.features)
        for sample, quad in enumerate(quads):
            hashes, orders, hits, records = trace_quad(index, query, quad, config, sample)
            true = [r for r in records if r["true"]]
            false = sorted([r for r in records if not r["true"]], key=lambda r:r["rms"])
            if not true or len({r["row"] for r in false}) < 2:
                continue
            chosen = max(true, key=lambda r:r["weight"])
            verifier = GeometryVerifier(xy, query.xy, 1)
            verifier.update(chosen["pose"][None], chosen["qv"][None], chosen["mv"][None])
            if verifier.first_accepted is None:
                continue
            for anchor in quad:
                ids, geo, app, rank = neighbor_data(query.xy, query.features, anchor)
                if len(ids) < 6 or set([anchor, *ids[rank[:3]]]) != set(quad):
                    continue
                if set(ids[:3]) == set(ids[rank[:3]]) or np.ptp(query.features[anchor]) < .4:
                    continue
                ma = query.source_ids[anchor]
                mids, _, _, mrank = neighbor_data(xy, features, ma)
                if not set(query.source_ids[ids[rank[:3]]]) <= set(mids[mrank[:5]]):
                    continue
                distinct = []
                for record in false:
                    if record["row"] not in {r["row"] for r in distinct}:
                        distinct.append(record)
                    if len(distinct) == 2:
                        break
                trace = []
                for s, q in enumerate(quads):
                    trace.extend(trace_quad(index, query, q, config, s)[3])
                return dict(index=index, query=query, config=config, qid=qid, quads=quads,
                    quad=quad, anchor=int(anchor), selected=chosen, wrong=distinct,
                    hashes=hashes, orders=orders, hits=hits, records=records, trace=trace)
    raise RuntimeError("Could not find an illustrative real query")


def points(ax, xy, colors, size=40, alpha=1, **kwargs):
    ax.scatter(xy[:, 0], xy[:, 1], c=np.clip(colors, 0, 1), s=size, alpha=alpha,
               edgecolors="white", linewidths=.6, zorder=3, **kwargs)


def frame(ax, xlabel="x (m)", ylabel="y (m)"):
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.7)
    ax.set_axisbelow(True)


def quad_lines(ax, xy, color=GOOD, alpha=.7, lw=1.5):
    for a, b in combinations(range(4), 2):
        ax.plot(xy[[a,b],0], xy[[a,b],1], color=color, alpha=alpha, lw=lw, zorder=2)


def labels(ax, xy, names):
    for p, name in zip(xy, names):
        ax.annotate(name, p, xytext=(6, 6), textcoords="offset points", fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=.8, pad=.6), zorder=8)


def setup(n, width=15, height=6):
    fig, axes = plt.subplots(1, n, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=.055, right=.965, bottom=.15, top=.77, wspace=.3)
    return fig, axes[0]


def overview(e):
    fig, axes = setup(2)
    index, q = e["index"], e["query"]
    heading(fig, "01 / the task", "Find a local view inside a much larger map",
            "The map is noise-free. The query is rotated, translated, noisy and missing 10% of points.")
    points(axes[0], index.xy, index.features, size=4, alpha=.65, rasterized=True)
    axes[0].add_patch(Circle(q.truth[:2], 4, fill=False, ec=GOOD, lw=2.5, zorder=5))
    axes[0].annotate("Actual query region", q.truth[:2]+[3, 3], xytext=(15, 29),
                     arrowprops=dict(arrowstyle="->", color=GOOD), color=GOOD)
    axes[0].set_title("Large map: 10,000 points / 30,000 stored quads", loc="left")
    points(axes[1], q.xy, q.features, size=55)
    quad_lines(axes[1], q.xy[e["quad"]])
    axes[1].set_title(f"Local query: {len(q.xy)} observed points", loc="left")
    for ax in axes:
        frame(ax)
    fig.text(.055, .045, "Point identities and the true pose are used only to explain/evaluate this example; they are not inputs to matching.",
             fontsize=10, color=MUTED)
    finish(fig, "method_01_map_and_query", "A real generated map and its noisy local query. The outlined quad is used throughout the worked example.")


def selection(e):
    q, anchor = e["query"], e["anchor"]
    ids, geo, app, rank = neighbor_data(q.xy, q.features, anchor)
    local = q.xy-q.xy[anchor]
    name = {int(i):f"p{j+1}" for j,i in enumerate(ids)}
    fig, axes = setup(3, 17, 6.5)
    heading(fig, "02 / choose the four points", "A slightly farther point can be a more repeatable neighbor",
            r"Rank up to 12 neighbors within 2 m by  $s_{ij}=\|x_i-x_j\|^2+16\,\mathrm{mean}[(f_i-f_j)^2]$.")
    for ax, chosen, title in zip(axes[:2], (ids[:3], ids[rank[:3]]),
                                 ("Spatial distance only", "Spatial distance + feature distance")):
        points(ax, local[ids], q.features[ids], size=100, alpha=.85)
        points(ax, local[[anchor]], q.features[[anchor]], size=170, marker="*")
        ax.add_patch(Circle((0,0), 2, fill=False, ls="--", ec="#b7c2cc"))
        quad_lines(ax, local[np.r_[anchor,chosen]])
        ax.scatter(local[chosen,0], local[chosen,1], s=180, facecolors="none", ec=GOOD, lw=2, zorder=5)
        labels(ax, local[ids], [name[int(i)] for i in ids])
        labels(ax, local[[anchor]], ["anchor"])
        ax.set(xlim=(-2.5,2.5), ylim=(-2.5,2.5), title=title)
        frame(ax)
    y = np.arange(len(ids))
    axes[2].barh(y, geo[rank], color="#b7c5d7", label="Spatial term")
    axes[2].barh(y, app[rank], left=geo[rank], color=GOOD, alpha=.8, label="Feature term")
    axes[2].set_yticks(y, [name[int(i)]+("  ✓" if j<3 else "") for j,i in enumerate(ids[rank])])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Combined score (lower is preferred)")
    axes[2].set_title("Query takes the three lowest scores", loc="left")
    axes[2].grid(axis="x")
    axes[2].set_axisbelow(True)
    axes[2].legend(fontsize=9, loc="lower right")
    fig.text(.055, .045, "Feature distance uses all D channels. RGB is only this example's descriptor; no PCA or feature clustering is required.",
             color=MUTED, fontsize=10)
    finish(fig, "method_02_neighbor_selection", "The actual query neighborhood, showing how spatial-plus-feature ranking changes the three selected neighbors. The bars are computed scores, not illustrative values.")


def construction(e):
    q, idx, anchor = e["query"], e["index"], e["anchor"]
    ma = q.source_ids[anchor]
    mids, _, _, mrank = neighbor_data(idx.xy, idx.features, ma)
    mids = mids[mrank[:5]]
    qids, _, _, qrank = neighbor_data(q.xy, q.features, anchor)
    chosen = qids[qrank[:3]]
    mapnames = {int(ma):"anchor"}
    mapnames.update({int(i):f"n{j+1}" for j,i in enumerate(mids)})
    fig = plt.figure(figsize=(16,7))
    heading(fig, "03 / build the index and query", "Store redundancy in the map; spend fewer quads in the query",
            "Both sides use the same neighbor score. The map keeps alternatives for changes caused by noise and missing points.")
    grid=fig.add_gridspec(2, 6, left=.055, right=.965, bottom=.15, top=.76, wspace=.6, hspace=.5)
    axm=fig.add_subplot(grid[:, :2])
    axq=fig.add_subplot(grid[:, 4:])
    for ax, xy, features, origin, keep, names, title in (
        (axm, idx.xy, idx.features, idx.xy[ma], np.r_[ma,mids], mapnames, "Map: anchor + five ranked neighbors"),
        (axq, q.xy, q.features, q.xy[anchor], np.r_[anchor,chosen],
         {int(i):mapnames.get(int(q.source_ids[i]),"?") for i in np.r_[anchor,chosen]},
         "Query: anchor + three ranked neighbors")):
        nearby=np.linalg.norm(xy-origin,axis=1)<=2.2
        points(ax, xy[nearby]-origin, features[nearby], size=45, alpha=.35)
        points(ax, xy[keep]-origin, features[keep], size=95)
        labels(ax, xy[keep]-origin, [names[int(i)] for i in keep])
        ax.add_patch(Circle((0,0),2,fill=False,ec="#b7c2cc",ls="--"))
        ax.set(xlim=(-2.5,2.5),ylim=(-2.5,2.5),title=title)
        frame(ax)
    quad_lines(axq,q.xy[np.r_[anchor,chosen]]-q.xy[anchor])
    mini=grid[:, 2:4].subgridspec(5,2, wspace=.18,hspace=.15)
    for k, triple in enumerate(combinations(mids,3)):
        ax=fig.add_subplot(mini[k//2,k%2])
        pts=idx.xy[np.r_[ma,triple]]-idx.xy[ma]
        quad_lines(ax,pts,alpha=.55,lw=.8)
        points(ax,pts,idx.features[np.r_[ma,triple]],size=20)
        ax.set(xlim=(-2.1,2.1),ylim=(-2.1,2.1),aspect="equal")
        ax.axis("off")
    fig.text(.5,.78,r"$\binom{5}{3}=10$ possible map quads",ha="center",fontsize=12,weight="bold")
    fig.text(.055,.065,"Map: enumerate → remove duplicates → filter valid quads → apply storage budget → compute hashes.",fontsize=10,color=MUTED)
    fig.text(.055,.03,"Query: enumerate one quad per anchor → remove duplicates → sort by largest span → skip impossible probes → look up at most 8 quads.",
             fontsize=10,color=MUTED)
    finish(fig,"method_03_map_vs_query_construction","Ten raw map combinations around one anchor versus its one query quad. Not every raw map combination survives validity filtering and the storage budget.")


def representation(e):
    idx,q,r=e["index"],e["query"],e["selected"]
    clean=idx.xy[r["mv"]]
    h=idx.hashes[r["row"]]
    noisy=e["hashes"][r["variant"]]
    fig,axes=setup(3,16,6.5)
    heading(fig,"04 / the QPI representation","Four points become four geometric numbers",
            "Use the longest pair as A–B, normalize A=(0,0) and B=(1,1), then order C and D consistently.")
    points(axes[0],clean-clean.mean(0),idx.features[r["mv"]],size=160)
    quad_lines(axes[0],clean-clean.mean(0),alpha=.35)
    axes[0].plot((clean-clean.mean(0))[:2,0],(clean-clean.mean(0))[:2,1],color=INK,lw=3)
    labels(axes[0],clean-clean.mean(0),["A","B","C","D"])
    axes[0].set_title("Physical quad: longest pair A–B",loc="left")
    frame(axes[0])
    normalized=np.vstack([[0,0],[1,1],h.reshape(2,2)])
    points(axes[1],normalized,idx.features[r["mv"]],size=140)
    labels(axes[1],normalized,["A","B","C","D"])
    axes[1].add_patch(Circle((.5,.5),np.sqrt(.5),fill=False,ls="--",ec=MUTED))
    axes[1].plot([0,1],[0,1],color=INK,lw=2)
    points(axes[1],noisy.reshape(2,2),q.features[r["qv"]][2:],size=70,marker="x")
    axes[1].set(xlim=(-.3,1.3),ylim=(-.3,1.3),title="Normalized coordinates")
    frame(axes[1],"u","v")
    axes[2].axis("off")
    axes[2].text(0,.88,r"$h=(u_C,v_C,u_D,v_D)$",fontsize=19)
    axes[2].text(0,.72,"Map hash",fontsize=12,weight="bold")
    axes[2].text(0,.62,np.array2string(h,precision=3),fontsize=12,family="monospace")
    axes[2].text(0,.48,"Noisy query hash",fontsize=12,weight="bold")
    axes[2].text(0,.38,np.array2string(noisy,precision=3),fontsize=12,family="monospace")
    axes[2].text(0,.20,f"4D distance = {np.linalg.norm(h-noisy):.4f}\nBall radius = {e['config'].hash_radius:g}",fontsize=13,color=GOOD)
    fig.text(.055,.065,"Canonical convention: uC ≤ uD and uC + uD ≤ 1. Colors follow the same point ordering; they are not in the hash.",fontsize=10,color=MUTED)
    fig.text(.055,.03,"Near ambiguous orderings, probe feasible alternatives separately. A later rigid pose fit rejects incompatible scale.",fontsize=10,color=MUTED)
    finish(fig,"method_04_qpi_representation","The actual stored hash and a corresponding noisy query variant. Crosses show query C/D; the circle is the Astrometry descriptor's diameter-circle validity constraint.")


def retrieval(e):
    idx,r=e["index"],e["selected"]
    h=e["hashes"][r["variant"]]
    rows=np.asarray(e["hits"][r["variant"]],dtype=int)
    distances=np.linalg.norm(idx.hashes-h,axis=1)
    assert set(rows)==set(np.flatnonzero(distances<=e["config"].hash_radius))
    fig,axes=setup(3,16,6.5)
    heading(fig,"05 / exhaustive ball lookup","One query quad can retrieve many map quads",
            f"This actual probe returns {len(rows)} hashes within 4D radius {e['config'].hash_radius:g}. Every returned hash is considered; there is no top-k cap.")
    for ax,j,name in zip(axes[:2],(0,2),("C coordinates","D coordinates")):
        ax.scatter(idx.hashes[:,j],idx.hashes[:,j+1],s=3,c="#c4ccd6",alpha=.25,rasterized=True)
        ax.scatter(idx.hashes[rows,j],idx.hashes[rows,j+1],s=44,c="#3678c6",alpha=.7,zorder=3)
        ax.scatter(*idx.hashes[r["row"],j:j+2],s=130,facecolors="none",ec=GOOD,lw=2.5,zorder=5)
        ax.scatter(*h[j:j+2],s=110,marker="*",c=INK,zorder=6)
        ax.add_patch(Circle(h[j:j+2],e["config"].hash_radius,fill=False,ec=INK,ls="--"))
        radius=e["config"].hash_radius*1.9
        ax.set(xlim=(h[j]-radius,h[j]+radius),ylim=(h[j+1]-radius,h[j+1]+radius),title=name)
        frame(ax,f"u{name[0]}",f"v{name[0]}")
    center=idx.xy[idx.tuples[rows]].mean(1)
    axes[2].scatter(idx.xy[::5,0],idx.xy[::5,1],s=3,c="#d7dde4",rasterized=True)
    axes[2].scatter(center[:,0],center[:,1],c="#3678c6",s=50)
    true_center=idx.xy[r["mv"]].mean(0)
    axes[2].scatter(*true_center,s=180,facecolors="none",ec=GOOD,lw=2.5)
    axes[2].set_title("Where these quads lie in the map",loc="left")
    frame(axes[2])
    fig.text(.055,.065,"Left/middle: 2D projections for display only. Passing both drawn circles is necessary but not sufficient; retrieval uses the full 4D norm.",fontsize=10,color=MUTED)
    fig.text(.055,.03,"Blue = returned hashes. Green ring = the actual source quad. Dark star = query hash. Other feasible variants produce additional probes.",fontsize=10,color=MUTED)
    finish(fig,"method_05_hash_ball_retrieval","Exact returned hash rows from one exhaustive four-dimensional ball query, projected for viewing and located back in the spatial map.")


def candidates(e):
    idx,q=e["index"],e["query"]
    records=[*e["wrong"],e["selected"]]
    fig,axes=setup(3,16,7)
    heading(fig,"06 / align and compare features","Geometric collisions can fit well but disagree in color",
            r"Fit an SE(2) pose for each correspondence; then weight it by $w=\exp[-\mathrm{mean}((f_q-f_m)^2)/(2\cdot0.08^2)]$.")
    for ax,r,title in zip(axes,records,("Collision 1","Collision 2","True source quad")):
        target=idx.xy[r["mv"]]
        source=transform(q.xy[r["qv"]],r["pose"])
        center=target.mean(0)
        points(ax,target-center,idx.features[r["mv"]],size=160,marker="o")
        points(ax,source-center,q.features[r["qv"]],size=75,marker="s")
        for a,b in zip(target-center,source-center):
            ax.plot([a[0],b[0]],[a[1],b[1]],c=INK,lw=1)
        labels(ax,target-center,["A","B","C","D"])
        ax.set_title(f"{title}\nfit RMS {r['rms']:.3f} m · vote weight {r['weight']:.3g}",loc="left",
                     color=GOOD if r["true"] else INK)
        frame(ax,"relative x (m)","relative y (m)")
        ax.set_ylim(ax.get_ylim()[0]-.7,ax.get_ylim()[1]+.3)
        for row,colors in enumerate((q.features[r["qv"]],idx.features[r["mv"]])):
            for col,color in enumerate(colors):
                ax.add_patch(Rectangle((.30+col*.13,-.21-row*.07),.11,.045,
                    transform=ax.transAxes,fc=color,ec="#d3dae3",clip_on=False))
            ax.text(.03,-.188-row*.07,"Query" if row==0 else "Map",transform=ax.transAxes,fontsize=10,va="center")
    fig.subplots_adjust(bottom=.28)
    fig.text(.055,.035,"Circles = map vertices; squares = transformed query vertices. All three candidates pass the same geometric fit gate.",fontsize=10,color=MUTED)
    finish(fig,"method_06_pose_and_feature_weights","Three actual retrieved, geometrically valid hypotheses. Color swatches preserve their explicit A/B/C/D correspondences; displayed residuals and weights are measured.")


def voting(e):
    votes=PoseVotes(e["config"])
    records=e["trace"]
    for i,r in enumerate(records):
        votes.add(r["pose"],r["sample"],r["weight"],r["rms"],i)
    poses=np.array([r["pose"] for r in records])
    weights=np.array([r["weight"] for r in records])
    fig,axes=setup(3,16,6.5)
    heading(fig,"07 / accumulate pose evidence","Consistent poses gather votes; matching features strengthen them",
            "Each distinct query quad contributes at most one vote to a pose cluster, so repeated hits from one quad cannot inflate support.")
    for ax,sizes,title in zip(axes[:2],(np.full(len(records),20),5+110*weights),
                              ("Unit-weight pose hypotheses","Feature-weighted pose hypotheses")):
        ax.scatter(poses[:,0],poses[:,1],s=sizes,c=np.where(weights>.2,GOOD,"#adb8c6"),alpha=.55)
        ax.scatter(*e["query"].truth[:2],s=200,facecolors="none",ec=INK,lw=2)
        ax.set_title(title,loc="left")
        frame(ax,"translation x (m)","translation y (m)")
    top=sorted(votes.clusters,key=lambda c:c.color_score,reverse=True)[:5]
    y=np.arange(len(top))
    axes[2].barh(y-.16,[c.plain_score for c in top],height=.3,color="#738097",label="Unit votes")
    axes[2].barh(y+.16,[c.color_score for c in top],height=.3,color=GOOD,label="Feature-weighted votes")
    axes[2].set_yticks(y,[f"Pose cluster {i+1}" for i in y])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Accumulated score")
    axes[2].set_title("Five strongest feature-vote clusters",loc="left")
    axes[2].grid(axis="x"); axes[2].set_axisbelow(True);axes[2].legend(fontsize=9,loc="lower right")
    fig.text(.055,.065,"Translation is shown in 2D; clustering also requires rotation agreement (0.3 m / 5° tolerances). The dark ring marks the true pose.",fontsize=10,color=MUTED)
    fig.text(.055,.03,"All eight samples are shown to explain accumulation. Online execution stops once additional-point verification accepts a pose.",fontsize=10,color=MUTED)
    finish(fig,"method_07_pose_voting","Actual hypotheses from eight sampled query quads. Marker sizes show feature weights; cluster scores deduplicate each sampled quad and use translation plus rotation.")


def verification(e):
    idx,q=e["index"],e["query"]
    fig,axes=setup(2,15,6.5)
    heading(fig,"08 / verify with new evidence","Accept only when additional points support the proposed pose",
            "The four generating query vertices and their map counterparts are excluded. A plausible quad alone cannot trigger acceptance.")
    for ax,r,title in zip(axes,(e["wrong"][0],e["selected"]),("Geometric collision","Correct hypothesis")):
        verifier=GeometryVerifier(idx.xy,q.xy,1)
        verifier.update(r["pose"][None],r["qv"][None],r["mv"][None])
        evidence=verifier.best()
        aligned=transform(q.xy,r["pose"])
        distances,nearest=cKDTree(idx.xy).query(aligned,k=1)
        allowed=(distances<=.16)
        allowed[r["qv"]]=False
        allowed &= ~np.isin(nearest,r["mv"])
        used=set()
        for j in np.argsort(distances):
            if allowed[j]:
                if int(nearest[j]) in used: allowed[j]=False
                else: used.add(int(nearest[j]))
        center=aligned.mean(0)
        nearby=np.linalg.norm(idx.xy-center,axis=1)<6
        points(ax,idx.xy[nearby]-center,idx.features[nearby],size=45,alpha=.45)
        ax.scatter(*(aligned[~allowed]-center).T,marker="x",c=BAD,s=30,zorder=5)
        ax.scatter(*(aligned[allowed]-center).T,facecolors="none",ec=GOOD,s=65,lw=1.7,zorder=5)
        ax.scatter(*(aligned[r["qv"]]-center).T,marker="s",facecolors="none",ec=INK,s=100,lw=2,zorder=6)
        for j in np.flatnonzero(allowed):
            a,b=aligned[j]-center,idx.xy[nearest[j]]-center
            ax.plot([a[0],b[0]],[a[1],b[1]],c=GOOD,lw=1.5)
        accepted=evidence["stop_ready"]
        ax.set_title(f"{title}: {'ACCEPT' if accepted else 'REJECT'}\n"
                     f"{evidence['support']} additional matches · log evidence {evidence['score']:.1f}",
                     loc="left",color=GOOD if accepted else BAD)
        ax.set(xlim=(-6,6),ylim=(-6,6))
        frame(ax,"relative map x (m)","relative map y (m)")
    fig.text(.055,.065,"Accept with ≥6 additional unique matches and log evidence ≥log(10⁹) ≈20.7. The likelihood model is approximate, not an error-rate guarantee.",fontsize=10,color=MUTED)
    fig.text(.055,.03,"Squares = excluded seed points; green rings = independent supporting matches; crosses = unmatched/excluded observations. Refine only after scoring.",fontsize=10,color=MUTED)
    finish(fig,"method_08_additional_point_verification","An actual false and true candidate checked against non-seed query points with unique map assignments. The evidence values are computed by the production verifier before refinement.")


def pipeline():
    fig=plt.figure(figsize=(16,6.5))
    heading(fig,"09 / complete pipeline","Geometry proposes locations; features prioritize them; new points verify",
            "The same geometric QPI and exhaustive radius index are used throughout.")
    steps=[
        ("MAP / OFFLINE","Noise-free points + features\nScore spatial neighbors\nEnumerate redundant quads\nStore canonical 4D hashes"),
        ("QUERY / ONLINE","Noisy local points + features\nScore spatial neighbors\nBuild compact quads\nTry larger spans first"),
        ("RETRIEVE","Probe feasible orderings\nExhaustive 4D ball query\nFit rigid transforms\nReject large fit residuals"),
        ("VOTE","Compare aligned features\nWeight SE(2) hypotheses\nDeduplicate per query quad\nChoose a cluster representative"),
        ("VERIFY + STOP","Exclude the four seed points\nCheck unique extra matches\nAccept sufficient evidence\nOtherwise try another quad")]
    for i,(title,body) in enumerate(steps):
        x=.045+i*.19
        fig.add_artist(FancyBboxPatch((x,.29),.17,.43,boxstyle="round,pad=.008,rounding_size=.015",
                                      transform=fig.transFigure,fc="#f2f7f8" if i in (0,1,3) else "#f5f7fa",
                                      ec="#d3dfe4",lw=1))
        fig.text(x+.012,.67,title,fontsize=11,weight="bold",color=GOOD)
        fig.text(x+.012,.60,body,fontsize=10,linespacing=1.9,va="top")
        if i >= 2:
            fig.add_artist(FancyArrowPatch((x-.025,.49),(x-.007,.49),transform=fig.transFigure,
                                           arrowstyle="-|>",mutation_scale=14,color=MUTED))
    fig.add_artist(plt.Line2D([.13,.13,.51],[.73,.79,.79],transform=fig.transFigure,color=MUTED))
    fig.add_artist(FancyArrowPatch((.51,.79),(.51,.73),transform=fig.transFigure,
                                   arrowstyle="-|>",mutation_scale=14,color=MUTED))
    fig.text(.32,.795,"stored index",ha="center",fontsize=9,color=MUTED)
    fig.text(.055,.15,"Map and query construction use the same scoring rule; the map stores more combinations to tolerate noise and missing points.",fontsize=12)
    fig.text(.055,.09,"Feature noise is not an automatic fallback: it can change the chosen points and the winning votes. A guaranteed geometry fallback would need explicit extra work.",
             fontsize=11,color=BAD)
    finish(fig,"method_09_pipeline","A schematic summary of the actual pipeline. Offline map indexing supplies the retrieval database; the query feeds the online retrieve–vote–verify sequence.")


def main():
    e=example()
    OUT.mkdir(parents=True,exist_ok=True)
    example_dir=OUT.parent/"worked_example"
    example_dir.mkdir(exist_ok=True)
    q,idx=e["query"],e["index"]
    np.savez_compressed(example_dir/"data.npz",map_xy=idx.xy,map_features=idx.features,
        query_xy=q.xy,query_features=q.features,source_ids=q.source_ids,truth=q.truth,
        quad=e["quad"],quads=e["quads"],anchor=e["anchor"],
        map_tuples=idx.tuples,map_hashes=idx.hashes)
    metadata=dict(seed=311,query_id=e["qid"],config=asdict(e["config"]),
                  source_hash_row=e["selected"]["row"],source_vote_weight=e["selected"]["weight"],
                  note="Illustration selected for legibility; benchmark runs use separate seeds.")
    (example_dir/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    for draw in (overview,selection,construction,representation,retrieval,candidates,voting,verification):
        draw(e)
        print(draw.__name__,flush=True)
    pipeline()
    (OUT/"method_captions.json").write_text(json.dumps(CAPTIONS,indent=2)+"\n")


if __name__=="__main__":
    main()
