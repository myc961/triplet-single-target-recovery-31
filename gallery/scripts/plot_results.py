"""Recreate the protocol, method overview and benchmark figures from the release."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np

HOME=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HOME/"results"))
from verify_scores import match, rows, score
from build_tables import pearson_leaders

FIGURES=HOME/"gallery/figures"
INK="#183648"
MUTED="#506777"
TEAL="#08796F"
ORANGE="#9F4826"
GRAY="#CCD8DD"
FIGBG="#FFFFFF"
DATASETS=("GSE90063","GSE211862")
BUDGETS=("zero","full")
ALIASES={"LatentAdditive":"PerturBench LatentAdditive","SetTransformer":"Set Transformer",
         "JanossyPooling":"Janossy Pooling","xLSTM-mLSTM":"xLSTM (mLSTM)"}
SUMMARY=rows("scores-summary.csv")
MACRO={(r["dataset"],r["budget"],r["method"]):r for r in SUMMARY}
MODELS=sorted((r["method"] for r in SUMMARY if r["dataset"]==DATASETS[0] and r["budget"]=="zero" and r["category"]=="model"),
              key=lambda method: -float(MACRO[DATASETS[0],"zero",method]["ate_pearson"]))

def base_ax(ax):
    ax.spines[["top","right"]].set_visible(False)
    for a in ("bottom","left"):
        ax.spines[a].set_color(GRAY)
    ax.tick_params(labelsize=9,colors=INK)
    ax.grid(axis="x",color="#E8EFF1",zorder=0)

def box(ax,x,y,w,h,text,fill="#E9F3F2",edge="#BCD8D5",size=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.014,rounding_size=.015",
                                linewidth=1.0,facecolor=fill,edgecolor=edge))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=size,color=INK,linespacing=1.4)

def arrow(ax,x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops={"arrowstyle":"-|>","linewidth":1.2,"color":MUTED},zorder=3)

def setup_diagram(title,subtitle):
    fig,ax=plt.subplots(figsize=(12,5.8))
    fig.subplots_adjust(left=.035,right=.975,top=.96,bottom=.07)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ax.text(.01,.965,title,va="top",fontsize=24,fontweight="bold",color=INK)
    ax.text(.01,.877,subtitle,ha="left",va="top",fontsize=11.3,color=MUTED)
    return fig,ax

def protocol():
    fig,ax=setup_diagram("Recover one target from a measured triplet",
                          "GSE90063 and GSE211862 · four triplets per dataset · three targets per triplet")
    ax.text(.025,.775,"a   Rotate the target",fontsize=15,fontweight="bold",color=INK)
    cols=("Ctrl","A","B","C","AB","AC","BC","ABC")
    x=.193+np.arange(8)*.044
    for label,i in zip(cols,x):
        ax.text(i,.68,label,ha="center",fontsize=10,fontweight="bold",color=INK)
    for j,target in enumerate("ABC"):
        y=.592-j*.093
        box(ax,.025,y-.028,.483,.056,"",size=8)
        ax.text(.044,y,f"Recover {target}",va="center",fontsize=10.5,fontweight="bold",color=INK)
        ax.scatter(x,[y]*len(x),s=30,color=TEAL,zorder=3)
        ax.scatter(x[j+1],y,s=108,marker="o",facecolor="#FFFFFF",edgecolor=ORANGE,linewidth=1.65,zorder=4)
    ax.scatter(.039,.303,s=26,color=TEAL,zorder=3)
    ax.text(.057,.303,"Other conditions available",va="center",fontsize=9.6,color=MUTED)
    ax.scatter(.264,.303,s=72,marker="o",facecolor="#FFFFFF",edgecolor=ORANGE,linewidth=1.45,zorder=4)
    ax.text(.282,.303,"Target-only condition",va="center",fontsize=9.6,color=MUTED)
    ax.plot([.533,.533],[.283,.785],color=GRAY,lw=1)
    ax.text(.568,.775,"b   Set access to the single target",fontsize=15,fontweight="bold",color=INK)
    box(ax,.577,.584,.373,.094,"Zero  ·  hide target-only train and validation","#E7F3F0","#BCDDDA",10.4)
    box(ax,.577,.431,.373,.094,"Full  ·  split every condition 70 / 15 / 15","#FBF0E9","#E9CDBE",10.4)
    ax.text(.577,.345,"Use each protocol’s own held-out target cells.",fontsize=10,color=MUTED)
    ax.text(.577,.292,"Compare methods within the same protocol.",fontsize=10,color=MUTED)
    box(ax,.025,.061,.926,.145,"One score per target across 2,000 genes. Average targets within each triplet, then triplets.\n31 methods × 2 datasets × 4 triplets × 3 targets × 2 protocols = 1,488 model evaluations.",
        "#EDF3F6","#D0E0E5",10.5)
    return fig

def method_overview():
    fig,ax=setup_diagram("Four modeling routes to the same query",
                          "Examples of the method families used in the release. Fitting or inference context uses the designated training partition.")
    centers=(.70,.545,.390,.235)
    names=("Generative expression models\nSAMS-VAE · CRADLE-VAE · CellCap",
           "Models of target combinations\nLatentAdditive · Set Transformer · Janossy Pooling",
           "Regression and sequence models\nTabR · BITS · Mamba-2",
           "Graph and missing-data models\nPolynormer · ReMasker · TabINR")
    box(ax,.020,.369,.182,.194,"Measured conditions\nwith matched controls","#EFF4F6","#D4E4E9",10.8)
    box(ax,.752,.369,.221,.194,"Query A alone\nScore predicted vs. observed\nsingle-target effects","#FBF0E9","#E9CDBE",10.8)
    for y,label in zip(centers,names):
        box(ax,.297,y-.044,.362,.089,label,"#E7F3F0","#BCDDDA",10)
        arrow(ax,.216,.466,.282,y)
        arrow(ax,.674,y,.737,.466+(y-.466)*.36)
    ax.text(.50,.119,"Validation guides checkpoint selection where applicable. Held-out target cells are reserved for scoring.",
            ha="center",fontsize=10.4,color=MUTED)
    return fig

def comparison():
    fig,axes=plt.subplots(1,2,figsize=(10.5,11.2),sharey=True)
    fig.subplots_adjust(left=.225,right=.975,top=.905,bottom=.135,wspace=.12)
    y=np.arange(len(MODELS))[::-1]
    for dataset,ax in zip(DATASETS,axes):
        ax.set_title(dataset,color=INK,fontsize=14,fontweight="bold",pad=8)
        for i,method in enumerate(MODELS):
            a,b=(float(MACRO[dataset,k,method]["ate_pearson"]) for k in BUDGETS)
            ax.plot((a,b),(y[i]+.11,y[i]-.11),color="#BDCCD2",linewidth=.9,zorder=1)
            if i%2==0:
                ax.axhspan(y[i]-.49,y[i]+.49,color="#F3F7F8",zorder=-2)
            ax.scatter(a,y[i]+.11,color=TEAL,s=33,zorder=3)
            ax.scatter(b,y[i]-.11,color=ORANGE,marker="D",s=27,zorder=3)
        for budget,col,linestyle in (("zero",TEAL,"--"),("full",ORANGE,":")):
            candidates=[float(r["ate_pearson"]) for r in SUMMARY if r["dataset"]==dataset and
                        r["budget"]==budget and r["category"]=="baseline" and r["ate_pearson"]]
            ax.axvline(max(candidates),color=col,linestyle=linestyle,lw=1.1,zorder=0)
        ax.set(xlim=(0,.92),ylim=(-.65,len(MODELS)-.35),xlabel="ATE-Pearson")
        ax.set_yticks(y,[ALIASES.get(m,m) for m in MODELS])
        base_ax(ax)
    fig.suptitle("Single-target recovery across 31 methods",x=.05,y=.97,ha="left",color=INK,fontsize=21,fontweight="bold")
    fig.legend(handles=[
        Line2D([0],[0],color=TEAL,marker="o",linestyle="none",label="Zero"),
        Line2D([0],[0],color=ORANGE,marker="D",linestyle="none",label="Full"),
        Line2D([0],[0],color=TEAL,linestyle="--",label="Best zero baseline"),
        Line2D([0],[0],color=ORANGE,linestyle=":",label="Best full baseline")],
        frameon=False,ncol=4,loc="lower center",bbox_to_anchor=(.60,.043),fontsize=9)
    fig.text(.055,.017,"Each panel: 12 target evaluations per method, aggregated equally within and across four triplets. Test cells differ across protocols.",
             fontsize=8.6,color=MUTED)
    return fig

def prediction_examples(methods, title):
    dataset, panel, target = "GSE211862", "1", "Myod1"
    fold = f"panel{panel}__{dataset}_{target}"
    records = {
        (row["budget"], row["method"]): row
        for row in rows("scores-per-target.csv")
        if (row["dataset"], row["panel"], row["target"]) == (dataset, panel, target)
    }
    bundles = {}
    limit = 0.0
    for budget in BUDGETS:
        with np.load(HOME / "results" / "vectors" / f"{budget}.npz", allow_pickle=False) as vectors:
            observed = vectors[f"{fold}__truth"]
            predictions = {method: vectors[f"{fold}__{method}"] for method in MODELS}
        bundles[budget] = observed, predictions
        limit = max(limit, *(np.abs(arr).max() for arr in (observed, *predictions.values())))
    limit = float(limit) * 1.08

    columns = len(methods)
    fig, axes = plt.subplots(2, columns, figsize=(5.6 if columns == 1 else 15.6, 8.9),
                            sharex=True, sharey=True, squeeze=False)
    left = .25 if columns == 1 else .13
    fig.subplots_adjust(left=left, right=.96, top=.78, bottom=.16, wspace=.12, hspace=.55)
    norm = LogNorm(vmin=1, vmax=2000)
    for i, budget in enumerate(BUDGETS):
        observed, predictions = bundles[budget]
        for j, method in enumerate(methods):
            ax = axes[i, j]
            prediction = predictions[method]
            record = records[budget, method]
            metrics = score(prediction, observed)
            match(metrics, record, (dataset, panel, target, budget, method))
            hexes = ax.hexbin(observed, prediction, gridsize=37, mincnt=1, cmap="viridis",
                              norm=norm, extent=(-limit, limit, -limit, limit), linewidths=0)
            if int(hexes.get_array().sum()) != observed.size:
                raise ValueError(f"{budget}/{method} hexbin did not account for all {observed.size} genes")
            ax.axhline(0, color="#E1E9ED", linewidth=.8, zorder=0)
            ax.axvline(0, color="#E1E9ED", linewidth=.8, zorder=0)
            ax.plot((-limit, limit), (-limit, limit), color=MUTED, linestyle="--", linewidth=1)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            ax.tick_params(labelsize=8.5, colors=INK, labelleft=j == 0, labelbottom=i == 1)
            for spine in ax.spines.values():
                spine.set_color("#91A6AE")
            if i == 0:
                ax.text(.5, 1.23, ALIASES.get(method, method), transform=ax.transAxes,
                        ha="center", fontsize=12, fontweight="bold", color=INK)
            for x, label, value in zip((.08, .36, .64, .92),
                                       ("ATE-P", "ATE-R²", "Top20-P", "Top20-R²"), metrics):
                ax.text(x, 1.13, label, transform=ax.transAxes, ha="center", fontsize=8, color=MUTED)
                ax.text(x, 1.055, "—" if value is None else f"{value:.4f}", transform=ax.transAxes,
                        ha="center", fontsize=9, fontweight="bold", color=INK)
        box = axes[i, 0].get_position()
        fig.text(left - .012, box.y0 + box.height * .64, budget.title(), ha="right", color=TEAL,
                 fontsize=11, fontweight="bold")
        fig.text(left - .012, box.y0 + box.height * .54, f'{record["target_test"]} test cells',
                 ha="right", color=MUTED, fontsize=8)

    fig.suptitle(title, x=.08, y=.963, ha="left", color=INK, fontsize=21, fontweight="bold")
    fig.text(.08, .897, f"{dataset} / Triplet {panel} / {target} / 2,000 scored genes",
             fontsize=10, color=MUTED)
    fig.supxlabel("Observed expression effect", x=(left + .96) / 2, y=.105, fontsize=11, color=INK)
    fig.supylabel("Predicted expression effect", x=.02, y=.49, fontsize=11, color=INK)
    bar = fig.add_axes([.48, .060, .44, .015])
    cbar = fig.colorbar(hexes, cax=bar, orientation="horizontal", ticks=[1, 10, 100, 1000, 2000])
    cbar.set_ticks([1, 10, 100, 1000, 2000], labels=["1", "10", "100", "1,000", "2,000"])
    cbar.set_label("Genes per hexagon (log scale)", fontsize=8, color=INK)
    cbar.ax.tick_params(labelsize=7.5, colors=MUTED)
    return fig




def r2_tradeoffs():
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.115,right=.97,top=.82,bottom=.245,wspace=.17)
    for ds,ax in zip(DATASETS,axes):
        for budget,col,mark in (("zero",TEAL,"o"),("full",ORANGE,"D")):
            obs=[MACRO[ds,budget,m] for m in MODELS]
            ax.scatter([float(x["ate_r2"]) for x in obs],[float(x["top20_r2"]) for x in obs],
                       marker=mark,color=col,s=27,alpha=.66,linewidth=0,label=budget.title())
        ax.axhline(0,linestyle=":",color=MUTED,lw=.9)
        ax.axvline(0,linestyle=":",color=MUTED,lw=.9)
        ax.set_title(ds,color=INK,fontsize=13,fontweight="bold",loc="left",pad=9)
        ax.set_xscale("symlog",linthresh=.2)
        ax.set_yscale("symlog",linthresh=.2)
        ax.set_xlabel("ATE-R²")
        base_ax(ax)
    axes[0].set_ylabel("Top20 R²")
    fig.suptitle("Effect magnitude across all 31 methods",x=.055,y=.962,ha="left",fontsize=21,color=INK,fontweight="bold")
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.56,.089),ncol=2,frameon=False,fontsize=9)
    fig.text(.055,.065,"Symmetric log axes preserve negative scores. The range from −0.2 to 0.2 is linear.",
             fontsize=8.8,color=MUTED)
    fig.text(.055,.025,"Each mark summarizes four triplets. Positive R² indicates lower squared error than the mean of the observed effects.",
             fontsize=8.8,color=MUTED)
    return fig

def dataset_benchmark():
    """Compare the observed leader and baseline inside each dataset and budget."""
    scores = {key: (float(row["ate_pearson"]) if row["ate_pearson"] else None,)
              for key, row in MACRO.items()}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.965, top=.69, bottom=.24, wspace=.20)
    for dataset, ax in zip(DATASETS, axes):
        ax.set_title(dataset, fontsize=13, fontweight="bold", loc="left", color=INK)
        for y, budget in ((1, "zero"), (0, "full")):
            model, baseline = pearson_leaders(scores, dataset, budget)
            high, low = (scores[dataset, budget, m][0] for m in (model, baseline))
            ax.plot((low, high), (y-.14, y+.14), color="#9eafb7", linewidth=1.4)
            ax.scatter(low, y-.14, marker="o", s=52, facecolor="white", edgecolor=ORANGE, linewidth=1.8, zorder=3)
            ax.scatter(high, y+.14, marker="D", s=54, color=TEAL, zorder=3)
            ax.annotate(f"{ALIASES.get(model, model)}  {high:.4f}", (high, y+.14), xytext=(0, 8),
                        textcoords="offset points", ha="center", color=TEAL, fontsize=9, fontweight="bold")
            ax.annotate(f"{low:.4f}", (low, y-.14), xytext=(0, -13),
                        textcoords="offset points", ha="center", color=ORANGE, fontsize=9)
        ax.set(xlim=(.50, .88), ylim=(-.48, 1.58), xticks=(.50,.60,.70,.80,.88), xlabel="ATE-Pearson")
        ax.set_yticks((0,1), ("Full", "Zero"))
        base_ax(ax)
    fig.suptitle("Best model and simple baseline by dataset", x=.105, y=.93, ha="left",
                 fontsize=21, color=INK, fontweight="bold")
    fig.text(.105, .819, "Each comparison uses the same protocol and its held-out test cells.",
             fontsize=10, color=MUTED)
    fig.legend(handles=[
        Line2D([0], [0], marker="D", color=TEAL, linestyle="none", label="Highest-scoring model"),
        Line2D([0], [0], marker="o", color=ORANGE, markerfacecolor="white", linestyle="none", label="Highest-scoring simple baseline"),
    ], loc="lower center", ncol=2, bbox_to_anchor=(.55,.045), frameon=False, fontsize=9)
    return fig


def export(fig,name,pdf=None):
    path=FIGURES/name
    fig.savefig(path.with_suffix(".png"),dpi=150,facecolor=FIGBG)
    svg = path.with_suffix(".svg")
    fig.savefig(svg, facecolor=FIGBG, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
    if pdf is not None:
        pdf.savefig(fig,facecolor=FIGBG)
    plt.close(fig)

def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42,
                         "axes.labelcolor":INK,"text.color":INK})
    assert len(MODELS)==31
    with PdfPages(FIGURES/"five_figures.pdf") as pdf:
        export(protocol(),"01_task",pdf)
        export(method_overview(),"02_method_families",pdf)
        export(comparison(),"03_ate_pearson",pdf)
        export(prediction_examples(("SAMS-VAE", "CRADLE-VAE", "PerturbedVAE", "LatentAdditive"),
                                   "Myod1: observed and predicted expression effects"), "04_myod1", pdf)
        export(r2_tradeoffs(),"05_r2_tradeoffs",pdf)
    export(prediction_examples(("SAMS-VAE",),"Myod1: SAMS-VAE"),"samsvae_myod1")
    export(dataset_benchmark(),"06_dataset_summary")

if __name__=="__main__":
    main()
