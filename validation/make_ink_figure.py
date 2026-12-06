"""Plot the locked Paris 4 assessment and two inspectable examples."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .audit_projection import PROPOSED
from .bench_projection import statistics


COLORS = {"text":"#182333", "muted":"#4a596c", "grid":"#dce4eb",
          "paper":"#ffffff", "teal":"#087f77", "blue":"#36658b", "faint":"#f4f7fa"}
LABELS = {
    "plain_2":"Five-plane max",
    "plain_27":"Wide max",
    "shifted_-3_12":"Tuned fixed band",
    "coherent_plain_24_9":"Adaptive without mesh",
    PROPOSED:"Adaptive with mesh",
}


def examples(cache, report):
    ranked = []
    for name in report["assessment_cases"]:
        folder = cache / f"PHercParis4-{name}"
        for e in json.loads((folder/"selection.json").read_bytes()):
            if e["stratum"] != "overlap":
                continue
            record = folder/f"{e['y']}-{e['x']}.npz"
            with np.load(record, allow_pickle=False) as data:
                mask = data["supervised"] & data["valid"]
                y = data["ink"][mask]
                if mask.mean() < .85 or min(np.sum(y), np.sum(~y)) < 500:
                    continue
                results = {k:statistics(y,data[k][mask])["ap"] for k in LABELS}
                gain = results[PROPOSED]-max(results["plain_2"], results["plain_27"])
                ranked.append((gain,name,e,record,results))
    ranked.sort(key=lambda r:r[0], reverse=True)
    if len(ranked)<2:
        raise ValueError("Need two labelled cases for the comparison figure.")
    first = ranked[0]
    second = next(row for row in ranked[1:] if row[1]!=first[1])
    return [first,second]


def label_rgb(a):
    unknown = matplotlib.colors.to_rgb("#dddfe8")
    background = matplotlib.colors.to_rgb("#182333")
    output = np.tile(unknown, a["ink"].shape+(1,))
    known = a["supervised"] & a["valid"]
    output[known] = background
    output[known & a["ink"]] = 1.
    return output


def make_figure(cache, results, png):
    report=json.loads(results.read_bytes())
    mean=report["by_stratum"]["all"]["means"]
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "text.color":COLORS["text"],
        "axes.labelcolor":COLORS["text"],"xtick.color":COLORS["muted"],
        "ytick.color":COLORS["text"],"figure.facecolor":"white","savefig.facecolor":"white",
    })
    fig=plt.figure(figsize=(12.2,10.8), dpi=170)
    fig.text(.06,.958,"Paris 4  /  virtual unwrapping",size=12,weight="bold",color=COLORS["teal"])
    fig.text(.06,.918,"Recovering ink across changing sheet depth",size=24,weight="bold")
    fig.text(.06,.886,
             f"{report['by_stratum']['all']['tiles']} labelled crops  ·  Six assessment segments  ·  One fixed 3D ink map",
             size=11,color=COLORS["muted"])
    graph=fig.add_axes([.125,.59,.815,.233])
    axes=[.0,.2,.4,.6,.8,1.]
    graph.set_xlim(0,1.0)
    graph.set_xticks(axes,[f"{n:.1f}" for n in axes])
    graph.set_ylim(-.55,5.55)
    graph.set_yticks(range(6),list(reversed(report["assessment_cases"])))
    graph.tick_params(axis="both",length=0,pad=8,labelsize=10)
    graph.grid(axis="x",color=COLORS["grid"])
    graph.set_axisbelow(True)
    for spine in graph.spines.values():
        spine.set_visible(False)
    for row,case in enumerate(reversed(report["assessment_cases"])):
        metrics=report["per_segment"][case]["all"]["metrics"]
        start,end=metrics["plain_2"]["ap"],metrics[PROPOSED]["ap"]
        graph.plot([min(start,end),max(start,end)],[row,row],c=COLORS["grid"],lw=4,zorder=2)
        graph.scatter(start,row,color=COLORS["blue"],s=45,zorder=3)
        graph.scatter(end,row,color=COLORS["teal"],s=64,zorder=4)
        graph.scatter(metrics["shifted_-3_12"]["ap"],row,facecolors="none",edgecolors="#ad663c",
                      marker="D",s=65,zorder=5)
    fig.text(.06,.851,"Average precision on labelled ink",size=13,weight="bold")
    fig.text(.06,.543,f"● Five-plane max  {mean['plain_2']['ap']:.3f}",
             size=10,color=COLORS["blue"],weight="bold")
    fig.text(.367,.543,f"◇ Tuned fixed band  {mean['shifted_-3_12']['ap']:.3f}",size=10,color="#944b26")
    fig.text(.675,.543,f"● Adaptive with mesh  {mean[PROPOSED]['ap']:.3f}",
             size=10,color=COLORS["teal"],weight="bold")
    fig.text(.06,.507,"Two geometrically selected overlap crops",size=13,weight="bold")
    fig.text(.06,.483,
             "Examples from two segments with mostly labelled pixels. The chart above includes all crops.",
             size=9,color=COLORS["muted"])
    selected=examples(cache,report)
    for j,title in enumerate(("Published labels","Five-plane max","Wide max","Adaptive with mesh")):
        fig.text(.12+j*.212,.445,title,size=10,weight="bold")
    for i,(_,case,e,record,metrics) in enumerate(selected):
        y0=.263-i*.163
        fig.text(.06,y0+.116,case,size=10,weight="bold")
        fig.text(.06,y0+.09,f"x {e['x']}\ny {e['y']}",size=8,color=COLORS["muted"],linespacing=1.6)
        with np.load(record,allow_pickle=False) as a:
            for j,key in enumerate((None,"plain_2","plain_27",PROPOSED)):
                cell=fig.add_axes([.105+j*.212,y0,.172,.154])
                cell.set_axis_off()
                if key is None:
                    cell.imshow(label_rgb(a),interpolation="nearest")
                else:
                    arr=a[key] if key==PROPOSED else a[key]/255.
                    cell.imshow(arr,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
                    cell.text(.03,.04,f"AP {metrics[key]:.2f}",transform=cell.transAxes,color="white",size=8,
                              bbox={"fc":"#182333","ec":"none","pad":2})
    fig.text(.06,.053,"Brighter pixels score as ink. In the reference, pale gray indicates unscored pixels.",
             size=9,color=COLORS["muted"])
    fig.text(.06,.032,"Source: Vesuvius Challenge, PHerc. Paris 4 · 20260411134726 · September 2026 predictions and labels.",
             size=8,color=COLORS["muted"])
    fig.savefig(png)
    plt.close(fig)
    return [{"segment":case,"x":e["x"],"y":e["y"],"ap":metrics} for _,case,e,_,metrics in selected]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    print(json.dumps(make_figure(args.cache,args.results,args.output),indent=2))


if __name__=="__main__":
    main()
