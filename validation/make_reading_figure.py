"""Make the larger w07 illustration from a CLI result and public reference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .case_data import SparseLabel
from .make_ink_figure import label_rgb


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("demo",type=Path)
    parser.add_argument("labels",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    meta=json.loads((args.demo/"projection.json").read_bytes())
    x,y,w,h=meta["xywh"]
    main=np.load(args.demo/"ink-score.npy",allow_pickle=False)
    thin=np.load(args.demo/"five-plane-score.npy",allow_pickle=False)
    reference={key:SparseLabel(args.labels/name).crop(y,x,h,w)>0
               for key,name in (("ink","inklabels"),("supervised","supervision"))}
    reference["valid"]=np.isfinite(thin)
    fig,axes=plt.subplots(1,3,figsize=(10.1,6.2),dpi=175,facecolor="white")
    fig.subplots_adjust(left=.042,right=.958,bottom=.105,top=.835,wspace=.115)
    fig.text(.042,.947,"A larger view of Paris 4, segment w07",weight="bold",size=20,color="#182333")
    fig.text(.042,.905,"The projected marks are shown on the same 0–1 score scale.",size=10,color="#4a596c")
    for ax,value,title in zip(axes,(label_rgb(reference),thin,main),
                              ("Published labels","Five-plane max","Adaptive with mesh")):
        ax.imshow(value,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(title,weight="bold",size=11,pad=8,color="#182333")
        ax.set_axis_off()
    start=w*.73
    end=start+500/9.6
    axes[-1].plot([start,end],[h*.95]*2,color="white",linewidth=2,solid_capstyle="butt")
    axes[-1].text((start+end)/2,h*.935,"0.5 mm",ha="center",va="bottom",color="white",size=8,
                  bbox={"facecolor":"#182333","pad":1,"edgecolor":"none"})
    fig.text(.042,.054,
             f"Crop x {x}, y {y} at 9.6 µm/pixel. White in the reference denotes labelled ink; pale gray denotes unscored areas.",
             size=8,color="#4a596c")
    fig.text(.042,.028,"Source: Vesuvius Challenge, 2.4 µm Paris 4 scan and September 2026 ink predictions and labels.",
             size=8,color="#4a596c")
    fig.savefig(args.output)
    plt.close(fig)


if __name__=="__main__":
    main()
