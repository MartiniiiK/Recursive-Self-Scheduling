"""Extract every formal proposal and its logged context, then render Figure 1."""
import argparse
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cell import PHASES

def render(data,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    rows=data["rows"]; total=data["protocol"]["rounds"]; half=total//2
    slots=data["protocol"]["slots"]
    fig,ax=plt.subplots(figsize=(9.4,4.95))
    fig.subplots_adjust(left=.085,bottom=.17,right=.96,top=.74)
    xevent=half+.5
    colors=["#286891","#A04D32"]
    for i,phase in enumerate(PHASES):
        rr=range(i*half+1,(i+1)*half+1)
        sub=[d for d in rows if d["phase"]==phase]
        best=[]
        for r in rr:
            column=[p for p in sub if p["r"]==r]
            valid=[p for p in column if p["J"] is not None]
            best.append(min((p["J"] for p in valid),default=np.nan))
            for p in column:
                x=r+.64*((p["slot"]+.5)/slots-.5)
                if p["J"] is None:
                    ax.plot(x,-.06,"x",transform=ax.get_xaxis_transform(),clip_on=False,color=colors[i],ms=3)
                else:
                    ax.scatter(x,p["J"],s=8,color=colors[i],alpha=.44,lw=0)
        ax.plot(list(rr),best,"o-",ms=2.6,lw=1.65,color=colors[i])
        ax.hlines(data["opt"][i],rr.start-.45,rr.stop-1+.45,color=colors[i],linestyles=(0,(5,3)))
        ax.annotate("OPT "+str(data["opt"][i]),(rr.start+.2,data["opt"][i]),xytext=(0,-10),
                    textcoords="offset points",color=colors[i],fontsize=8,weight="bold")
    ax.axvline(xevent,color="#555F63",ls=(0,(3,3)),lw=1)
    ax.annotate("",xy=(xevent,1),xycoords=("data","axes fraction"),xytext=(.55,1.085),
                textcoords="axes fraction",arrowprops=dict(arrowstyle="->",color="#616B6E"))
    ax.text(.51,1.10,f"Round {half+1}  ·  logged proposal prompt\n"+
            textwrap.fill(data["event"]["excerpt"],48)+"\nSelected intention: "+
            textwrap.shorten(data["event"]["claim"],width=56,placeholder=" …"),
            transform=ax.transAxes,fontsize=8,
            va="bottom",bbox=dict(boxstyle="round,pad=0.5",fc="#FFF6DD",ec="#BFA66C",lw=.8))
    ax.set(xlabel="RSS optimization round",ylabel="Makespan (time units)",xlim=(.4,total+.6))
    ax.set_xticks(sorted(set([1,half,half+1,total]+list(range(4,total,4)))-({half+1} if total>20 else set())))
    ax.margins(y=.09)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#E2E6E6",lw=.65);ax.set_axisbelow(True)
    fig.text(.085,.94,"Proposal makespans across an order and routing change",fontsize=14,weight="bold")
    fig.text(.085,.875,"Nominal order book",color=colors[0],weight="bold")
    fig.text(.085,.827,"After update: +2 valves, fine boring rerouted",color=colors[1],weight="bold")
    failed=sum(p["J"] is None for p in rows)
    model="Scripted-policy pilot" if data["protocol"]["no_model"] else "RSS model run"
    fig.text(.085,.035,f"{model}   ·   Seed {data['protocol']['seed']}   ·   Dot: proposal   ·   Line: minimum within round   ·   Failed: {failed}/{len(rows)}"+(" (× below axis)" if failed else ""),fontsize=8)
    for ext in ["png","pdf"]:
        fig.savefig(out/("figure1."+ext),dpi=240)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Render the Figure 1 JSON exported by run_shift.py.")
    p.add_argument("results",type=Path,help="Downloaded figure1_data.json (or its run directory)")
    p.add_argument("--out",type=Path,default=Path("figure1"))
    p.add_argument("--pptx",action="store_true",help="Also export an editable PowerPoint XY chart (requires python-pptx)")
    args=p.parse_args()
    source=args.results/"figure1_data.json" if args.results.is_dir() else args.results
    data=json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema_version",1)!=1:
        p.error("Unsupported Figure 1 data format")
    args.out.mkdir(exist_ok=True,parents=True)
    render(data,args.out)
    if args.pptx:
        from pptx_export import export_pptx
        export_pptx(data,args.out)
