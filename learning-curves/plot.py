"""Recreate any published curve from the bundled aggregate training trace."""
import argparse
from collections import defaultdict
import csv
import gzip
from statistics import median
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = ("method", "dataset", "panel", "target", "budget")
TRAIN = "#11675E"
VALID = "#9A461F"
INK = "#173447"
GRID = "#DCE5E7"

def key(row):
    return tuple(row[k] for k in KEY)

def figure_path(row):
    return Path("plots", row["method"], row["dataset"], "panel"+row["panel"],
                row["target"]+"-"+row["budget"]+".svg")

def line(x1,y1,x2,y2,color=GRID,extra=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" {extra}/>'

def text(x,y,s,size=11,anchor="start",bold=False,color=INK):
    weight=' font-weight="700"' if bold else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{weight}>{escape(s)}</text>'

def render(info, rows):
    series=defaultdict(list)
    for r in rows:
        if r["iteration"]:
            series[r["series"]].append(r)
    xs=[float(r["iteration"]) for rs in series.values() for r in rs]
    lo,hi=min(xs),max(xs)
    def nx(x):
        return 72+578*((x-lo)/(hi-lo) if hi>lo else .5)
    label=f'{info["method"]} / {info["dataset"]} / Triplet {info["panel"]} / {info["target"]} / {info["budget"]}'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="690" height="366" viewBox="0 0 690 366" role="img">',
         f'<title>{escape(label)}</title>', '<rect width="690" height="366" fill="white"/>',
         '<g font-family="Arial, sans-serif">',text(18,24,label,16,bold=True)]
    annotation=info["note"]
    if info["selected"]:
        annotation=f'Checkpoint used for prediction: {info["unit"]} {info["selected"]}.'
    if len(series)>1:
        annotation+=f" {len(series)} separate traces."
    out.append(text(18,44,annotation,10,color="#425966"))
    for k,(field,color) in enumerate([("training_value",TRAIN),("validation_value",VALID)]):
        top=75+134*k
        bottom=top+93
        heading=info["training_field"].replace("_"," ") if k==0 else info["validation_label"]
        pts=[float(r[field]) for rs in series.values() for r in rs if r[field]]
        out.append(text(72,top-10,heading or "Validation not logged during optimization",12,bold=True))
        if not pts:
            out.append(text(72,top+46,"No per-iteration validation measurements.",11,color="#657783"))
            continue
        ymin,ymax=min(pts),max(pts)
        margin=(ymax-ymin)*.04 if ymax>ymin else max(abs(ymin)*.04,1e-5)
        ymin,ymax=ymin-margin,ymax+margin
        def ny(y):
            return bottom-(y-ymin)/(ymax-ymin)*(bottom-top)
        for i in range(3):
            value=ymin+(ymax-ymin)*i/2
            y=ny(value)
            out.extend([line(72,y,650,y),text(67,round(y+4),f"{value:.4g}",10,"end")])
        out.extend([line(72,top,72,bottom,"#A2B3B8"),line(72,bottom,650,bottom,"#A2B3B8")])
        if info["selected"]:
            xx=nx(float(info["selected"]))
            out.append(line(xx,top,xx,bottom,INK,'stroke-dasharray="4 3" opacity=".68"'))
        observed=defaultdict(list)
        dense=len(series)>12
        for rs in series.values():
            measurement=[(float(r["iteration"]),float(r[field])) for r in rs if r[field]]
            for x,y in measurement:
                observed[x].append(y)
            trace=[(nx(x),ny(y)) for x,y in measurement]
            if not trace:
                continue
            if len(trace)==1:
                x,y=trace[0]
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="{color}"/>')
            else:
                coords=" ".join(f"{x:.1f},{y:.1f}" for x,y in trace)
                opacity=.10 if dense else (1 if len(series)==1 else .52)
                dashes='' if k==0 else ' stroke-dasharray="4 2"'
                out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5" opacity="{opacity}"{dashes}/>')
        if dense and len(observed)>1:
            mid=" ".join(f"{nx(x):.1f},{ny(median(ys)):.1f}" for x,ys in sorted(observed.items()))
            out.append(f'<polyline points="{mid}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        for position in sorted({round(lo+(hi-lo)*i/4) for i in range(5)}):
            x=nx(position)
            out.extend([line(x,bottom,x,bottom+3,"#A2B3B8"),text(round(x),bottom+15,str(position),10,"middle")])
    out.append(text(361,341,info["unit"],11,"middle"))
    footer="Axes use individual scales. Numeric values are in history.csv.gz."
    if len(series)>12:
        footer="Thick line: median of observed local fits at each iteration. Individual values are in history.csv.gz."
    out.append(text(18,358,footer,9,color="#425966"))
    return "\n".join(out+["</g>","</svg>",""])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method")
    parser.add_argument("--dataset")
    parser.add_argument("--panel")
    parser.add_argument("--target")
    parser.add_argument("--budget",choices=("zero","full"))
    parser.add_argument("--output",type=Path,default=HERE)
    a=parser.parse_args()
    with (HERE/"runs.csv").open(encoding="utf-8",newline="") as f:
        runs={key(r):r for r in csv.DictReader(f) if
              all(getattr(a,k) is None or r[k]==getattr(a,k) for k in KEY)}
    if not runs:
        raise SystemExit("No matching run. See runs.csv for the available keys.")
    traces=defaultdict(list)
    with gzip.open(HERE/"history.csv.gz","rt",encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if key(row) in runs:
                traces[key(row)].append(row)
    count=0
    for k,r in runs.items():
        if not r["records"]:
            continue
        rows=traces[k]
        if len(rows)!=int(r["records"]):
            raise ValueError(f"Incorrect number of records for {k}")
        path=a.output/figure_path(r)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(render(r,rows),encoding="utf-8")
        count+=1
    print(f"Rendered {count} curves; {len(runs)-count} frozen-inference runs have no optimization trace.")

if __name__=="__main__":
    main()
