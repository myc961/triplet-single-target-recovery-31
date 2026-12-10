"""Recalculate released scores from the paired 2,000-gene effect vectors.

Run from the repository root with Python 3.9+ and NumPy.
"""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
METRICS=("ate_pearson","ate_r2","top20_pearson","top20_r2")
DATASETS=("GSE90063","GSE211862")
BUDGETS=("zero","full")

def rows(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def score(prediction, truth):
    """Top20 ties follow the stable sort used to produce the published benchmark."""
    x,y=np.asarray(prediction),np.asarray(truth)
    if x.shape!=(2000,) or y.shape!=x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected paired finite vectors with 2,000 genes")
    def pair(p,t):
        var=((t-t.mean())**2).sum()
        pvar=((p-p.mean())**2).sum()
        r=float(np.corrcoef(p,t)[0,1]) if min(var,pvar)>1e-20 else None
        r2=float(1-((p-t)**2).sum()/var) if var>1e-20 else None
        return r,r2
    top=np.argsort(np.abs(y),kind="stable")[-20:]
    return pair(x,y)+pair(x[top],y[top])

def match(actual,row,label):
    for col,value in zip(METRICS,actual):
        expected=row[col]
        if value is None and expected.strip()=="":
            continue
        if value is None or not expected or not np.isclose(value,float(expected),rtol=1e-9,atol=1e-9):
            raise ValueError(f"{label} {col}: {value!r} differs from {expected!r}")

def average(values):
    return tuple(fmean(col) if all(v is not None for v in col) else None for col in zip(*values))

def main():
    target_rows=rows("scores-per-target.csv")
    summary_rows=rows("scores-summary.csv")
    groups=defaultdict(lambda: defaultdict(list))
    seen=set()
    for budget,count in zip(BUDGETS,(864,888)):
        selected=[r for r in target_rows if r["budget"]==budget]
        if len(selected)!=count:
            raise ValueError(f"{budget}: expected {count} rows; got {len(selected)}")
        with np.load(ROOT/"vectors"/f"{budget}.npz",allow_pickle=False) as v:
            used=set()
            if len(v.files)!=count+24:
                raise ValueError(f"{budget}: expected {count+24} effect arrays")
            for row in selected:
                dataset,method,target,panel=[row[k] for k in ("dataset","method","target","panel")]
                if dataset not in DATASETS or panel not in ("1","2","3","4"):
                    raise ValueError(f"Unknown dataset or panel: {row}")
                fold=f"panel{panel}__{dataset}_{target}"
                pred,truth=fold+"__"+method,fold+"__truth"
                ident=(budget,pred)
                if ident in seen:
                    raise ValueError(f"Duplicate prediction: {ident}")
                seen.add(ident)
                used.update((pred,truth))
                scores=score(v[pred],v[truth])
                match(scores,row,ident)
                groups[(budget,dataset,method)][panel].append(scores)
            if used!=set(v.files):
                raise ValueError(f"Unmatched effect arrays for {budget}")
    for row in summary_rows:
        group=tuple(row[k] for k in ("budget","dataset","method"))
        panels=groups.pop(group)
        if set(panels)!={"1","2","3","4"} or any(len(a)!=3 for a in panels.values()):
            raise ValueError(f"Unexpected group membership: {group}")
        match(average([average(a) for a in panels.values()]),row,group)
    if groups or len(summary_rows)!=146 or len(seen)!=1752:
        raise ValueError("Expected 31 models per protocol and 11 protocol-matched baseline rows per dataset")
    print("Verified 1,752 target-level rows and 146 aggregate rows from 48 observed profiles.")

if __name__=="__main__":
    main()
