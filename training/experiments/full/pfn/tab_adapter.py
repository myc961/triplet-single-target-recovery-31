"""TabPFNv2 in-context regression on train-only pseudo-queries for visible singletons."""
import os
import sys
from pathlib import Path
P = Path(__file__).resolve().parent
ROOT = P.parent
UPSTREAM = ROOT.parent / "zero_round_1/pfn"
for env, val in {"HF_HOME":str(P/"hf"),"TORCH_HOME":str(P/"torch"),"TABPFN_DISABLE_TELEMETRY":"1","DO_NOT_TRACK":"1","PYTHONDONTWRITEBYTECODE":"1","JOBLIB_TEMP_FOLDER":str(P/"tmp"),"TMP":str(P/"tmp"),"TEMP":str(P/"tmp")}.items():
    os.environ[env] = val

import numpy as np
import torch
from tabpfn import TabPFNRegressor

def feature(mu,n,var,t):
    # A singleton is omitted from its own pseudo-query feature calculation.
    pair = [mu[t|u]-mu[u] for u in (1,2,4) if u!=t and n[u] and n[t|u]]
    trip = mu[7]-mu[7^t] if n[7] and n[7^t] else np.full(mu.shape[-1],np.nan)
    direct = np.mean(pair,axis=0) if pair else np.full(mu.shape[-1],np.nan)
    return np.column_stack([direct,trip,mu[0],np.sqrt(np.maximum(0,var[0]))]).astype(np.float32)

def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(483017)
    out=ROOT/"predictions"/"TabPFNv2";out.mkdir(parents=True,exist_ok=True)
    for f in sorted((ROOT/"data").glob("*/train.npz")):
        dest=out/(f.parent.name+".npz")

        d=np.load(f)
        n=d["n_train"];mu=d["mu_train"];var=d["var_train"]; bs=d["batches"]
        t=1<<list(d["atoms"]).index(str(d["target"]))
        if not n[:,t].any():
            raise ValueError("The scored target has no training data")
        xs=[];ys=[]; queries=[]
        for b in range(len(bs)):
            for u in (1,2,4):
                if not n[b,u]:continue
                z=feature(mu[b],n[b],var[b],u)
                y=mu[b,u]-mu[b,0]
                valid=np.flatnonzero(np.isfinite(y)&np.isfinite(z[:,:2]).any(axis=1))
                if len(valid)==0: continue
                # Each batch and each visible target contributes uniformly to the context.
                take=rng.choice(valid,min(len(valid),max(32,256//len(bs))),replace=False)
                xs.append(z[take]);ys.append(y[take])
            queries.append(feature(mu[b],n[b],var[b],t))
        if dest.exists(): continue
        x=np.concatenate(xs); y=np.concatenate(ys)
        reg=TabPFNRegressor(model_path=UPSTREAM/"tabpfn-v2-regressor.ckpt", n_estimators=1,device="cuda" if torch.cuda.is_available() else "cpu",random_state=7163,fit_mode="fit_preprocessors",n_jobs=1)
        reg.fit(x,y)
        preds=[]
        for q in queries:
            pred=np.concatenate([reg.predict(z) for z in np.array_split(q,4)])
            preds.append(pred)
        preds=np.asarray(preds,dtype=np.float32)
        assert np.isfinite(preds).all()
        np.savez_compressed(dest,pred=preds,batches=bs)
        print(f.parent.name,len(x),preds.shape,flush=True)

if __name__=="__main__":
    main()
