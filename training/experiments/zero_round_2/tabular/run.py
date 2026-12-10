"""Fold-isolated tabular response estimation from matched perturbation contrasts."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for k in ("TEMP","TMP","TORCH_HOME","XDG_CACHE_HOME","MPLCONFIGDIR","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR"):
    d=HERE/"cache"/k
    d.mkdir(exist_ok=True,parents=True)
    os.environ[k]=str(d)
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def compile_original(file, replace):
    src = (HERE/file).read_text(encoding="utf-8")
    for old,new in replace:
        assert old in src, old
        src=src.replace(old,new)
    mod=types.ModuleType(file.split(".")[0])
    exec(compile(src,str(HERE/file),"exec"),mod.__dict__)
    return mod

g_orig=compile_original("grande_original.py",[("from ._utils import set_seed, vprint","def set_seed(seed):\n    torch.manual_seed(seed)\n    np.random.seed(seed)\ndef vprint(*args):\n    pass")])
r_orig=compile_original("realmlp_original.py",[("from preprocessing import get_realmlp_td_s_pipeline","")])

class RetrievalNet(nn.Module):
    """Numeric TabR with E, R and P blocks, exact dot-product L2 kNN."""
    def __init__(self,d):
        super().__init__()
        h=24
        self.E=nn.Linear(d,h)
        self.K=nn.Linear(h,h)
        self.T=nn.Sequential(nn.Linear(h,h*2),nn.ReLU(),nn.Linear(h*2,h,bias=False))
        self.label=nn.Linear(1,h)
        nn.init.uniform_(self.label.weight,-2**-.5,2**-.5)
        nn.init.uniform_(self.label.bias,-2**-.5,2**-.5)
        self.P=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.ReLU(),nn.Dropout(.05),nn.Linear(h*2,h))
        self.head=nn.Sequential(nn.LayerNorm(h),nn.ReLU(),nn.Linear(h,1))

    def forward(self,x,context,values):
        h=self.E(x); k=self.K(h); c=self.K(self.E(context))
        with torch.no_grad():
            score=2*k@c.T-c.square().sum(-1)
            idx=score.topk(min(c.shape[0],8),dim=-1).indices
        delta=k[:,None]-c[idx]
        weights=F.softmax(-delta.square().sum(-1),dim=-1)
        z=h+(weights[:,:,None]*(self.label(values[idx,None])+self.T(delta))).sum(1)
        return self.head(z+self.P(z)).squeeze(-1)

def input_rows(f):
    n=f["n_train"]; valn=f["n_val"]; mu=f["mu_train"]; vari=f["var_train"]
    vm=f["mu_val"]
    hid=1<<list(f["atoms"]).index(str(f["target"]))
    assert np.all(n[:,hid]==0) and np.all(valn[:,hid]==0) and np.all(n[:,0]>0)
    nb,_,ng=mu.shape
    assert ng==2000
    # Center each expression profile using a control from the identical batch.
    e=mu-mu[:,0:1]
    # Fold-wide reference calculated independently for each condition and gene.
    count=np.minimum(n,n[:,0,None])
    pooled=(np.nan_to_num(e)*count[...,None]).sum(0)/np.maximum(count.sum(0)[:,None],1)
    rel=count/(count+24.)
    est=rel[...,None]*np.nan_to_num(e)+(1-rel[...,None])*pooled
    ntotal=count.sum(0)
    ctrl=mu[:,0]
    sd=np.sqrt(vari[:,0].clip(min=0))
    A,B,C=1,2,4
    train=[]; query=[]
    for t in (A,B,C):
        for p in (A,B,C):
            if p==t or ntotal[p]==0: continue
            other=7^t^p
            assert other in (1,2,4)
            # Visible single p is the only singleton used amongst the features.
            condition_codes=[p,t|p,t|other,p|other,7]
            assert hid not in condition_codes and t not in condition_codes
            enc=[est[:,m] for m in condition_codes]
            # Signed contrasts + individual effects and reliability of each component.
            feats=[enc[1]-enc[0],enc[4]-enc[3],sum(enc[1:])/4,*enc,
                   ctrl,sd,*[np.broadcast_to(rel[:,m,None],(nb,ng)) for m in condition_codes]]
            xx=np.stack(feats,axis=-1).astype("float32")
            assert np.isfinite(xx).all()
            if t==hid:
                query.append(xx)
            else:
                assert (n[:,t]>0).all() and (valn[:,t]>0).all()
                yy=e[:,t].astype("float32")
                vv=(vm[:,t]-ctrl).astype("float32")
                train.append((t,xx,yy,vv))
    assert len(train)==2 and len(query)==2 and set(x[0] for x in train)=={1,2,4}-{hid}
    return train,np.stack(query),hid

def fit(method,fold,device,extend=False):
    seed=88621;torch.manual_seed(seed); rng=np.random.default_rng(seed)
    with np.load(fold/"train.npz") as f:
        train,q,hid=input_rows(f);batches=f["batches"].astype(str)
    xx=np.stack([a[1] for a in train]); yy=np.stack([a[2] for a in train]); vy=np.stack([a[3] for a in train])
    nrole,nb,ng,d=xx.shape
    train_only=xx.reshape(-1,d)
    med=np.median(train_only,axis=0)
    q25,q75=np.quantile(train_only,[.25,.75],axis=0)
    scale=np.maximum(np.where(q75-q25>1e-7,(q75-q25)/1.349,train_only.std(0)),.001)
    def transform(x):
        z=(x-med)/scale
        return torch.tensor(z/np.sqrt(1+(z/4)**2),device=device,dtype=torch.float32)
    ymean=float(yy.mean()); yscale=float(yy.std())+1e-7
    xt=transform(xx); xq=transform(q)
    y=torch.as_tensor((yy-ymean)/yscale,device=device);v=torch.as_tensor((vy-ymean)/yscale,device=device)
    if method=="TabR":
        net=RetrievalNet(d)
    elif method=="GRANDE":
        net=g_orig.GRANDE_Module(number_of_variables=d,number_of_classes=1,objective="regression",device=device,
                depth=3,n_estimators=16,dropout=.05,selected_variables=.8,batch_size=512,random_seed=seed)
    else:
        h=48
        net=nn.Sequential(r_orig.ScalingLayer(d),r_orig.NTPLinear(d,h),r_orig.Mish(),
                          r_orig.NTPLinear(h,h),r_orig.Mish(),r_orig.NTPLinear(h,h),r_orig.Mish(),
                          r_orig.NTPLinear(h,1,zero_init=True))
    net=net.to(device)
    nepoch=128
    if method=="RealMLP":
        weights=list(net.parameters())
        opt=torch.optim.Adam([{"params":weights[:1]},{"params":weights[1::2]},{"params":weights[2::2]}],betas=(.9,.95))
    elif method=="GRANDE":
        opt=torch.optim.Adam([{"params":[net.estimator_weights],"lr":.005},{"params":[net.split_index_array],"lr":.02},
                              {"params":[net.split_values],"lr":.02},{"params":[net.leaf_classes_array],"lr":.01}])
    else:
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    # Fixed independent of y. The candidate's raw single-target label is only on the support side.
    spx=[];spy=[]
    for r in range(2):
        gene=rng.choice(ng,512,replace=False); b=rng.integers(nb,size=512)
        spx.append(xt[r,b,gene]);spy.append(y[r,b,gene])
    # one balanced pass includes both partners and every gene; capture batch rotates (all in nb epochs)
    starts=rng.integers(nb,size=(2,ng))
    dev=HERE/"fits"/method/fold.name;dev.mkdir(exist_ok=True,parents=True)
    cv=dev/"history.csv"; best=np.inf; best_state=None; best_ep=0; meaningful=np.inf;last=0
    start_epoch=1
    patience=16
    if extend:
        receipt_path=dev/"receipt.json"
        if not receipt_path.exists(): raise ValueError("Missing first stage")
        prior=json.loads(receipt_path.read_text(encoding="utf8"))
        if prior["stop_reason"]!="maximum_epochs" or prior.get("extended",False): return
        checkpoint=torch.load(dev/"best.pt",map_location=device,weights_only=False)
        net.load_state_dict(checkpoint["weights"])
        best=prior["best_val_mse"];best_ep=prior["best_epoch"]
        best_state=copy.deepcopy(net.state_dict())
        start_epoch=prior["epochs"]+1
        last=start_epoch-1;meaningful=best;nepoch=256 if method=='RealMLP' else 320;patience=24
        for gp in opt.param_groups: gp["lr"]*=.5
    elapsed=time.monotonic()
    def pred(x,role):
        if method!="TabR": return net(x).reshape(-1)
        if role==2: return net(x,torch.cat(spx),torch.cat(spy))
        return net(x,spx[1-role],spy[1-role])
    def averaged_validation():
        preds=[]
        for r in range(2):
            chunks=[pred(z,r) for z in xt[r].reshape(-1,d).split(1024)]
            preds.append(torch.cat(chunks).reshape(nb,ng))
        return ((torch.stack(preds)-v)**2).mean().item()*yscale**2
    with cv.open("a" if extend else "w",encoding="utf8",newline="") as handle:
        writer=csv.writer(handle)
        if not extend: writer.writerow(["epoch","train_mse","validation_mse"])
        for ep in range(start_epoch,nepoch+1):
            net.train();tot=0;seen=0
            perm=rng.permutation(2*ng)
            for step,ix in enumerate(np.array_split(perm,8)):
                role=ix//ng;gene=ix%ng
                bb=(starts[role,gene]+ep-1)%nb
                if method=="RealMLP":
                    t=((ep-start_epoch)+step/8)/(nepoch-start_epoch+1)
                    learning=(.02 if extend else .04)*(.5-.5*math.cos(2*math.pi*math.log2(1+15*t)))
                    for gp,mult in zip(opt.param_groups,(6,1,.1)): gp["lr"]=learning*mult
                opt.zero_grad(set_to_none=True)
                if method=="TabR":
                    loss=0
                    for r in (0,1):
                        ok=role==r
                        a=xt[r,bb[ok],gene[ok]]
                        estimate=pred(a,r)
                        loss=loss+((estimate-y[r,bb[ok],gene[ok]])**2).sum()/len(ix)
                else:
                    a=xt[role,bb,gene]
                    loss=F.mse_loss(pred(a,2),y[role,bb,gene])
                loss.backward()
                opt.step()
                tot+=float(loss.detach())*len(ix);seen+=len(ix)
            net.eval()
            with torch.inference_mode(): val=averaged_validation()
            writer.writerow([ep,tot/seen*yscale**2,val]);handle.flush()
            if not math.isfinite(val): raise ValueError("Nonfinite validation MSE")
            if val<best:
                best=val;best_ep=ep; best_state=copy.deepcopy(net.state_dict())
            if val<meaningful*(1-.002):
                meaningful=val; last=ep
            if ep>=24 and ep-last>=patience: break
    net.load_state_dict(best_state);net.eval()
    with torch.inference_mode():
        p=torch.cat([pred(a,2) for a in xq.reshape(-1,d).split(1024)])
        effect=(p.reshape(2,nb,ng).mean(0)*yscale+ymean).cpu().numpy()
    assert effect.shape==(len(batches),2000) and np.isfinite(effect).all()
    path=ROOT/"predictions"/method/(fold.name+".npz");path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp"); 
    with temp.open("wb") as fp: np.savez_compressed(fp,pred=effect,batches=batches)
    os.replace(temp,path)
    torch.save({"weights":best_state,"feat_median":med.tolist(),"feat_scale":scale.tolist(),
                "ymean":ymean,"yscale":yscale,"retrieval_features":[v.cpu() for v in spx] if method=="TabR" else [],
                "retrieval_labels":[v.cpu() for v in spy] if method=="TabR" else []},dev/"best.pt")
    out=dict(method=method,fold=fold.name,seed=seed,device=device,train_singleton_target=0,val_singleton_target=0,
             best_epoch=best_ep,epochs=ep,best_val_mse=best,early_stopping_patience=patience,extended=extend,
             stop_reason="validation_plateau" if ep-last>=patience else "maximum_epochs",learning_rate_schedule=method=="RealMLP",
             train_features=d,batches=list(batches),gene_count=ng,train_partner_roles=[a[0] for a in train],
             elapsed_seconds=time.monotonic()-elapsed+(prior["elapsed_seconds"] if extend else 0),pred_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             train_input_sha256=hashlib.sha256((fold/"train.npz").read_bytes()).hexdigest())
    (dev/"receipt.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(method,fold.name,ep,best_ep,best,out["elapsed_seconds"],flush=True)

if __name__=="__main__":
    pa=argparse.ArgumentParser();pa.add_argument("method",choices=["TabR","RealMLP","GRANDE"]);pa.add_argument("--device",default="cpu");pa.add_argument("--fold");pa.add_argument("--extend",action="store_true");a=pa.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    data=ROOT.parent/"zero_round_1"/"data"
    for inp in sorted(data.glob("*/train.npz")):
        f=inp.parent
        if a.fold and a.fold!=f.name: continue
        receipt=HERE/"fits"/a.method/f.name/"receipt.json"
        if a.extend:
            for attempt in range(120):
                if receipt.exists(): break
                time.sleep(2)
        elif receipt.exists(): continue
        fit(a.method,f,a.device,a.extend)

