"""Fit the mLSTM readout for each fully measured target rotation."""
from pathlib import Path
import csv
import json
import copy
import random
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from author_backends import parallel_stabilized_simple
from hashlib import sha256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/"data"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
SEED=1907

def query_example(inp,batch,query,partner,missing):
    # The query singleton and the second partner singleton are absent from the context.
    # Repeat with the two partners swapped at inference, to remove partner-order dependence.
    codes=[0,partner,query|partner,query|missing,partner|missing,7]
    counts=inp["n_train"][batch,codes].astype(float)
    means=inp["mu_train"][batch,codes]
    ctrl=means[0]
    assert counts[0]>0 and query not in codes and missing not in codes
    observed=counts[1:]>0
    if not observed.any():
        raise ValueError("no usable treatment in batch")
    effects=np.nan_to_num(means-ctrl, nan=0.)
    # Empirical size weighting reduces the influence of exceptionally small conditions.
    weights=np.sqrt(counts[1:])*observed
    anchor=np.average(effects[1:],axis=0,weights=weights)
    n_genes=len(ctrl)
    x=np.zeros((n_genes,7,7),np.float32)
    for j,c in enumerate(codes):
        x[:,j,0]=effects[j]*(counts[j]/(counts[j]+16))
        x[:,j,1]=np.log1p(counts[j])/6
        x[:,j,2]=counts[j]>0
        x[:,j,3:6]=[bool(c&bit) for bit in (query,partner,missing)]
        x[:,j,6]=ctrl
    x[:,-1,0]=anchor
    x[:,-1,3]=1.
    x[:,-1,6]=ctrl
    return x,anchor.astype("float32")

class MatrixMemory(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.input=nn.Linear(7,width)
        self.norm=nn.LayerNorm(width)
        self.causal=nn.Conv1d(width,width,3,groups=width)
        self.qkv=nn.Linear(width,3*width)
        self.gates=nn.Linear(width*3,4)
        self.output_gate=nn.Linear(width,width)
        self.memory_norm=nn.GroupNorm(2,width)
        self.out=nn.Linear(width,width)
        self.readout=nn.Linear(width,1)
        with torch.no_grad():
            self.gates.bias[:2].zero_()
            self.gates.bias[2:].fill_(2.)
            self.readout.weight.zero_()
            self.readout.bias.zero_()
    def forward(self,arr):
        h=self.input(arr)
        z=self.norm(h)
        conv=F.silu(self.causal(F.pad(z.transpose(1,2),(2,0))).transpose(1,2))
        q,k,_=self.qkv(conv).chunk(3,dim=-1)
        v=self.qkv(z).chunk(3,dim=-1)[2]
        gates=self.gates(torch.cat([q,k,v],dim=-1))
        def as_heads(a):
            return a.reshape(a.shape[0],a.shape[1],2,-1).transpose(1,2)
        i,f=gates.chunk(2,dim=-1)
        y=parallel_stabilized_simple(as_heads(q),as_heads(k),as_heads(v),as_heads(i),as_heads(f))
        y=y.transpose(1,2).reshape_as(h)
        y=self.memory_norm(y.reshape(-1,h.shape[-1],1)).reshape_as(h)
        output=h+self.out((y+conv)*F.silu(self.output_gate(z)))
        return self.readout(output[:,-1]).flatten()

def train_one(folder):
    method="xLSTM-mLSTM"
    path=ROOT/"predictions"/method/(folder.name+".npz")
    logs=HERE/"runs"/folder.name
    if path.exists() and (logs/"receipt.json").exists():
        previous=json.loads((logs/"receipt.json").read_text())
        if previous["stop_reason"]!="step_limit" or previous["stop_step"]>=1800:
            return
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    d=np.load(folder/"train.npz",allow_pickle=False)
    hidden=1<<list(d["atoms"]).index(str(d["target"]))
    assert d["n_train"][:,hidden].sum() > 0 and d["n_val"][:,hidden].sum() > 0
    x=[]; y=[]; v=[]; test_x=[]; test_anchor=[]
    for b in range(len(d["batches"])):
        for q in (1,2,4):
            others=[i for i in (1,2,4) if i!=q]
            for p in others:
                other=next(i for i in others if i!=p)
                if q != hidden and not d["n_train"][b,q]:
                    continue
                feat,anchor=query_example(d,b,q,p,other)
                if d["n_train"][b,q]:
                    x.append(feat)
                    y.append((d["mu_train"][b,q]-d["mu_train"][b,0])-anchor)
                    v.append((d["mu_val"][b,q]-d["mu_train"][b,0])-anchor
                             if q==hidden else np.full_like(anchor,np.nan))
                if q==hidden:
                    test_x.append(feat)
                    test_anchor.append(anchor)
    def as_tensor(arr):return torch.tensor(np.asarray(arr),device=DEVICE,dtype=torch.float32)
    scale=max(.02,float(np.std(np.concatenate(y))))
    x=as_tensor(np.concatenate(x)); y=as_tensor(np.concatenate(y)/scale); v=as_tensor(np.concatenate(v)/scale)
    tx=as_tensor(np.concatenate(test_x))
    # Only train features define scaling. Leave binary label and missingness features unchanged.
    center=x[:,:,0].mean(); spread=x[:,:,0].std().clamp(min=.02)
    c0=x[:,:,6].mean();s0=x[:,:,6].std().clamp(min=.02)
    for items in (x,tx):
        items[:,:,0]=torch.clamp((items[:,:,0]-center)/spread,-12,12)
        items[:,:,6]=torch.clamp((items[:,:,6]-c0)/s0,-12,12)
    val_ok=torch.isfinite(v)
    rng=torch.Generator(device=DEVICE).manual_seed(SEED)
    valid_x=x[val_ok];valid_y=v[val_ok]
    assert len(valid_y)>0
    model=MatrixMemory().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
    best=float("inf");best_step=0;last=0;material=float("inf");saved=None;rows=[]
    max_steps=1800; interval=12; patience=120
    for step in range(max_steps+1):
        if step:
            ids=torch.randint(len(x),(384,),generator=rng,device=DEVICE)
            model.train();opt.zero_grad(set_to_none=True)
            loss=(model(x[ids])-y[ids]).square().mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if step%interval==0:
            model.eval()
            with torch.no_grad():
                pred=torch.cat([model(t) for t in x.split(1536)])
                tr=float((pred-y).square().mean())*scale**2
                va=float((pred[val_ok]-valid_y).square().mean())*scale**2
            assert np.isfinite([tr,va]).all()
            rows.append([step,tr,va])
            if va<best:
                best=va;best_step=step;saved=copy.deepcopy(model.state_dict())
            if va<material*(1.-.002):
                material=va;last=step
            if step-last>=patience:break
    model.load_state_dict(saved); model.eval()
    with torch.no_grad():
        raw=torch.cat([model(t) for t in tx.split(1536)]).cpu().numpy()
    anchor=np.asarray(test_anchor).reshape(-1,2,2000)
    pred=(anchor+raw.reshape(anchor.shape)*scale).mean(axis=1)
    assert np.isfinite(pred).all()
    logs.mkdir(parents=True,exist_ok=True); path.parent.mkdir(parents=True,exist_ok=True)
    with (logs/"history.csv").open("w",newline="") as file:
        cw=csv.writer(file);cw.writerow(["step","train_loss","val_loss"]);cw.writerows(rows)
    torch.save({"state_dict":saved,"centers_scales":[center.item(),spread.item(),c0.item(),s0.item(),scale]},logs/"best.pt")
    np.savez_compressed(path,pred=pred,batches=d["batches"])
    np.savez_compressed(logs/"untrained_anchor.npz",pred=anchor.mean(1),batches=d["batches"])
    receipt=dict(method=method,fold=folder.name,step_unit="optimizer step",best_step=best_step,stop_step=step,stop_reason="validation_plateau" if step-last>=patience else "step_limit",seed=SEED,target_train=int(d["n_train"][:,hidden].sum()),target_val=int(d["n_val"][:,hidden].sum()),runtime_device=DEVICE,best_validation_mse=best,train_gene_rows=len(x),validation_gene_rows=len(valid_y),input_sha256=sha256((folder/"train.npz").read_bytes()).hexdigest())
    (logs/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(folder.name,best_step,step,receipt["stop_reason"],flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    for file in sorted(DATA.glob("*/train.npz")):
        train_one(file.parent)

