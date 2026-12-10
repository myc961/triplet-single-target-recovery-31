"""Graph completion with fully measured conditions and independent held-out cells."""
from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
DATA = RUN / "data"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
for key in ["TORCH_HOME","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","TMP","TEMP"]:
    dst=HERE/"cache"/key
    dst.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(dst)
import argparse
import csv
import hashlib
import json
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
ADJ=np.array([[int(bin(i^j).count("1")==1) for j in range(8)] for i in range(8)],np.float32)
NEIGHBORS=torch.from_numpy(np.array([np.where(row)[0] for row in ADJ]))
POWER=np.array([bin(i).count("1") for i in range(8)])
SCALE=.25
NF=9
W=12
SEED=6408
MAX_EPOCH=520
MIN_EPOCH=18
PATIENCE=16

class TaylorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(NF,W),nn.ReLU(),nn.Linear(W,1))
        self.derivative=nn.Parameter(torch.ones(4))
        L=torch.eye(8)-torch.from_numpy(ADJ)/3
        self.register_buffer("basis",torch.stack([torch.linalg.matrix_power(L,k)/math.factorial(k) for k in range(4)]))
    def forward(self,x):
        spectral=(self.derivative[:,None,None]*self.basis).sum(0)
        return (spectral@self.encoder(x)).squeeze(-1)

class ChatLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.aj=nn.Linear(W,W,bias=False)
        self.ai=nn.Linear(W,W,bias=False)
        self.fuse_i=nn.Linear(W,W,bias=False)
        self.fuse_j=nn.Linear(W,W,bias=False)
        self.register_buffer("neighbors",NEIGHBORS)
    def forward(self,x):
        neighbor=x[:,self.neighbors]
        weight=torch.tanh(self.aj(x)[:,self.neighbors]+self.ai(x).unsqueeze(2))
        return self.fuse_i(x)+self.fuse_j((weight*neighbor).mean(2))
class Chat(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(NF,W)
        self.layers=nn.ModuleList([ChatLayer(),ChatLayer()])
        self.norms=nn.ModuleList([nn.LayerNorm(W),nn.LayerNorm(W)])
        self.head=nn.Linear(W,1)
    def forward(self,x):
        x0=x=F.relu(self.input(x))
        for layer,norm in zip(self.layers,self.norms): x=norm(layer(x)+x0)
        return self.head(x).squeeze(-1)

class PolyLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Linear(W,W)
        self.gat=nn.Linear(W,W,bias=False)
        self.left=nn.Linear(W,1,bias=False)
        self.right=nn.Linear(W,1,bias=False)
        self.selflin=nn.Linear(W,W)
        self.beta=nn.Parameter(torch.zeros(W))
        self.norm=nn.LayerNorm(W)
        self.register_buffer("neighbors",NEIGHBORS)
    def forward(self,x):
        value=self.gat(x)
        neighbor=value[:,self.neighbors]
        logits=F.leaky_relu(self.left(value)[:,self.neighbors]+self.right(value).unsqueeze(2),.2)
        agg=(logits.softmax(2)*neighbor).sum(2)
        h=self.hidden(x).relu()
        z=(agg+self.selflin(x)).relu()
        beta=self.beta.sigmoid()
        return (1-beta)*self.norm(h*z)+beta*z

class Poly(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(NF,W)
        self.layers=nn.ModuleList([PolyLocal(),PolyLocal()])
        self.ln=nn.LayerNorm(W)
        self.h=nn.Linear(W,W)
        self.key=nn.Linear(W,W)
        self.value=nn.Linear(W,W)
        self.beta=nn.Parameter(torch.zeros(W))
        self.gnorm=nn.LayerNorm(W)
        self.glout=nn.Linear(W,W)
        self.head=nn.Linear(W,1)
    def forward(self,x):
        x=self.input(x);local=0.
        for layer in self.layers:
            x=layer(x);local=local+x
        x=self.ln(local)
        # Single-head shared-query/key linear attention, batched independent graphs.
        k=self.key(x).sigmoid()
        value=self.value(x)
        att=(k@(k.transpose(1,2)@value))/(k*k.sum(1,keepdim=True)).sum(-1,keepdim=True).clamp_min(1e-8)
        global_feature=self.gnorm(att)*(self.h(x)+self.beta.sigmoid())
        return self.head(self.glout(global_feature).relu()).squeeze(-1)

ARCH={"TaylorNet":TaylorNet,"CHAT-GNN":Chat,"Polynormer":Poly}

def make_input(mu,n,q,b):
    keep=(n[b]>0).copy()
    keep[q]=False
    assert keep[0] and not keep[q]
    effect=mu[b]-mu[b,0][None]
    partners=np.where(keep & (np.arange(8)!=0))[0]
    weights=np.sqrt(n[b,partners])
    center=np.average(effect[partners],axis=0,weights=weights) if len(partners) else np.zeros(2000)
    x=np.zeros((2000,8,NF),dtype=np.float32)
    x[:,keep,0]=((effect[keep]-center[None])/SCALE).T
    x[:,:,1]=keep[None]
    x[:,keep,2]=np.log1p(n[b,keep])/6
    x[:,:,3]=POWER/3
    x[:,:,4]=POWER[np.arange(8)&q]/3
    x[:,:,5]=POWER[np.arange(8)^q]/3
    x[:,q,6]=1
    x[:,:,7]=center[:,None]/SCALE
    x[:,:,8]=mu[b,0,:,None]/3
    assert np.isfinite(x).all()
    return x,center.astype("float32")

def load_fold(path):
    with np.load(path) as inp:
        n=inp["n_train"];nv=inp["n_val"];mu=inp["mu_train"];mv=inp["mu_val"]
        hidden=1<<list(inp["atoms"]).index(str(inp["target"]))
        assert n[:,hidden].sum() > 0 and nv[:,hidden].sum() > 0
        gx=[];sy=[];vy=[];group=[];queries=[]
        for b in range(len(n)):
            assert n[b,0]>0
            for q in (1,2,3,4,5,6,7):
                if q==hidden:
                    queries.append(make_input(mu,n,q,b))
                if n[b,q]==0:continue
                x,anchor=make_input(mu,n,q,b)
                gx.append(x);group.append((b,q))
                sy.append((mu[b,q]-mu[b,0]-anchor).astype("float32")/SCALE)
                vy.append((mv[b,q]-mu[b,0]-anchor).astype("float32")/SCALE)
        return dict(x=np.stack(gx),y=np.stack(sy),v=np.stack(vy),q=np.array(group)[:,1],
                    a=hidden,groups=group,batches=inp["batches"].copy(),queries=queries,
                    n_target_train=int(n[:,hidden].sum()),n_target_val=int(nv[:,hidden].sum()))

def uniform_group(data,rng,ng,valid=False):
    which=np.arange(len(data["q"]))
    singleton=np.isin(data["q"],[1,2,4])
    if valid:
        eligible=which[(data["q"]==data["a"]) & np.isfinite(data["v"][:,0])]
        return rng.choice(eligible,ng,replace=True)
    # Give measured partner singletons half of the training queries.
    single=which[singleton]; other=which[~singleton]
    return np.where(rng.random(ng)<.5, rng.choice(single,ng),rng.choice(other,ng))

def train_chunk(method,entries,device):
    paths,folds=zip(*entries)
    m=len(folds); G=2000
    epochs=np.zeros(m,dtype=int);still=np.ones(m,dtype=bool)
    best=np.full(m,np.inf);best_epoch=np.zeros(m,dtype=int)
    material=np.full(m,np.inf);last=np.zeros(m,dtype=int)
    histories=[[] for _ in folds]; states=[None]*m
    models=[]
    for k in range(m):
        torch.manual_seed(SEED);models.append(ARCH[method]().to(device))
    params,buffers=stack_module_state(models)
    template=models[0];del models
    def single(p,b,x):
        return functional_call(template,(p,b),(x,))
    fwd=vmap(single,in_dims=(0,0,0))
    optim=torch.optim.AdamW(params.values(),lr=.0025,weight_decay=.0001)
    rng=[np.random.default_rng(SEED) for _ in folds]
    def cvrt(arr):
        return torch.from_numpy(np.stack(arr)).to(device)
    # Deterministic validation: use every gene; each gene is assigned one uniformly
    # sampled measured partner and batch. All validation-cell means stay disjoint.
    vg=[uniform_group(d,np.random.default_rng(31408),G,True) for d in folds]
    vxs=cvrt([d["x"][vg[i],np.arange(G)] for i,d in enumerate(folds)])
    vqs=cvrt([d["q"][vg[i]] for i,d in enumerate(folds)])
    vys=cvrt([d["v"][vg[i],np.arange(G)] for i,d in enumerate(folds)])
    for ep in range(1,MAX_EPOCH+1):
        template.train()
        permutation=[r.permutation(G) for r in rng]
        role=[uniform_group(d,r,G) for d,r in zip(folds,rng)]
        training=np.zeros(m)
        for off in range(0,G,250):
            sl=slice(off,off+250)
            xs=cvrt([d["x"][role[i][sl],permutation[i][sl]] for i,d in enumerate(folds)])
            qs=cvrt([d["q"][role[i][sl]] for i,d in enumerate(folds)])
            ys=cvrt([d["y"][role[i][sl],permutation[i][sl]] for i,d in enumerate(folds)])
            yhat=fwd(params,buffers,xs).gather(2,qs.unsqueeze(-1)).squeeze(-1)
            loss=(yhat-ys).square().mean(1)
            optim.zero_grad(set_to_none=True);loss.sum().backward()
            # Gradient clipping is per fold, preserving independent optimizers.
            with torch.no_grad():
                norms=torch.stack([p.grad.flatten(1).square().sum(1) for p in params.values()]).sum(0).sqrt()
                clip=(2/norms.clamp_min(1e-8)).clamp(max=1)
                for p in params.values():
                    p.grad.mul_(clip.reshape((m,)+(1,)*(p.ndim-1)))
            optim.step()
            training+=loss.detach().cpu().numpy()*250/G*SCALE**2
        template.eval()
        with torch.no_grad():
            vs=[]
            for off in range(0,G,250):
                sl=slice(off,off+250)
                yhat=fwd(params,buffers,vxs[:,sl]).gather(2,vqs[:,sl].unsqueeze(-1)).squeeze(-1)
                vs.append((yhat-vys[:,sl]).square().mean(1))
            values=torch.stack(vs).mean(0).cpu().numpy()*SCALE**2
        assert np.isfinite(values).all() and np.isfinite(training).all()
        for i in np.where(still)[0]:
            histories[i].append([ep,float(training[i]),float(values[i])]);epochs[i]=ep
            if values[i]<best[i]:
                best[i]=values[i];best_epoch[i]=ep
                states[i]={name:v[i].detach().cpu().clone() for name,v in dict(params,**buffers).items()}
            if values[i]<material[i]*.995:
                material[i]=values[i];last[i]=ep
            if ep>=MIN_EPOCH and ep-last[i]>=PATIENCE:still[i]=False
        if not still.any():break
    for i,(f,d) in enumerate(zip(paths,folds)):
        model=ARCH[method]().to(device);model.load_state_dict(states[i]);model.eval()
        out=HERE/"runs"/method/f.parent.name
        out.mkdir(exist_ok=True,parents=True);pred=[];anchors=[]
        with torch.no_grad():
            for query,anchor in d["queries"]:
                vec=torch.cat([model(torch.from_numpy(query[j:j+500]).to(device))[:,d["a"]] for j in range(0,G,500)]).cpu().numpy()*SCALE+anchor
                pred.append(vec);anchors.append(anchor)
        for label,vector in [(method,pred),("CubeContextMean",anchors)]:
            dst=RUN/"predictions"/label;dst.mkdir(exist_ok=True,parents=True)
            dst=dst/(f.parent.name+".npz")
            if label=="CubeContextMean" and dst.exists():
                with np.load(dst) as a:assert np.array_equal(a["pred"],np.stack(vector))
            else:
                temp=dst.with_suffix(".tmp.npz")
                np.savez_compressed(temp,pred=np.stack(vector),batches=d["batches"])
                temp.replace(dst)
        with (out/"history.csv").open("w",newline="") as fp:
            wr=csv.writer(fp);wr.writerow(["epoch","train_mse","val_mse"]);wr.writerows(histories[i])
        torch.save(states[i],out/"best.pt")
        result=dict(method=method,fold=f.parent.name,best_epoch=int(best_epoch[i]),epochs=int(epochs[i]),
                    stop_reason="validation_plateau" if not still[i] else "maximum_epochs",
                    best_val_mse=float(best[i]),seed=SEED,target_train=d["n_target_train"],
                    target_validation=d["n_target_val"],validation_genes=G,
                    n_trainable_parameters=sum(p.numel() for p in model.parameters()),gene_panel=G,
                    data_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                    prediction_sha256=hashlib.sha256((RUN/"predictions"/method/(f.parent.name+".npz")).read_bytes()).hexdigest())
        (out/"receipt.json").write_text(json.dumps(result,indent=2))
        print(method,f.parent.name,int(best_epoch[i]),int(epochs[i]),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("method",choices=list(ARCH)+["all"])
    p.add_argument("--chunk",type=int,default=6)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--fold", action="append")
    args=p.parse_args()
    files=sorted(DATA.glob("*/train.npz"));assert len(files)==24
    if args.fold:
        files=[file for file in files if file.parent.name in args.fold]
        assert len(files)==len(set(args.fold))
    device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print("Device",device,flush=True)
    for k in range(0,len(files),args.chunk):
        segment=files[k:k+args.chunk]
        entries=[(f,load_fold(f)) for f in segment]
        for method in ARCH if args.method=="all" else [args.method]:
            if all((HERE/"runs"/method/f.parent.name/"receipt.json").exists() for f in segment):continue
            start=time.perf_counter();train_chunk(method,entries,device)
            print("seconds in block",method,time.perf_counter()-start,flush=True)

if __name__=="__main__":main()

