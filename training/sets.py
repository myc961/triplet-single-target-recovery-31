"""Multi-output set regressors from the experimental fitting adapters."""
import copy, hashlib, importlib.util, json, math, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import itertools
from runtime import PANEL, OUTPUT, UPSTREAM
from benchdata import get_case,digest,save_eval,write_json

def read(path):
    return path.read_text(encoding="utf-8")

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

SCHEDULE = {"JanossyPooling":100, "SetTransformer":100, "NAM":150}

class SmallSetTransformer(nn.Module):
    """The max-regression demo's SAB → SAB → PMA → linear architecture."""

    def __init__(self, n_atoms, n_outputs):
        super().__init__()
        self.vocabulary_size = n_atoms + 1
        blocks = load_module("set_transformer_blocks", UPSTREAM / "SetTransformer/modules.py")
        self.enc = nn.Sequential(
            blocks.SAB(dim_in=self.vocabulary_size, dim_out=64, num_heads=4),
            blocks.SAB(dim_in=64, dim_out=64, num_heads=4),
        )
        self.dec = nn.Sequential(
            blocks.PMA(dim=64, num_heads=4, num_seeds=1),
            nn.Linear(in_features=64, out_features=n_outputs),
        )

    def forward(self, ids):
        encoded_ids = F.one_hot(ids, num_classes=self.vocabulary_size)
        encoded_ids = encoded_ids.to(dtype=self.dec[-1].weight.dtype)
        return self.dec(self.enc(encoded_ids)).squeeze(1)


def build_transformer(n_atoms, n_outputs):
    return SmallSetTransformer(n_atoms, n_outputs)
class Janossy(nn.Module):
    """Paper's LSTM pi-SGD branch. Exact permutation mean during evaluation for short sets."""
    def __init__(self, atoms, features):
        super().__init__()
        author = load_module("janossy_arithmetic", UPSTREAM / "JanossyPooling/arithmetic_tasks/models.py")
        self.net=author.TextModels(atoms+1,100,'lstm',1,100,1,torch.device('cpu'))
        self.net.final_layer=nn.Linear(self.net.final_layer.in_features,features)
        nn.init.xavier_uniform_(self.net.final_layer.weight)
        nn.init.zeros_(self.net.final_layer.bias)

    def forward(self, ids):
        n,length=ids.shape
        if length==1:
            return self.net(ids)
        if self.training:
            perm=torch.rand((n,length),device=ids.device).argsort(dim=1)
            return self.net(torch.gather(ids,1,perm))
        perms=torch.tensor(list(itertools.permutations(range(length))),device=ids.device)
        expanded=ids[:,perms].reshape(-1,length)
        return self.net(expanded).reshape(n,len(perms),-1).mean(dim=1)
def effects(d,rows,refrows):
    """Each label gets its own cell-weighted merge of observed, capture-matched contrasts."""
    obs=d['obs']; X=d['X']
    refs={b:X[f.index].mean(axis=0,dtype=np.float64) for b,f in obs.iloc[refrows].query("condition=='control'").groupby('batch')}
    label=[]; delta=[]
    for cond,block in obs.iloc[rows].groupby('condition',sort=True):
        if cond=='control':
            continue
        avg=np.zeros(X.shape[1],dtype=np.float64)
        for b,sub in block.groupby('batch'):
            avg+=(len(sub)/len(block))*(X[sub.index].mean(axis=0,dtype=np.float64)-refs[b])
        label.append(tuple(sorted(d['atoms'].index(a)+1 for a in cond.split('+'))))
        delta.append(avg)
    return label,torch.tensor(np.stack(delta),dtype=torch.float32)


def pred_effect(model,sets):
    zp=model(torch.tensor([[0]],dtype=torch.long)).reshape(1,-1)
    ans=[None]*len(sets)
    for length in sorted({len(s) for s in sets}):
        ix=[j for j,s in enumerate(sets) if len(s)==length]
        ids=torch.tensor([sets[j] for j in ix],dtype=torch.long)
        block=model(ids).reshape(len(ix),-1)-zp
        for j, row in zip(ix,block):
            ans[j]=row
    return torch.stack(ans)
def nam_data(c,rows,groups):
    obs=c['obs']; train=c['train']; x=c['X']
    ref={b:x[g.index].mean(0,dtype=np.float64) for b,g in obs.iloc[train].query("condition=='control'").groupby('batch')}
    masks=[];cov=[];effects=[];sizes=[]
    for (b,name),g in obs.iloc[rows].groupby(['batch','condition'],sort=True):
        m=[float(v in name.split('+')) for v in c['atoms']] if name!='control' else [0.]*len(c['atoms'])
        masks.append(m);cov.append(groups.index(b)); effects.append(x[g.index].mean(0,dtype=np.float64)-ref[b]);sizes.append(len(g))
    return (torch.tensor(masks,dtype=torch.float32),torch.nn.functional.one_hot(torch.tensor(cov),len(groups)).float(),torch.tensor(np.stack(effects),dtype=torch.float32),torch.tensor(sizes,dtype=torch.float32))
class FeatureNet(nn.Module):
    def __init__(self,out,units=8):
        super().__init__()
        self.beta=nn.Parameter(torch.empty(1,units)); self.center=nn.Parameter(torch.empty(1,units))
        nn.init.trunc_normal_(self.beta,4.,.5,3.,5.); nn.init.trunc_normal_(self.center,0.,.5,-1.,1.)
        self.linear=nn.Linear(units,out,bias=False);nn.init.xavier_uniform_(self.linear.weight)
    def forward(self,x):
        return self.linear(torch.clamp(torch.exp(self.beta)*(x-self.center),0.,1.))


class NAM(nn.Module):
    def __init__(self,n,b,o,tr):
        super().__init__()
        self.feature_nns=nn.ModuleList(FeatureNet(o) for _ in range(n))
        self.bias=nn.Parameter(torch.zeros(o));self.opt=torch.optim.Adam(self.parameters(),lr=.003)
    def parts(self,x):return torch.stack([net(x[:,j:j+1]) for j,net in enumerate(self.feature_nns)])
    def forward(self,x,b):return self.parts(x).sum(0)+self.bias
    def step(self,data,i):
        t,b,y,w=data
        self.opt.zero_grad()
        parts=self.parts(t)
        mse=(parts.sum(0)+self.bias-y).square().mean()
        loss=mse+.01*parts.square().mean()
        loss.backward();self.opt.step()
        return float(loss.detach())
def save_torch(payload, path):
    temp = path.with_suffix(".part")
    torch.save(payload, temp)
    os.replace(temp, path)


def history_file(rows, path):
    tmp = path.with_suffix(".part")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def make_training(name, c):
    groups = sorted(c["obs"].iloc[c["train"]].batch.unique())
    if name == "NAM":
        tr = nam_data(c,c["train"],groups)
        va = nam_data(c,c["val"],groups)
        model = NAM(tr[0].shape[1],tr[1].shape[1],tr[2].shape[1],tr)
        optimizer = model.opt
        def update(step):
            model.train()
            return model.step(tr,step)
        def measure():
            model.eval()
            with torch.no_grad():
                err = model(va[0],va[1])-va[2]
                return err.square().mean().sqrt().item()
        def predict():
            model.eval()
            tx = torch.zeros(len(groups),len(c["atoms"]))
            tx[:,c["atoms"].index(c["target"])]=1
            batch=torch.eye(len(groups))
            with torch.no_grad():
                p=(model(tx,batch)-model(torch.zeros_like(tx),batch)).numpy()
            return dict(zip(groups,p))
    else:
        tr,y = effects(c,c["train"],c["train"])
        va,v = effects(c,c["val"],c["train"])
        model = {"SetTransformer":build_transformer,"JanossyPooling":Janossy}[name](len(c["atoms"]),len(c["genes"]))
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4,eps=1e-8)
        def update(step):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss=(pred_effect(model,tr)-y).abs().mean()
            loss.backward()
            optimizer.step()
            return loss.item()
        def measure():
            model.eval()
            with torch.no_grad():
                return (pred_effect(model,va)-v).square().mean().sqrt().item()
        def predict():
            model.eval()
            with torch.no_grad():
                p=pred_effect(model,[(c["atoms"].index(c["target"])+1,)])[0].numpy()
            return {b:p for b in groups}
    return model,optimizer,update,measure,predict


def fit_sets(name,key,budget,out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    case=get_case(key,budget)
    model,opt,update,measure,predict=make_training(name,case)
    patience=SCHEDULE[name]
    split_sha=digest(PANEL/"protocol"/key/"rows.npz")
    signature=dict(split=split_sha,method=name,key=key,budget=budget,adapter=digest(Path(__file__)),model_runner=digest(Path(__file__)),
                   selection="minimum held-out non-target RMSE",patience_updates=patience,check_interval=10,max_steps=30000)
    if (out/"protocol.json").exists():assert json.loads(read(out/"protocol.json"))==signature
    write_json(out/"protocol.json",signature)
    last=out/"last.pt"
    step,best,best_step,hist,best_weights=0,math.inf,0,[],None
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=False)
        assert ck["signature"]==signature
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch"]); random.setstate(ck["random"]); np.random.set_state(ck["numpy"])
        step,best,best_step,hist,best_weights=(ck[k] for k in ["step","best","best_step","history","best_weights"])
    while step-best_step<patience and step<signature["max_steps"]:
        step+=1; loss=update(step)
        if not math.isfinite(loss):raise FloatingPointError((name,key,step,loss))
        if step!=1 and step%10:continue
        val=measure()
        if not math.isfinite(val):raise FloatingPointError((name,key,step,val))
        if val<best:best,best_step,best_weights=val,step,copy.deepcopy(model.state_dict())
        hist.append(dict(step=step,training_objective=loss,validation_rmse=val))
        if step==1 or step%100==0 or step-best_step>=patience:
            save_torch(dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),step=step,best=best,
                                   best_step=best_step,history=hist,best_weights=best_weights,torch=torch.get_rng_state(),
                                   numpy=np.random.get_state(),random=random.getstate()),last)
            history_file(hist,out/"history.csv")
    if step-best_step<patience:raise RuntimeError("Budget reached before validation patience; checkpoint retained")
    model.load_state_dict(best_weights)
    assert abs(measure()-best)<2e-6
    save_torch(dict(step=best_step,state=best_weights),out/"best.pt")
    save_eval(key,budget,predict(),out)
    write_json(out / "done.json", dict(method=name,case=key,budget=budget,best_step=best_step,final_step=step,stop="validation_patience"))
