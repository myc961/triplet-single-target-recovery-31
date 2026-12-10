"""Fit residual predictors with all available training singletons and held-out evaluation cells."""
import os
import sys
from pathlib import Path
HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
for key in ['TMP','TEMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME','HF_HOME','NUMBA_CACHE_DIR']:
    folder = HOME / 'cache' / key
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(HOME / 'upstream'))
import argparse
import copy
import csv
import hashlib
import json
import math
import time
import traceback
import types
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from efficient_kan import KAN
from tabm import TabM

def load_upstream(name, edits):
    file = HOME / 'upstream' / (name+'.py')
    body = file.read_text(encoding='utf-8')
    for old, new in edits:
        if old not in body:
            raise RuntimeError('unrecognized upstream source '+name)
        body = body.replace(old, new)
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    mod.__file__ = str(file)
    exec(compile(body, str(file), 'exec'), mod.__dict__)
    return mod

# Keep the original computation. Python 3.9 cannot evaluate the optional 3.10 type syntax.
def load_mamba():
    # A future import has to precede ordinary imports.
    return load_upstream('mamba2_minimal', [('import json','from __future__ import annotations\nimport json'), ('from typing import Iterable, NamedTuple, TypeAlias, cast','from typing import Iterable, NamedTuple, cast'), ('Device: TypeAlias = str | torch.device | None','Device = str')])
M2 = load_mamba()
NCA = load_upstream('modernNCA', [('from TALENT.model.lib.tabr.utils import make_module','def make_module(*args, **kwargs):\n    raise NotImplementedError("Optional TALENT numerical embedding disabled in this adapter.")')]).ModernNCA

def safe_json(path, data):
    temp = path.with_suffix('.temp')
    temp.write_text(json.dumps(data, ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    os.replace(temp,path)

def source_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def contrasts(f, batch, target):
    counts=f['n_train']; means=f['mu_train']; vars_=f['var_train']
    ctrl=means[batch,0]
    rem=[v for v in (1,2,4) if v!=target]
    pairs=[(rem[0]|target, rem[0]), (rem[1]|target, rem[1]), (7,rem[0]|rem[1])]
    evidence=[]; precision=[]; sampling=[]; available=[]
    for above, below in pairs:
        both=(counts[:,above]>0)&(counts[:,below]>0)
        where=np.flatnonzero(both)
        if both[batch]: where=np.array([batch])
        if len(where):
            n1=counts[where,above].astype(float); n2=counts[where,below].astype(float)
            ne=1/(1/n1+1/n2); w=ne/ne.sum()
            diff=np.sum(w[:,None]*(means[where,above]-means[where,below]),axis=0)
            var=np.sum(w[:,None]**2*(np.nan_to_num(vars_[where,above],nan=0)/n1[:,None]+np.nan_to_num(vars_[where,below],nan=0)/n2[:,None]),axis=0)
            size=ne.sum()
        else:
            diff=np.zeros_like(ctrl);var=np.zeros_like(ctrl);size=0
        evidence.append(diff); precision.append(size); sampling.append(np.sqrt(np.maximum(var,0)));available.append(size>0)
    # Two pair contrasts are unordered; order them by support, triple contrast always last.
    ix=[0,1,2] if precision[0]>=precision[1] else [1,0,2]
    evidence=np.stack(evidence)[ix]; precision=np.asarray(precision)[ix]; sampling=np.stack(sampling)[ix]; available=np.asarray(available)[ix]
    anchor=evidence[available].mean(0) if available.any() else np.zeros_like(ctrl)
    # Zero padded missing evidence has an explicit mask log1p(n_eff)==0.
    logn=np.broadcast_to(np.log1p(precision[:,None]),evidence.shape)
    other=[np.nan_to_num(ctrl),np.sqrt(np.maximum(np.nan_to_num(vars_[batch,0]),0)),anchor]
    feats=np.column_stack([*evidence,*sampling,*logn,*other])
    return np.nan_to_num(feats).astype('float32'), np.asarray(anchor,'float32')

def make_data(f):
    target=1<<list(f['atoms'].astype(str)).index(str(f['target']))
    nt=f['n_train']; nv=f['n_val']
    if not nt[:,target].any() or not nv[:,target].any():
        raise ValueError('The scored target needs independent training and validation cells')
    rows=[]; queries=[]; batch_n=len(nt)
    for b in range(batch_n):
        for atom in [1,2,4]:
            feat,anchor=contrasts(f,b,atom)
            if atom==target:
                queries.append((feat,anchor))
            if not nt[b,atom] or not nt[b,0]:
                continue
            truth=f['mu_train'][b,atom]-f['mu_train'][b,0]
            # A fixed training control reference cancels in train/validation residual comparisons.
            valid=f['mu_val'][b,atom]-f['mu_train'][b,0] if nv[b,atom]>0 else np.full_like(truth,np.nan)
            rows.append((feat,anchor,truth,valid,atom,b))
    if not rows: raise ValueError('No training singletons')
    x=np.stack([v[0] for v in rows]); anchor=np.stack([v[1] for v in rows])
    y=np.stack([v[2] for v in rows])-anchor; val=np.stack([v[3] for v in rows])-anchor
    xq=np.stack([v[0] for v in queries]); aq=np.stack([v[1] for v in queries])
    # Train only: ordering of the response genes by their average control expression.
    order=np.argsort(np.nanmean(f['mu_train'][:,0],axis=0),kind='stable')
    ctr=x.mean((0,1)); spread=np.maximum(x.std((0,1)),1e-5)
    x=((x-ctr)/spread).clip(-8,8); xq=((xq-ctr)/spread).clip(-8,8)
    scale=max(np.std(y),0.001).item()
    return dict(x=x,y=y/scale,v=val/scale,xq=xq,aq=aq,scale=scale,order=order,role=np.asarray([v[4] for v in rows]),ctr=ctr,spread=spread,target=target,groups=[(v[5],v[4]) for v in rows])

class MambaScan(nn.Module):
    def __init__(self,n_features,device):
        super().__init__()
        self.project=nn.Linear(n_features,16)
        conf=M2.Mamba2Config(d_model=16,n_layer=1,d_state=8,headdim=8,chunk_size=16)
        self.norm=nn.LayerNorm(16); self.mix=M2.Mamba2(conf,device=device); self.out=nn.Linear(16,1)
        # The minimal implementation expects trained checkpoint values; initialize its SSM per Mamba2Simple.
        with torch.no_grad():
            dt=torch.exp(torch.empty(conf.nheads, device=device).uniform_(math.log(.001), math.log(.1)))
            self.mix.dt_bias.copy_(dt+torch.log(-torch.expm1(-dt)))
            self.mix.A_log.copy_(torch.empty(conf.nheads, device=device).uniform_(1,16).log())
            self.mix.D.fill_(1)
    def forward(self,x):
        h=self.project(x); y,_=self.mix(self.norm(h)); return self.out(h+y).squeeze(-1)

def seed_all(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def fit(method,fold,device,max_epochs,patience,extend):
    inp=fold/'train.npz'
    with np.load(inp,allow_pickle=False) as f:
        ds=make_data(f); batches=f['batches'].astype(str); genes=f['genes'].astype(str)
    seed=1907
    seed_all(seed)
    nfeat=ds['x'].shape[-1]; out=HOME/'runs'/method/fold.name;out.mkdir(parents=True,exist_ok=True)
    nroot=ROOT/'predictions'/method;nroot.mkdir(parents=True,exist_ok=True)
    dest=nroot/(fold.name+'.npz')
    file_digest=source_digest(inp)
    record_path=out/'receipt.json'
    prior = json.loads(record_path.read_text(encoding='utf8')) if record_path.is_file() else {}
    if dest.exists() and prior.get('input_sha256')==file_digest:
        if not extend or prior.get('final_validation_review',False): return
        if prior.get('stop_reason')=='patience':
            prior['final_validation_review']=True
            safe_json(record_path, prior)
            return
    if extend and not prior:
        raise RuntimeError('First stage not complete')
    seq=method=='Mamba-2'; nca=method=='ModernNCA'
    def tensor(a,dtype=torch.float32): return torch.as_tensor(a,device=device,dtype=dtype)
    def axis(a):
        return a[:,ds['order']] if seq else a
    def pack(a,features=False):
        a=axis(a)
        return tensor(a if seq else a.reshape((-1,nfeat) if features else -1))
    x=pack(ds['x'],True); y=pack(ds['y']); val=pack(ds['v']); xq=pack(ds['xq'],True)
    valid=torch.isfinite(val)
    if not valid.any(): raise RuntimeError('No singleton validation cells for checkpoint selection.')
    role=tensor(np.repeat(ds['role'],len(genes)),torch.long); scales=ds['scale']
    if method=='KAN': model=KAN([nfeat,10,1],grid_size=5,spline_order=3,grid_range=[-3,3])
    elif method=='TabM': model=TabM.make(n_num_features=nfeat,d_out=1,n_blocks=2,d_block=32,k=8,dropout=0.08)
    elif nca: model=NCA(d_in=nfeat,d_num=nfeat,d_out=1,dim=12,dropout=.05,d_block=24,n_blocks=1,num_embeddings=None,temperature=.65,sample_rate=1)
    elif seq: model=MambaScan(nfeat,device)
    else: raise ValueError(method)
    model=model.to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=(.0015 if not seq else .002),weight_decay=.0001)
    n=len(x); rng=torch.Generator().manual_seed(seed); best=float('inf'); best_ep=0; best_state=None; curves=[]
    def basic(z):
        pred=model(z)
        if seq: return pred
        if method=='TabM': return pred.squeeze(-1)
        return pred.squeeze(-1)
    def memory_pred(xs, ids=None):
        # Supervised optimizations exclude same-role support. Full-budget
        # validation and testing read the same bank of training support rows.
        if ids is None:
            groups=[(None,torch.arange(len(x),device=device))]
        else:
            groups=[(k,torch.nonzero(role!=k).flatten()) for k in torch.unique(ids)]
        ret=torch.empty(len(xs),device=device)
        for k,which in groups:
            mask=torch.arange(len(xs),device=device) if k is None else torch.nonzero(ids==k).flatten()
            if len(which)<2: raise RuntimeError('No distinct partner retrieval support')
            for idx in mask.split(256):
                ret[idx]=model(xs[idx],None,x[which],y[which],False)
        return ret
    def validate():
        if nca: return memory_pred(x)
        if seq: return basic(x)
        pp=torch.cat([basic(z) for z in x.split(512)])
        return pp.mean(-1) if method=='TabM' else pp
    first_epoch=1
    material_best=float('inf'); last_material=0; stalled=False
    if extend:
        saved=torch.load(out/'best.pt',map_location=device,weights_only=False)
        model.load_state_dict(saved['weights'])
        best_state=copy.deepcopy(model.state_dict())
        best=prior['best_val_mse']/scales**2
        best_ep=prior['best_epoch']
        with (out/'training_curve.csv').open(encoding='utf8') as old:
            curves=[(int(z['epoch']),float(z['train_effect_residual_mse']),float(z['validation_effect_residual_mse'])) for z in csv.DictReader(old)]
        first_epoch=prior['epochs']+1
        material_best=best;last_material=first_epoch-1
        # Warm-restart from selected checkpoint. Original Adam moments were not exported.
        for group in optim.param_groups:group['lr']*=.5
    for epoch in range(first_epoch,max_epochs+1):
        model.train(); epoch_loss=0.;seen=0
        if seq:
            loops=[torch.arange(n,device=device)]
        else:
            loops=torch.randperm(n,generator=rng).to(device).split(384)
        for idx in loops:
            if len(idx)<2 and nca: continue
            optim.zero_grad(set_to_none=True)
            if nca:
                # Each query gets independent support from the opposite partner role. Use the
                # upstream regression kernel with candidate subsampling; no self index is possible.
                loss=0.
                for k in torch.unique(role[idx]):
                    query=idx[role[idx]==k];other=torch.nonzero(role!=k).flatten()
                    if len(query)<2 or len(other)<2: continue
                    ix=torch.randperm(len(other),generator=rng)[:384].to(device)
                    est=model(x[query],None,x[other[ix]],y[other[ix]],False)
                    loss=loss+F.mse_loss(est,y[query])*len(query)/len(idx)
                if isinstance(loss,float): continue
            else:
                pred=basic(x[idx]); obs=y[idx]
                if method=='TabM': obs=obs.unsqueeze(-1).expand_as(pred)
                loss=F.mse_loss(pred,obs)
            if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optim.step()
            epoch_loss+=float(loss.detach())*len(idx);seen+=len(idx)
        model.eval()
        with torch.no_grad(): vloss=F.mse_loss(validate()[valid],val[valid]).item()
        if not np.isfinite(vloss):raise ValueError('nonfinite validation loss')
        curves.append((epoch,epoch_loss/max(seen,1)*scales**2,vloss*scales**2))
        if vloss < best-1e-7:
            best=vloss;best_ep=epoch;best_state=copy.deepcopy(model.state_dict())
        if vloss < material_best*(1-.005):
            material_best=vloss;last_material=epoch
        stalled=epoch-(last_material if extend else best_ep)>=patience
        if stalled: break
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        if nca: p=memory_pred(xq)
        elif seq: p=basic(xq)
        else:
            p=torch.cat([basic(z) for z in xq.split(512)])
            if method=='TabM':p=p.mean(-1)
        p=p.detach().cpu().numpy().reshape(ds['aq'].shape)
        if seq: p=p[:,np.argsort(ds['order'])]
        effect=ds['aq']+p*scales
    assert np.isfinite(effect).all()
    torch.save(dict(weights={k:v.cpu() for k,v in best_state.items()},gene_order=ds['order'].tolist(),feature_center=ds['ctr'].tolist(),feature_scale=ds['spread'].tolist(),y_scale=scales),out/'best.pt')
    with (out/'training_curve.csv').open('w',newline='',encoding='utf8') as ff:
        writer=csv.writer(ff);writer.writerow(['epoch','train_effect_residual_mse','validation_effect_residual_mse']);writer.writerows(curves)
    with (dest.with_suffix('.tmp')).open('wb') as ff:
        np.savez_compressed(ff,pred=effect.astype('float32'),batches=batches)
    os.replace(dest.with_suffix('.tmp'),dest)
    safe_json(record_path,dict(method=method,fold=fold.name,seed=seed,epochs=epoch,best_epoch=best_ep,stop_reason=('validation_plateau_0.5pct' if extend else 'patience') if stalled else 'maximum_epochs',batch_names=batches.tolist(),best_val_mse=best*scales**2,source_file=str(inp),input_sha256=file_digest,training_singleton_groups=ds['groups'],fitting_rows=int(np.prod(ds['y'].shape)),gene_count=len(genes),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),device=str(device),target_mask=ds['target'],prediction_sha256=source_digest(dest),final_validation_review=bool(extend),warm_restart_at=first_epoch if extend else None,early_stopping_patience=patience))
    print(f'{method} {fold.name} selected epoch={best_ep}/{epoch} val={best*scales**2:.6f}',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('methods',nargs='*',default=['KAN','Mamba-2','TabM','ModernNCA']);parser.add_argument('--fold',nargs='*');parser.add_argument('--device',default='cpu');parser.add_argument('--max-epochs',type=int,default=100);parser.add_argument('--patience',type=int,default=14);parser.add_argument('--extend',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    folders=sorted(f.parent for f in (ROOT/'data').glob('*/train.npz') if not args.fold or f.parent.name in args.fold)
    if not folders:raise ValueError('No matching frozen folds')
    failed=0
    for fold in folders:
        for method in args.methods:
            try:
                if args.extend:
                    for attempt in range(360):
                        if (HOME/'runs'/method/fold.name/'receipt.json').exists():break
                        time.sleep(5)
                fit(method,fold,torch.device(args.device),args.max_epochs,args.patience,args.extend)
            except Exception:
                traceback.print_exc();failed+=1
    if failed:sys.exit(1)

if __name__=='__main__':main()

