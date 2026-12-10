"""Fit three numerical table imputers on the 70/15/15 fully measured inputs."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
for key in ('TMP','TEMP','TORCH_HOME','CUDA_CACHE_PATH','XDG_CACHE_HOME','MPLCONFIGDIR'):
    folder = HERE / 'cache' / key
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np
import torch
from torch import nn

SEED = 41829
SCALE = .25
NGENES = 2000
SINGLES = (1,2,4)

def tensor(x, device):
    return torch.as_tensor(x, device=device)

def rotations():
    # Position j (binary code j+1) means the identical subset of the renamed A, B, C.
    return np.array([[sum(1<<((a+r)%3) for a in range(3) if code&(1<<a)) for code in range(1,8)]
                     for r in range(3)])

class Tables:
    def __init__(self, fold, device):
        self.device = device
        with np.load(fold/'train.npz', allow_pickle=False) as data:
            self.target = 1 << list(data['atoms'].astype(str)).index(str(data['target']))
            self.batches = data['batches'].astype(str)
            nt,nv = data['n_train'],data['n_val']
            assert nt[:,self.target].sum() > 0 and nv[:,self.target].sum() > 0
            assert np.all(nt[:,0]>0) and data['genes'].shape==(NGENES,)
            self.nt=nt.copy()
            self.nv=nv.copy()
            obs=data['mu_train']-data['mu_train'][:,[0]]
            val=data['mu_val']-data['mu_train'][:,[0]]
            perms=rotations()
            self.codes=tensor(perms,device)
            def oriented(arr):
                return np.transpose(arr[:,perms,:],(0,1,3,2)).reshape(-1,7)
            scaled=np.nan_to_num(oriented(obs)/SCALE).astype('float32')
            self.values=tensor(scaled,device)
            self.val=val.astype('float32')
            w=nt[:,perms].astype('float32')
            self.weights=tensor(np.repeat(w[:,:,None],NGENES,axis=2).reshape(-1,7),device)
            self.num_rows=len(scaled)
            assert torch.isfinite(self.values).all() and np.isfinite(obs[nt>0]).all()
    def validate_queries(self):
        # Fixed uniform readout subsample to make iterative latent fitting practical.
        genes=np.sort(np.random.default_rng(4928).choice(NGENES,160,replace=False))
        return [(b,t,genes) for b in range(len(self.batches)) for t in (self.target,)
                if self.nv[b,t]>0 and self.nt[b,t]>0]

def center(x,weights,observed):
    w=weights*observed
    return ((x*w).sum(-1)/w.sum(-1).clamp_min(1)).unsqueeze(-1)

class ReMasker(nn.Module):
    def __init__(self,h=16):
        super().__init__()
        self.token=nn.Linear(1,h)
        self.pos=nn.Parameter(torch.randn(1,7,h)*.05)
        self.cls=nn.Parameter(torch.zeros(1,1,h))
        self.mask=nn.Parameter(torch.zeros(1,1,h))
        def layer(): return nn.TransformerEncoderLayer(h,2,2*h,0.,'gelu',batch_first=True,norm_first=True)
        self.enc=nn.ModuleList([layer(),layer()])
        self.dec=layer()
        self.to_decoder=nn.Linear(h,h)
        self.read=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,1))
    def forward(self,x,seen):
        v=self.token(x.unsqueeze(-1))+self.pos
        z=torch.cat([self.cls.expand(len(x),-1,-1),v],dim=1)
        padding=torch.cat([torch.zeros_like(seen[:,:1]),~seen],dim=1)
        for layer in self.enc:
            z=layer(z,src_key_padding_mask=padding)
        z=self.to_decoder(z[:,1:])
        hidden=torch.where(seen[:,:,None],z,self.mask)+self.pos
        return self.read(self.dec(hidden)).squeeze(-1)

class Mixer(nn.Module):
    def __init__(self,h,count):
        super().__init__()
        self.n1=nn.LayerNorm(h); self.n2=nn.LayerNorm(h)
        self.mix=nn.Sequential(nn.Linear(count,count*2),nn.GELU(),nn.Linear(count*2,count))
        self.channel=nn.Sequential(nn.Linear(h,h*2),nn.GELU(),nn.Linear(h*2,h))
    def forward(self,x):
        x=x+self.mix(self.n1(x).transpose(1,2)).transpose(1,2)
        return x+self.channel(self.n2(x))

class PMAE(nn.Module):
    def __init__(self,h=16):
        super().__init__()
        self.token=nn.Linear(1,h)
        self.pos=nn.Parameter(torch.randn(1,7,h)*.05)
        self.cls=nn.Parameter(torch.zeros(1,1,h))
        self.mask=nn.Parameter(torch.zeros(1,1,h))
        self.enc=nn.Sequential(Mixer(h,8),Mixer(h,8))
        self.to_decoder=nn.Linear(h,h)
        self.decoder=Mixer(h,8)
        self.head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,1))
    def forward(self,x,seen):
        v=torch.where(seen[:,:,None],self.token(x.unsqueeze(-1))+self.pos,0.)
        latent=self.enc(torch.cat([self.cls.expand(len(x),-1,-1),v],dim=1))
        z=self.to_decoder(latent)
        z=torch.cat([z[:,:1],torch.where(seen[:,:,None],z[:,1:],self.mask)+self.pos],dim=1)
        dec=self.decoder(z)
        return self.head(dec[:,1:]).squeeze(-1)

class TabINR(nn.Module):
    def __init__(self,nrows,hidden=32,dim=8):
        super().__init__()
        self.row=nn.Embedding(nrows,dim)
        self.col=nn.Parameter(torch.empty(7,dim))
        nn.init.normal_(self.col,std=.1); nn.init.normal_(self.row.weight,std=.1)
        self.a=nn.Linear(2*dim,hidden)
        self.b=nn.Linear(hidden,hidden)
        self.out=nn.Linear(hidden,1)
        self.dropout=nn.Dropout(.1)
        with torch.no_grad():
            self.a.weight.uniform_(-1/(2*dim),1/(2*dim))
            limit=math.sqrt(6/hidden)/30
            self.b.weight.uniform_(-limit,limit)
            self.out.weight.uniform_(-limit,limit)
    def decode(self,z):
        z=torch.cat([z[:,None,:].expand(-1,7,-1),self.col[None,:,:].expand(len(z),-1,-1)],dim=-1)
        z=self.dropout(torch.sin(30*self.a(z)))
        z=self.dropout(torch.sin(30*self.b(z)))
        return self.out(z).squeeze(-1)
    def infer(self,x,seen):
        # Use new row embeddings, initialized identically. Fit these only to visible
        # training entries. Summing rowwise losses prevents dependence on chunk size.
        with torch.enable_grad():
            z=torch.zeros(len(x),self.row.embedding_dim,device=x.device,requires_grad=True)
            opt=torch.optim.Adam([z],lr=.03)
            for _ in range(16):
                diff=(self.decode(z)-x)*seen
                objective=(diff.square().sum(1)/seen.sum(1).clamp_min(1)).sum()
                grad,=torch.autograd.grad(objective,z)
                z.grad=grad
                opt.step()
                opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            return self.decode(z)

def fit_objective(method,model,ds,rows):
    x=ds.values[rows]
    weights=ds.weights[rows]
    obs=weights>0
    if method=='TabINR':
        anchor=center(x,weights,obs)
        residual=x-anchor
        pred=model.decode(model.row(rows))
        return (pred-residual).square()[obs].mean()
    if method=='PMAE':
        p=obs.float().mean(0)
        ratio=.5+.05*torch.log((1-p).clamp_min(1e-8)/p.clamp_min(1e-8))
        prob=torch.where(p==1,torch.zeros_like(p),ratio.clamp(0,1))
    else:
        prob=.4
    seen=obs & (torch.rand_like(x)>prob)
    if method=="PMAE":
        # If the proportional rule produces no masked value, reserve a
        # reconstruction target. Keep at least one observed input.
        needs_query=(obs.sum(1)>1) & (seen == obs).all(1)
        possible=obs[needs_query]
        candidates=possible.clone()
        candidates[:,[2,4,5,6]]=False
        candidates=torch.where(candidates.any(1,keepdim=True),candidates,possible)
        selected=torch.rand_like(x[needs_query]).masked_fill(~candidates,-1).argmax(1)
        seen[torch.where(needs_query)[0],selected]=False
    # Always retain an observed input. Avoid manufacturing a label for naturally missing data.
    empty=~seen.any(1)
    keep=weights.argmax(1)
    seen[torch.arange(len(seen),device=x.device),keep] |= empty
    anchor=center(x,weights,seen)
    residual=x-anchor
    masked=obs & ~seen
    pred=model(torch.where(seen,residual,0.),seen)
    errors=(pred-residual).square()
    if method=='PMAE':
        count=obs.sum(0)
        return ((errors*obs).sum(0)/count.clamp_min(1))[count>0].mean()
    return (errors*masked).sum()/masked.sum().clamp_min(1) + (errors*seen).sum()/seen.sum().clamp_min(1)

def predict_queries(model,ds,queries):
    model.eval()
    groups=[]
    for b,t,genes in queries:
        for r in range(3):
            rows=(b*3+r)*NGENES+genes
            groups.append((rows,int(np.where(rotations()[r]==t)[0][0])))
    x=ds.values[np.concatenate([g[0] for g in groups])]
    w=ds.weights[np.concatenate([g[0] for g in groups])]
    pos=tensor(np.concatenate([np.full(len(ix),j,dtype='int64') for ix,j in groups]),ds.device)
    seen=w>0
    seen.scatter_(1,pos[:,None],False)
    c=center(x,w,seen)
    assert torch.all(seen.any(1))
    residual=torch.where(seen,x-c,0.)
    parts=[]
    with torch.no_grad():
        for i in range(0,len(x),2048):
            sl=slice(i,i+2048)
            p=model.infer(residual[sl],seen[sl]) if isinstance(model,TabINR) else model(residual[sl],seen[sl])
            parts.append((p.gather(1,pos[sl,None])+c[sl]).flatten()*SCALE)
    pred=torch.cat(parts).cpu().numpy()
    prior=(c*SCALE).flatten().cpu().numpy()
    result=[]
    at=0
    for _,_,genes in queries:
        n=len(genes)*3
        result.append((pred[at:at+n].reshape(3,-1).mean(0),prior[at:at+n].reshape(3,-1).mean(0)))
        at+=n
    return result

def run_fold(method,f):
    dest=ROOT/'predictions'/method/(f.name+'.npz')
    out=HERE/'runs'/method/f.name
    receipt=out/'receipt.json'
    if receipt.exists() and dest.exists():
        prev=json.loads(receipt.read_text())
        valid=method=='TabINR' or prev.get('reference_revision')==2
        extend=prev['stop_reason']=='epoch_cap' and prev['epochs']<int(os.environ.get('IMPUTE_EPOCH_CAP','500'))
        replay=os.environ.get('IMPUTE_REPLAY_OFFGRID')=='1' and not prev.get('extra_epoch100_check')
        if valid and not extend and not replay: return
    out.mkdir(parents=True,exist_ok=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED); np.random.seed(SEED)
    ds=Tables(f,device)
    model=TabINR(ds.num_rows) if method=='TabINR' else (ReMasker() if method=='ReMasker' else PMAE())
    model=model.to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    # Each raw (batch, gene) row is visited exactly once per epoch; the role orientation
    # cycles each epoch so every observed row embedding is fitted once in three epochs.
    raw_rows=len(ds.batches)*NGENES
    batch_size=512
    queries=ds.validate_queries()
    target_val=np.concatenate([ds.val[b,t,genes] for b,t,genes in queries])
    assert np.isfinite(target_val).all()
    best=np.inf; current_ref=np.inf; best_weights=None; best_epoch=0; plateau_from=0
    history=[]
    cap=int(os.environ.get('IMPUTE_EPOCH_CAP','500'))
    reason='epoch_cap'
    for epoch in range(1,cap+1):
        model.train()
        total=0.
        order=torch.randperm(raw_rows,device=device)
        for ix in order.split(batch_size):
            batch=ix//NGENES; gene=ix%NGENES; role=(gene+epoch)%3
            row=(batch*3+role)*NGENES+gene
            optim.zero_grad(set_to_none=True)
            loss=fit_objective(method,model,ds,row)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optim.step()
            total+=loss.item()*len(ix)
        train=total/raw_rows*SCALE**2
        # Inspect every 3 epochs, after a full traversal of all cyclic orientations.
        if epoch%3==0 or epoch in (1,100,cap):
            out_val=predict_queries(model,ds,queries)
            val=float(np.mean((np.concatenate([p for p,_ in out_val])-target_val)**2))
            if not np.isfinite(val): raise ValueError((f,epoch,val))
            if val<best:
                best_epoch,best,best_weights=epoch,val,copy.deepcopy(model.state_dict())
            if val<current_ref*(1-.003):
                plateau_from,current_ref=epoch,val
            if epoch>=15 and epoch-plateau_from>=15: reason='validation_plateau'
        else:
            val=None
        history.append(dict(epoch=epoch,train_loss=train,validation_loss=val))
        if reason=='validation_plateau': break
    model.load_state_dict(best_weights)
    targetq=[(b,ds.target,np.arange(NGENES)) for b in range(len(ds.batches))]
    pairs=predict_queries(model,ds,targetq)
    effects=np.asarray([p for p,_ in pairs],dtype='float32')
    assert effects.shape==(len(ds.batches),NGENES) and np.isfinite(effects).all()
    np.savez_compressed(dest,pred=effects,batches=ds.batches)
    if method=='ReMasker':
        direct=ROOT/'predictions'/'ImputerContextMean'
        direct.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(direct/(f.name+'.npz'),pred=np.stack([c for _,c in pairs]),batches=ds.batches)
    with (out/'history.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    torch.save({'model':best_weights,'epoch':best_epoch},out/'best.pt')
    receipt.write_text(json.dumps(dict(method=method,fold=f.name,best_epoch=best_epoch,epochs=len(history),
        stop_reason=reason,validation_loss=best,trainable_parameters=sum(x.numel() for x in model.parameters()),
        validation_readouts=160,seed=SEED,extra_epoch100_check=True,reference_revision=2,target_single_train=int(ds.nt[:,ds.target].sum()),
        target_single_val=int(ds.nv[:,ds.target].sum()),input_sha256=hashlib.sha256((f/'train.npz').read_bytes()).hexdigest(),
        prediction_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2))
    print(method,f.name,len(history),reason,best_epoch,round(best,6),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['TabINR','ReMasker','PMAE'])
    parser.add_argument('--fold',action='append')
    args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    for f in sorted(DATA.iterdir()):
        if f.is_dir() and (not args.fold or f.name in args.fold):
            run_fold(args.method,f)



