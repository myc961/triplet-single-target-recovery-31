"""Windows inference port of the official MapPFN MMDiT with original EMA arrays.

Array offsets follow Equinox pytree declaration order in map_pfn/models/{map_pfn,mmdit}.
Only the fixed-step ODE solver, deterministic measured-cell sampling, and feature
partition are task adaptations. Only the training portion forms the context.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

P=Path(__file__).resolve().parent
ROOT=P.parent
UPSTREAM=ROOT.parent/"zero_round_1/pfn"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

class MapPFN:
    def __init__(self, device=DEVICE):
        self.device=device
        # Official dictionary serializes sorted keys; the first leaf is EMA count.
        with (UPSTREAM/"mappfn-base.ckpt").open("rb") as fp:
            self.w=[torch.as_tensor(np.load(fp,allow_pickle=False),device=device) for _ in range(77)]
        assert int(self.w[0])==401605 and self.w[30].shape==(8,768,256)
        self.w[0]=None

    def context(self, controls, treated, labels, label_only=False):
        # controls: W*S*G, treated: W*K*S*G, labels: (K+1)*50.
        # When label_only, slots 0..2 enter only the treatment projection.
        w=self.w
        linear=w[68][:,3:] if label_only else w[68]
        k=treated.shape[1]
        c0=F.linear(controls,linear,w[69])+w[72]+w[75][k]+w[76]
        c1=F.linear(treated,linear,w[69])+w[73]+w[75][:k][None,:,None,:]
        c=torch.cat((c0,c1.flatten(1,2)),dim=1)
        t=F.linear(labels,w[70],w[71])+w[74]+w[75][:k+1]
        t=t.clone()
        t[-1]+=w[76]
        return c,t[None].expand(c.shape[0],-1,-1)

    def velocity(self,x,c,t,step):
        w=self.w
        def linear(a,i,l=None,bias=True):
            ww=w[i] if l is None else w[i][l]
            bb=(w[i+1] if l is None else w[i+1][l]) if bias else None
            return F.linear(a,ww,bb)
        n=torch.cat((w[1][None].expand(x.shape[0],-1,-1),x),dim=1)
        streams=[linear(n,2)+w[10],linear(c,6)+w[11],linear(t,8)+w[12]]
        lens=[z.shape[1] for z in streams]
        tp=step*w[13]
        emb=linear(F.gelu(linear(torch.cat((tp.sin(),tp.cos())),14),approximate="tanh"),16)
        for l in range(8):
            qs=[];ks=[];vs=[]
            for j,z in enumerate(streams):
                scale,bias=linear(emb,39+2*j,l).chunk(2)
                zz=F.layer_norm(z,(256,),w[18+j*2][l],w[19+j*2][l],1e-5)
                q,k,v=linear(zz*(1+scale)+bias,30+j,l,bias=False).view(*z.shape[:2],3,4,64).unbind(2)
                qs.append(q);ks.append(k);vs.append(v)
            q,k,v=(torch.cat(a,dim=1) for a in (qs,ks,vs))
            def rms(z,start):
                z=z.float()
                return (z*torch.rsqrt((z*z).mean(-1,keepdim=True)+1e-8))*w[start][l]+w[start+1][l]
            q=rms(q,51);k=rms(k,53)
            seq=q.shape[1]
            pad=(-seq)%64
            q,k,v=[F.pad(a.transpose(1,2),(0,0,0,pad)).to(torch.bfloat16) for a in (q,k,v)]
            att=F.scaled_dot_product_attention(q,k,v).transpose(1,2)[:,:seq].reshape(x.shape[0],seq,256).to(c.dtype)
            outs=att.split(lens,dim=1)
            nexts=[]
            for j,z in enumerate(streams):
                z=z+linear(outs[j],33+2*j,l)
                scale,bias=linear(emb,45+2*j,l).chunk(2)
                zz=F.layer_norm(z,(256,),w[24+j*2][l],w[25+j*2][l],1e-5)
                zz=linear(zz*(1+scale)+bias,55+4*j,l)
                nexts.append(z+linear(F.gelu(zz,approximate="tanh"),57+4*j,l))
            streams=nexts
        return linear(streams[0][:,8:],4)

    def generate(self,c,t,noise,steps=8):
        w=self.w
        original=noise.shape[0]
        c=torch.cat([c,w[67].expand_as(c)],dim=0)
        t=torch.cat([t,w[67].expand_as(t)],dim=0)
        x=noise
        # Explicit midpoint, classifier-free guidance 2. Fixed grid across folds.
        def rhs(z,u):
            a=self.velocity(torch.cat((z,z),dim=0),c,t,u)
            return 2*a[:original]-a[original:]
        for i in range(steps):
            mid=x+(0.5/steps)*rhs(x,i/steps)
            x=x+rhs(mid,(i+0.5)/steps)/steps
        return x

def windows(genes,atoms):
    lower={s.lower():i for i,s in enumerate(genes)}
    anchors=[lower.get(a.lower()) for a in atoms]
    mode="measured" if all(i is not None for i in anchors) else "labels_only"
    if mode=="labels_only" and any(i is not None for i in anchors):
        raise ValueError("Partially measured target anchors require explicit treatment")
    pool=np.array([i for i in range(len(genes)) if i not in anchors])
    windows=[]; valid=[]
    for pos in range(0,len(pool),47):
        vals=pool[pos:pos+47]
        real=len(vals)
        if real<47:
            vals=np.concatenate([vals,pool[:47-real]])
        full=np.r_[anchors,vals].astype(int) if mode=="measured" else vals
        windows.append(full);valid.append(real)
    return mode,np.array(windows),valid,anchors,pool

def run(f,model,out,subset=4,steps=8):
    d=np.load(f)
    a=list(d["atoms"]); q=1<<a.index(str(d["target"])); genes=d["genes"]; batchnames=d["batches"]
    mode,wins,valid,anchors,pool=windows(genes,a)
    cd=np.load(f.parent/"cells.npz")
    x=cd["X_train"];codes=cd["code_train"];bs=cd["batch_train"]
    if not np.any(codes == q):
        raise ValueError("The scored target has no training data")
    seed=int.from_bytes(hashlib.sha256(f.parent.name.encode()).digest()[:4],"little")
    rng=np.random.default_rng(seed)
    results=[]
    for b in range(len(batchnames)):
        conditions=[c for c in range(1,8) if np.any((bs==b)&(codes==c))]
        labels=np.zeros((len(conditions)+1,50),np.float32)
        for row,code in enumerate(conditions+[q]):
            labels[row,:3]=[int(bool(code&(1<<i))) for i in range(3)]
        ys=[]
        for code in [0]+conditions:
            indices=np.flatnonzero((bs==b)&(codes==code))
            pick=rng.choice(indices,16,replace=len(indices)<16)
            ys.append(x[pick])
        observed=np.stack(ys)
        groundcontrol=d["mu_train"][b,0]
        # Seeded antithetic normal noise. No central bias fitted from data.
        noise=rng.normal(size=(len(wins),16,50)).astype("float32")
        noise=np.concatenate((noise,-noise),axis=1)
        gp=lambda arr:torch.as_tensor(np.ascontiguousarray(arr),device=model.device,dtype=torch.float32)
        output=[]
        with torch.inference_mode(),torch.autocast(device_type=model.device, dtype=torch.bfloat16,enabled=model.device=="cuda"):
            for offset in range(0,len(wins),subset):
                block=wins[offset:offset+subset]
                raw=gp(np.transpose(observed[:,:,block],(2,0,1,3)))
                c,t=model.context(raw[:,0],raw[:,1:],gp(labels),label_only=mode=="labels_only")
                pred=model.generate(c,t,gp(noise[offset:offset+len(block)]),steps=steps).float().mean(1)
                output.extend(pred.cpu().numpy())
        post_mean=np.zeros(len(genes),dtype="float32")
        for i,v in enumerate(valid):
            post_mean[pool[i*47:i*47+v]]=output[i][3:3+v]
        if mode=="measured":
            post_mean[anchors]=np.asarray(output)[:,:3].mean(0)
        results.append(post_mean-groundcontrol)
    results=np.asarray(results)
    assert np.isfinite(results).all()
    np.savez_compressed(out/(f.parent.name+".npz"),pred=results,batches=batchnames)
    print(f.parent.name,mode,len(batchnames),float(np.abs(results).mean()),flush=True)

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=MapPFN()
    out=ROOT/"predictions"/"MapPFN";out.mkdir(exist_ok=True,parents=True)
    # Process a sparse and dense batch count early, preserving the same solver for all.
    for f in sorted((ROOT/"data").glob("*/train.npz")):
        if (out/(f.parent.name+".npz")).exists():continue
        run(f,model,out,subset=12)
if __name__=="__main__":
    main()
