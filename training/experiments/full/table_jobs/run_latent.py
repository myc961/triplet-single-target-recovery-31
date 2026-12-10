from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT.parents[2]
UPSTREAM=Path(os.environ.get("TRIPLET_SOURCES", BASE/"upstream")).resolve()
os.environ["TRIPLET_PANEL"]=str(ROOT)
os.environ["TRIPLET_OUTPUT"]=str(HERE)
os.environ["TRIPLET_UPSTREAM"]=str(UPSTREAM/"LatentAdditive")
for key in ("TORCH_HOME","CUDA_CACHE_PATH","MPLCONFIGDIR"):
    directory=HERE/"cache"/key
    directory.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(directory)
sys.path.insert(0,str(BASE/"training"))
# Use the same author modules that the zero-measurement comparison used.
# The public reader expects 'LatentAdditive' under UPSTREAM, so load its adapter
# in this namespace with only the upstream location adjusted.
upstream=UPSTREAM/"LatentAdditive"/"src/perturbench/modelcore"
upstream_file=BASE/"training/perturbench_adapter.py"
text=upstream_file.read_text(encoding="utf-8")
old="src = UPSTREAM/'LatentAdditive/src/perturbench/modelcore'"
assert text.count(old)==1
scope={}
scope["__name__"]="full_latent_upstream"
text=text.replace(old,"src = __import__('pathlib').Path("+repr(str(upstream))+")")
exec(compile(text,str(upstream_file),"exec"),scope)
LatentAdditive=scope["scope"]["LatentAdditive"]
SEED=1905

def read_cells(path,role):
    x=np.asarray(path[f"X_{role}"],dtype=np.float32)
    codes=np.asarray(path[f"code_{role}"],dtype=np.int64)
    batches=np.asarray(path[f"batch_{role}"],dtype=np.int64)
    return x,codes,batches

def sha(path):
    with path.open("rb") as source:
        h=hashlib.sha256()
        for block in iter(lambda:source.read(4*1024**2),b""):h.update(block)
    return h.hexdigest()

def train(fold,device):
    folder=HERE/"fits/LatentAdditive"/fold.name
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"receipt.json"
    pred_path=HERE/"predictions/LatentAdditive"/(fold.name+".npz")
    if receipt.exists() and pred_path.exists():return
    pred_path.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with np.load(fold/"train.npz") as info:
        batches=info["batches"].astype(str)
        hid=1<<list(info["atoms"]).index(str(info["target"]))
    with np.load(fold/"cells.npz") as cells:
        x,c,b=read_cells(cells,"train")
        xv,cv,bv=read_cells(cells,"val")
        assert all("test" not in key for key in cells.files)
    assert (c==hid).any() and (cv==hid).any()
    nb=len(batches)
    masks=1<<np.arange(3)
    controls=[np.flatnonzero((c==0)&(b==i)) for i in range(nb)]
    assert all(len(arr) for arr in controls)
    y=torch.tensor(x,device=device)
    val=torch.tensor(xv,device=device)
    code=(c[:,None]&masks[None,:])!=0
    valcode=(cv[:,None]&masks[None,:])!=0
    dose=torch.tensor(code,dtype=torch.float32,device=device)
    valdose=torch.tensor(valcode,dtype=torch.float32,device=device)
    one_hot=np.eye(nb,dtype=np.float32)
    batch=torch.tensor(one_hot[b],device=device)
    valbatch=torch.tensor(one_hot[bv],device=device)
    def refs(rows,indices,generator):
        paired=np.empty(len(rows),dtype=np.int64)
        for k,control in enumerate(controls):
            valid=indices[rows]==k
            paired[valid]=generator.choice(control,size=int(valid.sum()))
        return paired
    rng=np.random.default_rng(SEED)
    vr=refs(np.arange(len(xv)),bv,np.random.default_rng(SEED+1))
    torch.manual_seed(SEED)
    network=LatentAdditive(n_genes=x.shape[1],n_perts=3,transform=None,context={"batch_count":nb},evaluation=None,
                           n_layers=2,encoder_width=128,decoder_width=128,latent_dim=32,softplus_output=False,
                           inject_covariates_encoder=True,inject_covariates_decoder=True,dropout=0.1).to(device)
    opt=torch.optim.Adam(network.parameters(),lr=0.0003,weight_decay=1e-8)
    batch_size=128
    best=float("inf")
    meaningful=float("inf")
    best_epoch=last=0
    best_state=None
    schedule=500
    patience=50
    with (folder/"history.csv").open("w",newline="",encoding="utf8") as handle:
        writer=csv.writer(handle)
        writer.writerow(["epoch","train_mse","validation_mse","target_validation_mse"])
        for e in range(1,schedule+1):
            network.train()
            train_total=0.
            order=rng.permutation(len(x))
            for st in range(0,len(order),batch_size):
                row=order[st:st+batch_size]
                estimate=network(y[refs(row,b,rng)],dose[row],{"batch":batch[row]})
                loss=network.decoder.reconstruction_loss(estimate,y[row])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                train_total+=float(loss.detach())*len(row)
            network.eval()
            validation_sum=target_validation_sum=0.
            with torch.inference_mode():
                for st in range(0,len(xv),batch_size):
                    vrows=slice(st,st+batch_size)
                    vp=network(y[vr[vrows]],valdose[vrows],{"batch":valbatch[vrows]})
                    losses=(vp-val[vrows]).square().sum(-1)
                    validation_sum+=float(losses.sum())
                    target_validation_sum+=float(losses[cv[vrows]==hid].sum())
            vl=validation_sum/len(xv)/x.shape[1]
            tl=target_validation_sum/int((cv==hid).sum())/x.shape[1]
            tr=train_total/len(x)/x.shape[1]
            if not all(map(math.isfinite,(vl,tl,tr))):raise ValueError("Nonfinite reconstruction error")
            writer.writerow([e,tr,vl,tl])
            handle.flush()
            if vl<best:
                best=vl
                best_epoch=e
                best_state=copy.deepcopy(network.state_dict())
            if vl<meaningful*(1-.002):
                meaningful=vl
                last=e
            if e>=5 and e-last>=patience: break
    assert best_state is not None
    network.load_state_dict(best_state)
    torch.save({"weights":best_state,"epoch":best_epoch,"validation_mse_per_gene":best},folder/"best.pt")
    network.eval()
    effects=[]
    with torch.inference_mode():
        for k,ctl in enumerate(controls):
            chunks=[]
            for l in range(0,len(ctl),256):
                ix=ctl[l:l+256]
                query=torch.as_tensor(np.broadcast_to((hid&masks)!=0,(len(ix),3)).copy(),dtype=torch.float32,device=device)
                chunks.append(network(y[ix],query,{"batch":batch[ix]}).cpu().numpy())
            effects.append(np.concatenate(chunks).mean(axis=0,dtype=np.float64)-x[ctl].mean(axis=0,dtype=np.float64))
    pred=np.stack(effects)
    assert pred.shape==(nb,x.shape[1]) and np.isfinite(pred).all()
    stage=pred_path.with_suffix(".temp.npz")
    np.savez_compressed(stage,pred=pred,batches=batches)
    stage.replace(pred_path)
    meta=dict(method="LatentAdditive",fold=fold.name,seed=SEED,device=device,
          train_singleton_target=int((c==hid).sum()),val_singleton_target=int((cv==hid).sum()),
          best_epoch=best_epoch,epochs=e,best_val_mse=best,n_genes=x.shape[1],max_epochs=schedule,
          stop_reason="validation_plateau" if e-last>=patience else "maximum_epochs",
          pred_sha256=sha(pred_path),train_input_sha256=sha(fold/"cells.npz"),
          elapsed_seconds=time.monotonic()-start)
    receipt.write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf8")
    print(f"{fold.name} {e=} {best_epoch=} val={best:.6f} elapsed={meta['elapsed_seconds']:.1f}",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--fold")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data=sorted((ROOT/"data").glob("*/cells.npz"))
    assert data
    for path in data:
        if not args.fold or path.parent.name==args.fold:train(path.parent,args.device)
