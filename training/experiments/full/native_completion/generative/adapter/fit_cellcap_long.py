"""Fit original CellCapModel to integer counts and experimental perturbation design."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
from environment import UPSTREAM, PUBLIC, OUT
import os
from long_control import progress, stopping_rule, import_or_resume, halt_unconverged, draw_curve
from training_utils import freeze_protocol, reconcile_checkpoint, read, finish, restore, record_checkpoint, signature
from pathlib import Path
import json
import sys
import time
import random
import subprocess
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from benchdata import CASES,BUDGETS,get_case,save_eval,write_json,digest
SOURCE=UPSTREAM/"CellCap"
sys.path.insert(0,str(SOURCE))
from cellcap.model import CellCapModel
from scvi import REGISTRY_KEYS

def run(key,budget):
    out=OUT/"CellCap"/key/budget
    if (out/"final_complete.json").exists():return
    c=get_case(key,budget);out.mkdir(parents=True,exist_ok=True)
    np.random.seed(0);torch.manual_seed(0);random.seed(0)
    frozen=json.loads((PUBLIC/"protocol/frozen.json").read_text("utf8"))[key]
    source=Path(frozen["source"]);tr,va=c["train"],c["val"]
    kept=np.r_[tr,va];original=sp.load_npz(source/"raw_counts.npz").tocsr()[kept]
    raw=original[:,c["panel"]];lib=np.asarray(original.sum(1)).ravel();del original
    ri=np.full(len(c["X"]),-1,int);ri[kept]=np.arange(len(kept))
    batches=sorted(c["obs"].iloc[tr].batch.unique())
    batch=torch.tensor(pd.Categorical(c["obs"].batch,categories=batches).codes.copy(),dtype=torch.long)
    cov=torch.nn.functional.one_hot(batch,len(batches)).float()
    D=torch.tensor(np.load(source/"dosage.npy"),dtype=torch.float32)
    opts=dict(n_input=len(c["genes"]),n_drug=len(c["atoms"]),n_covar=len(batches),n_prog=50,n_latent=10)
    net=CellCapModel(**opts).cpu()
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-5,eps=1e-8)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=30,factor=.6,threshold=0.,threshold_mode="abs",min_lr=0.)
    cfg=dict(method="CellCap",official_url="https://github.com/broadinstitute/CellCap",commit=subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip(),author_model_sha256=digest(SOURCE/"cellcap/model.py"),model_kwargs=opts,device="cpu",precision="float32",intraop_threads=2,selection=stopping_rule("CellCap"),validation_every_epochs=1,seed=0,lr=.001,optimizer="AdamW weight_decay=1e-5 eps=1e-8, scvi validation ELBO ReduceLROnPlateau",source_entrypoint_hash=digest(SOURCE/"cellcap/scvi_module.py"),adapter_sha256=digest(Path(__file__)),case=key,budget=budget,source_row_hash=frozen["row_hash"],inputs="Integer counts on frozen 2000 genes; binary design with no treatment for reporter controls; one-hot measured batch; original NB objective, adversarial loss and 50 response programs. Validation minimum over all fixed validation rows, including target singles.",generation="Same-batch TRAIN controls, matched random basal draws in exact target and control designs. Thirty-two draws per training control; normalize sampled native NB counts by mean full library/panel coverage for each control via observed full vs selected ratio, log1p normalized counts then mean predicted differences.",branches="All architectural components/weights native. Only data interface, fixed splitting, training orchestration and benchmark paired-control projection implemented here.")
    assert len(c["atoms"])==3 and len(c["genes"])==2000 and c["obs"].condition.iloc[va].eq(c["target"]).any()
    fp=freeze_protocol(out,cfg)
    def tensor(rows,dose=None):
        ix=ri[rows];assert (ix>=0).all()
        return {REGISTRY_KEYS.X_KEY:torch.from_numpy(raw[ix].toarray().astype(np.float32)).cpu(),"TARGET_KEY":(D[rows] if dose is None else dose).cpu(),"COVAR_KEY":cov[rows].cpu()}
    def values(rows):
        r=net.forward(tensor(rows))[2]
        rec=r.reconstruction_loss_sum/len(rows)
        kl=r.kl_local_sum/len(rows)
        return r.loss,rec,kl
    st=dict(step=0,epoch=0,best=float("inf"),best_step=0,seconds=0.,bad=0,scheduler=scheduler.state_dict())
    hist=[]
    ck=import_or_resume(out,"CellCap",key,budget,fp)
    if ck:
        net.load_state_dict(ck["model"]);optimizer.load_state_dict(ck["optimizer"]);restore(ck["rng"])
        st=ck["state"];hist=ck["history"];scheduler.load_state_dict(st["scheduler"])
    prior=st["seconds"];t0=time.monotonic()
    valrows=np.random.default_rng(9301).permutation(va)
    valparts=np.array_split(valrows,int(np.ceil(len(va)/128)))
    cap=int(os.environ.get("VAE_MAX_UNITS","3500"))
    while not progress("CellCap",hist)["converged"]:
        if st["epoch"]>=cap:
            halt_unconverged("CellCap",out,hist)
        epoch=st["epoch"]+1
        net.train();acc=0.;rec_acc=0.;order=np.random.permutation(tr);cursor=0
        while cursor<len(order):
            end=min(cursor+128,len(order))
            if len(order)-end==1:end+=1
            ids=order[cursor:end];cursor=end
            optimizer.zero_grad(set_to_none=True);v,rec,_=values(ids);assert torch.isfinite(v)
            v.backward();optimizer.step();acc+=len(ids)*float(v.detach());rec_acc+=len(ids)*float(rec.detach());st["step"]+=1
        net.eval()
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            torch.manual_seed(9301)
            valobj=0.;vrec=0.;vkl=0.
            for ids in valparts:
                loss,rec,kl=values(ids)
                valobj+=len(ids)*float(loss);vrec+=len(ids)*float(rec);vkl+=len(ids)*float(kl)
            valobj/=len(va);vrec/=len(va);vkl/=len(va)
        assert np.isfinite([valobj,vrec,vkl,acc,rec_acc]).all()
        scheduler.step(vrec+vkl)
        st.update(epoch=epoch,seconds=prior+time.monotonic()-t0,scheduler=scheduler.state_dict())
        improved=vrec<st["best"]
        if improved:st.update(best=vrec,best_step=st["step"],best_epoch=epoch,bad=0)
        else:st["bad"]+=1
        hist.append(dict(step=st["step"],epoch=epoch,train_loss=acc/len(tr),train_reconstruction=rec_acc/len(tr),validation_loss=valobj,validation_reconstruction=vrec,validation_elbo=vrec+vkl,lr=optimizer.param_groups[0]["lr"],seconds=st["seconds"]))
        record_checkpoint(out,net,optimizer,st,hist,fp,improved)
        print("EPOCH",epoch,st["step"],vrec,flush=True)

    continued=(out/"continuation_audit.json").is_file()
    write_json(out/"training_complete.json",dict(converged=True,continued=continued,provenance="continued" if continued else "new",method="CellCap",case=key,budget=budget,completed_epochs=st["epoch"],completed_steps=st["step"],best_epoch=st["best_epoch"],best_step=st["best_step"],best_sha256=digest(out/"best.pt"),last_sha256=digest(out/"last.pt"),stop_reason="validation_plateau",convergence=progress("CellCap",hist),selection="minimum native held-out reconstruction",selection_used_test=False,reused=False))
    net.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=False)["model"]);net.eval()
    preds={}
    with torch.no_grad():
        for bn in batches:
            nt=tr[(c["obs"].batch.iloc[tr].to_numpy()==bn)&(c["obs"].condition.iloc[tr].to_numpy()=="control")]
            effect=np.zeros(len(c["genes"]));count=0
            for ix,ids in enumerate(np.array_split(nt,int(np.ceil(len(nt)/64)))):
                cc=tensor(ids);coverage=np.asarray(raw[ri[ids]].sum(1)).ravel()/lib[ri[ids]]
                avg=[]
                for target in [False,True]:
                    rng_seed=19101+ix;torch.manual_seed(rng_seed);total=0.
                    a=torch.zeros((len(ids),len(c["atoms"])))
                    if target:a[:,c["atoms"].index(c["target"])]=1.
                    cc["TARGET_KEY"]=a.cpu()
                    for j in range(32):
                        # Common encoder RNG across arms; NB sampling has a data-dependent RNG draw count.
                        torch.manual_seed(rng_seed+100*j)
                        _,g=net.forward(cc,compute_loss=False)
                        x=g["px"].sample().cpu().numpy().astype(np.float64)
                        total+=np.log1p(x*(10000*coverage/np.maximum(x.sum(1),1))[:,None]).sum(0)
                    avg.append(total/32)
                effect+=avg[1]-avg[0];count+=len(ids)
            preds[bn]=effect/count
    result=save_eval(key,budget,preds,out)
    draw_curve("CellCap",out)
    finish(out,result)
