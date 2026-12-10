"""Original scDisInFact dataset, two-phase native optimizer and predict_counts."""
from environment import UPSTREAM, PUBLIC, OUT
import os
from long_control import progress, stopping_rule, import_or_resume, halt_unconverged, draw_curve
from training_utils import freeze_protocol, reconcile_checkpoint, read, restore, rng, finish, record_checkpoint, signature
import random
import sys,json,subprocess,time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from benchdata import CASES,BUDGETS,get_case,save_eval,write_json,digest
SRC=UPSTREAM/"scDisInFact";sys.path.insert(0,str(SRC))
from scDisInFact.model import create_scdisinfact_dataset,scdisinfact
from scDisInFact.loss_function import NB

def fit(key,budget):
    out=OUT/"scDisInFact"/key/budget
    if (out/"final_complete.json").exists():return
    out.mkdir(parents=True,exist_ok=True);random.seed(0);np.random.seed(0);torch.manual_seed(0);c=get_case(key,budget);tr,va=c["train"],c["val"];kept=np.r_[tr,va]
    frozen=json.loads((PUBLIC/"protocol/frozen.json").read_text("utf8"))[key]
    src=Path(frozen["source"]);atoms=c["atoms"];panel=c["panel"]
    orig=sp.load_npz(src/"raw_counts.npz").tocsr()[kept];lib=np.asarray(orig.sum(1)).ravel();raw=orig[:,panel].tocsr();del orig
    t=raw[:len(tr)];v=raw[len(tr):];lookup=np.full(len(c["X"]),-1,int);lookup[kept]=np.arange(len(kept))
    obs=c["obs"].copy()
    for j,g in enumerate(atoms):
        obs[g]=np.where(np.load(src/"dosage.npy")[:,j]>0,"on","off")
    meta=obs.iloc[tr].copy().reset_index(drop=True)
    data=create_scdisinfact_dataset(t,meta,atoms,"batch")
    size=max(2,min(32,128//len(data["datasets"])))
    mod=scdisinfact(data_dict=data,Ks=[8]+[4]*len(atoms),batch_size=size,interval=10,lr=.0005,seed=0,device=torch.device("cuda"))
    # Official train_model's diagnostic 'test_loaders' are samples of TRAIN. Replace
    # diagnostics with an explicit frozen-validation native NB reconstruction score.
    mod.test_loaders=[]
    native_loss=mod.loss;epoch_values=[]
    def tracked(*args,**kwargs):
        parts=native_loss(*args,**kwargs)
        recon,kc,kd,mc,md,cl,gl=parts
        w=mod.lambs
        objective=(recon+w["mmd_comm"]*mc+w["kl_comm"]*kc if len(epoch_values)%2==0 else recon+w["mmd_diff"]*md+w["class"]*cl+w["kl_diff"]*kd+w["gl"]*gl)
        epoch_values.append((float(recon.detach()),float(objective.detach())))
        return parts
    mod.loss=tracked
    batches=data["matching_dict"]["batch_name"]
    bval=torch.LongTensor(pd.Categorical(obs.iloc[va].batch,categories=batches).codes.copy())[:,None]
    def vl():
        nll=0.
        with torch.no_grad():
            for ii in np.array_split(np.arange(len(va)),int(np.ceil(len(va)/128))):
                x=v[ii].toarray();size_factor=x.sum(1,keepdims=True)/100.
                xnorm=torch.tensor(data["scaler"].transform(np.log1p(x/size_factor)),dtype=torch.float32)
                inf=mod.inference(xnorm,bval[ii],clamp_comm=.01,clamp_diff=.01)
                gen=mod.generative(z_c=inf["mu_c"],z_d=inf["mu_d"],batch_ids=bval[ii])
                criterion=NB(theta=gen["theta"],scale_factor=torch.tensor(size_factor,dtype=torch.float32,device="cuda"),device=torch.device("cuda"))
                nll+=len(ii)*float(criterion.loss(y_true=torch.tensor(x,dtype=torch.float32,device="cuda"),y_pred=gen["mu"]))
        return nll/len(va)
    commit=subprocess.check_output(["git","-C",str(SRC),"rev-parse","HEAD"],text=True).strip()
    cfg=dict(source="https://github.com/ZhangLabGT/scDisInFact",commit=commit,source_file_sha256=digest(SRC/"scDisInFact/model.py"),seed=0,fixed_split_sha256=frozen["row_hash"],method="scDisInFact",case=key,budget=budget,genes=len(panel),selection=stopping_rule("scDisInFact"),source_example="One native train_model(nepochs=0) complete epoch per call",device="cuda",adapter_sha256=digest(Path(__file__)),batch_per_condition=size,training="Original train_model has inclusive epoch range; train_model(nepochs=0) per loop performs one full native epoch of zipped stratified TRAIN loaders. Original two optimizers phases and all penalties retained. Selection by fixed-val native NB reconstruction per gene using deterministic latent means; track native train reconstruction. TRAIN-only original total100 log/scaler normalization.",design="Separate binary factor per measured target (on/off), measured batch. Shared8 +4 latent per binary attribute; identical frozen 2000 genes. Original predict_counts re-encodes matched TRAIN controls and applies TRAIN-derived conditional centroids. Output count means projected to benchmark log1pTP10K with TRAIN-control full/panel coverage.",official_native_prediction="scdisinfact.predict_counts")
    assert len(atoms)==3 and len(panel)==2000 and not obs.condition.iloc[va].eq(c["target"]).any()
    fp=freeze_protocol(out,cfg)
    st=dict(step=0,epoch=0,best=float("inf"),best_step=0,seconds=0.)
    hist=[]
    ck=import_or_resume(out,"scDisInFact",key,budget,fp)
    if ck:
        mod.load_state_dict(ck["model"]);mod.opt.load_state_dict(ck["optimizer"])
        restore(ck["rng"]);st=ck["state"];hist=ck["history"]
    previous=st["seconds"];t0=time.monotonic()
    cap=int(os.environ.get("VAE_MAX_UNITS","2000"))
    while not progress("scDisInFact",hist)["converged"]:
        if st["epoch"]>=cap:
            halt_unconverged("scDisInFact",out,hist)
        epoch=st["epoch"]+1
        epoch_values.clear();mod.train_model(nepochs=0,recon_loss="NB")
        assert epoch_values and len(epoch_values)%2==0
        mod.eval()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(9301);val=vl()
        assert np.isfinite(val) and np.isfinite(epoch_values).all()
        st.update(step=st["step"]+len(epoch_values),epoch=epoch,seconds=previous+time.monotonic()-t0)
        improved=val<st["best"]
        if improved:st.update(best=val,best_step=st["step"],best_epoch=epoch)
        paired=np.asarray(epoch_values)
        hist.append(dict(step=st["step"],epoch=epoch,train_loss=paired[:,1].mean(),train_reconstruction=paired[:,0].mean(),train_common_objective=paired[::2,1].mean(),train_diff_objective=paired[1::2,1].mean(),validation_loss=val,seconds=st["seconds"]))
        record_checkpoint(out,mod,mod.opt,st,hist,fp,improved)
        print("EPOCH",epoch,val,flush=True)
    continued=(out/"continuation_audit.json").is_file()
    write_json(out/"training_complete.json",dict(converged=True,continued=continued,provenance="continued" if continued else "new",method="scDisInFact",case=key,budget=budget,completed_epochs=st["epoch"],completed_steps=st["step"],best_epoch=st["best_epoch"],best_step=st["best_step"],best_sha256=digest(out/"best.pt"),last_sha256=digest(out/"last.pt"),stop_reason="validation_plateau",convergence=progress("scDisInFact",hist),selection_used_test=False,reused=False))
    ck=torch.load(out/"best.pt",weights_only=False,map_location="cuda");mod.load_state_dict(ck["model"]);mod.eval()
    preds={}
    for b in batches:
        nt=tr[(obs.batch.iloc[tr].to_numpy()==b)&(obs.condition.iloc[tr].to_numpy()=="control")]
        ii=lookup[nt];x=raw[ii].toarray();cm=obs.iloc[nt].copy();fraction=x.sum(1)/lib[ii];means=[]
        for activate in [False,True]:
            levels=["on" if activate and a==c["target"] else "off" for a in atoms]
            pp=mod.predict_counts(input_counts=x,meta_cells=cm,condition_keys=atoms,batch_key="batch",predict_conds=levels,predict_batch=None)
            pp=np.asarray(pp,dtype=np.float64)
            means.append(np.log1p(10000*pp/np.maximum(pp.sum(1),1e-12)[:,None]*fraction[:,None]).mean(0))
        preds[str(b)]=means[1]-means[0]
    result=save_eval(key,budget,preds,out)
    draw_curve("scDisInFact",out)
    finish(out,result)
