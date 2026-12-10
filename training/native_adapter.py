import os, sys, random, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from runtime import PANEL as PUBLIC, HERE, UPSTREAM
from benchdata import get_case, write_json
_config = json.loads((HERE / "native_config.json").read_text())
CFG = _config["cradle"]
CFG_SAM = _config["sams"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(n)


class Dataset:
    def __init__(self,key,budget,out):
        self.case=get_case(key,budget)
        c=self.case;self.atoms=c["atoms"];self.target=c["target"];self.X=c["X"]
        self.train=c["train"];self.validation=c["val"];self.other_test=np.empty(0,np.int64)
        self.conditions=c["obs"].condition.to_numpy();self.batches=c["obs"].batch.to_numpy()
        self.nt=self.train[self.conditions[self.train]=="control"]
        self.batch_names=sorted(set(self.batches[self.train]))
        self.path=out;self.conditions=np.asarray(self.conditions)
        source=Path(json.loads((PUBLIC/"protocol/frozen.json").read_text("utf8"))[key]["source"])
        self.source=source
        # Only fitting/validation RNA rows enter this object. Mask excluded rows including all test cells.
        panel=c["panel"];kept=np.r_[self.train,self.validation]
        original=sp.load_npz(source/"raw_counts.npz").tocsr()
        raw=original[kept][:,panel].tocsr()
        self.fractions=np.zeros(len(self.X));self.fractions[kept]=np.asarray(raw.sum(1)).ravel()/np.asarray(original[kept].sum(1)).ravel()
        coo=raw.tocoo()
        self.raw=sp.csr_matrix((coo.data,(kept[coo.row],coo.col)),shape=self.X.shape)
        self.library=np.asarray(self.raw.sum(1)).ravel()
        self.D=np.load(source/"dosage.npy");self.qc=np.load(source/"qc.npy")
        self.factual=self.train[self.D[self.train].sum(1)>0]
        self.val_factual=self.validation[self.D[self.validation].sum(1)>0]
        lx=self.raw[self.train].astype(np.float64);lx.data=np.log1p(lx.data)
        m=np.asarray(lx.mean(0)).ravel();sq=np.asarray(lx.power(2).mean(0)).ravel()
        np.savez(out/"normalization.npz",mean=m.astype(np.float32),std=np.maximum(np.sqrt(np.maximum(sq-m*m,0)),.001).astype(np.float32))
        assert np.max(np.abs(np.log1p(raw[:16].toarray()*10000./(self.library[kept[:16]]/self.fractions[kept[:16]])[:,None])-self.X[kept[:16]]))<1e-5
        quality=self.qc[:,0].astype(int);gen=np.random.default_rng(7100);lookup={};cfrows={}
        self.cf=np.zeros(self.X.shape,np.float32)
        for (cond,batch),group in c["obs"].iloc[self.train].groupby(["condition","batch"],sort=True):
            indices=group.index.to_numpy()
            for q in [0,1]:
                rows=indices[quality[indices]==q]
                if len(rows):
                    rows=gen.choice(rows,size=min(50,len(rows)),replace=False)
                    lookup[(cond,batch,q)]=np.sort(self.raw[rows].toarray(),axis=0)[(len(rows)-1)//2]
                    cfrows[str((cond,batch,q))]=rows.tolist()
        for i in kept:
            k=(self.conditions[i],self.batches[i],1-quality[i])
            if k in lookup:self.cf[i]=lookup[k]
        write_json(out/"counterfactual_train_sources.json",cfrows)
    def tensor(self,x): return torch.as_tensor(np.array(x,copy=True),dtype=torch.float32,device=DEVICE)


class Sams:
    def __init__(self,d):
        sys.path.insert(0,str(UPSTREAM/"SAMS-VAE"))
        from sams_vae.models.sams_vae import SAMSVAEModel,SAMSVAECorrelatedNormalGuide,SAMSVAE_ELBOLossModule
        from sams_vae.data.utils.perturbation_datamodule import ObservationNormalizationStatistics
        st=np.load(d.path/"normalization.npz");stat=ObservationNormalizationStatistics(log_x_mean=d.tensor(st["mean"]),log_x_std=d.tensor(st["std"]))
        m=CFG_SAM["model"]; dims=dict(n_latent=m["n_latent"],n_treatments=len(d.atoms),n_phenos=d.X.shape[1])
        self.model=SAMSVAEModel(**dims,mask_prior_prob=m["mask_prior"],embedding_prior_scale=1.,likelihood_key=m["likelihood"],decoder_n_layers=1,decoder_n_hidden=m["hidden"])
        self.guide=SAMSVAECorrelatedNormalGuide(**dims,basal_encoder_n_layers=1,basal_encoder_n_hidden=m["hidden"],basal_encoder_input_normalization="log_standardize",embedding_encoder_n_layers=m["embedding_layers"],embedding_encoder_n_hidden=m["hidden"],mean_field_encoder=False,x_normalization_stats=stat)
        self.net=SAMSVAE_ELBOLossModule(self.model,self.guide).to(DEVICE);self.data=d
        self.counts={k:d.tensor((d.D[ix]!=0).sum(0)) for k,ix in [("train",d.train),("validation",d.validation)]}
    def loss(self,rows,split="train"):
        d=self.data
        return self.net.loss(X=d.tensor(d.raw[rows].toarray()),D=d.tensor(d.D[rows]),D_obs_counts=self.counts[split],condition_values={"library_size":d.tensor(d.library[rows])},n_particles=5)
    @torch.no_grad()
    def samples(self):
        d=self.data;seed(19101);D=torch.zeros(2,len(d.atoms),device=DEVICE);D[0,d.atoms.index(d.target)]=1;out=[]
        for _ in range(50):
            _,post=self.guide(n_particles=50);post["z_basal"]=torch.randn(50,1,200,device=DEVICE).expand(50,2,-1)
            post["library_size"]=torch.full((2,),10000.,device=DEVICE)
            _,s=self.model(D=D,condition_values=post,n_particles=50);x=s["x"];out.append(torch.log1p(x*10000./x.sum(-1,keepdim=True)).cpu().numpy())
        x=np.concatenate(out);return {d.target:x[:,0],"control":x[:,1]}


def native_effects(b,d,method):
    b.net.eval()
    samples=b.samples() if method=="SAMS-VAE" else b.predict()[1]
    effects={}
    for batch in d.batch_names:
        ref=d.nt[d.batches[d.nt]==batch];n=len(samples[d.target])
        # GSE900 normalized full RNA before the panel projection. Calibrate selected
        # count draws to that scale using only observed same-batch TRAIN NT coverage.
        fraction=np.random.default_rng(19101).choice(d.fractions[ref],size=n,replace=True)
        def mean(x):
            if np.all(fraction==1):return np.asarray(x,dtype=np.float64).mean(0)
            return np.log1p(np.expm1(x.astype(np.float64))*fraction[:,None]).mean(0)
        effects[batch]=mean(samples[d.target])-mean(samples["control"])
    return effects
