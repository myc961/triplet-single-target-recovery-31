import sys, types
import numpy as np
import torch
from runtime import UPSTREAM
from native_adapter import CFG as CONFIG, seed
def cradle_imports():
 base=UPSTREAM/'CRADLE-VAE/cradle_vae'
 for name,rel in [('cradle_vae',''),('cradle_vae.models','models'),('cradle_vae.models.cradle_vae','models/cradle_vae'),('cradle_vae.models.cradle_vae.guides','models/cradle_vae/guides'),('cradle_vae.models.utils','models/utils'),('cradle_vae.data','data'),('cradle_vae.data.utils','data/utils')]:
  if name not in sys.modules:m=types.ModuleType(name);m.__path__=[str(base/rel)];sys.modules[name]=m
 from cradle_vae.models.cradle_vae.model import cradle_vae_Model
 from cradle_vae.models.cradle_vae.guides.correlated_normal_guide import cradle_vae_CorrelatedNormalGuide
 from cradle_vae.models.cradle_vae.loss_module import cradle_vae_ELBOLossModule
 from cradle_vae.data.utils.perturbation_datamodule import ObservationNormalizationStatistics
 return cradle_vae_Model,cradle_vae_CorrelatedNormalGuide,cradle_vae_ELBOLossModule,ObservationNormalizationStatistics


class Cradle:
 def __init__(self,d):
  self.data=d;Model,Guide,Loss,Stats=cradle_imports()
  from numeric_compat import install
  from numeric_loss64 import install_instance
  install();cfg=CONFIG['cradle'];stats=np.load(d.path/'normalization.npz');base=dict(n_latent=cfg['latent'],n_treatments=len(d.atoms),n_phenos=d.raw.shape[1],n_qc=1)
  model=Model(**base,mask_prior_prob=cfg['mask_prior'],embedding_prior_scale=1,likelihood_key='library_nb',decoder_n_layers=1,decoder_n_hidden=cfg['hidden'],sum_mode=False)
  guide=Guide(**base,basal_encoder_n_layers=1,basal_encoder_n_hidden=cfg['hidden'],embedding_encoder_n_layers=cfg['embedding_layers'],embedding_encoder_n_hidden=cfg['hidden'],basal_encoder_input_normalization='log_standardize',mean_field_encoder=False,x_normalization_stats=Stats(log_x_mean=torch.as_tensor(stats['mean']),log_x_std=torch.as_tensor(stats['std'])))
  self.net=Loss(model,guide,beta=cfg['beta'],alpha=float(d.qc[d.train].mean())).to('cuda');install_instance(self.net)
  self.counts={};self.qcounts={}
  for split,rows in [('train',d.train),('validation',d.validation),('other_test',d.other_test)]:self.counts[split]=d.tensor((d.D[rows]!=0).sum(0));self.qcounts[split]=d.tensor((d.qc[rows]!=0).sum(0))
 def arguments(self,rows,split):
  d=self.data;return dict(X=d.tensor(d.raw[rows].toarray()),D=d.tensor(d.D[rows]),qc=d.tensor(d.qc[rows]),cfX=d.tensor(d.cf[rows]),D_obs_counts=self.counts[split],qc_obs_counts=self.qcounts[split],condition_values={'library_size':d.tensor(d.library[rows])},n_particles=CONFIG['cradle']['particles'])
 def loss(self,rows,split='train',**kw):
  loss,parts=self.net.loss(**self.arguments(rows,split));return loss,{k:float(v.detach()) for k,v in parts.items()}
 @torch.no_grad()
 def predict(self):
  self.net.eval();cfg=CONFIG['evaluation'];d=self.data;means={};samples={}
  for label in [d.target,'control']:
   seed(cfg['seed']);D=torch.zeros(1,len(d.atoms),device='cuda')
   if label!='control':D[0,d.atoms.index(label)]=1
   vectors=[]
   for start in range(0,cfg['particles'],cfg['chunk']):
    n=min(cfg['chunk'],cfg['particles']-start);_,post=self.net.guide(n_particles=n);post['library_size']=torch.tensor([float(cfg['cradle_library'])],device='cuda');_,out=self.net.model(D=D,qc=torch.zeros(1,1,device='cuda'),condition_values=post,n_particles=n);x=out['x_good'].reshape(n,-1).cpu().numpy().astype('float64');lib=x.sum(1);assert (lib>0).all();vectors.append(np.log1p(10000*x/lib[:,None]).astype('float32'))
   samples[label]=np.concatenate(vectors);means[label]=samples[label].astype('float64').mean(0)
  return means,samples,dict(target_expression_used=False,basal='native model prior; posterior global embeddings/masks',library='fixed10000',particles=cfg['particles'])
