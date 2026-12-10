"""Author's existing ELBO arithmetic accumulated in float64, same terms/weights.

Only normal log-probabilities, KL algebra and term accumulation use float64;
neural parameters, network forward and generated observations remain float32.
"""
import torch
from torch.distributions import Normal

def logprob64(distribution,value):
 if isinstance(distribution,Normal):
  return Normal(distribution.loc.double(),distribution.scale.double()).log_prob(value.double())
 return distribution.log_prob(value).double()

def loss64(self,X,D,D_obs_counts,qc,qc_obs_counts,cfX=None,condition_values=None,n_particles=1,test=False,x_var_info=None):
 guide_dists,model_dists,samples,cf_guide_dists,cf_guide_samples,pred_qc=self.forward(X=X,D=D,cfX=cfX,qc=qc,condition_values=condition_values,n_particles=n_particles)
 terms={};good=model_dists['p_x_good'].log_prob(X).double();bad=model_dists['p_x_bad'].log_prob(X).double()
 alpha=self.alpha
 if alpha is None:alpha=qc.double().sum()/qc.shape[0]
 if qc.shape[1]>1:qc=qc.max(axis=1)[0].unsqueeze(-1)
 quality=qc.double();terms['reconstruction']=(alpha*((1-quality)*good)+(1-alpha)*(quality*bad)).sum(-1)
 idx=torch.nonzero(cfX.sum(1)!=0).squeeze(1)
 kl=self.beta*self.kldiv_normal(cf_guide_dists['q_z_basal'].mean[:,idx,:].double(),cf_guide_dists['q_z_basal'].stddev[:,idx,:].double(),guide_dists['q_z_cf_basal'].mean[:,idx,:].double(),guide_dists['q_z_cf_basal'].stddev[:,idx,:].double())
 kl=kl.sum()
 for k in guide_dists:
  var_key=k[2:]
  if k=='q_z_cf_basal':continue
  term=logprob64(model_dists['p_'+var_key],samples[var_key])-logprob64(guide_dists[k],samples[var_key])
  if var_key in self.perturbation_plated_variables:
   if 'qc' in var_key:term=self._compute_reweighted_perturbation_plated_loss_term(quality,qc_obs_counts.double(),term)
   else:term=self._compute_reweighted_perturbation_plated_loss_term(D.double(),D_obs_counts.double(),term)
  terms[var_key]=term.sum(-1)
 value=-sum(terms.values()).mean()+kl
 metrics={'loss_term_'+k:-v.detach().cpu().mean() for k,v in terms.items()};metrics['cf_KLdivergence']=kl
 return value,metrics

def install_instance(loss_module):
 import types
 loss_module.loss=types.MethodType(loss64,loss_module)
