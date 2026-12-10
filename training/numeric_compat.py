"""Forward-equivalent repair of author's exp -> nan_to_num variance sanitization.

The author already replaces overflowed variance by1e6. ExpBackward can still
produce Inf*0=NaN behind that replacement. Evaluate the replacement mask without
autograd and never exponentiate an overflowing argument on the tracked branch.
No new variance bounds, posterior prior, network, or objective are introduced.
"""
import torch
from torch.distributions import Normal

def safe_native_variance(logvar,eps):
 with torch.no_grad():
  original=torch.exp(logvar)+eps
  finite=torch.isfinite(original)
  replacement=torch.nan_to_num(original.abs(),nan=1e-6,posinf=1e6,neginf=1e-6)
 tracked=torch.exp(torch.where(finite,logvar,torch.zeros_like(logvar)))+eps
 return torch.where(finite,tracked.abs(),replacement)

def safe_gaussian_forward(self,x):
 multiple=len(x.shape)==3
 if multiple:n_particles,n,x_dim=x.shape;x=x.reshape(n_particles*n,x_dim)
 z=self.mlp(x);mean=self.mean_encoder(z);var=safe_native_variance(self.log_var_encoder(z),self.var_eps)
 if multiple:mean=mean.reshape(n_particles,n,-1);var=var.reshape(n_particles,n,-1)
 mean=torch.nan_to_num(mean,nan=1e-6,posinf=1e6,neginf=1e-6)
 return Normal(mean,var.sqrt())

def install():
 from cradle_vae.models.utils.mlp import BaseGaussianLikelihoodMLP
 BaseGaussianLikelihoodMLP.forward=safe_gaussian_forward
