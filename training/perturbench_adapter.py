import torch, logging
from torch import nn
from torch.nn import functional as F
from abc import abstractmethod
from runtime import UPSTREAM
import numpy as np
def design(d):
    obs = d['obs']
    atoms = d['atoms']
    A = np.zeros((len(obs),len(atoms)), dtype=np.float32)
    for c, rows in obs.groupby('condition').groups.items():
        if c != 'control':
            for g in c.split('+'):
                A[list(rows),atoms.index(g)] = 1
    batches = sorted(obs.batch.unique())
    b = np.asarray([batches.index(k) for k in obs.batch])
    return A, b, batches


def borrowed(path, names, namespace):
    import ast
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    import __future__
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec',flags=__future__.annotations.compiler_flag),namespace)

class Base(nn.Module):
    COUNT_DISTRIBUTIONS = ()
    def __init__(self, n_genes, n_perts, context, **kwargs):
        super().__init__()
        self.n_input_features = self.n_output_features = n_genes
        self.n_input_perturbation_features = n_perts
        self.n_total_covariates = context['batch_count']
        self.embedding_decoder = None
    def save_hyperparameters(self):
        pass
    def log(self,*args,**kwargs):
        pass

src = UPSTREAM/'LatentAdditive/src/perturbench/modelcore'
scope = dict(torch=torch,nn=nn,F=F,abstractmethod=abstractmethod,PerturbationModel=Base,log=logging.getLogger(__name__))
borrowed(src/'nn/mlp.py',['MLP'],scope)
borrowed(src/'nn/decoders.py',['Decoder','DeepIsotropicGaussian'],scope)
borrowed(src/'models/latent_additive.py',['LatentAdditive'],scope)
torch.set_num_threads(2)
