"""Connect a frozen triplet to the pinned PerturbedVAE model and its native sampler."""
import __future__
import ast
import random
import sys
import types
from collections import defaultdict
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, Subset


def load_class_definition(path, name, namespace):
    # Isolate the requested class from unrelated optional imports in author notebooks.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    module = ast.Module(body=[definition], type_ignores=[])
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return namespace[name]


def load_author_model(checkout):
    package_root = checkout / "Norman_double"
    for name, path in [("Norman_double", package_root), ("Norman_double.models", package_root / "models")]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module

    # The author's model file imports this helper for its separate MMD model.
    # Only the standard PerturbedVAE class is instantiated here.
    if "utils" not in sys.modules:
        path = checkout / "utils.py"
        module = types.ModuleType("utils")
        module.__file__ = str(path)
        module.__dict__.update(torch=torch, nn=torch.nn, np=np)
        load_class_definition(path, "MMD_loss", module.__dict__)
        sys.modules["utils"] = module

    for short_name in ("components", "perturbedvae"):
        name = f"Norman_double.models.{short_name}"
        if name not in sys.modules:
            path = package_root / "models" / (short_name + ".py")
            module = types.ModuleType(name)
            module.__file__ = str(path)
            module.__package__ = "Norman_double.models"
            sys.modules[name] = module
            code = compile(path.read_bytes(), str(path), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
            exec(code, module.__dict__)
    return sys.modules["Norman_double.models.perturbedvae"].PerturbedVAE


def native_sampler(checkout, fold, batch_size):
    scope = dict(Sampler=Sampler, Dataset=Dataset, Subset=Subset, List=List, random=random, defaultdict=defaultdict)
    sampler_class = load_class_definition(checkout / "data" / "pipelines.py", "InterventionBatchSampler", scope)

    class ConditionDataset(Dataset):
        def __init__(self):
            self.str_labels = fold.conditions[fold.factual].tolist()

        def __len__(self):
            return len(self.str_labels)

    return sampler_class(ConditionDataset(), batch_size, drop_last=False)


class Perturbed:
    def __init__(self, checkout, fold, config):
        self.data = fold
        self.config = config
        self.device = fold.device
        self.atoms = fold.atoms
        model_type = load_author_model(checkout)
        architecture = ("z_v_dim", "z_i_dim", "hidden_dim", "n_layers", "slope", "anneal")
        self.net = model_type(
            x_dim=fold.X.shape[1],
            u_dim=len(self.atoms),
            device=self.device,
            **{key: config["perturbed"][key] for key in architecture},
        )

    def coefficients(self, step, total, full=False):
        weights = ("warmup_pct", "beta_v_max", "beta_i_max", "align_max", "sparsity_max")
        options = {key: self.config["perturbed"][key] for key in weights}
        self.net.anneal(total, total if full else step, **options)

    def loss(self, rows):
        fold = self.data
        anchors = np.random.choice(fold.nt, size=len(rows), replace=True)
        if not set(anchors).issubset(fold.train):
            raise ValueError("PerturbedVAE loss received a control outside the training fold")
        return self.net.loss(
            fold.tensor(fold.X[rows]),
            fold.tensor(fold.D[rows]),
            fold.tensor(fold.X[anchors]),
        )

    @torch.no_grad()
    def predict(self):
        fold = self.data
        config = self.config["evaluation"]
        self.net.eval()
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config["seed"])

        draws = {fold.target: [], "control": []}
        for start in range(0, config["particles"], config["chunk"]):
            count = min(config["chunk"], config["particles"] - start)
            anchors = np.random.choice(fold.nt, size=count, replace=True)
            _, _, mu_i, logvar_i = self.net.encode(fold.tensor(fold.X[anchors]))
            z_i = self.net._reparam(mu_i, logvar_i)
            # Share the same anchor, z_i and structural noise across target and control.
            base = self.net.B_from_i_to_v(z_i) + torch.randn(count, self.net.z_v_dim, device=self.device)
            for label, blocks in draws.items():
                dosage = torch.zeros(count, len(self.atoms), device=self.device)
                if label != "control":
                    dosage[:, self.atoms.index(label)] = 1
                weights = self.net.weight_vec2mat(torch.tanh(self.net.W_net(dosage)), self.net.z_v_dim)
                identity = torch.eye(self.net.z_v_dim, device=self.device).unsqueeze(0)
                z_v = torch.linalg.solve(identity - weights, base.unsqueeze(-1)).squeeze(-1)
                expression = self.net.decoder(torch.cat([z_v, z_i], dim=-1))
                if not torch.isfinite(expression).all():
                    raise FloatingPointError("Nonfinite decoded expression")
                blocks.append(expression.cpu().numpy())

        return {label: np.concatenate(blocks).astype("float64").mean(0) for label, blocks in draws.items()}
