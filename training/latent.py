"""Full-epoch fits using the frozen two-dataset adapter and original LatentAdditive modules."""
import argparse
import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from runtime import HERE, OUTPUT as RESULT_ROOT
import numpy as np
import pandas as pd
import torch
from benchdata import digest, get_case, save_eval
from perturbench_adapter import design, scope, src

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
SEED = 1905
OUTPUT = RESULT_ROOT / "LatentAdditive"

def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)

def atomic_torch(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)

def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def fit(key, budget):
    out = OUTPUT / key / budget
    out.mkdir(parents=True, exist_ok=True)
    data = get_case(key, budget)
    A, b, batches = design(data)
    train, val = data["train"], data["val"]
    ctl = data["obs"].condition.eq("control").to_numpy()
    controls = [train[(b[train] == k) & ctl[train]] for k in range(len(batches))]
    assert all(len(c) > 0 for c in controls) and not np.intersect1d(train, val).size
    torch.manual_seed(SEED)
    X = torch.from_numpy(data["X"])
    doses = torch.from_numpy(A)
    batch = torch.eye(len(batches))[torch.from_numpy(b)]
    rng = np.random.default_rng(SEED)
    def paired(rows, generator):
        answer = np.empty(len(rows), dtype=int)
        for k, pool in enumerate(controls):
            mask = b[rows] == k
            answer[mask] = generator.choice(pool, mask.sum())
        return answer
    vref = paired(val, np.random.default_rng(SEED + 1))
    sources = [src / "models/latent_additive.py", src / "nn/mlp.py", src / "nn/decoders.py",
               HERE / "perturbench_adapter.py", Path(sys.modules["benchdata"].__file__),
               Path(__file__)]
    cfgroot = src.parent / "configs"
    sources += [cfgroot / "experiment/neurips2025/norman19/latent_best_params_norman19.yaml",
                cfgroot / "callbacks/early_stopping.yaml"]
    protocol = dict(case=key, budget=budget, seed=SEED, model="LatentAdditive", parameters="2 layers; widths 128; 32 latent; dropout 0.1; include batch covariates; isotropic Gaussian",
        optimizer="Adam", lr=0.0003, weight_decay=1e-8, batch_size=128, epoch="one shuffled pass over every training row",
        max_epochs=2500, min_epochs=5, monitor="fixed non-target validation reconstruction loss, once per epoch", patience=50,
        adaptation="Previous local architecture, preprocessing and optimizer retained; extended upper budget for validation convergence, patience from official callback; CPU fp32",
        data_hash=signature(data["X"]), train_hash=signature(train), val_hash=signature(val), control_refs_hash=signature(vref), design_hash=signature(A), batch_hash=signature(b),
        sources={f.name:digest(f) for f in sources})
    protfile = out / "protocol.json"
    if protfile.exists() and json.loads(protfile.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Frozen training fingerprint changed")
    atomic_json(protfile, protocol)
    final = out / "final_complete.json"
    if final.exists():
        existing = json.loads(final.read_text(encoding="utf-8"))
        for f, value in existing["sha256"].items():
            if digest(out / f) != value:
                raise RuntimeError(f"Completed artifact changed: {f}")
        return
    model = scope["LatentAdditive"](n_genes=X.shape[1], n_perts=A.shape[1], transform=None, context=dict(batch_count=len(batches)), evaluation=None,
            n_layers=2, encoder_width=128, decoder_width=128, latent_dim=32, softplus_output=False, inject_covariates_encoder=True, inject_covariates_decoder=True, dropout=0.1)
    opt = torch.optim.Adam(model.parameters(), lr=protocol["lr"], weight_decay=protocol["weight_decay"])
    def loss(rows, refs):
        pred = model(X[refs], doses[rows], {"batch":batch[rows]})
        return model.decoder.reconstruction_loss(pred, X[rows])
    first, best_epoch, best, best_state, hist = 1, 0, float("inf"), None, []
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["protocol_sha256"] != digest(protfile):
            raise RuntimeError("Resume fingerprint mismatch")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        rng.bit_generator.state = ck["numpy_rng"]
        first, best_epoch, best, best_state, hist = ck["epoch"]+1, ck["best_epoch"], ck["best_loss"], ck["best_state"], ck["history"]
    for epoch in range(first, protocol["max_epochs"] + 1):
        if epoch > protocol["min_epochs"] and epoch-1-best_epoch >= protocol["patience"]:
            break
        model.train()
        total = 0.
        order = rng.permutation(train)
        for start in range(0, len(order), 128):
            rows = order[start:start+128]
            v = loss(rows, paired(rows, rng))
            if not torch.isfinite(v):
                raise RuntimeError(f"Non-finite training loss epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            v.backward()
            opt.step()
            total += float(v.detach()) * len(rows)
        model.eval()
        with torch.no_grad():
            vl = sum(float(loss(val[s:s+128], vref[s:s+128])) * len(val[s:s+128]) for s in range(0,len(val),128)) / len(val)
        if not math.isfinite(vl):
            raise RuntimeError("Non-finite validation loss")
        if vl < best:
            best, best_epoch, best_state = vl, epoch, copy.deepcopy(model.state_dict())
        hist.append(dict(epoch=epoch, step=epoch*math.ceil(len(train)/128), train_loss=total/len(train), val_loss=vl))
        done = epoch == protocol["max_epochs"] or (epoch>=protocol["min_epochs"] and epoch-best_epoch >= protocol["patience"])
        if epoch == 1 or epoch%5 == 0 or done:
            atomic_torch(last, dict(epoch=epoch, state=model.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                                  history=hist, best_epoch=best_epoch, best_loss=best, best_state=best_state, protocol_sha256=digest(protfile)))
            pd.DataFrame(hist).to_csv(out / "history.csv.tmp", index=False)
            os.replace(out / "history.csv.tmp", out / "history.csv")
            atomic_json(out / "current.json", dict(at=now(),case=key,budget=budget,epoch=epoch,best_epoch=best_epoch,last_val_loss=vl))
        if done:
            break
    end = hist[-1]["epoch"]
    atomic_torch(out / "best.pt", dict(epoch=best_epoch,state=best_state,val_loss=best, protocol_sha256=digest(protfile)))
    atomic_json(out/"training_complete.json",dict(at=now(),best_epoch=best_epoch,final_epoch=end,updates=hist[-1]["step"],reason="validation_patience" if end-best_epoch >=50 else "epoch_cap",checkpoint_sha256=digest(out/"best.pt")))
    model.load_state_dict(best_state)
    model.eval()
    preds = {}
    with torch.no_grad():
        for k, c in enumerate(controls):
            numbers = []
            for start in range(0,len(c),256):
                rows = c[start:start+256]
                ts = torch.zeros(len(rows),A.shape[1])
                ts[:,data["atoms"].index(data["target"])] = 1.
                numbers.append(model(X[rows],ts,{"batch":batch[rows]}).numpy())
            preds[batches[k]] = np.concatenate(numbers).mean(0,dtype=np.float64) - data["X"][c].mean(0,dtype=np.float64)
    result = save_eval(key,budget,preds,out)
    files = ["protocol.json","training_complete.json","best.pt","last.pt","history.csv","predictions_by_batch.npz","paired_vectors.npz","metrics.json"]
    if budget == "zero":
        files.append("all_hidden_vectors.npz")
    atomic_json(final,dict(at=now(),sha256={f:digest(out/f) for f in files}))
    print(now(),key,budget,"best",best_epoch,"end",end,"r",result["pearson"],flush=True)
