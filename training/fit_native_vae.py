"""Fit the unchanged SAMS or CRADLE neural objective on the new fixed three-target folds."""
import os
import time
import numpy as np
import torch

from environment import OUT, PUBLIC
from benchdata import digest, write_json, save_eval
from training_utils import freeze_protocol, restore, rng, finish, record_checkpoint
from native_adapter import Dataset, Sams, native_effects, seed, CFG, CFG_SAM, DEVICE
from cradle_adapter import Cradle
from long_control import progress, stopping_rule, import_or_resume, halt_unconverged, draw_curve


def validation(model, rows, method):
    frozen = rng()
    seed(9301)
    model.net.eval()
    starts = list(range(0, len(rows), 128))
    if method == "CRADLE-VAE" and len(starts) > 1 and len(rows) - starts[-1] == 1:
        starts.pop()
    try:
        total = 0.
        with torch.no_grad():
            for start, end in zip(starts, starts[1:] + [len(rows)]):
                batch = rows[start:end]
                total += len(batch) * float(model.loss(batch, "validation")[0])
        return total / len(rows)
    finally:
        restore(frozen)
        model.net.train()


def fit(method, key, budget):
    if DEVICE != "cuda":
        raise RuntimeError("SAMS-VAE and CRADLE-VAE require shared CUDA worker")
    out = OUT / method / key / budget
    out.mkdir(parents=True, exist_ok=True)
    seed(0)
    data = Dataset(key, budget, out)
    sams = method == "SAMS-VAE"
    model = Sams(data) if sams else Cradle(data)
    config = dict(method=method, case=key, budget=budget, optimizer="Adam", lr=.0003,
                  weight_decay=.000001, clip=100, batch=128, particles=5, seed=0,
                  selection=stopping_rule(method), validation_frequency="100 updates" if sams else "each complete epoch",
                  author_commit=CFG_SAM["author_commit"] if sams else CFG["cradle"]["commit"],
                  row_sha256=digest(PUBLIC/"protocol"/key/"rows.npz"), normalization_sha256=digest(out/"normalization.npz"),
                  source_receipt=digest(data.source/"complete.json"), input_genes=len(data.case["genes"]),
                  atoms=data.atoms, target_train=int((data.conditions[data.train]==data.target).sum()),
                  target_validation=int((data.conditions[data.validation]==data.target).sum()),
                  validation_seed=9301)
    assert config["input_genes"]==2000 and config["target_validation"]==0 and len(data.atoms)==3
    assert (config["target_train"]>0)==(budget=="few10")
    fp = freeze_protocol(out, config)
    opt = torch.optim.Adam(model.net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    st = dict(step=0,epoch=1,cursor=0,order=None,best=float("inf"),best_step=0,bad=0,seconds=0.)
    history = []
    ck = import_or_resume(out, method, key, budget, fp)
    if ck:
        model.net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        restore(ck["rng"])
        st, history = ck["state"], ck["history"]
        checked = validation(model, data.validation, method)
        assert np.isclose(checked, history[-1]["validation_loss"], rtol=1e-5, atol=1e-6), (checked, history[-1])
    prior, started = st["seconds"], time.monotonic()
    total, seen = 0., 0
    cap = int(os.environ.get("VAE_MAX_UNITS", "120000" if sams else "8000"))
    converged = progress(method, history)["converged"]
    while not converged:
        if history and (st["step"] if sams else history[-1]["epoch"])>=cap:
            halt_unconverged(method, out, history)
        if st["order"] is None or st["cursor"]==len(st["order"]):
            if st["order"] is not None:
                st["epoch"]+=1
            st["order"] = np.random.permutation(data.train)
            st["cursor"] = 0
        end = min(len(st["order"]),st["cursor"]+128)
        if not sams and len(st["order"])-end==1:
            end+=1
        rows = st["order"][st["cursor"]:end]
        st["cursor"] = end
        model.net.train()
        opt.zero_grad(set_to_none=True)
        loss = model.loss(rows)[0]
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite native training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 100, error_if_nonfinite=True)
        opt.step()
        st["step"]+=1
        seen+=len(rows)
        total+=len(rows)*float(loss.detach())
        validate = st["step"]%100==0 if sams else end==len(st["order"])
        if not validate:
            continue
        val = validation(model, data.validation, method)
        if not np.isfinite(val):
            raise FloatingPointError("nonfinite native validation loss")
        improved = val<st["best"]
        if improved:
            st.update(best=val,best_step=st["step"],bad=0)
        else:
            st["bad"]+=1
        st["seconds"] = prior+time.monotonic()-started
        history.append(dict(step=st["step"],epoch=st["epoch"],train_loss=total/seen,validation_loss=val,seconds=st["seconds"]))
        total, seen = 0., 0
        record_checkpoint(out, model.net, opt, st, history, fp, improved)
        converged = progress(method, history)["converged"]
        print(method, key, budget, st["step"], st["epoch"], val, flush=True)
    continued=(out/"continuation_audit.json").is_file()
    write_json(out/"training_complete.json",dict(reused=False,converged=True,continued=continued,provenance="continued" if continued else "new",method=method,case=key,budget=budget,completed_steps=st["step"],
               completed_epochs=st["epoch"]-int(st["cursor"]!=len(st["order"])),best_step=st["best_step"],
               best_sha256=digest(out/"best.pt"),last_sha256=digest(out/"last.pt"),convergence=progress(method,history),
               stop_reason="validation_plateau",selection_used_test=False,fingerprint=fp))
    best = torch.load(out/"best.pt",map_location=DEVICE,weights_only=False)
    model.net.load_state_dict(best["model"])
    model.net.eval()
    result = save_eval(key, budget, native_effects(model,data,method), out)
    draw_curve(method,out)
    finish(out, result)
