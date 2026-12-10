from environment import OUT, PUBLIC
import os, json, random, hashlib
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from benchdata import digest, write_json

def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])
def atomic_checkpoint(path, payload):
    temp=path.with_name(path.name+".partial")
    torch.save(payload,temp)
    os.replace(temp,path)
def reconcile_checkpoint(out):
    pending=out/"best_pending.pt"
    last=out/"last.pt"
    if not last.exists():return
    committed=torch.load(last,map_location="cpu",weights_only=False)
    if pending.exists():
        new=torch.load(pending,map_location="cpu",weights_only=False)
        if int(new["step"])==int(committed["state"]["best_step"]):
            os.replace(pending,out/"best.pt")
    best=out/"best.pt"
    if not best.exists():
        raise RuntimeError("Committed validation-best weights missing; cannot substitute current weights: "+str(best))
    blob=torch.load(best,map_location="cpu",weights_only=False)
    step=blob.get("step",blob.get("updates",blob.get("best_step")))
    assert int(step)==int(committed["state"]["best_step"]), (step,committed["state"]["best_step"],best)
    materialize_history(out,committed["history"])

def materialize_history(out, history):
    assert history and history[-1]["step"]>=history[0]["step"]
    temp=out/"history.csv.tmp"
    pd.DataFrame(history).to_csv(temp,index=False)
    os.replace(temp,out/"history.csv")

def record_checkpoint(out, net, opt, state, history, fingerprint, improved):
    data=dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=rng(),state=state,history=history,fingerprint=fingerprint)
    write_best=improved
    if not improved and not (out/"best.pt").exists():raise RuntimeError("Validation-best weights disappeared before commit")
    if write_best:
        atomic_checkpoint(out/"best_pending.pt",dict(model=net.state_dict(),step=state["best_step"],validation_loss=state["best"]))
    atomic_checkpoint(out/"last.pt",data)
    if write_best:
        os.replace(out/"best_pending.pt",out/"best.pt")
    materialize_history(out,history)
def signature(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(path):
    return json.loads(path.read_text("utf-8-sig"))
def finish(out, result, source=None):
    cp=Path(source) if source else out/"best.pt"
    if source is None:reconcile_checkpoint(out)
    for n in ("metrics.json","paired_vectors.npz","predictions_by_batch.npz","history.csv"):
        assert (out/n).is_file() and (out/n).stat().st_size>0
    status=read(out/"training_complete.json")
    assert digest(cp)==status["best_sha256"]
    history=pd.read_csv(out/"history.csv")
    assert int(history.step.iloc[-1])==int(status["completed_steps"])
    selection_column="validation_reconstruction" if status["method"]=="CellCap" else "validation_loss"
    assert int(history.loc[history[selection_column].idxmin(),"step"])==int(status["best_step"]), "Selected step differs from actual minimum"
    write_json(out/"final_complete.json",dict(**status,checkpoint=str(cp),metrics=result["main"],metric_sha256=digest(out/"metrics.json"),prediction_sha256=digest(out/"predictions_by_batch.npz"),history_sha256=digest(out/"history.csv"),eval_panel_genes=result["evaluation_genes"]))



def freeze_protocol(out, cfg):
    path=out/"protocol.json"
    if path.exists():
        if read(path)!=cfg:
            raise RuntimeError("Existing frozen protocol differs; preserved original: "+str(path))
    else:
        write_json(path,cfg)
    return signature(cfg)
