"""Fit one native model to the frozen full protocol and publish a verified prediction."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
FULL = HERE.parents[1]

def configure(panel, method):
    env = {
        "TRIPLET_PANEL": str(HERE/"panels"/panel), "TRIPLET_OUTPUT": str(HERE/"cpu_scdis"/"runs"/panel),
        "OMP_NUM_THREADS":"2", "OPENBLAS_NUM_THREADS":"2", "MKL_NUM_THREADS":"2",
        "MPLBACKEND":"Agg", "WANDB_MODE":"disabled", "PYTHONDONTWRITEBYTECODE":"1",
    }
    limits = ("TEMP","TMP","TMPDIR","MPLCONFIGDIR","NUMBA_CACHE_DIR","XDG_CACHE_HOME","CUDA_CACHE_PATH",
              "TORCH_HOME","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","HF_HOME","SCVI_LOGGING_DIR","WANDB_DIR")
    for var in limits:
        path=HERE/"cpu_scdis"/"cache"/method/var
        path.mkdir(parents=True,exist_ok=True)
        env[var]=str(path)
    if method!="scDisInFact":
        raise ValueError("CPU lane supports native scDisInFact only")
    env["CUDA_VISIBLE_DEVICES"]="-1"
    sys.dont_write_bytecode=True
    os.environ.update(env)
    sys.path.insert(0,str(HERE/"adapter"))

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def digest(path):
    hashobj=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):
            hashobj.update(block)
    return hashobj.hexdigest()

def run(method, fold):
    panel,case=fold.split("__",1)
    configure(panel,method)
    import numpy as np
    import pandas as pd
    import torch
    import benchdata
    from environment import OUT, PUBLIC, UPSTREAM
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CPU worker must not use CUDA")
    out=OUT/method/case/"full"
    status=out/"final_complete.json"
    if not status.is_file():
        c=benchdata.get_case(case,"full")
        target=c["target"]
        assert c["obs"].iloc[c["val"]].condition.eq(target).any()
        assert c["obs"].iloc[c["train"]].condition.eq(target).any()
        assert np.isfinite(c["X"][np.r_[c["train"],c["val"]]]).all()
        if method=="CellCap":
            from fit_cellcap_long import run as _fit
            _fit(case,"full")
        elif method=="scDisInFact":
            from fit_scdis_cpu import fit
            fit(case,"full")
        elif method=="PerturbedVAE":
            from fit_pvae import fit
            fit(PUBLIC,case,"full",UPSTREAM/method,out,"cuda")
        else:
            from fit_native_vae import fit
            fit(method,case,"full")
    closed=read(status)
    hist=pd.read_csv(out/"history.csv")
    if method=="PerturbedVAE":
        summary=read(out/"provenance.json")
        elig=hist.loc[hist.epoch>=46]
        assert int(elig.loc[elig.validation_loss.idxmin(),"epoch"])==closed["best_epoch"]
        status_note=summary["stop_reason"]
        for name,value in closed["sha256"].items():
            assert digest(out/name)==value
    else:
        assert closed["selection_used_test"] is False
        assert closed["converged"] is True
        assert digest(out/"history.csv")==closed["history_sha256"]
        assert digest(out/"predictions_by_batch.npz")==closed["prediction_sha256"]
        status_note=closed["stop_reason"]
    with np.load(FULL/"data"/fold/"train.npz",allow_pickle=False) as info:
        batches=info["batches"].astype(str)
    with np.load(out/"predictions_by_batch.npz",allow_pickle=False) as pred:
        matrix=np.stack([pred[b] for b in batches])
    assert matrix.shape==(len(batches),2000) and np.isfinite(matrix).all()
    with np.load(FULL/"heldout"/fold/"truth.npz",allow_pickle=False) as a, np.load(out/"paired_vectors.npz",allow_pickle=False) as b:
        assert np.allclose(np.average(a["batch_truth"],weights=a["test_batch_counts"],axis=0),b["truth"],rtol=1e-8,atol=1e-9)
        assert np.allclose(np.average(matrix,weights=a["test_batch_counts"],axis=0),b["prediction"],rtol=1e-8,atol=1e-9)
    dest=HERE/"predictions"/method
    dest.mkdir(parents=True,exist_ok=True)
    p=dest/(fold+".npz")
    temp=p.with_suffix(".tmp.npz")
    np.savez(temp,pred=matrix,batches=batches)
    temp.replace(p)
    benchdata.write_json(dest/(fold+".json"), {
        "method":method,"fold":fold,"prediction_sha256":digest(p),"validation_history_sha256":digest(out/"history.csv"),
        "stop_reason":status_note,"test_used_for_selection":False,"rows":len(hist),"hardware":"cpu",
        "native_run":str(out),"training_protocol_sha256":digest(out/"protocol.json"),
        "target_train":read(out/"metrics.json")["target_train"],
    })
    print("VERIFIED",method,fold,status_note,flush=True)

def locked_run(method,fold):
    import msvcrt
    import time
    locks=HERE/"fold_locks"/method
    locks.mkdir(parents=True,exist_ok=True)
    output=HERE/"predictions"/method/fold
    with (locks/(fold+".lock")).open("a+b") as handle:
        if handle.tell()==0:
            handle.write(b"1")
            handle.flush()
        while True:
            if output.with_suffix(".npz").is_file() and output.with_suffix(".json").is_file():
                return
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error:
                if error.errno not in (11,13,36):
                    raise
                time.sleep(3)
            else:
                break
        if not (output.with_suffix(".npz").is_file() and output.with_suffix(".json").is_file()):
            run(method,fold)

if __name__=="__main__":
    locked_run(*sys.argv[1:])