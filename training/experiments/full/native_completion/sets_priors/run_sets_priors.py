"""Fit five published benchmark branches on the frozen full 70/15/15 inputs."""
from pathlib import Path
from types import ModuleType
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time

HERE = Path(__file__).resolve().parent
CODE_FULL = HERE.parents[1]
FULL = Path(os.environ.get("TRIPLET_FULL_DATA", CODE_FULL)).resolve()
BASE = CODE_FULL.parents[2]
WORK = Path(os.environ.get("TRIPLET_RUN_OUT", HERE)).resolve()
T = BASE / "training"
SOURCES = Path(os.environ.get("TRIPLET_SOURCES", BASE / "upstream")).resolve()
GENEPT = Path(os.environ.get("TRIPLET_GENEPT", BASE / "work/genept_targets.npz")).resolve()
METHODS = ("SetTransformer", "JanossyPooling", "NAM", "scLAMBDA", "Scouter")

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def json_write(path, item):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding="utf8")
    tmp.replace(path)

def runtime(method, lambda_device):
    use_gpu = method == "Scouter" or (method == "scLAMBDA" and lambda_device == "cuda")
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(TRIPLET_PANEL=str(FULL), TRIPLET_OUTPUT=str(WORK),
                      TRIPLET_UPSTREAM=str(SOURCES), TRIPLET_GENEPT=str(GENEPT))
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "XDG_CACHE_HOME"):
        cache = WORK / "cache" / key
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(cache)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    sys.path.insert(0, str(T))
    global np, pd, torch
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(3 if method=="scLAMBDA" and not use_gpu else 2)
    torch.set_num_interop_threads(1)
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable for this fit")
    bench = ModuleType("benchdata")
    bench.get_case = read_case
    bench.digest = sha
    bench.write_json = json_write
    def no_test(*args, **kwargs):
        raise RuntimeError("Fitting may not access held-out expression")
    bench.save_eval = no_test
    sys.modules["benchdata"] = bench
    return use_gpu

def read_case(key, budget):
    if budget != "full":
        raise ValueError("Reader only opens strict full split")
    fold = FULL / "data" / key
    with np.load(fold / "train.npz", allow_pickle=False) as meta:
        atoms = meta["atoms"].astype(str).tolist()
        genes = meta["genes"].astype(str).tolist()
        target = str(meta["target"])
        batches = meta["batches"].astype(str)
        n_train, n_val = meta["n_train"], meta["n_val"]
    with np.load(fold / "cells.npz", allow_pickle=False) as cells:
        needed = {f"{col}_{role}" for col in ("X", "code", "batch") for role in ("train", "val")}
        assert set(cells.files) == needed, key
        x_train, x_val = cells["X_train"], cells["X_val"]
        code_train, code_val = cells["code_train"], cells["code_val"]
        batch_train, batch_val = cells["batch_train"], cells["batch_val"]
    assert len(atoms) == 3 and len(genes) == 2000 and len(set(genes)) == 2000
    assert target in atoms
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
    for count, codes, ids in ((n_train, code_train, batch_train),(n_val, code_val, batch_val)):
        actual = np.zeros_like(count)
        np.add.at(actual, (ids,codes), 1)
        assert np.array_equal(actual,count) and (count.sum(0)>0).all() and (count[:,0]>0).all(), key
    levels = np.array(["+".join(sorted(atom for pos, atom in enumerate(atoms) if code & (1 << pos)))
                       if code else "control" for code in range(8)])
    x = np.concatenate((x_train,x_val))
    labels = levels[np.concatenate((code_train,code_val))]
    group = batches[np.concatenate((batch_train,batch_val))]
    obs = pd.DataFrame({"condition":labels,"batch":group})
    train = np.arange(len(x_train))
    val = np.arange(len(x_train),len(x))
    assert np.intersect1d(train,val).size == 0 and target in labels[train] and target in labels[val], key
    return dict(X=x,obs=obs,genes=genes,atoms=atoms,target=target,train=train,val=val,
                key=key,budget=budget,batches=batches)

def prior_adapter(method, use_gpu):
    name = "sclambda_adapter" if method == "scLAMBDA" else "scouter_adapter"
    path = T / (name + ".py")
    source = path.read_text(encoding="utf8")
    before = "assert self.target not in self.names[self.va]"
    assert source.count(before) == 1
    source = source.replace(before, "assert self.target in self.names[self.tr] and self.target in self.names[self.va]")
    if method=="scLAMBDA" and use_gpu:
        source = source.replace("device='cpu'","device='cuda'").replace(".to('cpu')",".to('cuda')")
        source = source.replace("torch.random.fork_rng(devices=[])", "torch.random.fork_rng(devices=[0])")
    mod = ModuleType(name+"_full")
    mod.__file__ = str(path)
    exec(compile(source,str(path),"exec"),vars(mod))
    return mod

def save_checkpoint(path,item):
    temp = path.with_suffix(".partial")
    torch.save(item,temp)
    temp.replace(path)

def write_metrics(path, rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w",newline="",encoding="utf8") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def fit_sets(method,key,out,case,signature):
    import sets
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    network, opt, update, measure, predict = sets.make_training(method,case)
    patience = sets.SCHEDULE[method]
    step, best, best_step, meaningful, progress = 0, math.inf, 0, math.inf, 0
    best_state, history = None, []
    checkpoint=out/"last.pt"
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert saved["signature"]==signature
        network.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch"]); random.setstate(saved["random"]); np.random.set_state(saved["numpy"])
        step,best,best_step,meaningful,progress,best_state,history=(saved[k] for k in ("step","best","best_step","meaningful","progress","best_state","history"))
    cap=30000
    while step-progress<patience and step<cap:
        step+=1
        loss=update(step)
        if not math.isfinite(loss):
            raise FloatingPointError((method,key,step,loss))
        if step!=1 and step%10:
            continue
        val=measure()
        if not math.isfinite(val):
            raise FloatingPointError((method,key,step,val))
        if val<best:
            best,best_step,best_state=val,step,copy.deepcopy(network.state_dict())
        if val < meaningful * (1.0-1e-4):
            meaningful,progress=val,step
        history.append(dict(step=step,training_objective=loss,validation_rmse=val))
        if step==1 or step%100==0 or step-progress>=patience or step==cap:
            save_checkpoint(checkpoint,dict(signature=signature,model=network.state_dict(),optimizer=opt.state_dict(),step=step,
                                            best=best,best_step=best_step,meaningful=meaningful,progress=progress,
                                            best_state=best_state,history=history,torch=torch.get_rng_state(),
                                            random=random.getstate(),numpy=np.random.get_state()))
            write_metrics(out/"history.csv",history)
        if step % 500 == 0:
            print(f"{method} {key} step={step} best={best_step} validation={val:.6g}",flush=True)
    assert best_state is not None
    network.load_state_dict(best_state)
    assert abs(measure()-best)<2e-6
    save_checkpoint(out/"best.pt",dict(step=best_step,weights=best_state,validation_rmse=best))
    return predict(), dict(fit_units="steps",updates=step,best_unit=best_step,best_validation=best,
                           stop_reason="validation_plateau" if step-progress>=patience else "maximum_steps",
                           relative_minimum_improvement=1e-4, patience=patience)

def fit_prior(method,key,out,use_gpu,signature):
    adapter=prior_adapter(method,use_gpu)
    cls=adapter.MODELS[method]
    torch.manual_seed(cls.seed)
    fit=adapter.Fit(method,key,"full")
    runner=cls(fit)
    best,best_epoch,weights,updates,history=None,0,None,0,[]
    ck=out/"last.pt"
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=False)
        assert state["signature"]==signature
        runner.net.load_state_dict(state["weights"])
        for optimizer,saved in zip(runner.opts+runner.scheds,state["optimizer_scheduler"]):
            optimizer.load_state_dict(saved)
        fit.gen.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if use_gpu:
            torch.cuda.set_rng_state(state["cuda_rng"])
        history,best,best_epoch,weights,updates=(state[k] for k in ("history","best","best_epoch","best_weights","updates"))
    min_epochs=0 if method=="Scouter" else 200
    patience=5 if method=="Scouter" else 50
    cap=1000 if method=="Scouter" else 3000
    def plateau(epoch):
        return best_epoch>0 and epoch>=min_epochs and epoch-best_epoch>=patience
    epoch=len(history)
    while not plateau(epoch) and epoch<cap:
        epoch+=1
        tr_loss,tr_updates=runner.epoch()
        updates+=tr_updates
        if not math.isfinite(tr_loss) or tr_updates<=0:
            raise FloatingPointError((method,key,epoch,tr_loss,tr_updates))
        val=None
        if epoch%runner.check_every==0:
            val=runner.validate()
            if not math.isfinite(val):
                raise FloatingPointError((method,key,epoch,val))
            if runner.improved(val,best):
                best,best_epoch=val,epoch
                weights={k:v.detach().cpu().clone() for k,v in runner.net.state_dict().items()}
        history.append(dict(epoch=epoch,training_loss=tr_loss,validation_score=val,updates=updates))
        if epoch%10==0 or plateau(epoch) or epoch==cap:
            save_checkpoint(ck,dict(signature=signature,weights=runner.net.state_dict(),best=best,best_epoch=best_epoch,
                            best_weights=weights,updates=updates,history=history,
                            optimizer_scheduler=[v.state_dict() for v in runner.opts+runner.scheds],
                            numpy_rng=fit.gen.get_state(),torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if use_gpu else None))
            write_metrics(out/"history.csv",history)
            print(f"{method} {key} epoch={epoch} best={best_epoch} validation={val}",flush=True)
    assert weights is not None
    runner.net.load_state_dict(weights)
    save_checkpoint(out/"best.pt",dict(epoch=best_epoch,weights=weights,validation=best))
    runner.net.eval()
    with torch.inference_mode(),torch.random.fork_rng(devices=[0] if use_gpu else []):
        torch.manual_seed(3026)
        pred={b:runner.delta(pool,fit.target) for b,pool in fit.pools.items()}
    return pred, dict(fit_units="epochs",epochs=epoch,updates=updates,best_unit=best_epoch,best_validation=best,
                      stop_reason="validation_plateau" if plateau(epoch) else "maximum_epochs",patience=patience)

def run(method, fold, gpu):
    key=fold["fold"]
    start=time.monotonic()
    out=WORK/"fits"/method/key
    out.mkdir(parents=True,exist_ok=True)
    pred=WORK/"predictions"/method/(key+".npz")
    pred.parent.mkdir(parents=True,exist_ok=True)
    case=read_case(key,"full")
    basis=FULL/"data"/key
    info_sha=sha(basis/"train.npz")
    assert info_sha==fold["train_sha256"]
    labels=case["obs"].condition.to_numpy()
    target_train=int((labels[case["train"]]==case["target"]).sum())
    target_val=int((labels[case["val"]]==case["target"]).sum())
    assert (target_train,target_val,len(case["train"]),len(case["val"]))==(
        fold["target_train"],fold["target_val"],fold["train"],fold["validation"])
    rule="full validation condition ATE Pearson" if method=="scLAMBDA" else (
        "full validation loss" if method=="Scouter" else "full validation RMSE")
    sig=dict(method=method,fold=key,train_sha256=info_sha,cells_sha256=sha(basis/"cells.npz"),
             device="cuda" if gpu else "cpu",validation=rule)
    receipt=out/"receipt.json"
    if receipt.exists():
        previous=json.loads(receipt.read_text(encoding="utf8"))
        assert sig==previous["signature"] and pred.is_file() and sha(pred)==previous["pred_sha256"]
        print(f"{method} {key} already verified",flush=True)
        return
    if method in ("Scouter","scLAMBDA"):
        value,stats=fit_prior(method,key,out,gpu,sig)
    else:
        value,stats=fit_sets(method,key,out,case,sig)
    batches=case["batches"]
    value=np.asarray([value[k] for k in batches],dtype=np.float64)
    assert value.shape==(len(batches),2000) and np.isfinite(value).all()
    temp=pred.with_suffix(".partial.npz")
    np.savez_compressed(temp,pred=value,batches=batches)
    temp.replace(pred)
    json_write(receipt,dict(signature=sig,method=method,fold=key,target_train=target_train,target_val=target_val,
                            n_genes=2000,pred_sha256=sha(pred),duration_seconds=time.monotonic()-start,**stats))
    print(f"{method} {key} {stats['stop_reason']} {time.monotonic()-start:.1f}s",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=METHODS)
    parser.add_argument("--fold")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--lambda-device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    gpu=runtime(args.method,args.lambda_device)
    folds=json.loads((FULL/"fold_audit.json").read_text(encoding="utf8"))
    if args.fold:
        folds=[fold for fold in folds if fold["fold"]==args.fold]
    if args.shard is not None:
        assert 0 <= args.shard < args.shards
        folds = folds[args.shard::args.shards]
    assert folds
    errors=[]
    for fold in folds:
        try:
            run(args.method,fold,gpu)
        except Exception as error:
            import traceback
            errors.append((fold["fold"],str(error)))
            traceback.print_exc()
    if errors:
        raise RuntimeError(f"{len(errors)} failed {args.method} folds: {errors}")

if __name__=="__main__":
    main()
