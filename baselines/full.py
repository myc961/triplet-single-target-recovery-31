"""Recompute full-budget simple baselines from local prepared fold inputs."""
import argparse, csv, json
from pathlib import Path
import numpy as np

def baseline(inp, q, expected):
    effect = inp["mu_train"] - inp["mu_train"][:,[0]]
    if np.any(~np.isfinite(effect).all(axis=(1,2)) & (expected > 0)):
        raise ValueError("A scoring batch lacks a training condition")
    effect = np.nan_to_num(effect)
    partners = [k for k in (1,2,4) if k!=q]
    a,b = partners
    pair1,pair2 = effect[:,q|a]-effect[:,a], effect[:,q|b]-effect[:,b]
    triple = effect[:,7]-effect[:,a|b]
    return {"ObservedFullMean":effect[:,q],"TrainMean":effect[:,1:].mean(axis=1),
        "PartnerSubtraction":(pair1+pair2)/2,"TripleMinusPair":triple,
        "TripleCorrection":pair1+pair2-triple,"Zero":np.zeros_like(effect[:,q])}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arg=parser.parse_args()
    folds=json.loads((arg.full/"fold_audit.json").read_text(encoding="utf8"))
    meta=[]
    for fold in folds:
        key=fold["fold"]
        with np.load(arg.full/"data"/key/"train.npz",allow_pickle=False) as data, np.load(arg.full/"heldout"/key/"truth.npz",allow_pickle=False) as held:
            assert np.array_equal(data["batches"], held["batches"]), key
            target = 1 << list(data["atoms"]).index(fold["target"])
            counts=held["test_batch_counts"]
            vectors={name: np.average(matrix,axis=0,weights=counts) for name,matrix in baseline(data,target,counts).items()}
            vectors["truth"] = np.average(held["batch_truth"],axis=0,weights=counts)
        dest=arg.out/(key+".npz")
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,**vectors)
        meta.extend(dict(dataset=fold["dataset"],panel=fold["panel"],target=fold["target"],method=m) for m in vectors if m!="truth")
    with (arg.out/"rows.csv").open("w",encoding="utf8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=("dataset","panel","target","method"))
        writer.writeheader()
        writer.writerows(meta)
    print(f"Rebuilt {len(meta)} baseline vectors from {len(folds)} full folds.")

if __name__ == "__main__":
    main()
