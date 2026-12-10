"""Build training-only inputs from the public benchmark's frozen zero split."""
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TRIPLET_EXPERIMENT_ROOT", SCRIPT_ROOT)).resolve()
RELEASE = SCRIPT_ROOT.parents[2]
PREPARED = Path(os.environ.get("TRIPLET_PREPARED", RELEASE / "work")).resolve()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def atomic_npz(path, arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)

def prepare():
    manifest = read(RELEASE / "protocol/manifest.json")
    audit = []
    for panel, cases in sorted(manifest.items()):
        specs = read(PREPARED / panel / "protocol/cases.json")
        for case, frozen in sorted(cases.items()):
            key = f"{panel}__{case}"
            fold = ROOT / "data" / key
            fold.mkdir(parents=True, exist_ok=True)
            entry = specs[case]
            source = Path(entry["source"])
            public = RELEASE / "protocol/frozen" / panel / case
            split_path = public / "rows.npz"
            fingerprint = hashlib.sha256(split_path.read_bytes()).hexdigest()
            assert fingerprint == frozen["row_hash"]
            with np.load(split_path) as rows:
                train = rows["zero"].copy()
                val = rows["val"].copy()
                test = rows["test"].copy()
                hidden = rows["all_hidden"].copy()
                cols = rows["panel"].copy()
            assert not set(train) & set(val) and not set(hidden) & (set(train) | set(val))
            target = entry["target"]
            atoms = np.array(entry["atoms"], dtype=str)
            obs = pd.read_csv(source / "obs.csv", keep_default_na=False)
            expr = np.load(source / "log_expression.npy", mmap_mode="r")
            genes = pd.read_csv(source / "genes.csv", keep_default_na=False).gene_symbol.iloc[cols].to_numpy(dtype=str)
            released_genes = pd.read_csv(public / "genes.tsv.gz", sep="\t", keep_default_na=False)
            assert len(cols) == 2000 and np.array_equal(released_genes.gene_symbol, genes)
            cond = obs.condition.to_numpy()
            assert set(cond[hidden]) == {target} and set(test) <= set(hidden)
            batch = obs.batch.to_numpy(dtype=str)
            batches = np.unique(batch[train])
            codes = {"+".join(sorted(atoms[j] for j in range(3) if mask & (1<<j))) or "control":mask for mask in range(8)}
            code = np.array([codes[c] for c in cond], dtype=np.int8)
            bc = np.searchsorted(batches, batch)
            test_counts = [int(np.sum(batch[test]==b)) for b in batches]
            assert sum(test_counts)==len(test)
            thin = dict(atoms=atoms,target=np.array(target),genes=genes,batches=batches)
            cells = {}
            for name, ix in [("train",train),("val",val)]:
                group = code[ix]
                x = np.asarray(expr[np.ix_(ix,cols)], dtype=np.float32)
                assert np.isfinite(x).all() and target not in cond[ix]
                cells.update({f"X_{name}":x, f"code_{name}":group, f"batch_{name}":bc[ix]})
                n = np.zeros((len(batches),8),dtype=int)
                mu = np.full((len(batches),8,2000),np.nan,dtype=np.float64)
                var = np.full_like(mu,np.nan)
                for bi in range(len(batches)):
                    for mask in range(8):
                        subset=x[(group==mask) & (bc[ix]==bi)]
                        n[bi,mask]=len(subset)
                        if len(subset):
                            mu[bi,mask]=subset.mean(axis=0,dtype=np.float64)
                            var[bi,mask]=subset.var(axis=0,dtype=np.float64)
                thin.update({f"n_{name}":n, f"mu_{name}":mu, f"var_{name}":var})
            atomic_npz(fold/"cells.npz",cells)
            atomic_npz(fold/"train.npz",thin)
            audit.append(dict(fold=key,panel=panel,case=case,dataset=entry["dataset"],target=target,atoms="+".join(atoms),train=len(train),validation=len(val),target_train=0,target_val=0,target_test=len(test),unreleased_single_pool=len(hidden)-len(test),test_batch_counts=test_counts,rows_sha256=fingerprint))
            print(key, len(train),len(val),len(test),flush=True)
    assert len(audit)==24
    (ROOT/"fold_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")

if __name__ == "__main__":
    prepare()

