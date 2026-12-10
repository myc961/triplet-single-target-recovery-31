"""Make a shared full-observation split while preserving each old training stratum."""
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TRIPLET_EXPERIMENT_ROOT", SCRIPT_ROOT)).resolve()
PARENT = ROOT.parent
RELEASE = SCRIPT_ROOT.parents[2]
PREPARED = Path(os.environ.get("TRIPLET_PREPARED", RELEASE / "work")).resolve()
SPLITS = ("train", "val", "test")
RATIOS = np.array([70, 15, 15], dtype=np.int64)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(path)

def ordered(items):
    return sorted(items, key=lambda x: hashlib.sha256(("full-701515-v1|" + x).encode()).digest())

def quota(n):
    counts, remainder = divmod(n * RATIOS, 100)
    for i in np.argsort(-remainder, kind="stable")[:n-counts.sum()]:
        counts[i] += 1
    return counts

def enroll(groups, key, train, val, available):
    reference = (frozenset(train), frozenset(val), frozenset(available))
    if key in groups and groups[key] != reference:
        raise ValueError(f"Different barcode pools for {key}")
    groups[key] = reference

def make_assignments(groups):
    conditions = {}
    for (ds, cond, batch), value in groups.items():
        conditions.setdefault((ds, cond), {})[batch] = value
    assigned = {}
    for (ds, cond), records in sorted(conditions.items()):
        batches = sorted(records)
        sizes = np.array([sum(map(len, records[b])) for b in batches])
        totals = quota(sizes.sum())
        if min(totals) < 1:
            raise ValueError(f"Cannot split condition {(ds,cond)} into three nonempty sets")
        requests = (sizes[:, None] * RATIOS[None, :]) // 100
        for j, batch in enumerate(batches):
            old_train, old_val, _ = records[batch]
            assert len(old_train) <= requests[j,0] and len(old_val) <= requests[j,1], (ds,cond,batch,requests[j],len(old_train),len(old_val))
        remaining_counts = totals - requests.sum(axis=0)
        remaining_rows = sizes - requests.sum(axis=1)
        assert np.all(remaining_counts >= 0)
        while remaining_rows.sum():
            deficits = sizes[:,None] * RATIOS[None,:] / 100.0 - requests
            deficits[(remaining_rows[:,None] == 0) | (remaining_counts[None,:] == 0)] = -np.inf
            j,k = np.unravel_index(np.argmax(deficits), deficits.shape)
            assert np.isfinite(deficits[j,k])
            remaining_rows[j] -= 1
            remaining_counts[k] -= 1
            requests[j,k] += 1
        assert np.array_equal(requests.sum(axis=0), totals)
        for j, batch in enumerate(batches):
            train, val, unused = records[batch]
            leftover = ordered(unused)
            a = requests[j,0] - len(train)
            b = a + requests[j,1] - len(val)
            parts = (list(train)+leftover[:a], list(val)+leftover[a:b], leftover[b:])
            assert [len(p) for p in parts] == list(requests[j])
            for name, part in zip(SPLITS, parts):
                for cell in part:
                    tag = (ds, cell)
                    if tag in assigned:
                        raise ValueError(f"Duplicate cell {tag}")
                    assigned[tag] = name
    return assigned

def main():
    groups, case_map = {}, {}
    for panel, cases in sorted(read(RELEASE/"protocol/manifest.json").items()):
        specs = read(PREPARED/panel/"protocol/cases.json")
        for case, frozen in sorted(cases.items()):
            spec = specs[case]
            source = Path(spec["source"])
            obs = pd.read_csv(source/"obs.csv", keep_default_na=False, dtype={"cell_id":str,"batch":str})
            assert obs.cell_id.is_unique
            prior_path = RELEASE/"protocol/frozen"/panel/case/"rows.npz"
            assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == frozen["row_hash"]
            with np.load(prior_path,allow_pickle=False) as old:
                codes = np.full(len(obs),"other",dtype="<U5")
                codes[old["zero"]] = "train"
                codes[old["val"]] = "val"
                cols = old["panel"].copy()
                assert len(cols) == len(set(cols)) == 2000
            obs["prior_split"] = codes
            ds = spec["dataset"]
            for (cond,batch), row in obs.groupby(["condition","batch"], sort=True):
                if cond == spec["target"]:
                    continue
                ids = row.cell_id
                enroll(groups,(ds,cond,batch),ids[row.prior_split=="train"],ids[row.prior_split=="val"],ids[row.prior_split=="other"])
            case_map[f"{panel}__{case}"] = (panel,case,source,spec,obs,cols)
    assignment = make_assignments(groups)
    audit, strata = [], []
    for key, (panel,case,source,spec,obs,cols) in case_map.items():
        ds,target,atoms = spec["dataset"],spec["target"],np.array(spec["atoms"],dtype=str)
        code_map = {"+".join(sorted(atoms[j] for j in range(3) if mask & (1<<j))) or "control":mask for mask in range(8)}
        assert set(code_map) == set(obs.condition)
        code = np.asarray([code_map[c] for c in obs.condition],dtype=np.int8)
        query = code_map[target]
        batches = np.unique(obs.batch.to_numpy(dtype=str))
        bi = np.searchsorted(batches,obs.batch.to_numpy(dtype=str))
        part = np.array([assignment[(ds,c)] for c in obs.cell_id])
        assert np.all(part[obs.prior_split=="train"]=="train")
        expr = np.load(source/"log_expression.npy", mmap_mode="r")
        genes = pd.read_csv(source/"genes.csv",keep_default_na=False).gene_symbol.iloc[cols].to_numpy(dtype=str)
        gene_path = RELEASE/"protocol/frozen"/panel/case/"genes.tsv.gz"
        assert np.array_equal(genes,pd.read_csv(gene_path,sep="\t",keep_default_na=False).gene_symbol)
        fold = ROOT/"data"/key
        fold.mkdir(parents=True,exist_ok=True)
        train = dict(atoms=atoms,target=np.array(target),genes=genes,batches=batches)
        cells = {}
        rowsets = {s:np.flatnonzero(part==s) for s in SPLITS}
        assert np.array_equal(np.sort(np.concatenate(list(rowsets.values()))),np.arange(len(obs)))
        for name in ("train","val"):
            ix = rowsets[name]
            exprs = np.asarray(expr[np.ix_(ix,cols)],dtype=np.float32)
            assert np.isfinite(exprs).all()
            cc, bb = code[ix],bi[ix]
            cells.update({f"X_{name}":exprs,f"code_{name}":cc,f"batch_{name}":bb})
            n = np.zeros((len(batches),8),dtype=np.int64)
            means = np.full((len(batches),8,2000),np.nan,dtype=np.float64)
            variances = np.full_like(means,np.nan)
            for batch in range(len(batches)):
                for cond in range(8):
                    subset = exprs[(cc==cond)&(bb==batch)]
                    n[batch,cond] = len(subset)
                    if len(subset):
                        means[batch,cond] = np.mean(subset,axis=0,dtype=np.float64)
                        variances[batch,cond] = np.var(subset,axis=0,dtype=np.float64)
            train.update({f"n_{name}":n,f"mu_{name}":means,f"var_{name}":variances})
        t = rowsets["test"]
        use = t[code[t]==query]
        test_counts = np.bincount(bi[use], minlength=len(batches))
        assert train["n_train"][:,query].sum() and train["n_val"][:,query].sum() and test_counts.sum()
        assert np.all(train["n_train"][:,0][test_counts>0]>0)
        truth = np.zeros((len(batches),2000),dtype=np.float64)
        for i in np.flatnonzero(test_counts):
            rows = use[bi[use]==i]
            truth[i] = np.mean(expr[np.ix_(rows,cols)],axis=0,dtype=np.float64) - train["mu_train"][i,0]
        test_folder=ROOT/"heldout"/key
        test_folder.mkdir(parents=True,exist_ok=True)
        save(test_folder/"truth.npz",batch_truth=truth,batches=batches,test_batch_counts=test_counts)
        save(fold/"train.npz",**train)
        save(fold/"cells.npz",**cells)
        table = obs[["cell_id","batch","condition"]].assign(split=part)
        table.to_csv(test_folder/"splits.csv",index=False,encoding="utf-8-sig")
        case_stats=table.groupby(["condition","batch","split"]).size().unstack(fill_value=0).reindex(columns=SPLITS,fill_value=0).reset_index()
        strata.append(case_stats.assign(fold=key,dataset=ds,panel=panel,target=target))
        audit.append(dict(fold=key,panel=panel,case=case,dataset=ds,target=target,atoms="+".join(atoms),train=len(rowsets["train"]),validation=len(rowsets["val"]),test=len(rowsets["test"]),target_train=int(train["n_train"][:,query].sum()),target_val=int(train["n_val"][:,query].sum()),target_test=int(len(use)),test_batch_counts=test_counts.tolist(),train_sha256=hashlib.sha256((fold/"train.npz").read_bytes()).hexdigest()))
        print(key,len(use),flush=True)
    assert len(audit)==24
    (ROOT/"fold_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    pd.concat(strata,ignore_index=True).to_csv(ROOT/"split_counts.csv",index=False,encoding="utf-8-sig")

if __name__ == "__main__":
    main()

