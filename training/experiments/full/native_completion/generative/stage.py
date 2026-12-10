"""Stage pinned native model adapters and strict full assignments without editing upstream."""
import hashlib
import json
from pathlib import Path
import os
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FULL = HERE.parents[1]
ROOT = FULL.parents[2]
TRAINING = ROOT / "training"
PREPARED = Path(os.environ.get("TRIPLET_PREPARED", ROOT / "work")).resolve()
UPSTREAM = Path(os.environ.get("TRIPLET_SOURCES", ROOT / "upstream")).resolve()
UPSTREAMS = {m: UPSTREAM / m for m in
             ("SAMS-VAE", "CRADLE-VAE", "PerturbedVAE", "CellCap", "scDisInFact")}

FILES = (
    "benchdata.py", "cradle_adapter.py", "environment.py", "fetch_sources.py",
    "fit_cellcap_long.py", "fit_native_vae.py", "fit_pvae.py", "fit_scdis_long.py", "long_control.py",
    "native_adapter.py", "native_config.json", "native_pvae.py", "numeric_compat.py",
    "numeric_loss64.py", "pvae_config.json", "pvae_source_hashes.json", "runtime.py",
    "training_utils.py", "upstreams.json",
)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def hashfile(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
        return h.hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected unique source text: {old}")
    return source.replace(old, new)

def stage_files():

    mapping = {
        "benchdata.py": [
            ('BUDGETS = ("zero", "few10")', 'BUDGETS = ("full",)'),
            ("def save_eval(key,budget,dict_by_batch,outdir):",
             "def save_eval(key,budget,dict_by_batch,outdir):"),
        ],
        "fit_native_vae.py": [
            ('config["target_validation"]==0', 'config["target_validation"]>0'),
            ('assert (config["target_train"]>0)==(budget=="few10")', 'assert config["target_train"]>0 and budget=="full"'),
        ],
        "fit_pvae.py": [
            ('self.target in self.conditions[self.val]', 'self.target not in self.conditions[self.val]'),
            ('No target single-cell validation.', 'Includes full-budget target validation; test withheld.'),
        ],
        "fit_cellcap_long.py": [
            ('not c["obs"].condition.iloc[va].eq(c["target"]).any()', 'c["obs"].condition.iloc[va].eq(c["target"]).any()'),
            ('all held-out non-target validation rows', 'all fixed validation rows, including target singles'),
        ],
        "fit_scdis_long.py": [
            ('not obs.condition.iloc[va].eq(c["target"]).any()', 'obs.condition.iloc[va].eq(c["target"]).any()'),
        ],
    }
    destination = HERE / "adapter"
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in FILES:
        source = (TRAINING / name).read_text(encoding="utf-8-sig")
        for old, new in mapping.get(name,()):
            source = substitute(source, old, new)
        if name == "runtime.py":
            source = substitute(source, 'UPSTREAM = Path(os.environ["TRIPLET_UPSTREAM"]).resolve()',
                """class LocalUpstreams:
    paths = __import__("json").loads((HERE.parent / "upstreams_local.json").read_text(encoding="utf-8"))
    def __truediv__(self, suffix):
        parts = Path(suffix).parts
        return Path(self.paths.get(parts[0], HERE / parts[0])).joinpath(*parts[1:])
UPSTREAM = LocalUpstreams()""")
        if name.endswith(".py"):
            compile(source, str(destination/name), "exec")
        target = destination / name
        blob = source.encode("utf-8")
        if target.exists() and target.read_bytes()!=blob:
            raise ValueError(f"Existing staged code differs: {target}")
        target.write_bytes(blob)
        manifest[name] = {"source_sha256": hashfile(TRAINING/name), "staged_sha256": hashfile(target)}
    write_json(HERE / "adapter_manifest.json", manifest)
    actual = {}
    expected = read(TRAINING/"upstreams.json")
    for method, tree in UPSTREAMS.items():
        head = subprocess.check_output(["git","--no-optional-locks","-C",str(tree),"rev-parse","HEAD"], text=True).strip()
        if head!=expected[method][1]:
            raise ValueError((method,tree,head,expected[method][1]))
        subprocess.run(["git","--no-optional-locks","-C",str(tree),"diff","--quiet","HEAD","--"],check=True)
        actual[method] = str(tree.resolve())
    write_json(HERE / "upstreams_local.json", actual)

def stage_folds():
    audits = read(FULL/"fold_audit.json")
    assert len(audits)==24
    receipts = []
    for panel in ("panel1","panel2","panel3","panel4"):
        folder = HERE/"panels"/panel/"protocol"
        cases = read(PREPARED/panel/"protocol/cases.json")
        frozen = read(PREPARED/panel/"protocol/frozen.json")
        for item in (f for f in audits if f["panel"]==panel):
            case,fold,target = item["case"],item["fold"],item["target"]
            upstream = PREPARED/panel/"protocol"/case/"rows.npz"
            assert hashfile(upstream)==frozen[case]["row_hash"], upstream
            with np.load(upstream, allow_pickle=False) as old:
                genes = old["panel"].copy()
            src = Path(cases[case]["source"])
            cols = ["cell_id","condition","batch"]
            obs = pd.read_csv(src/"obs.csv", usecols=cols, dtype=str, keep_default_na=False).set_index("cell_id")
            all_splits = FULL/"heldout"/fold/"splits.csv"
            meta = pd.read_csv(all_splits, dtype=str, keep_default_na=False).set_index("cell_id")
            assert obs.index.is_unique and meta.index.is_unique and set(obs.index)==set(meta.index)
            meta = meta.loc[obs.index]
            assert np.array_equal(obs[["batch","condition"]],meta[["batch","condition"]])
            cond = obs.condition.to_numpy()
            split = meta.split.to_numpy()
            tr,va,te = (np.flatnonzero(split==v) for v in ("train","val","test"))
            target_test = te[cond[te]==target]
            assert (len(tr),len(va),len(te))==(item["train"],item["validation"],item["test"])
            assert (sum(cond[tr]==target),sum(cond[va]==target),len(target_test))==tuple(item[k] for k in ("target_train","target_val","target_test"))
            train_file = FULL/"data"/fold/"train.npz"
            assert hashfile(train_file)==item["train_sha256"]
            with np.load(train_file, allow_pickle=False) as infile:
                actual = pd.read_csv(src/"genes.csv",keep_default_na=False).gene_symbol.iloc[genes].to_numpy(dtype=str)
                assert np.array_equal(actual,infile["genes"])
                ordered_batches = np.sort(obs.batch.unique().astype(str))
                assert np.array_equal(ordered_batches,infile["batches"])
            rows = folder/case/"rows.npz"
            rows.parent.mkdir(parents=True,exist_ok=True)
            if rows.exists():
                with np.load(rows, allow_pickle=False) as prior:
                    assert all(np.array_equal(prior[k], v) for k,v in [("full",tr),("val",va),("test",target_test),("panel",genes)])
            else:
                np.savez(rows,full=tr,val=va,test=target_test,panel=genes)
            frozen[case].update(row_hash=hashfile(rows), split_hash=hashfile(all_splits), protocol="full701515", full_train=len(tr), val=len(va), test=len(target_test))
            receipts.append({"fold":fold,"source":str(src),"rows_sha256":frozen[case]["row_hash"],"full_split_sha256":frozen[case]["split_hash"]})
        write_json(folder/"cases.json", cases)
        write_json(folder/"frozen.json", frozen)
    assert len(receipts)==24
    write_json(HERE/"fold_receipts.json",receipts)

if __name__=="__main__":
    stage_files()
    stage_folds()
    print("Prepared audited strict full inputs and native adapters",flush=True)