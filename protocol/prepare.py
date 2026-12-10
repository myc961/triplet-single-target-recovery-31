"""Rebuild one frozen three-target fold from the public GEO files. See README.md."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def digest(path):
    total = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            total.update(block)
    return total.hexdigest()


def check(test, message):
    if not test:
        raise ValueError(message)


def store_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name, suffix=".tmp", delete=False) as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
    Path(stream.name).replace(path)


def reconstruct_rows(dataset, obs, target):
    """Regenerate the predeclared barcode partitions without reading the counts."""
    parts = {k: [] for k in ("zero", "val", "pool", "test", "added", "all_hidden")}
    is_mouse = dataset == "GSE90063"
    for group_key, group in obs.groupby(["condition", "batch"] if is_mouse else "condition", sort=True):
        cond = group_key[0] if is_mouse else group_key
        rows = group.index.to_numpy()
        if cond == target and not is_mouse:
            rows = sorted(rows, key=lambda ix: hashlib.sha256(("20261201|" + obs.cell_id.iat[ix]).encode()).digest())
            n = max(1, round(.30 * len(rows)))
            test, pool = rows[:n], rows[n:]
            n_few = max(1, round(.10 * len(pool)))
        else:
            key = f"{cond}|{group_key[1]}|seed0" if is_mouse else f"{cond}|seed0"
            if cond == target:
                key = f"{dataset}|{target}|{group_key[1]}|target_budget_split|seed0"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
            rows = np.random.default_rng(seed).permutation(rows)
            n = int(.7 * len(rows))
            if cond == target:
                pool, test = rows[:n], rows[n:]
                n_few = max(1, int(.10 * len(pool)))
            else:
                n = max(1, n)
                parts["zero"].extend(rows[:n])
                parts["val"].extend(rows[n:n + int(.15 * len(rows))])
                continue
        parts["test"].extend(test)
        parts["pool"].extend(pool)
        parts["added"].extend(pool[:n_few])
        parts["all_hidden"].extend(rows)
    parts["few10"] = parts["zero"] + parts["added"]
    return {k: np.sort(np.asarray(v, dtype=np.int64)) for k,v in parts.items()}




def frozen(panel, key):
    spec = MANIFEST[panel][key]
    ds = key.split("_", 1)[0]
    fold = HERE / "frozen" / panel / key
    table = fold.parent / f"{ds}_cells.tsv.gz"
    check(digest(table) == spec["cell_table_sha256"], f"Wrong cell manifest for {key}")
    for name, expected in spec["sha256"].items():
        check(digest(fold / name) == expected, f"Wrong frozen file {fold.name}/{name}")
    obs = pd.read_csv(table, sep="\t", keep_default_na=False)
    check(obs.cell_id.is_unique and len(obs) == spec["source_cells"], "Cell identifiers")
    with np.load(fold / "rows.npz", allow_pickle=False) as f:
        rows = {k: f[k] for k in f.files}
    for k, regenerated in reconstruct_rows(ds, obs, spec["target"]).items():
        check(np.array_equal(regenerated, rows[k]), f"Frozen split differs from deterministic split: {key}/{k}")
    zero, val, test, pool, added = (rows[k] for k in ("zero", "val", "test", "pool", "added"))
    for k in ("zero", "val", "test", "pool", "few10", "added", "all_hidden"):
        a = rows[k]
        check(len(np.unique(a)) == len(a) and np.all((a >= 0) & (a < len(obs))), k)
    core = np.concatenate([zero, val, test, pool])
    check(len(np.unique(core)) == len(core), "Overlapping partitions")
    check(set(test) | set(pool) == set(np.flatnonzero(obs.condition.eq(spec["target"]))), "Target partition")
    check(set(rows["all_hidden"]) == set(test) | set(pool), "Hidden rows")
    check(set(added) <= set(pool) and set(rows["few10"]) == set(zero) | set(added), "Few-shot exposure")
    check(len(set(rows["panel"])) == 2000, "Feature count")
    for k, field in [("train_zero","zero"),("train_few","few10"),("test","test"),("val","val"),
                     ("hidden_all","all_hidden"),("pool","pool"),("added","added")]:
        check(len(rows[field]) == spec[k], f"{field} count")
    return ds, spec, fold, obs, rows


def raw_path(directory, item):
    file = directory / item["filename"]
    check(file.is_file(), f"Missing {file.name}. Download {item['url']}")
    check(file.stat().st_size == item["bytes"] and digest(file) == item["sha256"], f"File integrity: {file.name}")
    return file


def original_column(filename):
    with gzip.open(filename, "rt", encoding="utf-8", newline="") as f:
        data = csv.reader(f)
        check(next(data) == ["", "0"], filename.name)
        items = []
        for i, (index, value) in enumerate(data):
            check(int(index) == i, filename.name)
            items.append(value)
    return items


def mouse(directory, obs):
    files = [raw_path(directory, item) for item in SOURCES["GSE90063"]["files"]]
    counts_file, cell_file, gene_file, guide_file = files
    positions = obs.source_column_0based.to_numpy()
    cells = np.asarray(original_column(cell_file))
    check(np.array_equal(cells[positions], obs.cell_id), "RNA and cell barcode order differ")
    expected_guides = {bar: set() for bar in obs.cell_id}
    csv.field_size_limit(10_000_000)
    with gzip.open(guide_file, "rt", encoding="utf-8", newline="") as f:
        for guide, barcodes in csv.reader(f):
            for bar in barcodes.split(","):
                if bar.strip() in expected_guides:
                    expected_guides[bar.strip()].add(guide)
    for row in obs.itertuples():
        guides = expected_guides[row.cell_id]
        check("|".join(sorted(guides)) == row.guide_ids, "GEO guide mismatch")
        if not guides:
            raise ValueError("Missing measured guide call")
        targets = {g.rsplit("_", 1)[0].removeprefix("m_") for g in guides if "MouseNTC" not in g}
        check(("+".join(sorted(targets)) or "control") == row.condition, "Guide target mismatch")
    symbols = original_column(gene_file)
    genes = pd.DataFrame({"source_gene_label": symbols, "gene_id": [g.split("_",1)[0] for g in symbols],
                          "gene_symbol": [g.split("_",1)[1] for g in symbols]})
    with gzip.open(counts_file,"rb") as f, threadpool_limits(limits=2):
        matrix = mmread(f)
    check(matrix.shape == (len(genes),len(cells)), "Unexpected raw shape")
    return matrix.tocsc()[:, positions].T.tocsr(), genes


def collide(directory, obs, source_columns, tempdir):
    spec = SOURCES["GSE211862"]
    item = spec["files"][0]
    # An explicitly supplied, verified decompressed file avoids redundant copies.
    uncompressed = directory / item["filename"].removesuffix(".gz")
    if not uncompressed.is_file():
        archive = raw_path(directory, item)
        uncompressed = tempdir / "replicate1.h5ad"
        with gzip.open(archive, "rb") as f, uncompressed.open("wb") as out:
            shutil.copyfileobj(f, out)
    check(digest(uncompressed) == spec["uncompressed_h5ad_sha256"], "H5AD SHA-256")
    positions = obs.source_row.to_numpy()
    with h5py.File(uncompressed) as f:
        check(np.array_equal(f["obs/index"].asstr()[:][positions], obs.cell_id), "Cell barcode order")
        def strings(key):
            g = f[f"obs/{key}"]
            codes = g["codes"][:][positions]
            check((codes >= 0).all(), "Missing category")
            return g["categories"].asstr()[:][codes]
        check((strings("time") == "48h").all() and np.array_equal(strings("batch"), obs.batch), "Time/batch")
        check(np.array_equal(strings("inferred_category_real"), obs.source_label), "Perturbation labels")
        gs = f["raw/var/_index"].asstr()[:][source_columns]
        g = f["raw/X"]
        a = sparse.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g.attrs["shape"]))
        return a[positions][:, source_columns].tocsr(), pd.DataFrame({"gene_symbol":gs,"source_column":source_columns})


def build(raw_dir, out_root, panel, key):
    ds, spec, fold, obs, rows = frozen(panel,key)
    root = out_root.resolve() / panel
    source = root / "data" / key
    source.parent.mkdir(parents=True, exist_ok=True)
    row_dir = root / "protocol" / key
    row_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = source / "complete.json"
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=source.parent,prefix=key+"-") as temporary:
            tempdir = Path(temporary)
            work = tempdir / "data"
            work.mkdir()
            columns = np.load(fold / "source_genes.npy",allow_pickle=False)
            if ds == "GSE90063":
                matrix, genes = mouse(raw_dir, obs)
            else:
                matrix, genes = collide(raw_dir, obs, columns, tempdir)
            check(np.isfinite(matrix.data).all() and np.equal(matrix.data, np.floor(matrix.data)).all()
                  and np.all(matrix.data >= 0) and np.max(matrix.data) < 2**31, "Invalid counts")
            matrix = matrix.astype(np.int32)
            gp = pd.read_csv(fold/"genes.tsv.gz",sep="\t",keep_default_na=False)
            check(np.array_equal(genes.gene_symbol.values[rows["panel"]],gp.gene_symbol.values), "Feature identity")
            genes.to_csv(work/"genes.csv",index=False)
            libs = np.asarray(matrix.sum(axis=1)).ravel()
            check((libs>0).all(), "Empty library")
            if ds=="GSE90063":
                libs=libs.astype(np.float64)
            np.save(work/"library.npy",libs)
            sparse.save_npz(work/"raw_counts.npz",matrix)
            logged=np.lib.format.open_memmap(work/"log_expression.npy",mode="w+",dtype="float32",shape=matrix.shape)
            for start in range(0,len(obs),128):
                stop=start+128
                block=matrix[start:stop].toarray().astype(np.float64)
                logged[start:stop]=np.log1p(block*10000/libs[start:stop,None])
            logged.flush()
            del logged
            doses=np.array([[float(t in c.split("+")) for t in spec["atoms"]] for c in obs.condition],dtype=np.float32)
            np.save(work/"dosage.npy",doses)
            np.save(work/"panel.npy",rows["panel"])
            np.save(work/"selected_source_genes.npy",columns)
            remaining=np.setdiff1d(np.arange(len(obs),dtype=np.int64),np.r_[rows["zero"],rows["val"],rows["all_hidden"]])
            obs=obs.copy()
            for role, ix in [("train",rows["zero"]),("validation",rows["val"]),("target_test",rows["all_hidden"]),("other_test",remaining)]:
                np.save(work/(role+".npy"),ix)
                obs.loc[ix,"role"]=role
            obs.to_csv(work/"obs.csv",index=False,encoding="utf-8-sig")
            for name in ("normalization.npz","qc.npy"):
                shutil.copyfile(fold/name, work/name)
            meta = {"dataset":ds,"target":spec["target"],"atoms":spec["atoms"],"cohort_rows":len(obs),
                    "frozen_rows":spec["row_hash"],"artifacts":{p.name:digest(p) for p in sorted(work.iterdir())}}
            store_json(work/"complete.json",meta)
            work.rename(source)
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    check(receipt["frozen_rows"]==spec["row_hash"] and all(digest(source/name)==h for name,h in receipt["artifacts"].items()),"Prepared fold changed")
    shutil.copyfile(fold/"rows.npz", row_dir/"rows.npz")
    common={"source":str(source), "receipt":digest(receipt_path)}
    for name, item in [
        ("cases",dict(key=key,dataset=ds,target=spec["target"],atoms=spec["atoms"],covariates=spec["covariates"],source=str(source))),
        ("frozen",dict(**common, **{k: spec[k] for k in ("genes","source_cells","hidden_all","test","pool","added","train_zero","train_few","val","row_hash","batch_count")},case=spec["target"]))
    ]:
        f=root/"protocol"/(name+".json")
        data=json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        data[key]=item
        store_json(f,data)
    print(panel,key,source)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true",help="check all 24 published folds without GEO downloads")
    p.add_argument("--raw",type=Path,help="directory containing the source files from sources.json")
    p.add_argument("--out",type=Path,help="prepared data workspace")
    p.add_argument("--panel",type=int,choices=(1,2,3,4))
    p.add_argument("--case",help="e.g. GSE211862_Myod1; omit to prepare all six folds in the panel")
    args=p.parse_args()
    if args.verify:
        for panel,cases in MANIFEST.items():
            for key in cases:
                frozen(panel,key)
        print("Verified 24 folds and the shared test sets for both budgets.")
        return
    if args.raw is None or args.out is None or args.panel is None:
        p.error("provide --raw, --out and --panel (or --verify)")
    panel=f"panel{args.panel}"
    if args.case and args.case not in MANIFEST[panel]:
        p.error(f"{args.case} not in {panel}; choose from {', '.join(MANIFEST[panel])}")
    for key in ([args.case] if args.case else MANIFEST[panel]):
        build(args.raw,args.out,panel,key)

if __name__=="__main__":
    main()
