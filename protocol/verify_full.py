"""Verify all 24 released full allocations and optionally rebuilt numeric inputs."""
import argparse, csv, gzip, hashlib, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "full"

def read_rows(path, gz):
    opener = gzip.open if gz else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", type=Path, help="Rebuilt full experiment tree with data/ and heldout/")
    arg = parser.parse_args()
    manifest = json.loads((ROOT/"fold_audit.json").read_text(encoding="utf8"))
    assert len(manifest) == len({fold["fold"] for fold in manifest}) == 24
    seen = {}
    for fold in manifest:
        key = fold["fold"]
        rows = read_rows(ROOT/"assignments"/(key+".csv.gz"), True)
        assert len(rows) == len({r["cell_id"] for r in rows})
        assert Counter(r["split"] for r in rows) == {"train":fold["train"],"val":fold["validation"],"test":fold["test"]}
        target = Counter(r["split"] for r in rows if r["condition"] == fold["target"])
        assert tuple(target[r] for r in ("train","val","test")) == tuple(fold[f"target_{r}"] for r in ("train","val","test"))
        for r in rows:
            ident = (fold["dataset"], r["cell_id"])
            value = (r["condition"], r["batch"], r["split"])
            assert seen.setdefault(ident, value) == value, ident
        if arg.rebuilt:
            assert rows == read_rows(arg.rebuilt/"heldout"/key/"splits.csv",False), key
            npz=arg.rebuilt/"data"/key/"train.npz"
            assert hashlib.sha256(npz.read_bytes()).hexdigest() == fold["train_sha256"], key
    print(f"Verified {len(manifest)} full splits and {len(seen)} consistently assigned cells.")

if __name__ == "__main__":
    main()
