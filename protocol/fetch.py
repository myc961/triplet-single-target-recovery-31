import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

MANIFEST = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item, dest):
    target = dest / item["filename"]
    if target.exists():
        if target.stat().st_size != item["bytes"] or digest(target) != item["sha256"]:
            raise ValueError(f"Existing file has unexpected size or checksum: {target.name}")
        return
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        candidate = Path(temp) / item["filename"]
        with urlopen(item["url"], timeout=90) as source, candidate.open("wb") as f:
            shutil.copyfileobj(source, f, length=1024*1024)
        if candidate.stat().st_size != item["bytes"] or digest(candidate) != item["sha256"]:
            raise ValueError(f"Downloaded file failed integrity check: {target.name}")
        candidate.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the exact public GEO input files and verify SHA-256.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(MANIFEST), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for study in args.dataset or sorted(MANIFEST):
        for entry in MANIFEST[study]["files"]:
            fetch(entry, args.out)
            print(study, entry["filename"])
