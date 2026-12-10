"""Paths are passed by run.py and kept separate from the release checkout."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = Path(os.environ["TRIPLET_PANEL"]).resolve()
OUTPUT = Path(os.environ["TRIPLET_OUTPUT"]).resolve()
class LocalUpstreams:
    paths = __import__("json").loads((HERE.parent / "upstreams_local.json").read_text(encoding="utf-8"))
    def __truediv__(self, suffix):
        parts = Path(suffix).parts
        return Path(self.paths.get(parts[0], HERE / parts[0])).joinpath(*parts[1:])
UPSTREAM = LocalUpstreams()
GENEPT = Path(os.environ.get("TRIPLET_GENEPT", str(UPSTREAM / "genept_targets.npz")))
