"""Paths are passed by run.py and kept separate from the release checkout."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = Path(os.environ["TRIPLET_PANEL"]).resolve()
OUTPUT = Path(os.environ["TRIPLET_OUTPUT"]).resolve()
UPSTREAM = Path(os.environ["TRIPLET_UPSTREAM"]).resolve()
GENEPT = Path(os.environ.get("TRIPLET_GENEPT", str(UPSTREAM / "genept_targets.npz")))
