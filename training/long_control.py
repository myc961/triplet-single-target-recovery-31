"""Validation-only stopping and verified reuse of identical legacy Stat3 fits."""
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np

from environment import OUT, PUBLIC
from benchdata import digest, write_json

RULES = {
    "SAMS-VAE": ("validation_loss", 100, 30),
    "CRADLE-VAE": ("validation_loss", 50, 50),
    "CellCap": ("validation_reconstruction", 50, 50),
    "scDisInFact": ("validation_loss", 101, 50),
}
REL_DELTA = 1e-4


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def progress(method, history):
    column, minimum, patience = RULES[method]
    anchor = None
    last = 0
    for index, point in enumerate(history, 1):
        v = float(point[column])
        if not math.isfinite(v):
            raise FloatingPointError(f"{method} has a nonfinite {column} at check {index}")
        if anchor is None or anchor - v > REL_DELTA * max(abs(anchor), 1e-8):
            anchor, last = v, index
    return dict(metric=column, minimum_checks=minimum, patience_checks=patience,
                relative_min_delta=REL_DELTA, validation_checks=len(history),
                checks_since_material_improvement=len(history)-last,
                converged=len(history)>=minimum and len(history)-last>=patience)


def stopping_rule(method):
    col, minimum, patience = RULES[method]
    return {"metric": col, "minimum_checks": minimum, "patience_checks": patience,
            "relative_min_delta": REL_DELTA, "checkpoint_selection": "raw minimum validation score"}


def import_or_resume(out, method, key, budget, fingerprint):
    import torch
    from training_utils import reconcile_checkpoint, signature
    reconcile_checkpoint(out)
    if (out / "last.pt").is_file():
        checkpoint = torch.load(out / "last.pt", weights_only=False, map_location="cpu")
        assert checkpoint["fingerprint"] == fingerprint
        return checkpoint
    return None


def halt_unconverged(method, out, history):
    status = progress(method, history)
    write_json(out / "unconverged_at_cap.json", status)
    raise RuntimeError("Safety cap reached while validation had not plateaued. Resume last.pt with a higher cap.")


def draw_curve(method, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    h = pd.read_csv(out / "history.csv")
    f, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for ax, key, title in zip(axes, ("train_loss", RULES[method][0]), ("Training objective", "Validation selection criterion")):
        ax.plot(h["step"], h[key], lw=1.3)
        ax.set(xlabel="Optimizer updates", ylabel=key, title=title)
        ax.grid(alpha=.22)
    f.suptitle(f"{method} | {out.parent.name} | {out.name}")
    f.savefig(out / "training_validation_loss.png", dpi=145)
    plt.close(f)
