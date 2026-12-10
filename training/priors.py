"""Three-target benchmark runner for the previously audited Scouter and scLAMBDA branches."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from runtime import OUTPUT, PANEL, GENEPT as PRIOR_FILE
def configure_runtime(method):
    cache = OUTPUT / "cache" / "priors" / method
    for name in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME"):
        path = cache / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["MPLBACKEND"] = "Agg"
    if method == "scLAMBDA":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(f)


def hash_stream(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        result.update(block)
    return result.hexdigest()


def json_read(path):
    return path.read_text(encoding="utf-8-sig")


def read(path):
    return json.loads(json_read(path))


def plateau(method, epoch, best_epoch):
    if best_epoch == 0:
        return False
    if method == "Scouter":
        return epoch - best_epoch >= 5
    return epoch >= 200 and epoch - best_epoch >= 50


def atomic_save(path, data):
    import torch
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(path)


def copy_history_and_plot(out, history, method, key, budget):
    import matplotlib.pyplot as plt
    import pandas as pd
    frame = pd.DataFrame(history)
    temp = out / "history.tmp"
    frame.to_csv(temp, index=False)
    temp.replace(out / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    axes[0].plot(frame["epoch"], frame["train_loss"])
    val = frame.dropna(subset=["validation_score"])
    axes[1].plot(val["epoch"], val["validation_score"], marker=".", markersize=3)
    axes[0].set_ylabel("Training objective")
    axes[1].set_ylabel("Validation loss" if method == "Scouter" else "Validation effect Pearson")
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.suptitle(f"{method} | {key} | {budget}")
    fig.savefig(out / "training_validation_loss.png", dpi=140)
    plt.close(fig)


def run(method, key, budget):
    import numpy as np
    import pandas as pd
    import torch
    import benchdata as bench
    out = OUTPUT / method / key / budget
    out.mkdir(parents=True, exist_ok=True)
    import importlib
    adapter = importlib.import_module("sclambda_adapter" if method == "scLAMBDA" else "scouter_adapter")
    source, ns = Path(adapter.__file__), vars(adapter)
    runner_type = ns["MODELS"][method]
    fingerprint_data = dict(method=method, case=key, budget=budget, seed=runner_type.seed,
        native_wrapper=sha(source), adapter=sha(Path(__file__)),
        author_sources={p.name: sha(p) for p in ns["source_paths"](method)},
        embeddings=sha(PRIOR_FILE),
        bench=sha(Path(bench.__file__)), split=sha(PANEL / "protocol" / key / "rows.npz"),
        stopping=("original validation loss, min_delta 0.001, patience 5 epochs" if method == "Scouter"
                  else "minimum 200 epochs; highest non-target validation Pearson every ten epochs; five checks without a new best"))
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
    if (out / "config.json").exists() and read(out / "config.json") != fingerprint_data:
        raise ValueError(f"Existing fold has a different configuration: {out}")
    bench.write_json(out / "config.json", fingerprint_data)
    if (out / "final_complete.json").exists():
        done = read(out / "final_complete.json")
        if sha(Path(done["best_checkpoint"])) != done["best_sha256"] or sha(out / "history.csv") != done["history_sha256"]:
            raise ValueError(f"Stored completion no longer matches its artifacts: {out}")
        return
    cuda = method == "Scouter"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("This run uses the previous Scouter CUDA branch; CUDA unavailable")
    torch.set_num_threads(2 if cuda else 4)
    if not cuda:
        torch.set_num_interop_threads(1)
    torch.manual_seed(runner_type.seed)
    fit = ns["Fit"](method, key, budget)
    runner = runner_type(fit)
    best, best_epoch, best_weights, updates, history = None, 0, None, 0, []
    resume_file = out / "last.pt"
    if resume_file.exists():
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint configuration differs")
        runner.net.load_state_dict(state["weights"])
        for obj, saved in zip(runner.opts + runner.scheds, state["optimizer_scheduler"]):
            obj.load_state_dict(saved)
        fit.gen.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        best_weights, updates = state["best_weights"], state["updates"]
        del state
    safeguard = 1000 if cuda else 3000
    while not plateau(method, len(history), best_epoch):
        epoch = len(history) + 1
        if epoch > safeguard:
            raise RuntimeError(f"Validation plateau unconfirmed at {safeguard} epochs; resume requires reviewing and extending guard")
        loss, steps = runner.epoch()
        updates += steps
        val = None
        if not np.isfinite(loss) or steps <= 0:
            raise ArithmeticError(f"Invalid training objective/update at epoch {epoch}")
        if epoch % runner.check_every == 0:
            val = runner.validate()
            if not np.isfinite(val):
                raise ArithmeticError(f"Non-finite validation objective at epoch {epoch}")
            if runner.improved(val, best):
                best, best_epoch = float(val), epoch
                best_weights = {k: v.detach().cpu().clone() for k, v in runner.net.state_dict().items()}
        history.append(dict(epoch=epoch, train_loss=loss, validation_score=val, updates=updates))
        if epoch % 10 == 0 or plateau(method, epoch, best_epoch):
            atomic_save(resume_file, dict(fingerprint=fingerprint, history=history, updates=updates,
                        weights=runner.net.state_dict(), best=best, best_epoch=best_epoch, best_weights=best_weights,
                        optimizer_scheduler=[obj.state_dict() for obj in runner.opts + runner.scheds],
                        numpy_rng=fit.gen.get_state(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if cuda else None))
            tmp = out / "history.tmp"
            pd.DataFrame(history).to_csv(tmp, index=False)
            tmp.replace(out / "history.csv")
            print(f"{method} {key} {budget} epoch={epoch} train={loss:.6g} validation={val} best={best_epoch}", flush=True)
    runner.net.load_state_dict(best_weights)
    best_path = out / "best.pt"
    atomic_save(best_path, dict(epoch=best_epoch, score=best, state=best_weights, fingerprint=fingerprint))
    bench.write_json(out / "training_complete.json", dict(epochs=len(history), best_epoch=best_epoch, updates=updates,
        best_validation=best, best_sha256=sha(best_path), last_sha256=sha(resume_file),
        stop="non_target_validation_patience", validation_plateau=True, fingerprint=fingerprint, reused=False))
    runner.net.eval()
    with torch.inference_mode(), torch.random.fork_rng(devices=[0] if cuda else []):
        torch.manual_seed(3026)
        predictions = {b: runner.delta(pool, fit.target) for b, pool in fit.pools.items()}
    bench.save_eval(key, budget, predictions, out)
    copy_history_and_plot(out, history, method, key, budget)
    bench.write_json(out / "final_complete.json", dict(method=method, case=key, budget=budget, converged=True,
        reused=False, best_checkpoint=str(best_path), best_sha256=sha(best_path), history_sha256=sha(out / "history.csv")))
