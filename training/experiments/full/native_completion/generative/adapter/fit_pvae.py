"""Run one native PerturbedVAE fit on a published three-target rotation."""
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "pvae_config.json").read_text(encoding="utf-8"))
CFG = CONFIG["perturbed"]
FIELDS = ["epoch", "step", "train_loss", "validation_loss", "seconds"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else legacy_digest(f)


def legacy_digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(4 * 1024**2), b""):
        checksum.update(block)
    return checksum.hexdigest()


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def rng_state(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(states, device):
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(states[3].cpu(), device)


def atomic_torch(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def write_history(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


class Fold:
    def __init__(self, case, source, device):
        self.device = device
        self.X = case["X"]
        self.atoms = case["atoms"]
        self.target = case["target"]
        self.conditions = case["obs"]["condition"].to_numpy()
        self.batches = case["obs"]["batch"].to_numpy()
        self.train = case["train"]
        self.val = case["val"]
        self.D = np.load(source / "dosage.npy", allow_pickle=False)
        if self.D.shape != (len(self.X), len(self.atoms)):
            raise ValueError("Dosage dimensions disagree with published atom list")
        for i, atom in enumerate(self.atoms):
            rows = np.flatnonzero(self.conditions == atom)
            if len(rows) and not np.all(self.D[rows] == np.eye(len(self.atoms))[i]):
                raise ValueError(f"Dosage ordering differs at {atom}")
        self.nt = self.train[self.conditions[self.train] == "control"]
        self.factual = self.train[self.D[self.train].sum(axis=1) > 0]
        self.val_factual = self.val[self.D[self.val].sum(axis=1) > 0]
        if len(self.nt) == 0 or len(self.val_factual) == 0 or self.target not in self.conditions[self.val]:
            raise ValueError("Check training control and validation conditions")
        if len(self.X[self.factual[0]]) != 2000:
            raise ValueError("Expected 2,000 evaluation genes")

    def tensor(self, values):
        return torch.as_tensor(np.array(values, copy=True), dtype=torch.float32, device=self.device)


@torch.no_grad()
def validate(model, fold, max_steps, device):
    state = rng_state(device)
    previous = dict(model.net.coeffs)
    model.net.eval()
    try:
        seed(9301)
        model.coefficients(max_steps, max_steps, full=True)
        rows = fold.val_factual
        blocks = np.array_split(rows, int(np.ceil(len(rows) / 64)))
        loss = sum(float(model.loss(ids)[0]) * len(ids) for ids in blocks) / len(rows)
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite fixed-coefficient validation loss")
        return loss
    finally:
        restore_rng(state, device)
        model.net.coeffs = previous
        model.net.train()


@torch.no_grad()
def predict(model, fold):
    all_controls = fold.nt
    model.net.eval()
    result = {}
    try:
        for batch in sorted(set(fold.batches[fold.train])):
            fold.nt = all_controls[fold.batches[all_controls] == batch]
            if not len(fold.nt):
                raise ValueError(f"Missing train control for {batch}")
            means = model.predict()
            result[batch] = means[fold.target] - means["control"]
    finally:
        fold.nt = all_controls
    return result


def fit(panel, case_name, budget, upstream, out, device, check=False):
    """Fit one frozen fold; check=True exercises the network without any optimizer updates."""
    out.mkdir(parents=True, exist_ok=True)
    import benchdata
    if case_name not in benchdata.CASES:
        raise ValueError(f"{case_name} not in {panel.name}")
    device = torch.device(device)
    seed(0)
    case = benchdata.get_case(case_name, budget)
    source = Path(benchdata.specs[case_name]["source"])
    fold = Fold(case, source, device)
    from native_pvae import Perturbed, native_sampler
    model = Perturbed(upstream, fold, CONFIG)
    sampler = native_sampler(upstream, fold, CFG["batch"])
    steps_limit = CFG["max_epochs"] * len(sampler)
    opt = torch.optim.Adam(model.net.parameters(), lr=CFG["lr"], weight_decay=CFG.get("weight_decay", 0.0))
    from fetch_sources import verify_perturbedvae_sources
    sources = verify_perturbedvae_sources(upstream)
    for name in ("native_pvae.py", "pvae_config.json", "fit_pvae.py"):
        sources[name] = digest(ROOT / name)
    frozen = panel / "protocol" / case_name / "rows.npz"
    protocol = dict(method="PerturbedVAE", panel=panel.name, case=case_name, budget=budget,
                    seed=0, device=str(device), training=CFG, evaluation=CONFIG["evaluation"], validation_seed=9301,
                    fit_rows=len(fold.train), validation=len(fold.val), perturbation_fit_rows=len(fold.factual),
                    perturbation_val_rows=len(fold.val_factual), steps_per_epoch=len(sampler), maximum_epochs=CFG["max_epochs"],
                    atom_order=fold.atoms, frozen_split_sha256=digest(frozen), parameters=sum(v.numel() for v in model.net.parameters()),
                    sources=sources,
                    gene_order_sha256=hashlib.sha256("\n".join(case["genes"]).encode()).hexdigest(),
                    data_receipt=read_json(panel / "protocol" / "frozen.json")[case_name]["receipt"],
                    selection="Minimum native validation loss with final annealing weights from epoch 46, patience 20 checks. Includes full-budget target validation; test withheld.",
                    prediction="2500 same-latent target/control draws per batch, same-batch training controls (seed 19101, chunks of 50)")
    if check:
        tick = time.monotonic()
        model.net.train()
        rows = fold.factual[next(iter(sampler))]
        model.coefficients(0, steps_limit)
        loss, _ = model.loss(rows)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.net.parameters(), CFG["clip"], error_if_nonfinite=True)
        val = validate(model, fold, steps_limit, device)
        means = predict(model, fold)
        if not all(v.shape == (2000,) and np.isfinite(v).all() for v in means.values()):
            raise ValueError("Invalid predicted effect vector")
        summary = dict(panel=panel.name, case=case_name, budget=budget, device=str(device),
                       batch=len(rows), parameters=protocol["parameters"], step0_loss=float(loss.detach()),
                       validation=val, grad_norm=float(norm), prediction_batches=len(means), elapsed_seconds=time.monotonic()-tick,
                       optimizer_updates=0, steps_per_epoch=len(sampler), split_hash=protocol["frozen_split_sha256"])
        benchdata.write_json(out / "selfcheck.json", summary)
        print(json.dumps(summary), flush=True)
        return
    proto = out / "protocol.json"
    if proto.exists() and read_json(proto) != protocol:
        raise ValueError("Protocol fingerprint changed for this output")
    benchdata.write_json(proto, protocol)
    if (out / "final_complete.json").exists():
        receipt = read_json(out / "final_complete.json")
        if all((out / name).is_file() and digest(out / name) == sha for name, sha in receipt["sha256"].items()):
            return
        raise ValueError("Completed fold receipt verification failed")
    best_path, latest = out / "best.pt", out / "last.pt"
    epoch = step = bad = 0
    history = []
    best = math.inf
    elapsed = 0.
    if latest.exists():
        last = torch.load(latest, map_location="cpu", weights_only=False)
        if last["protocol_sha256"] != digest(proto):
            raise ValueError("Saved fit belongs to different protocol")
        model.net.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        step, epoch, bad, best = (last[k] for k in ("step","epoch","bad","best"))
        history = last["history"]
        elapsed = history[-1]["seconds"]
        sampler.batches = last["sampler_batches"]
        restore_rng(last["rng"], device)
    start = time.monotonic()
    while epoch < CFG["max_epochs"] and bad < CFG["patience"]:
        epoch += 1
        total_loss, nrows = 0., 0
        model.net.train()
        for local in sampler:
            rows = fold.factual[local]
            model.coefficients(step, steps_limit)
            opt.zero_grad(set_to_none=True)
            loss, _ = model.loss(rows)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.net.parameters(), CFG["clip"], error_if_nonfinite=True)
            opt.step()
            step += 1
            total_loss += float(loss.detach()) * len(rows)
            nrows += len(rows)
        val = validate(model, fold, steps_limit, device)
        if nrows != len(fold.factual):
            raise AssertionError("Native sampler did not visit all training perturbation cells")
        history.append(dict(epoch=epoch, step=step, train_loss=total_loss/nrows, validation_loss=val,
                            seconds=elapsed+time.monotonic()-start))
        if epoch >= CFG["selection_start_epoch"]:
            if val < best:
                best, bad = val, 0
                atomic_torch(best_path, dict(model=model.net.state_dict(),step=step,epoch=epoch,validation_loss=val))
            else:
                bad += 1
        write_history(out / "history.csv", history)
        if epoch % 5 == 0 or epoch == CFG["max_epochs"] or bad >= CFG["patience"]:
            atomic_torch(latest, dict(model=model.net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,step=step,
                                     protocol_sha256=digest(proto),bad=bad,best=best,history=history,
                                     sampler_batches=sampler.batches,rng=rng_state(device)))
        print(f"{panel.name} {case_name} {budget} epoch={epoch} step={step} train={total_loss/nrows:.6g} val={val:.6g}",flush=True)
    ck = torch.load(best_path,map_location=device,weights_only=False)
    model.net.load_state_dict(ck["model"])
    eligible = [row for row in history if row["epoch"] >= CFG["selection_start_epoch"]]
    selected = min(eligible, key=lambda row: row["validation_loss"])
    if selected["epoch"] != ck["epoch"] or selected["validation_loss"] != ck["validation_loss"]:
        raise ValueError("Best checkpoint does not match validation history")
    effects = predict(model, fold)
    reason = "patience" if bad >= CFG["patience"] else "max_epochs"
    benchdata.write_json(out / "provenance.json",
                         dict(type="new native fit", best_epoch=ck["epoch"],best_step=ck["step"],stop_epoch=epoch,
                              completed_updates=step,stop_reason=reason,best_validation_loss=ck["validation_loss"],
                              sha256=digest(best_path),history_sha256=digest(out / "history.csv"),
                              protocol_sha256=digest(proto),source_commit=CFG["commit"],elapsed_seconds=history[-1]["seconds"]))
    benchdata.save_eval(case_name, budget, effects, out)
    files = ["protocol.json", "best.pt", "history.csv", "metrics.json", "paired_vectors.npz",
             "predictions_by_batch.npz", "provenance.json"]
    if budget == "zero":
        files.append("all_hidden_vectors.npz")
    benchdata.write_json(out / "final_complete.json", dict(origin="new", panel=panel.name, case=case_name,
                         budget=budget, best_epoch=ck["epoch"], stop_epoch=epoch,
                         sha256={name:digest(out / name) for name in files}))
    print(f"Complete {out}", flush=True)
