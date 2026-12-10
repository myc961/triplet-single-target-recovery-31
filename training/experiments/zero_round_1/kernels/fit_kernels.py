"""Fit two published epistasis kernels on frozen three-locus expression landscapes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODES = np.arange(8)
MASKS = np.array([1, 2, 4])
SINGLE = (0, 1, 2, 4)
PAIRS = (3, 5, 6)
XOR = CODES[:, None] ^ CODES[None, :]
DIFFERENT = (XOR[:, :, None] & MASKS) != 0
WALSH = np.array([[(-1.) ** (int(code & component).bit_count()) for component in CODES]
                  for code in CODES]) / np.sqrt(8.)


def connectedness(params):
    rho = np.exp(params[:3])
    factors = np.where(DIFFERENT, (1 - rho) / (1 + rho), 1.)
    amplitude = np.exp(params[3])
    kernel = amplitude * factors.prod(axis=2)
    derivatives = []
    for i in range(3):
        term = np.prod(np.delete(factors, i, axis=2), axis=2)
        derivatives.append(-2 * amplitude * term * DIFFERENT[:, :, i] * rho[i] / (1 + rho[i]) ** 2)
    return kernel, np.array(derivatives + [kernel])


def local_epistasis(params):
    low = np.exp(params[:4])
    precisions = np.exp(params[4:])
    eig = np.zeros(8)
    eig[list(SINGLE)] = low
    eig[list(PAIRS)] = 1 / (4 * precisions)
    eig[7] = 1 / (4 * precisions.sum())
    return (WALSH * eig) @ WALSH.T


def fit_batch(method, means, var, ns, val_means, val_n, query):
    obs = np.flatnonzero(ns > 0)
    if query in obs or val_n[query] or 0 not in obs:
        raise ValueError("Expected hidden query and observed control")
    Y = means[obs].astype(float)
    sample_var = np.where(ns[obs, None] > 1, var[obs] * ns[obs, None] /
                          np.maximum(ns[obs, None] - 1, 1), 0)
    pooled_variance = (sample_var * (ns[obs, None] - 1)).sum(axis=0) / max(ns[obs].sum() - len(obs), 1)
    # A single observation cannot estimate within-condition variance. Borrow the
    # fold's other measured cells for that case; do not call its uncertainty zero.
    sem2 = np.where(ns[obs, None] > 1, sample_var, pooled_variance) / ns[obs, None]
    center = Y.mean(axis=0)
    scale = np.maximum(Y.std(axis=0), .025)
    Y = (Y - center) / scale
    noise = sem2.T / scale[:, None] ** 2 + 1.e-5
    cov = Y @ Y.T / Y.shape[1]
    I = np.arange(len(obs))
    history = []
    if method == "EpiK":
        # Exact Gaussian multi-readout log likelihood and gradient. Share the
        # three site parameters and amplitude, retain individual readout noise.
        initial = np.array([-1., -1., -1., 0.])
        bounds = [(-8, 8)] * 4
        def objective(x):
            K, dK = connectedness(x)
            Kobs = K[np.ix_(obs, obs)]
            A = np.broadcast_to(Kobs, (Y.shape[1], len(obs), len(obs))).copy()
            A[:, I, I] += noise
            inverse = np.linalg.inv(A)
            alpha = (inverse @ Y.T[:, :, None])[:, :, 0]
            objective_value = .5 * (np.linalg.slogdet(A)[1] + (alpha * Y.T).sum(1)).mean()
            gradient_weight = (inverse - alpha[:, :, None] * alpha[:, None, :]).mean(0)
            gradient = .5 * (dK[:, obs][:, :, obs] * gradient_weight[None]).sum((1, 2))
            return objective_value, gradient
        def callback(x):
            history.append(float(objective(x)[0]))
        best = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                        callback=callback, options={"maxiter": 160, "ftol": 1.e-8})
        K = connectedness(best.x)[0]
    else:
        # Each XOR identifies exactly the subset of mismatching binary loci.
        cov[I, I] -= noise.mean(axis=0)
        bins = XOR[np.ix_(obs, obs)].ravel()
        counts = np.bincount(bins, minlength=8)
        moments = np.bincount(bins, weights=cov.ravel(), minlength=8) / np.maximum(counts, 1)
        def objective(x):
            return (counts * (local_epistasis(x)[0] - moments) ** 2).sum() / counts.sum()
        def callback(x):
            history.append(float(objective(x)))
        best = minimize(objective, np.zeros(7), method="L-BFGS-B", bounds=[(-10, 10)] * 7,
                        callback=callback, options={"maxiter": 240, "ftol": 1.e-12, "gtol": 1.e-8})
        K = local_epistasis(best.x)
    A = np.broadcast_to(K[np.ix_(obs, obs)], (Y.shape[1], len(obs), len(obs))).copy()
    A[:, I, I] += noise
    alpha = np.linalg.solve(A, Y.T[:, :, None])[:, :, 0]
    fitted = (K[:, obs] @ alpha.T) * scale + center
    held = np.flatnonzero(val_n > 0)
    valrmse = np.sqrt(np.mean((val_means[held] - fitted[held]) ** 2)) if len(held) else None
    effect = fitted[query] - means[0]
    if not np.isfinite(effect).all():
        raise FloatingPointError("Non-finite prediction")
    return effect, history, {"params": best.x.tolist(), "optimizer_success": bool(best.success),
                             "message": str(best.message), "iterations": int(best.nit),
                             "objective": float(best.fun), "visible_val_mean_RMSE": valrmse}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["EpiK", "EpistasisEB"])
    args = parser.parse_args()
    models = HERE / "fit" / args.method
    predictions = ROOT / "predictions" / args.method
    for directory in (models, predictions):
        directory.mkdir(exist_ok=True, parents=True)
    for source in sorted((ROOT / "data").glob("*/train.npz")):
        fold = source.parent.name
        data = np.load(source)
        query = 1 << list(data["atoms"]).index(str(data["target"]))
        outputs, summaries, traces = [], [], []
        for i, batch in enumerate(data["batches"]):
            effect, hist, summary = fit_batch(args.method, data["mu_train"][i], data["var_train"][i],
                                               data["n_train"][i], data["mu_val"][i], data["n_val"][i], query)
            outputs.append(effect)
            summaries.append(dict(batch=str(batch), **summary))
            traces.extend((batch, j + 1, loss) for j, loss in enumerate(hist))
        (models / (fold + ".json")).write_text(json.dumps(summaries, indent=2), encoding="utf8")
        with (models / (fold + "_history.csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["batch", "iteration", "training_objective"])
            writer.writerows(traces)
        np.savez_compressed(predictions / (fold + ".npz"), batches=data["batches"],
                            pred=np.array(outputs, dtype=np.float32))
        print(args.method, fold, len(outputs), flush=True)


if __name__ == "__main__":
    main()
