"""Complete-search BITS for three binary perturbations with 2,000 separate responses."""
import csv
import itertools
import json
from pathlib import Path

from numba import njit
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIT = ROOT / "kernels" / "fit" / "BITS"
PRED = ROOT / "predictions" / "BITS"
GAMMAS = (.04, .20)
LAMBDAS = (.06, .25, .6)
RELAX = (0., .5, 1.)


def make_terms():
    masks, names, orders = [], [], []
    for order in (1, 2, 3):
        for indices in itertools.combinations(range(3), order):
            for pattern in itertools.product((1, 0), repeat=order):
                if order == 1 and pattern == (0,):
                    continue  # With an intercept, 1-X and X give the very same stump.
                names.append(" & ".join(("" if value else "!") + "ABC"[i] for i, value in zip(indices, pattern)))
                orders.append(order)
                masks.append([all(((code >> i) & 1) == value for i, value in zip(indices, pattern))
                              for code in range(8)])
    return np.array(masks, dtype=float).T, np.array(names), np.array(orders)


FEATURES, NAMES, ORDERS = make_terms()


@njit
def lasso(Z, w, response, active, frac):
    """Cyclic coordinate descent; input term columns have weighted unit variance."""
    n, p = Z.shape
    ng = response.shape[1]
    coefficients = np.zeros((p, ng))
    worst_kkt = 0.
    for g in range(ng):
        inds = np.flatnonzero(active[:, g])
        if len(inds) == 0:
            continue
        residual = response[:, g].copy()
        lmax = 0.
        for j in inds:
            a = sum(w * Z[:, j] * residual)
            lmax = max(lmax, abs(a))
        lam = max(frac * lmax, 1.e-10)
        for sweep in range(700):
            max_change = 0.
            for j in inds:
                old = coefficients[j, g]
                opt = old + sum(w * Z[:, j] * residual)
                new = max(opt - lam, 0.) - max(-opt - lam, 0.)
                if old != new:
                    residual -= (new-old) * Z[:, j]
                    coefficients[j, g] = new
                    max_change = max(max_change, abs(new-old))
            if max_change < 1.e-8 + lmax*1.e-6:
                break
        for j in inds:
            slope = sum(w * Z[:, j] * residual)
            beta = coefficients[j, g]
            violation = abs(slope - np.sign(beta)*lam) if beta != 0 else max(abs(slope) - lam, 0.)
            worst_kkt = max(worst_kkt, violation)
    return coefficients, worst_kkt


def refit_ols(Z, w, response, beta):
    active = np.abs(beta) > 1.e-8
    keys = (active.T.astype(np.uint32) @ (1 << np.arange(Z.shape[1], dtype=np.uint32)))
    uniq, inv = np.unique(keys, return_inverse=True)
    ols = np.zeros_like(beta)
    weighted_response = np.sqrt(w)[:, None] * response
    for k, key in enumerate(uniq):
        if key == 0:
            continue
        cols = np.flatnonzero((key & (1 << np.arange(Z.shape[1]))) != 0)
        genes = np.flatnonzero(inv == k)
        design = np.sqrt(w)[:, None] * Z[:, cols]
        ols[np.ix_(cols, genes)] = np.linalg.pinv(design) @ weighted_response[:, genes]
    return ols


def fit_batch(mu, ns, validation, vn, query):
    obs = np.flatnonzero(ns)
    vobs = np.flatnonzero(vn)
    if not len(vobs):
        raise ValueError("No independent validation cells in capture batch")
    w = ns[obs] / ns.sum()
    wv = vn[vobs] / vn.sum()
    means = mu[obs].astype(float)
    intercept = w @ means
    response = means - intercept
    termmean = w @ FEATURES[obs]
    sd = np.sqrt(w @ (FEATURES[obs] - termmean)**2)
    valid = (sd > 1.e-10)
    Z = (FEATURES - termmean) / np.where(valid, sd, 1.)
    Z[:, ~valid] = 0
    Zobs = Z[obs]
    ZTW = Zobs.T * w
    nr, ng = len(NAMES), len(intercept)
    genes = np.arange(ng)
    best, tuning, trace = None, [], []
    valmean = validation[vobs]
    def error(real, pred, weights):
        return float(weights @ ((pred - real) ** 2).mean(1))
    # With Z standardized, |Zᵀ W residual| is equation (4) before the length penalty.
    score0 = np.abs(ZTW @ response)
    gamma_max = (score0 / ORDERS[:, None]).max(axis=0)
    for frac_gamma in GAMMAS:
        gamma = gamma_max * frac_gamma
        base = np.zeros((nr, ng))
        active = np.zeros((nr, ng), dtype=bool)
        for step in range(51):
            fit = intercept + Z @ base
            trace.append([frac_gamma, step, error(means, fit[obs], w), error(valmean, fit[vobs], wv)])
            if step == 50:
                break
            gradient = ZTW @ (means - fit[obs])
            score = np.abs(gradient) - ORDERS[:, None] * gamma
            score[~valid] = -np.inf
            pick = score.argmax(0)
            used = score[pick, genes] > 1.e-12
            j, g = pick[used], genes[used]
            base[j, g] += .1 * gradient[j, g]
            active[j, g] = True
        for lam in LAMBDAS:
            sparse, kkt = lasso(Zobs, w, response, active, lam)
            least = refit_ols(Zobs, w, response, sparse)
            for mixing in RELAX:
                beta = mixing * sparse + (1. - mixing) * least
                fitted = intercept + Z @ beta
                train = error(means, fitted[obs], w)
                val = error(valmean, fitted[vobs], wv)
                tuning.append(dict(gamma_fraction=frac_gamma, lambda_fraction=lam, kappa=mixing,
                                   train_mean_MSE=train, visible_val_mean_MSE=val, max_lasso_kkt=kkt))
                if best is None or val < best[0]:
                    best = (val, fitted[query]-mu[0], beta, tuning[-1])
    return best[1], best[2], intercept, termmean, sd, best[3], tuning, trace


def main():
    for directory in (FIT, PRED):
        directory.mkdir(exist_ok=True, parents=True)
    for source in sorted((ROOT / "data").glob("*/train.npz")):
        fold, d = source.parent.name, np.load(source)
        query = 1 << list(d["atoms"]).index(str(d["target"]))
        preds, all_tune, trace, all_selections = [], [], [], []
        for i, batch in enumerate(d["batches"]):
            pred, beta, intercept, mean, sd, best, tuning, path = fit_batch(
                d["mu_train"][i], d["n_train"][i], d["mu_val"][i], d["n_val"][i], query)
            preds.append(pred); all_selections.append(dict(batch=str(batch), **best))
            all_tune.extend(dict(batch=str(batch), **row) for row in tuning)
            trace.extend([str(batch)] + row for row in path)
            np.savez_compressed(FIT / (fold + "_batch" + str(i) + ".npz"), coef=beta, intercept=intercept,
                                standardized_term_mean=mean, standardized_term_sd=sd, terms=NAMES, atoms=d["atoms"])
        predictions = np.asarray(preds, dtype=np.float32)
        if not np.isfinite(predictions).all():
            raise FloatingPointError(fold)
        results = {"selected":all_selections, "visible_validation_grid":all_tune}
        (FIT / (fold + ".json")).write_text(json.dumps(results, indent=2), encoding="utf8")
        with (FIT / (fold + "_history.csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["batch","gamma_fraction","iteration","train_condition_mean_MSE","visible_val_condition_mean_MSE"])
            writer.writerows(trace)
        np.savez_compressed(PRED / (fold + ".npz"), batches=d["batches"], pred=predictions)
        print(fold, flush=True)


if __name__ == "__main__":
    main()
