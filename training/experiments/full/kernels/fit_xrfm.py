"""Apply upstream xRFM to learn a fold-local correction to matched contrasts."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

from xrfm import RFM, xRFM


def trace_fits():
    """Record the actual upstream MSE before each RFM metric update."""
    history = []
    serial = [0]
    score = RFM._compute_validation_metrics
    def with_trace(model, X_train, y_train, X_val, y_val, iteration_num=None, is_final=False, **kw):
        metrics = score(model, X_train, y_train, X_val, y_val, iteration_num=iteration_num,
                        is_final=is_final, **kw)
        if not hasattr(model, "_audit_number"):
            serial[0] += 1
            model._audit_number = serial[0]
        train_mse = model.score(X_train, y_train, metrics=["mse"])["mse"]
        history.append((model._audit_number, len(X_train), iteration_num, is_final,
                        float(train_mse), float(metrics[model.tuning_metric])))
        return metrics
    RFM._compute_validation_metrics = with_trace
    return history


class BatchXRFM(xRFM):
    """Set the upstream routing AGOP bootstrap size for the small CPU fits."""
    def _get_agop_on_subset(self, X, y, **kwargs):
        return super()._get_agop_on_subset(X, y, subset_size=384, **kwargs)


def contrast_features(means, counts, target):
    # For an auxiliary target never use the target-only group as a feature.
    pairs, triple = [], None
    for partner in range(1, 8):
        treated = partner | target
        if partner & target or not counts[partner] or not counts[treated]:
            continue
        diff = means[treated] - means[partner]
        if partner in (1, 2, 4):
            pairs.append(diff)
        else:
            triple = diff
    if not pairs or triple is None:
        raise ValueError("Missing separately observable pair and triplet contrasts")
    pair = np.mean(pairs, axis=0)
    base = np.mean(pairs + [triple], axis=0)
    features = np.column_stack([pair, triple, base, np.abs(pair - triple), means[0]])
    return features.astype(np.float32), base.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="*")
    args = parser.parse_args()
    models = HERE / "fit" / "xRFM"
    predictions = ROOT / "predictions" / "xRFM"
    for directory in (models, predictions):
        directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    history = trace_fits()
    for source in sorted((ROOT / "data").glob(args.pattern + "/train.npz")):
        fold = source.parent.name
        trace_file = models / (fold + "_history.csv")
        if (predictions / (fold + ".npz")).is_file() and trace_file.exists():
            continue
        data = np.load(source)
        query = 1 << list(data["atoms"]).index(str(data["target"]))
        outputs, summaries, fold_trace = [], [], []
        for i, batch in enumerate(data["batches"]):
            counts, means = data["n_train"][i], data["mu_train"][i]
            features, train_labels, val_labels = [], [], []
            for aux in (bit for bit in (1, 2, 4) if counts[bit]):
                features_aux, base = contrast_features(means, counts, aux)
                features.append(features_aux)
                train_labels.append(means[aux] - means[0] - base)
                val_labels.append(data["mu_val"][i, aux] - means[0] - base)
            X = np.concatenate(features)
            y = np.concatenate(train_labels).astype(np.float32)
            val_y = np.concatenate(val_labels).astype(np.float32)
            valid = np.isfinite(val_y)
            if not np.isfinite(y).all() or not valid.any():
                raise ValueError("Training labels or validation coverage invalid")
            location, scale = X.mean(0), np.maximum(X.std(0), .001)
            X = (X - location) / scale
            query_X, query_base = contrast_features(means, counts, query)
            query_X = (query_X - location) / scale
            params = {
                "model": {"kernel": "l2_high_dim", "exponent": 1., "bandwidth": 10.,
                          "diag": False, "bandwidth_mode": "constant"},
                "fit": {"reg": .1, "iters": 3, "early_stop_rfm": False, "return_best_params": True}
            }
            model = BatchXRFM(rfm_params=params, max_leaf_size=700, n_trees=1, n_tree_iters=0,
                              device="cpu", n_threads=2, refill_size=1, random_state=419 + i,
                              split_method="top_vector_agop_on_subset", tuning_metric="mse",
                              use_temperature_tuning=False, verbose=False)
            history.clear()
            model.fit(X, y, X[valid], val_y[valid])
            fold_trace.extend((str(batch), *row) for row in history)
            pred = model.predict(query_X).reshape(-1)
            train_pred = model.predict(X).reshape(-1)
            pred = query_base + np.asarray(pred)
            if not np.isfinite(pred).all():
                raise FloatingPointError("Nonfinite xRFM prediction")
            outputs.append(pred)
            leaves = model._collect_leaf_nodes(model.trees[0])
            summaries.append({"batch": str(batch), "n_auxiliary_records": len(y),
                              "leaf_best_iterations": [leaf["model"].best_iter for leaf in leaves],
                              "train_residual_MSE": float(((np.asarray(train_pred)-y)**2).mean()),
                              "visible_validation_residual_MSE": float(((np.asarray(train_pred)[valid]-val_y[valid])**2).mean())})
            torch.save({"model": model.get_state_dict(), "feature_mean": location,
                        "feature_sd": scale}, models / (fold + "_batch" + str(i) + ".pt"))
        (models / (fold + ".json")).write_text(json.dumps(summaries, indent=2), encoding="utf8")
        out = predictions / (fold + ".npz")
        if out.exists():
            np.testing.assert_allclose(np.load(out)["pred"], np.array(outputs), atol=1e-6, rtol=1e-6)
        else:
            np.savez_compressed(out, batches=data["batches"], pred=np.array(outputs))
        with trace_file.open("w", encoding="utf8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["batch", "local_RFM_id", "training_rows", "RFM_iteration", "final_eval",
                        "train_mse", "validation_mse"])
            w.writerows(fold_trace)
        print("xRFM", fold, len(outputs), flush=True)


if __name__ == "__main__":
    main()
