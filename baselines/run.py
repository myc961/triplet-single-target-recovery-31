"""Fit the five published zero-budget baselines on one prepared three-target fold."""
import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
from verify_scores import METRICS, match, rows, score


def predictions(case):
    """Only training rows are used here. Each capture has its own controls and estimates."""
    obs = case["obs"]
    train = case["train"]
    target = case["target"]
    partners = sorted(set(case["atoms"]) - {target})
    if len(partners) != 2:
        raise ValueError("Expected exactly three distinct targets")
    first, second = partners
    by_method = {}
    support = {}
    for batch, cells in obs.iloc[train].groupby("batch", sort=True):
        averages = {}
        for condition, group in cells.groupby("condition"):
            active = frozenset() if condition == "control" else frozenset(condition.split("+"))
            averages[active] = case["X"][group.index].mean(axis=0, dtype=np.float64)

        def mean(*targets):
            key = frozenset(targets)
            if key not in averages:
                raise ValueError(f"Missing condition {sorted(key)} in capture {batch}")
            return averages[key]

        control = mean()
        from_first = mean(target, first) - mean(first)
        from_second = mean(target, second) - mean(second)
        from_triple = mean(target, first, second) - mean(first, second)
        estimates = {
            "Zero": np.zeros_like(control),
            "TrainMean": np.mean([values - control for active, values in averages.items() if active], axis=0),
            "PartnerSubtraction": (from_first + from_second) / 2,
            "TripleMinusPair": from_triple,
            "TripleCorrection": from_first + from_second - from_triple,
        }
        target_train = int((cells["condition"] == target).sum())
        if target_train:
            raise ValueError("The target single condition must be hidden at zero budget")
        for method, effect in estimates.items():
            by_method.setdefault(method, {})[str(batch)] = effect
        support[str(batch)] = dict(cells=len(cells), distinct_conditions=len(averages),
                                   first_order_paths=2, triple_paths=1, observed_target_train=target_train)
    return by_method, support


def check_reference(scores, vectors, dataset, panel, target):
    records = {
        row["method"]: row for row in rows("scores-per-target.csv")
        if row["dataset"] == dataset and row["panel"] == str(panel)
        and row["budget"] == "zero" and row["target"] == target
        and row["category"] == "baseline"
    }
    if set(records) != set(vectors):
        raise ValueError("Published and rebuilt baseline names differ")
    maximum = 0.0
    fold = f"panel{panel}__{dataset}_{target}"
    with np.load(REPO / "results/vectors/zero.npz", allow_pickle=False) as published:
        for row in scores:
            method = row["method"]
            match(tuple(row[metric] for metric in METRICS), records[method], (fold, method))
            for field, generated in vectors[method].items():
                key = f"{fold}__{method if field == 'prediction' else 'truth'}"
                stored = published[key]
                maximum = max(maximum, float(np.max(np.abs(stored - generated))))
                np.testing.assert_allclose(stored, generated, atol=1e-10, rtol=1e-10)
    print(f"{fold} zero: {len(scores)} baselines verified; maximum vector discrepancy {maximum:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Output root of protocol/prepare.py")
    parser.add_argument("--panel", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--case", required=True, help="One prepared dataset_target, e.g. GSE90063_Stat3")
    parser.add_argument("--budget", choices=("zero",), default="zero", help="Frozen zero-budget split (default: zero)")
    parser.add_argument("--out", type=Path, required=True, help="Writable output root")
    parser.add_argument("--check-published", action="store_true", help="Compare regenerated scores and vectors to the release")
    args = parser.parse_args()
    panel_directory = args.prepared.resolve() / f"panel{args.panel}"
    if not (panel_directory / "protocol" / "cases.json").exists():
        parser.error("Prepare this panel with protocol/prepare.py before running the baselines")

    # Reuse the exact cell visibility, batch weighting, and final scoring entry points from training.
    # Only the prepared panel is read by benchdata. No model implementation or weight is loaded.
    os.environ["TRIPLET_PANEL"] = str(panel_directory)
    os.environ["TRIPLET_OUTPUT"] = str(args.out.resolve())
    os.environ.setdefault("TRIPLET_UPSTREAM", str(REPO / "upstream"))
    sys.path.insert(0, str(REPO / "training"))
    import benchdata

    if args.case not in benchdata.specs:
        parser.error(f"Prepare {args.case} in panel {args.panel} before running this command")
    root = args.out.resolve() / f"panel{args.panel}" / "baselines"
    budget = args.budget
    case = benchdata.get_case(args.case, budget)
    estimates, support = predictions(case)
    output_rows = []
    vectors = {}
    dataset = benchdata.specs[args.case]["dataset"]
    for method, per_batch in estimates.items():
        dest = root / method / "outputs" / args.case / budget
        benchdata.save_eval(args.case, budget, per_batch, dest)
        benchdata.write_json(dest / "training_support.json", dict(batch_support=support, fallback_captures=[]))
        with np.load(dest / "paired_vectors.npz", allow_pickle=False) as pair:
            vectors[method] = {field: pair[field] for field in ("prediction", "truth")}
        metrics = dict(zip(METRICS, score(**vectors[method])))
        output_rows.append(dict(panel=args.panel, dataset=dataset, budget=budget,
                                target=case["target"], method=method, **metrics))
    with (root / f"{args.case}_{budget}_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)
    if args.check_published:
        check_reference(output_rows, vectors, dataset, args.panel, case["target"])
    print(f"Wrote cell-derived baseline results under {root}")


if __name__ == "__main__":
    main()
