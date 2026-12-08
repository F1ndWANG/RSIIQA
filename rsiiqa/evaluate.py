"""Independent evaluation of persisted, ID-addressed predictions."""

import math
from collections import defaultdict

import numpy as np

from .io import file_digest, read_json, read_rows, study_lock, write_json


def _ranks(values):
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.r_[0, np.flatnonzero(ordered[:-1] != ordered[1:]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) / 2, ends - starts)
    return ranks


def _pearson(first, second):
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator == 0:
        return None
    return float(np.clip((first @ second) / denominator, -1, 1))


def metrics(labels, predictions):
    actual = np.asarray(labels, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if (actual.ndim != 1 or actual.shape != predicted.shape or len(actual) < 2
            or not np.isfinite(actual).all() or not np.isfinite(predicted).all()):
        raise ValueError("Evaluation requires matching finite vectors with at least two values")
    error = predicted - actual
    return {
        "count": len(actual),
        "srocc": _pearson(_ranks(actual), _ranks(predicted)),
        "plcc": _pearson(actual, predicted),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
    }


def read_scores(path, column):
    scores = {}
    for row in read_rows(path, ("id", column)):
        identifier = row["id"].strip()
        score = float(row[column])
        if not identifier or identifier in scores or not math.isfinite(score):
            raise ValueError(f"Duplicate, blank or non-finite prediction/label in {path}")
        scores[identifier] = score
    return scores


def evaluate_predictions(path, labels):
    scores = read_scores(path, "score")
    if scores.keys() != labels.keys():
        raise ValueError("Prediction and label IDs must match exactly")
    return metrics(list(labels.values()), [scores[identifier] for identifier in labels])


def _summary(rows):
    summary = {}
    for key in ("srocc", "plcc", "mae", "rmse"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {
            "defined": len(values),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    return summary


def finalize(root, labels_path):
    """Read test labels only after the study has frozen its complete prediction set."""
    with study_lock(root):
        ready = read_json(root / "ready.json")
        if file_digest(root / "frozen.json") != ready["frozen_sha256"]:
            raise ValueError("The frozen experimental decision was modified")
        frozen = read_json(root / "frozen.json")
        expected = {(run, seed) for run in {"mean", frozen["selected"]} for seed in frozen["seeds"]}
        actual = {(run["candidate"], run["seed"]) for run in ready["runs"]}
        if expected != actual or len(ready["runs"]) != len(expected):
            raise ValueError("Prediction set does not match the frozen candidate/seed pairs")

        label_hash = file_digest(labels_path)
        report_path = root / "final_report.json"
        if report_path.exists():
            prior = read_json(report_path)
            if prior["labels_sha256"] != label_hash or prior["ready_sha256"] != file_digest(root / "ready.json"):
                raise ValueError("This study has already been evaluated with other inputs")
        else:
            prior = None
        labels = read_scores(labels_path, "mos")
        if labels.keys() != set(ready["test_ids"]):
            raise ValueError("Test labels must match the frozen test IDs exactly")

        results = []
        by_candidate = defaultdict(dict)
        for run in ready["runs"]:
            path = (root / run["predictions"]).resolve()
            if not path.is_relative_to(root.resolve()) or file_digest(path) != run["sha256"]:
                raise ValueError(f"Prediction integrity check failed for {run['candidate']} seed {run['seed']}")
            result = evaluate_predictions(path, labels)
            results.append({**run, "metrics": result})
            by_candidate[run["candidate"]][run["seed"]] = result
        change = []
        if frozen["selected"] != "mean":
            for seed in frozen["seeds"]:
                baseline = by_candidate["mean"][seed]
                candidate = by_candidate[frozen["selected"]][seed]
                change.append({
                    "seed": seed,
                    **{metric: candidate[metric] - baseline[metric]
                       if candidate[metric] is not None and baseline[metric] is not None else None
                       for metric in ("srocc", "plcc", "mae", "rmse")},
                })
        report = {
            "selected": frozen["selected"],
            "labels_sha256": label_hash,
            "ready_sha256": file_digest(root / "ready.json"),
            "results": results,
            "summary": {name: _summary(list(rows.values())) for name, rows in by_candidate.items()},
            "paired_deltas": change,
            "delta_summary": _summary(change) if change else None,
        }
        if prior is not None and prior != report:
            raise ValueError("The prior final report does not match independent recomputation")
        if prior is None:
            write_json(report_path, report)
        return report
