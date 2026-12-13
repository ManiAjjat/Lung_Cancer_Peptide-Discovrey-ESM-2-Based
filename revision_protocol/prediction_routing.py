"""Validate one model's OOF batch and route metrics on frozen predictions."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class Assignment:
    peptide_id: str
    label: int
    group: str
    fold: int


@dataclass(frozen=True)
class Prediction:
    peptide_id: str
    label: int
    fold: int
    probability: float | None = None
    decision_score: float | None = None


@dataclass(frozen=True)
class Batch:
    assignments: tuple[Assignment, ...]
    predictions: tuple[Prediction, ...]
    svm: bool
    grouped: bool
    spanning_groups: tuple[str, ...]


@dataclass(frozen=True)
class Metric:
    value: float | None
    source: str
    reason: str | None = None


@dataclass(frozen=True)
class BootstrapReplicate:
    number: int
    difference: float | None
    reason: str | None


def _index(rows):
    by_id = {}
    for row in rows:
        if not isinstance(row.peptide_id, str) or not row.peptide_id.strip():
            raise ValueError("Missing peptide ID")
        if row.peptide_id in by_id:
            raise ValueError(f"Duplicate peptide ID: {row.peptide_id}")
        if row.label not in (0, 1) or type(row.fold) is not int or row.fold < 1:
            raise ValueError(f"Invalid label or fold: {row.peptide_id}")
        by_id[row.peptide_id] = row
    if not by_id:
        raise ValueError("Empty record set")
    return by_id


def validate_batch(assignments, predictions, *, svm, grouped, tuning=False):
    """Call per dataset, analysis, repeat, representation and classifier.

    For tuning, assignments describe inner validation folds within one outer fit.
    An SVM tuning record can omit probability.
    """
    expected = _index(assignments)
    observed = _index(predictions)
    if expected.keys() != observed.keys():
        missing = sorted(expected.keys() - observed.keys())
        unexpected = sorted(observed.keys() - expected.keys())
        raise ValueError(f"Prediction coverage mismatch: missing={missing}, unexpected={unexpected}")
    folds_by_group = defaultdict(set)
    for peptide_id, assignment in expected.items():
        if not isinstance(assignment.group, str) or not assignment.group.strip():
            raise ValueError(f"Missing group: {peptide_id}")
        row = observed[peptide_id]
        if (row.label, row.fold) != (assignment.label, assignment.fold):
            raise ValueError(f"Label or fold mismatch: {peptide_id}")
        folds_by_group[assignment.group].add(assignment.fold)
        p = row.probability
        if p is None and not (tuning and svm):
            raise ValueError(f"Missing probability: {peptide_id}")
        if p is not None and (not isfinite(p) or not 0 <= p <= 1):
            raise ValueError(f"Invalid probability: {peptide_id}")
        score = row.decision_score
        if (svm and score is None) or (score is not None and not isfinite(score)):
            raise ValueError(f"Missing or nonfinite decision score: {peptide_id}")
    spanning = tuple(sorted(group for group, folds in folds_by_group.items() if len(folds) > 1))
    if grouped and spanning:
        raise ValueError(f"Groups span folds: {spanning}")
    order = sorted(expected)
    return Batch(tuple(expected[i] for i in order), tuple(observed[i] for i in order),
                 svm, grouped, spanning)


def _ranking(labels, scores, source):
    if set(labels) != {0, 1}:
        unavailable = Metric(None, source, "requires both true classes")
        return {"average_precision": unavailable, "auroc": unavailable}
    return {
        "average_precision": Metric(float(average_precision_score(labels, scores)), source),
        "auroc": Metric(float(roc_auc_score(labels, scores)), source),
    }


def _ranking_for_rows(rows, *, margins):
    labels = [row.label for row in rows]
    if margins:
        return _ranking(labels, [row.decision_score for row in rows], "decision_score")
    return _ranking(labels, [row.probability for row in rows], "probability")


def _folds(rows):
    folds = defaultdict(list)
    for row in rows:
        folds[row.fold].append(row)
    return folds


def tuning_average_precision(batch):
    """Return inner-fold AP for the batch's classifier."""
    return {fold: _ranking_for_rows(rows, margins=batch.svm)["average_precision"]
            for fold, rows in sorted(_folds(batch.predictions).items())}


def _evaluate(rows, *, margins):
    if any(row.probability is None for row in rows):
        raise ValueError("Evaluation requires probabilities")
    result = _ranking_for_rows(rows, margins=margins)
    result["brier_score"] = Metric(mean((row.probability - row.label) ** 2 for row in rows),
                                   "probability")
    tp = tn = fp = fn = 0
    for row in rows:
        predicted = row.probability >= 0.50
        tp += row.label == 1 and predicted
        tn += row.label == 0 and not predicted
        fp += row.label == 0 and predicted
        fn += row.label == 1 and not predicted

    source = "probability_at_0.50"
    def ratio(numerator, denominator, reason):
        if denominator == 0:
            return Metric(None, source, reason)
        return Metric(numerator / denominator, source)

    result.update({
        "sensitivity": ratio(tp, tp + fn, "no true positives in subset"),
        "specificity": ratio(tn, tn + fp, "no true negatives in subset"),
        "precision": ratio(tp, tp + fp, "no predicted positives"),
        "f1": ratio(2 * tp, 2 * tp + fp + fn, "no true or predicted positives"),
        "mcc": ratio(tp * tn - fp * fn, sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
                     "requires both true and both predicted classes"),
    })
    return result


def evaluate(batch):
    """Return metrics by outer fold and pooled across calibrated probabilities."""
    by_fold = {fold: _evaluate(rows, margins=batch.svm)
               for fold, rows in sorted(_folds(batch.predictions).items())}
    return by_fold, _evaluate(batch.predictions, margins=False)


def _verify_pair(left, right):
    if left.assignments != right.assignments or left.grouped != right.grouped:
        raise ValueError("Paired batches must have identical IDs, labels, groups and folds")


def _cluster_draws(batch, *, replicates, seed):
    if replicates < 1:
        raise ValueError("At least one replicate is required")
    strata = defaultdict(list)
    for row in batch.assignments:
        stratum = row.fold if batch.grouped else None
        strata[stratum].append(row.group)
    clusters = [sorted(set(groups)) for groups in strata.values()]
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        yield tuple(str(group) for groups in clusters
                    for group in rng.choice(groups, size=len(groups), replace=True))


def _sample_pairs(left, right, groups):
    by_group = defaultdict(list)
    for assignment, lrow, rrow in zip(left.assignments, left.predictions, right.predictions):
        by_group[assignment.group].append((lrow, rrow))
    pairs = [pair for group in groups for pair in by_group[group]]
    return tuple(zip(*pairs))


def paired_cluster_bootstrap(left, right, *, metric, scope, replicates, seed):
    """Return each attempted left-minus-right replicate on fixed predictions."""
    _verify_pair(left, right)
    if scope not in {"pooled", "fold_mean"}:
        raise ValueError("Scope must be pooled or fold_mean")
    results = []
    for number, groups in enumerate(_cluster_draws(left, replicates=replicates, seed=seed), 1):
        lp, rp = _sample_pairs(left, right, groups)
        if scope == "pooled":
            comparisons = [(None, lp, rp)]
        else:
            lf, rf = _folds(lp), _folds(rp)
            comparisons = [(fold, lf.get(fold, []), rf.get(fold, []))
                           for fold in sorted({row.fold for row in left.assignments})]
        deltas, reasons = [], []
        for fold, lrows, rrows in comparisons:
            location = "pooled" if fold is None else f"fold {fold}"
            if not lrows:
                reasons.append(f"{location}: no sampled rows")
                continue
            lm = _evaluate(lrows, margins=fold is not None and left.svm)[metric]
            rm = _evaluate(rrows, margins=fold is not None and right.svm)[metric]
            reasons.extend(f"{location} {side}: {m.reason}"
                           for side, m in (("left", lm), ("right", rm)) if m.reason)
            if lm.value is not None and rm.value is not None:
                deltas.append(lm.value - rm.value)
        results.append(BootstrapReplicate(number, None if reasons else mean(deltas),
                                          "; ".join(reasons) or None))
    return results

