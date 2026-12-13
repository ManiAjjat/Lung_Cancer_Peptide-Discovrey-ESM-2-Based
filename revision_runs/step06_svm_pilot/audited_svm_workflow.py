"""Fit and evaluate one grouped outer fold using explicit peptide IDs."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from statistics import mean
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prediction_routing import Assignment, Batch, Prediction, tuning_average_precision, validate_batch


@dataclass(frozen=True)
class Candidate:
    name: str
    C: float
    gamma: float | str
    pca_variance: float | None = None


@dataclass(frozen=True)
class Event:
    stage: str
    outer_fold: int
    inner_fold: int | None
    configuration: str
    ids: tuple[str, ...]


@dataclass(frozen=True)
class WorkflowResult:
    selected: Candidate
    candidate_fold_ap: dict
    calibration_rows: tuple[Prediction, ...]
    calibrator: LogisticRegression
    scaler: StandardScaler
    pca: PCA | None
    svm: SVC
    batch: Batch
    lineage: tuple[Event, ...]


@dataclass(frozen=True)
class Counts:
    n: int
    active: int
    inactive: int
    prevalence: float
    tn: int
    fp: int
    fn: int
    tp: int


class CalibrationError(ValueError):
    """The calibration procedure needs review before probabilities are reported."""


def _new_sigmoid():
    return LogisticRegression(solver="lbfgs", C=1.0, l1_ratio=0.0, fit_intercept=True,
                              class_weight=None, max_iter=1000, tol=1e-8)


def _fit_sigmoid(scores, labels, *, checkpoint=None):
    margins = np.asarray(scores, dtype=float)
    if not np.isfinite(margins).all():
        raise CalibrationError("Nonfinite calibration margins")
    if np.ptp(margins) == 0:
        raise CalibrationError("Constant calibration margins")
    sigmoid = _new_sigmoid()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        sigmoid.fit(margins.reshape(-1, 1), labels)
    converged = not (any(issubclass(w.category, ConvergenceWarning) for w in caught)
                     or np.any(sigmoid.n_iter_ >= sigmoid.max_iter))
    if checkpoint is not None:
        checkpoint("calibrator", {"coef": sigmoid.coef_.tolist(),
                                  "intercept": sigmoid.intercept_.tolist(),
                                  "iterations": sigmoid.n_iter_.tolist(),
                                  "converged": converged,
                                  "warnings": [str(w.message) for w in caught]})
    if not converged:
        raise CalibrationError(f"Sigmoid failed to converge: iterations={sigmoid.n_iter_.tolist()}")
    slope = sigmoid.coef_[0, 0]
    if not np.isfinite(slope) or not np.isfinite(sigmoid.intercept_[0]) or slope <= 0:
        raise CalibrationError(f"Invalid sigmoid parameters: slope={slope}, "
                               f"intercept={sigmoid.intercept_[0]}")
    return sigmoid


def positive_probabilities(estimator, margins):
    classes = np.flatnonzero(np.asarray(estimator.classes_) == 1)
    if len(classes) != 1:
        raise ValueError("Expected exactly one class-1 probability column")
    return estimator.predict_proba(np.asarray(margins).reshape(-1, 1))[:, classes[0]]


def _check_splits(features, assignments, outer_fold, inner_folds):
    roster = {}
    groups = {}
    for row in assignments:
        key = row.peptide_id
        if (not isinstance(key, str) or not key.strip() or key in roster
                or not isinstance(row.group, str) or not row.group.strip()
                or row.label not in (0, 1) or type(row.fold) is not int or row.fold < 1):
            raise ValueError(f"Invalid or duplicate outer assignment: {key}")
        roster[key] = row
        if groups.setdefault(row.group, row.fold) != row.fold:
            raise ValueError(f"Family crosses outer folds: {row.group}")
    if features.keys() != roster.keys():
        raise ValueError("Feature IDs must match the assignment roster")
    train = tuple(sorted(key for key, row in roster.items() if row.fold != outer_fold))
    test = tuple(sorted(set(roster) - set(train)))
    if not train or not test or inner_folds.keys() != set(train):
        raise ValueError("Inner assignments must cover exactly the outer-training IDs")
    buckets = defaultdict(list)
    inner_groups = {}
    for key in train:
        fold = inner_folds[key]
        group = roster[key].group
        if type(fold) is not int or fold < 1:
            raise ValueError(f"Invalid inner fold: {key}")
        if inner_groups.setdefault(group, fold) != fold:
            raise ValueError(f"Family crosses inner folds: {group}")
        buckets[fold].append(key)
    if len(buckets) < 2:
        raise ValueError("At least two inner folds are required")
    splits = []
    for fold, val in sorted(buckets.items()):
        fit = tuple(sorted(set(train) - set(val)))
        if any({roster[key].label for key in ids} != {0, 1} for ids in (fit, val)):
            raise ValueError(f"Inner fold {fold} requires both classes in fit and validation")
        splits.append((fold, fit, tuple(val)))
    return roster, train, test, splits


def fit_grouped_svm(features, assignments, *, outer_fold, inner_folds, candidates, on_event=None, on_checkpoint=None):
    """Fit one outer fold. Candidate order breaks ties. All inputs are keyed by ID.

    on_event receives fit and evaluation lineage as it happens, including on failure.
    """
    roster, train, test, splits = _check_splits(features, assignments, outer_fold, inner_folds)
    candidates = tuple(candidates)
    if not candidates or len({c.name for c in candidates}) != len(candidates):
        raise ValueError("Provide a nonempty ordered list of uniquely named candidates")
    lineage = []

    def record(stage, inner, candidate, ids):
        event = Event(stage, outer_fold, inner, candidate.name, ids)
        lineage.append(event)
        if on_event is not None:
            on_event(event)

    def checkpoint(stage, value):
        if on_checkpoint is not None:
            on_checkpoint(stage, value)

    def labels(ids):
        return [roster[key].label for key in ids]

    def pipeline(candidate, inner, fit, score):
        x_fit = np.asarray([features[key] for key in fit], dtype=float)
        record("scaler.fit", inner, candidate, fit)
        scaler = StandardScaler().fit(x_fit)
        record("scaler.transform.fit", inner, candidate, fit)
        x_fit = scaler.transform(x_fit)
        pca = None
        if candidate.pca_variance is not None:
            record("pca.fit", inner, candidate, fit)
            pca = PCA(n_components=candidate.pca_variance, svd_solver="full").fit(x_fit)
            checkpoint("pca", {"candidate": candidate.name, "outer_fold": outer_fold,
                               "inner_fold": inner, "dimensions": int(pca.n_components_),
                               "fit_count": len(fit)})
            record("pca.transform.fit", inner, candidate, fit)
            x_fit = pca.transform(x_fit)
        record("svm.fit", inner, candidate, fit)
        svm = SVC(kernel="rbf", class_weight="balanced",
                  C=candidate.C, gamma=candidate.gamma).fit(x_fit, labels(fit))
        x_score = np.asarray([features[key] for key in score], dtype=float)
        record("scaler.transform.score", inner, candidate, score)
        x_score = scaler.transform(x_score)
        if pca is not None:
            record("pca.transform.score", inner, candidate, score)
            x_score = pca.transform(x_score)
        record("svm.decision_function", inner, candidate, score)
        return scaler, pca, svm, svm.decision_function(x_score)

    candidate_fold_ap = {}
    scores = {}
    inner_roster = [Assignment(key, roster[key].label, roster[key].group, inner_folds[key])
                    for key in train]
    for candidate in candidates:
        tuning = []
        for inner, fit, val in splits:
            _, _, _, margins = pipeline(candidate, inner, fit, val)
            if not np.isfinite(margins).all():
                raise CalibrationError(f"Nonfinite inner margins: {candidate.name}, fold {inner}")
            tuning.extend(Prediction(key, roster[key].label, inner, decision_score=float(margin))
                          for key, margin in zip(val, margins, strict=True))
        batch = validate_batch(inner_roster, tuning, svm=True, grouped=True, tuning=True)
        candidate_fold_ap[candidate.name] = tuning_average_precision(batch)
        scores[candidate.name] = batch.predictions
        checkpoint("tuning_candidate", {"configuration": asdict(candidate),
                   "fold_average_precision": {f: asdict(m) for f, m in candidate_fold_ap[candidate.name].items()},
                   "mean_average_precision": mean(m.value for m in candidate_fold_ap[candidate.name].values())})

    selected = max(candidates, key=lambda c: mean(m.value for m in candidate_fold_ap[c.name].values()))
    calibration = scores[selected.name]
    checkpoint("selected_configuration", asdict(selected))
    checkpoint("calibration_rows", [dict(asdict(row), sequence_group=roster[row.peptide_id].group)
                                    for row in calibration])
    record("sigmoid.fit", None, selected, tuple(row.peptide_id for row in calibration))
    calibrator = _fit_sigmoid([row.decision_score for row in calibration],
                             [row.label for row in calibration], checkpoint=checkpoint)
    scaler, pca, svm, margins = pipeline(selected, None, train, test)
    if not np.isfinite(margins).all():
        raise CalibrationError("Nonfinite outer-test margins")
    record("sigmoid.predict_proba", None, selected, test)
    probabilities = positive_probabilities(calibrator, margins)
    predictions = [Prediction(key, roster[key].label, outer_fold, float(p), float(m))
                   for key, p, m in zip(test, probabilities, margins, strict=True)]
    batch = validate_batch([roster[key] for key in test], predictions, svm=True, grouped=True)
    return WorkflowResult(selected, candidate_fold_ap, calibration, calibrator,
                          scaler, pca, svm, batch, tuple(lineage))


def evaluation_counts(batch):
    """Return per-fold and pooled counts to accompany prediction_routing.evaluate."""
    folds = defaultdict(list)
    for row in batch.predictions:
        folds[row.fold].append(row)

    def summarize(rows):
        n = len(rows)
        active = sum(row.label for row in rows)
        tp = sum(row.label == 1 and row.probability >= .50 for row in rows)
        fp = sum(row.label == 0 and row.probability >= .50 for row in rows)
        return Counts(n, active, n - active, active / n, n - active - fp, fp, active - tp, tp)

    return {fold: summarize(rows) for fold, rows in sorted(folds.items())}, summarize(batch.predictions)

