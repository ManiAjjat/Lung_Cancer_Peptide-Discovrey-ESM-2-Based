from dataclasses import replace
from statistics import mean
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score

from prediction_routing import Assignment, Prediction, evaluate, validate_batch
from svm_workflow import (
    CalibrationError, Candidate, _fit_sigmoid, _new_sigmoid, evaluation_counts,
    fit_grouped_svm, positive_probabilities,
)


class SVMWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.assignments = []
        self.features = {}
        self.inner = {}
        for group in range(12):
            for label in (0, 1):
                key = f"{group:02d}-{label}"
                outer = 1 if group >= 8 else 2
                self.assignments.append(Assignment(key, label, f"family-{group}", outer))
                signal = (2 * label - 1) * (2.0 + group / 40)
                self.features[key] = [signal, signal * .8 + group / 20, (group % 4) / 10]
                if outer == 2:
                    self.inner[key] = group % 4 + 1
        self.candidates = (Candidate("pca-first", 1.0, "scale", .95),
                           Candidate("scaled-second", 1.0, "scale"))

    def fit(self, features=None, assignments=None, inner=None, on_event=None):
        return fit_grouped_svm(self.features if features is None else features,
                               self.assignments if assignments is None else assignments,
                               outer_fold=1, inner_folds=self.inner if inner is None else inner,
                               candidates=self.candidates, on_event=on_event)

    def test_fit_lineage_calibration_coverage_and_selection(self):
        rows = {row.peptide_id: row for row in self.assignments}
        train, test = set(self.inner), set(rows) - set(self.inner)
        captured = []

        def capture(scores, labels):
            captured.append((list(scores), list(labels)))
            return _fit_sigmoid(scores, labels)

        with patch("svm_workflow._fit_sigmoid", side_effect=capture):
            result = self.fit()
        self.assertEqual(result.selected, self.candidates[0])
        self.assertEqual([[m.value for m in folds.values()]
                          for folds in result.candidate_fold_ap.values()], [[1] * 4, [1] * 4])
        # Independently calculate AP for the selected candidate from its actual margins.
        for fold in range(1, 5):
            val = [row for row in result.calibration_rows if row.fold == fold]
            ap = average_precision_score([r.label for r in val], [r.decision_score for r in val])
            self.assertEqual(ap, result.candidate_fold_ap[result.selected.name][fold].value)
        self.assertEqual(mean(m.value for m in result.candidate_fold_ap[result.selected.name].values()), 1)
        self.assertEqual([r.peptide_id for r in result.calibration_rows], sorted(train))
        self.assertEqual(captured, [([r.decision_score for r in result.calibration_rows],
                                     [rows[k].label for k in sorted(train)])])
        for event in result.lineage:
            self.assertEqual(event.outer_fold, 1)
            if event.inner_fold is None:
                expected = test if event.stage.endswith((".score", "decision_function", "predict_proba")) else train
            else:
                val = {key for key, fold in self.inner.items() if fold == event.inner_fold}
                expected = val if event.stage.endswith((".score", "decision_function")) else train - val
                if expected != val:
                    self.assertFalse({rows[k].group for k in expected}
                                     & {rows[k].group for k in val | test})
            self.assertEqual(set(event.ids), expected, event)
            self.assertEqual(event.ids, tuple(sorted(expected)))
        self.assertEqual([e.stage for e in result.lineage].count("svm.fit"), 9)
        self.assertEqual([e.stage for e in result.lineage].count("pca.fit"), 5)
        self.assertEqual([e.stage for e in result.lineage].count("sigmoid.fit"), 1)
        self.assertEqual([e.stage for e in result.lineage].count("sigmoid.predict_proba"), 1)
        self.assertGreater(result.calibrator.coef_[0, 0], 0)
        self.assertLess(result.calibrator.n_iter_[0], result.calibrator.max_iter)
        self.assertEqual(result.batch, validate_batch([rows[k] for k in test],
                         result.batch.predictions, svm=True, grouped=True))
        self.assertTrue(all(np.isfinite(r.decision_score) and 0 <= r.probability <= 1
                            for r in result.batch.predictions))
        _, counts = evaluation_counts(result.batch)
        self.assertEqual((counts.n, counts.active, counts.inactive, counts.prevalence),
                         (8, 4, 4, .5))
        self.assertEqual((counts.tn, counts.fp, counts.fn, counts.tp), (4, 0, 0, 4))

    def test_higher_mean_inner_ap_beats_candidate_order(self):
        blurred = Candidate("constant-inner-scores", 1.0, 1e8)
        result = fit_grouped_svm(self.features, self.assignments, outer_fold=1,
                                 inner_folds=self.inner, candidates=(blurred, self.candidates[0]))
        scores = result.candidate_fold_ap
        self.assertEqual([m.value for m in scores[blurred.name].values()], [.5] * 4)
        self.assertEqual([m.value for m in scores[self.candidates[0].name].values()], [1] * 4)
        self.assertEqual(result.selected, self.candidates[0])

    def assert_same_fit(self, a, b):
        self.assertEqual(a.selected, b.selected)
        self.assertEqual(a.candidate_fold_ap, b.candidate_fold_ap)
        self.assertEqual(a.calibration_rows, b.calibration_rows)
        for first, second, attributes in (
            (a.scaler, b.scaler, ("mean_", "var_", "scale_")),
            (a.pca, b.pca, ("mean_", "components_", "explained_variance_")),
            (a.svm, b.svm, ("support_", "support_vectors_", "intercept_", "dual_coef_", "class_weight_")),
            (a.calibrator, b.calibrator, ("coef_", "intercept_", "classes_", "n_iter_")),
        ):
            self.assertEqual(first.get_params(), second.get_params())
            for attr in attributes:
                np.testing.assert_allclose(getattr(first, attr), getattr(second, attr), atol=1e-12, rtol=1e-12)

    def test_outer_label_feature_and_input_order_isolation(self):
        original = self.fit()
        flipped = [replace(row, label=1-row.label) if row.fold == 1 else row
                   for row in self.assignments]
        changed_label = self.fit(assignments=flipped)
        self.assert_same_fit(original, changed_label)
        def values(result):
            return [(r.decision_score, r.probability) for r in result.batch.predictions]
        np.testing.assert_allclose(values(original), values(changed_label), atol=1e-12, rtol=1e-12)
        self.assertNotEqual(evaluate(original.batch), evaluate(changed_label.batch))
        changed_features = {k: [-x for x in v] if k not in self.inner else v
                            for k,v in self.features.items()}
        changed_input = self.fit(features=changed_features)
        self.assert_same_fit(original, changed_input)
        self.assertFalse(np.allclose(values(original), values(changed_input)))
        shuffled = self.fit(dict(reversed(list(self.features.items()))), self.assignments[::-1],
                            dict(reversed(list(self.inner.items()))))
        self.assert_same_fit(original, shuffled)
        self.assertEqual(original.lineage, shuffled.lineage)
        self.assertEqual([r.peptide_id for r in original.batch.predictions],
                         [r.peptide_id for r in shuffled.batch.predictions])
        np.testing.assert_allclose(values(original), values(shuffled), atol=1e-12, rtol=1e-12)

    def test_contaminated_splits_fail_before_fit(self):
        outer_leak = list(self.assignments)
        outer_leak[-1] = replace(outer_leak[-1], group=outer_leak[0].group)
        inner_leak = dict(self.inner, **{"00-1": 2})
        accidental_test = dict(self.inner, **{"11-0": 1})
        for roster, inner, problem in (
            (outer_leak, self.inner, "crosses outer"),
            (self.assignments, inner_leak, "crosses inner"),
            (self.assignments, accidental_test, "exactly the outer-training"),
        ):
            events = []
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                self.fit(assignments=roster, inner=inner, on_event=events.append)
            self.assertEqual(events, [])

    def test_class_one_probability_uses_classes(self):
        class ReversedColumns:
            classes_ = np.array([1, 0])

            def predict_proba(self, x):
                return np.array([[.8, .2], [.3, .7]])

        np.testing.assert_array_equal(positive_probabilities(ReversedColumns(), [2, -1]), [.8, .3])

    def test_calibration_failure_diagnostics(self):
        for margins, reason in (([1, 1], "Constant"), ([np.nan, 1], "Nonfinite"),
                                ([1, -1], "slope=-")):
            with self.subTest(reason=reason), self.assertRaisesRegex(CalibrationError, reason):
                _fit_sigmoid(margins, [0, 1])
        limited = _new_sigmoid().set_params(max_iter=1)
        with patch("svm_workflow._new_sigmoid", return_value=limited):
            with self.assertRaisesRegex(CalibrationError, "failed to converge"):
                self.fit()

    def test_margin_shift_can_change_pooled_ap_after_sigmoid(self):
        calibrator = _fit_sigmoid([-3, -2, -1, 1, 2, 3], [0, 0, 0, 1, 1, 1])
        assignments = [Assignment("a", 1, "a", 1), Assignment("b", 0, "b", 1),
                       Assignment("c", 1, "c", 2), Assignment("d", 0, "d", 2)]

        def metrics(margins, probabilities):
            rows = [Prediction(a.peptide_id, a.label, a.fold, float(p), m)
                    for a, p, m in zip(assignments, probabilities, margins)]
            return evaluate(validate_batch(assignments, rows, svm=True, grouped=True))

        original, shifted = [2, -1, 1, -2], [12, 9, 1, -2]
        p = positive_probabilities(calibrator, original)
        before = metrics(original, p)
        self.assertEqual(before, metrics(shifted, p))
        after = metrics(shifted, positive_probabilities(calibrator, shifted))
        self.assertEqual(before[1]["average_precision"].value, 1)
        self.assertAlmostEqual(after[1]["average_precision"].value, 5 / 6)
        self.assertTrue(all(fold["average_precision"].value == 1 for fold in after[0].values()))


if __name__ == "__main__":
    unittest.main()

