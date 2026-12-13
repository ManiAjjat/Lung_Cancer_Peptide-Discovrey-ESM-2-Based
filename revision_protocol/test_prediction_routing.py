from collections import Counter
from dataclasses import replace
import unittest

from prediction_routing import (
    Assignment, Prediction, _cluster_draws, _sample_pairs, evaluate,
    paired_cluster_bootstrap, tuning_average_precision, validate_batch,
)


class PredictionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.assignments = [
            Assignment("a", 1, "a", 1), Assignment("b", 0, "b", 1),
            Assignment("c", 1, "c", 2), Assignment("d", 0, "d", 2),
        ]
        self.rows = [
            Prediction("a", 1, 1, .9, 2), Prediction("b", 0, 1, .6, -1),
            Prediction("c", 1, 2, .5, 1), Prediction("d", 0, 2, .1, -2),
        ]

    def batch(self, rows=None, assignments=None, *, svm=True, grouped=True, tuning=False):
        return validate_batch(self.assignments if assignments is None else assignments,
                              self.rows if rows is None else rows,
                              svm=svm, grouped=grouped, tuning=tuning)

    def test_shuffled_join_and_perfect_fold_ranking(self):
        batch = self.batch(self.rows[::-1], self.assignments[1:] + self.assignments[:1])
        self.assertEqual(batch, self.batch())
        folds, pooled = evaluate(batch)
        for fold in folds.values():
            self.assertEqual(fold["average_precision"].value, 1)
            self.assertEqual(fold["auroc"].value, 1)
            self.assertEqual(fold["auroc"].source, "decision_score")
        self.assertAlmostEqual(pooled["average_precision"].value, (1 + 2 / 3) / 2)
        self.assertEqual(pooled["auroc"].value, .75)
        self.assertEqual(pooled["auroc"].source, "probability")

    def test_margin_scale_shift_cannot_change_pooled_ranking(self):
        shifted = [replace(row, decision_score=row.decision_score + (100 if row.fold == 1 else 0))
                   for row in self.rows]
        # Raw order changes from a,c,b,d to a,b,c,d.
        def raw_order(rows):
            return [row.peptide_id for row in sorted(rows, key=lambda r: -r.decision_score)]
        self.assertEqual(raw_order(self.rows), ["a", "c", "b", "d"])
        self.assertEqual(raw_order(shifted), ["a", "b", "c", "d"])
        self.assertEqual(evaluate(self.batch()), evaluate(self.batch(shifted)))

    def test_tuning_and_non_svm_use_the_declared_score_source(self):
        rows = [replace(row, probability=1 - row.probability) for row in self.rows]
        svm_tuning = self.batch([replace(row, probability=None) for row in rows], tuning=True)
        self.assertEqual(tuning_average_precision(svm_tuning)[1].value, 1)
        other = self.batch(rows, svm=False)
        for metrics in (tuning_average_precision(other)[1], evaluate(other)[0][1]["average_precision"]):
            self.assertEqual(metrics.value, .5)
            self.assertEqual(metrics.source, "probability")
        with self.assertRaisesRegex(ValueError, "requires probabilities"):
            evaluate(svm_tuning)

    def test_ties_threshold_and_one_predicted_class(self):
        all_at_threshold = self.batch([replace(row, probability=.5) for row in self.rows], svm=False)
        _, m = evaluate(all_at_threshold)
        for name in ("average_precision", "auroc", "precision"):
            self.assertEqual(m[name].value, .5)
        self.assertEqual(m["sensitivity"].value, 1)
        self.assertEqual(m["specificity"].value, 0)
        self.assertEqual(m["brier_score"].value, .25)
        self.assertIsNone(m["mcc"].value)
        self.assertTrue(m["mcc"].reason)
        _, m = evaluate(self.batch([replace(row, probability=.1) for row in self.rows]))
        self.assertIsNone(m["precision"].value)
        self.assertEqual(m["precision"].reason, "no predicted positives")
        self.assertEqual(m["f1"].value, 0)  # Positives exist and all were missed.

    def test_single_true_class(self):
        _, m = evaluate(self.batch(self.rows[::2], self.assignments[::2]))
        for name in ("average_precision", "auroc", "specificity", "mcc"):
            self.assertIsNone(m[name].value)
            self.assertTrue(m[name].reason)
        self.assertAlmostEqual(m["brier_score"].value, .13)
        self.assertEqual(m["sensitivity"].value, 1)

    def test_bad_prediction_records(self):
        cases = [
            (self.rows[1:], "coverage mismatch"),
            (self.rows + self.rows[:1], "Duplicate"),
            ([replace(self.rows[0], peptide_id="")] + self.rows[1:], "Missing peptide ID"),
            ([replace(self.rows[0], label=0)] + self.rows[1:], "Label or fold mismatch"),
            ([replace(self.rows[0], fold=2)] + self.rows[1:], "Label or fold mismatch"),
            ([replace(self.rows[0], decision_score=float("nan"))] + self.rows[1:], "nonfinite"),
        ]
        for probability in (-.01, 1.01, float("inf"), float("nan")):
            cases.append(([replace(self.rows[0], probability=probability)] + self.rows[1:],
                          "Invalid probability"))
        for rows, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.batch(rows)

    def test_pair_rejects_different_ids_labels_or_folds(self):
        for field, value in (("label", 0), ("fold", 2), ("peptide_id", "unexpected")):
            right = self.batch([replace(self.rows[0], **{field: value})] + self.rows[1:],
                               [replace(self.assignments[0], **{field: value})] + self.assignments[1:])
            with self.assertRaisesRegex(ValueError, "Paired batches"):
                self.bootstrap(self.batch(), right)

    def bootstrap(self, left, right, *, scope="fold_mean"):
        return paired_cluster_bootstrap(left, right, metric="average_precision",
                                        scope=scope, replicates=30, seed=18)

    def test_grouped_draws_remain_within_fold_and_keep_invalid_attempts(self):
        batch = self.batch()
        draws = list(_cluster_draws(batch, replicates=30, seed=18))
        for draw in draws:
            self.assertEqual(sum(g in ("a", "b") for g in draw), 2)
            self.assertEqual(sum(g in ("c", "d") for g in draw), 2)
        results = self.bootstrap(batch, batch)
        self.assertEqual([r.number for r in results], list(range(1, 31)))
        expected_valid = [len(set(draw)) == 4 for draw in draws]
        self.assertIn(True, expected_valid)
        self.assertIn(False, expected_valid)
        for result, valid in zip(results, expected_valid):
            self.assertEqual(result.difference, 0 if valid else None)
            self.assertEqual(result.reason is None, valid)
            if not valid:
                self.assertIn("requires both true classes", result.reason)

    def test_stratified_spanning_family_is_drawn_once_globally(self):
        assignments = [replace(row, group="shared") if row.peptide_id in ("a", "c") else row
                       for row in self.assignments]
        with self.assertRaisesRegex(ValueError, "Groups span folds"):
            self.batch(assignments=assignments)
        left = self.batch(assignments=assignments, grouped=False)
        right = self.batch([replace(row, probability=1 - row.probability) for row in self.rows],
                           assignments, grouped=False)
        self.assertEqual(left.spanning_groups, ("shared",))
        lp, rp = _sample_pairs(left, right, ("shared", "shared", "b"))
        self.assertEqual(Counter(r.peptide_id for r in lp), {"a": 2, "c": 2, "b": 1})
        self.assertEqual([r.peptide_id for r in lp], [r.peptide_id for r in rp])
        for draw in _cluster_draws(left, replicates=30, seed=18):
            lp, rp = _sample_pairs(left, right, draw)
            self.assertEqual(len(draw), 3)  # Three global families, four fold fragments.
            multiplicity = Counter(r.peptide_id for r in lp)
            self.assertEqual(multiplicity["a"], draw.count("shared"))
            self.assertEqual(multiplicity["c"], draw.count("shared"))
            self.assertEqual([r.peptide_id for r in lp], [r.peptide_id for r in rp])
        self.assertTrue(any("no sampled rows" in (r.reason or "")
                            for r in self.bootstrap(left, right)))
        forward = self.bootstrap(left, right, scope="pooled")
        reverse = self.bootstrap(right, left, scope="pooled")
        self.assertTrue(any(r.difference not in (None, 0) for r in forward))
        for a, b in zip(forward, reverse):
            self.assertEqual(a.difference, None if b.difference is None else -b.difference)


if __name__ == "__main__":
    unittest.main()

