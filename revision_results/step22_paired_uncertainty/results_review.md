# Grouped benchmark results review

Aggregate v2 supplied 800 accepted outer combinations, 160 five-fold sets and 469,328 saved predictions. All frozen prediction, assignment, and configuration hashes matched. Analytic weighted metrics matched the released point estimates and a materialized family draw per task and fitted model matched the established metric implementation.

## Primary average-precision contrasts

The endpoint is the unweighted mean of five paired outer-fold AP differences. The table counts the observed directions across ten tasks for each contrast. These are descriptive task counts.

| Classifier | Contrast | Positive | Zero | Negative | Observed extrema across tasks |
|---|---|---:|---:|---:|---|
| lr | esm2 minus traditional | 8 | 0 | 2 | aippred -0.014, lung +0.151 |
| lr | protbert minus traditional | 6 | 0 | 4 | aippred -0.084, lung +0.135 |
| lr | progen2 minus traditional | 8 | 0 | 2 | aippred -0.013, lung +0.079 |
| svm | esm2 minus traditional | 9 | 0 | 1 | aippred -0.016, lung +0.110 |
| svm | protbert minus traditional | 6 | 0 | 4 | aippred -0.081, grisoni_breast +0.073 |
| svm | progen2 minus traditional | 5 | 0 | 5 | ahtpin -0.031, lung +0.061 |
| rf | esm2 minus traditional | 6 | 0 | 4 | aippred -0.118, lung +0.080 |
| rf | protbert minus traditional | 4 | 0 | 6 | aippred -0.173, grisoni_breast +0.081 |
| rf | progen2 minus traditional | 4 | 0 | 6 | aippred -0.105, grisoni_breast +0.071 |
| xgb | esm2 minus traditional | 6 | 0 | 4 | aippred -0.106, grisoni_breast +0.059 |
| xgb | protbert minus traditional | 1 | 0 | 9 | aippred -0.174, grisoni_breast +0.057 |
| xgb | progen2 minus traditional | 4 | 0 | 6 | aippred -0.102, sanders_cpp +0.018 |

The pooled-probability AP direction differs from the mean-fold AP direction in 7 of 120 primary contrasts, counting a change to or from zero. Pooled AP uses probabilities for all classifiers. Fold AP and AUROC use SVM margins and probabilities for the other classifiers. MCC and F1 use the inclusive 0.50 threshold. Lower Brier scores are better, so a negative left-minus-right Brier difference favors the left representation.

## Interval interpretation

Descriptive family-cluster bootstrap intervals conditional on fitted models and fixed OOF predictions.

Each task has 5,000 attempted draws. Whole families were sampled within outer folds with full membership and multiplicity. Every comparison within a task shares the same draws. An undefined metric on either side of any required fold invalidates that entire paired mean-fold replicate. Pooled metrics concatenate the same resampled folds. The validity table lists every comparison and the archives retain every attempted ID and model-side reason code.

98 of 2400 intervals were suppressed under the predeclared 95% validity safeguard. Passing the safeguard does not establish coverage. Percentile intervals use valid paired differences. They omit variability from repeated training and new partitions. They are descriptive and carry no multiplicity adjustment. Interval exclusion of zero supports no blanket significance claim.

Suppressed interval counts by scope and metric are mean_outer_fold auroc (24), mean_outer_fold average_precision (24), mean_outer_fold mcc (45), pooled_oof mcc (5).

## Known source dependence

The ten tasks span nine named published collections. Lung and breast share the Grisoni collection, CancerPPD and PDB proxy sourcing. AntiCP 2.0 also draws on CancerPPD and prior peptide datasets. HemoPI2 and Nonfouling have hemolysis-source links. AntiAngioPred and AHTpin use Swiss-Prot sources, and iDPPIV and AHTpin share BIOPEP sourcing. These dependencies and exact overlaps limit cross-task interpretation. Peptides were not pooled across tasks. Folds and tasks were not treated as independent replications.

## Remaining revision work

- Ordinary stratified nested-CV comparison.
- Measured-only sensitivity analysis.
- ESM-2 batch-variation impact.
- Main and supplementary figure replacement decisions.
- Scientific Contribution section and point-by-point editor response.
