# Grouped nested-CV benchmark QC

Accepted 795 of 800 outer combinations, including 16 verified Step 17 reuses. Failed 5. Pending 0. Complete five-fold OOF sets: 159 of 160.

Accepted folds passed ID, group, sequence, label, feature hash, candidate order, and saved-metric checks. Full OOF metrics are published only for complete five-fold sets. Paired differences use within-task predictions on the same frozen assignment. AP and AUROC use SVM margins within folds and probabilities for every pooled analysis. Threshold-based metrics use 0.50. These summaries describe performance without treating folds as independent replicates. The ten tasks include shared source collections and sequence overlaps documented in the locked-task register.

The ESM-2 exception, ordinary stratified comparison, and measured-only sensitivity analysis remain open.

## Failed combinations

- nonfouling fold 1, lr / esm2:     https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- nonfouling fold 2, lr / esm2:     https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- nonfouling fold 3, lr / esm2:     https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- nonfouling fold 4, lr / esm2:     https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- nonfouling fold 5, lr / esm2:     https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

Production manifest SHA-256 `020429dcb9d3e2a380daff7b743ca12fcc7f83059295a7cab6832a7b5e5317ec`.
