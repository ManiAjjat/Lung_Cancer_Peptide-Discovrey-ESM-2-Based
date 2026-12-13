# Evaluation protocol v4

## Questions and analysis populations

Compare the 32 deterministic physicochemical descriptors with frozen ESM-2 embeddings and, when available, additional frozen protein language models. Use matched classifier families (logistic regression, RBF-SVM, random forest and XGBoost), peptide partitions, search budgets and scoring code. Estimate paired representation differences per classifier, with no winner selected using outer scores. Report the direction and magnitude of all comparisons, including null or reversed gains.

| Analysis | Population | Interpretation |
|---|---|---|
| Primary | Original 901-peptide benchmark, grouped nested CV | Generalization to families held out under the 0.80 edit-similarity rule, on a benchmark combining measured and presumed negatives |
| Secondary | Same 901 peptides, ordinary stratified nested CV | Generalization to held-out peptides when related sequences can appear in training |
| Sensitivity | 99 active and 52 experimentally inactive peptides, grouped nested CV with refitting and retuning | Performance on the measured subset of this source, with higher positive prevalence and fewer observations |

In the full benchmark, report false-positive rates or specificity and score distributions separately for 52 experimental and 750 presumed negatives. For subgroup ranking analyses, specify the common positive comparison group and report the resulting prevalence. These comparisons are descriptive and share positives. The measured-only analysis cannot establish external validity across assays, sources or cell lines. The prior holdout was used extensively for reporting and exploratory analyses. This protocol uses retrospective revised evaluation across the available data.

## Authoritative submission files

These paths and SHA-256 hashes identify the final submission files reviewed after Step 1.

| Path | SHA-256 |
|---|---|
| `E:\postdoc-work\submission-folder\Professor-suggestion\20112026\submission folder\11302026\Manuscript.docx` | `5c693880041b9057b640361c411d83c39ec99a8e69b10a8f200652d9913f3bbe` |
| `E:\postdoc-work\submission-folder\Professor-suggestion\20112026\submission folder\11302026\Supplementary Figures.docx` | `430b0bc1ab522a3489fe1e57f03a1699d4e5ad4c8890322418dad11dc5b4381a` |
| `E:\postdoc-work\submission-folder\Professor-suggestion\20112026\submission folder\11302026\Supplementary Tables.xlsx` | `bcc787727c27fab0de13d1ef08c11b16b67efd02c78fa84beac70ef626dbf5e0` |

## Group definition and resampling

Use global unit-cost edit distance: each substitution, insertion or deletion costs one, and matches cost zero. Similarity is one minus the distance divided by the longer sequence length. Add an undirected edge at similarity ≥0.80 and use connected components, keyed by smallest peptide ID. Transitive chains can place peptides below 0.80 in the same component. Keep whole components together and retain full-benchmark keys in the measured-only subset. The threshold comes from the previous audit. Do not change it in response to performance.

Use five outer folds and four inner folds for both grouped analyses. See [fold feasibility](fold_feasibility.md) and [provisional assignments](provisional_grouped_assignments.csv). For the ordinary stratified comparison, use the same five-by-four design, shuffling with recorded seeds and stratifying on the three label-provenance categories when feasible. Inner splits are generated solely within each outer training partition. Match partitions across representations for a given analysis and dataset. Measure related-family overlap in the ordinary comparison.

```mermaid
flowchart LR
    A[Sequences and labels] --> B[Outer split]
    B --> C[Outer training]
    B --> D[Outer test]
    C --> E[Inner tuning and fold-fitted preprocessing]
    E --> F[Refit chosen pipeline on outer training]
    F --> G[Predict outer test once]
    D --> G
    G --> H[Assemble out-of-fold predictions]
```

The provisional grouped assignments were chosen with StratifiedGroupKFold over seeds 2026 through 2089 inclusive. Candidates had every available label-provenance category in each validation fold. The balance criterion minimized the sum, across folds and available categories, of squared relative deviations from the target count for that category (total count divided by the number of folds). Ties used the lowest seed. The same procedure was used independently within each outer-training partition. This was label-based balancing. Step 3 reused the saved assignments without a new search.

## Matched fitting and prediction

Use identical predeclared search budgets per classifier and representation. A proposed budget is 24 candidate pipelines per classifier and representation, with matched classifier hyperparameter ranges, the same inner folds and a documented deterministic search schedule. Lock the candidate lists, seeds, scoring implementation and tie break before any fit. Select by mean inner-validation average precision with a fixed candidate-order tie break. Keep the same weighting policy for a classifier across representations and compute any data-dependent class weights on the corresponding training rows.

Fit scaling, optional PCA and any feature filters inside each inner-training partition. For scaled linear and kernel models, consider no PCA and variance targets such as 90% and 95%, with actual dimensions determined by that training partition. Apply the same options to comparable inputs. Use raw features for the tree-based benchmark. No supervised feature filtering is planned. Refit the chosen pipeline on the full outer-training set, then predict its outer test fold. Cache deterministic descriptors and frozen per-sequence embeddings before splitting only if processing the sequence requires no dataset-fitted transform.

Use native classifier probabilities for the other model families. RBF-SVM is the exception and uses the explicit sigmoid below. Use a fixed threshold of 0.50 on the resulting positive-class probability for all classifiers, with equality classified as positive.

### RBF-SVM tuning, calibration and outer evaluation

1. Tune scikit-learn `SVC(kernel="rbf", class_weight="balanced")` on the existing four inner folds. Use binary labels 0 and 1. Compute average precision from raw validation `decision_function` scores, with a larger score indicating class 1. Select the candidate by mean inner-fold AP using the predeclared tie break. No calibration subfolds or fitted calibrators are needed for candidate scoring. The installed scikit-learn 1.9.0 deprecates the SVC probability keyword. Leave it unset so SVC produces margins and the separately fitted sigmoid supplies probabilities. This is the margin-only path corresponding to probability=False.
2. For the selected configuration, generate one out-of-fold decision score per outer-training peptide on the same inner folds. Reuse the selected candidate's cached scores only when they reproduce this exact fitting procedure and lineage. Fit scaling and optional PCA anew on each inner fit partition. Compute balanced SVC weights on that fit partition only, with no additional sample weights. In grouped analyses each fit excludes the scored peptide's entire sequence family. The ordinary stratified comparison uses its own inner stratified splits and may share families.
3. Fit a single scikit-learn `LogisticRegression(solver="lbfgs", C=1.0, l1_ratio=0.0, fit_intercept=True, class_weight=None, max_iter=1000, tol=1e-8)` on the outer-training scores as a single raw feature, using the 0/1 labels and no sample weights. The installed scikit-learn 1.9.0 constructor accepts this configuration with an L2-regularized slope and intercept. The Step 4 check instantiated the estimator without fitting it, so no API correction was required. Give every peptide equal weight so probabilities target the evaluated population's observed prevalence. Keep C fixed. Store slope, intercept, configuration, convergence diagnostics and score summaries. A nonpositive slope, constant or nonfinite margins, or failure to converge triggers a review before reporting probability-based SVM results. Preserve and report those diagnostics, with no automatic sign flip, recalibration or threshold change.
4. Refit the chosen SVM and its preprocessing on all outer-training rows. Apply the fitted sigmoid once to the refitted pipeline's outer-test margins, saving both raw margins and positive-class probabilities. No outer-test labels, scores or distributions enter fitting, configuration selection or probability adjustment.
5. The selected configuration and calibrator both use outer-training data. Calibration OOF scores are conditional on a configuration selected using the same inner labels. Their metrics cannot serve as independent estimates. Only the frozen outer predictions supply held-out evaluation. Differences between inner-fitted and refitted SVM score scales can affect the transferred sigmoid. Report score-scale and convergence diagnostics as described in the [calibration feasibility report](svm_calibration_feasibility.md).

## Metrics and uncertainty

Primary metric is average precision, the precision weighted by each increase in recall. It differs from trapezoidal integration of a precision–recall curve. Secondary metrics are AUROC, MCC, F1, sensitivity, specificity, precision, and Brier score. Report prevalence, class counts, confusion counts and metric values per outer fold and on pooled out-of-fold predictions. Declare undefined metrics as unavailable with the reason. For SVM, use raw decision scores for fold-level AP and AUROC. For the other classifiers use positive-class probabilities for ranking. Summarize the fold-level ranking metrics by mean and range. For pooled ranking, use out-of-fold probabilities for every classifier and label this a separate summary since cross-fold calibration can change ordering. Do not pool raw SVM margins for ranking. Holding probabilities fixed makes pooled metrics insensitive to changes in stored raw margins. Rescoring changed margins through a fitted sigmoid can change cross-fold probability ordering and pooled ranking even when within-fold ranking is unchanged. The [synthetic integration check](svm_workflow_checks.md) demonstrates this difference. Use out-of-fold probabilities for Brier score and the fixed 0.50 classification metrics at fold and pooled levels. Return unavailable with a reason for AP and AUROC on single-class subsets. Sensitivity and specificity require their respective true class. Precision requires predicted positives, F1 requires at least one true or predicted positive, and MCC requires both classes in both truth and predictions. Brier score remains available on any nonempty subset.

## Paired family-cluster bootstrap

In grouped analyses, sample as many whole families with replacement as originally appear in each outer fold. Families are nested within outer folds by construction. In ordinary stratified analyses, sample families globally with replacement, drawing as many families as originally appear across all folds. Carry each family's sampled multiplicity into every fold containing its members. Sampling its fold fragments independently would break the dependence structure.

Use one draw for both representations in a pair. Match by dataset, analysis, repeat, classifier, peptide ID, true label, group and fold before sampling. Include every member of a sampled family once per occurrence of that family in the draw. For fold-mean ranking comparisons, compute paired differences inside each fixed outer fold and average across those folds. For pooled comparisons, compute the paired difference on the pooled probability predictions. Keep each attempted replicate with its index and validity status. A missing required fold or undefined metric on either side invalidates that replicate. Record the reason and summarize attempted and valid replicate counts without replacement draws. For descriptive 95% intervals, use the 2.5th and 97.5th percentiles of valid differences and disclose when omissions or small counts limit interpretation.

The intervals are conditional on fixed predictions and cannot estimate variation from retraining. Folds and repeats share data and do not constitute independent experimental replicates.

## Dataset and model expansion

Screen candidate datasets later using a prespecified inventory of release and source provenance, assay and cell line, target activity, units and exposure, label and negative definitions, class and family counts, modifications, duplicates and conflicting labels. Audit exact sequence overlap and related families across datasets, as well as shared publications, databases and assay records. Analyze overlapping sources together or identify their dependence when reporting; do not count subsets of one resource as independent evidence. Seek approximately ten eligible datasets if supported by the inventory. Stratify synthesis by endpoint, with broader peptide-activity tasks reported separately from anticancer tasks. Define label harmonization, exclusions, grouping and feasible fold counts before inspecting comparative performance.

Add ProtBERT as the proposed first frozen comparator. Consider ProGen2 as a separate causal-model comparator if a suitable checkpoint, license, reproducible extraction and compute budget are available. Before use, specify exact checkpoint revision, tokenizer and handling of ambiguous or modified residues, selected layer, residue pooling, special-token handling, context limits, precision and batch policy. Validate alignment, shape and finiteness on identical peptide IDs. Record any known overlap with pretraining sources when ascertainable. Apply the same classifier comparisons and scoring policy across representations.

## Records and progression gates

Save one test prediction per dataset, analysis, peptide, repeat, outer fold, representation and classifier. Include peptide ID, sequence, binary label, label provenance, sequence group, raw decision score for SVM, positive-class probability, threshold, predicted class and configuration identifier. Save outer and inner assignments, full inner-search scores and failures, selected configurations, preprocessing and calibration settings, seeds, environment and model versions, input hashes and integrity checks. Keep original run artifacts separate.

Advance only after dataset identity and labels are validated, split coverage and fold class counts pass, training/test group overlap is zero where required, metrics can be reconstructed from prediction records, and an implementation check confirms fold-local preprocessing and scoring. The observed performance of ESM-2 is irrelevant to those gates. Finalize the classifier grids and dataset screening criteria before fitting. Verify the SVM implementation against split and scoring fixtures before any real-data fitting. Manuscript changes and the Scientific Contribution section follow verified results.

