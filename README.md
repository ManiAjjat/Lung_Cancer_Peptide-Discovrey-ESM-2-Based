# Lung cancer anticancer peptide prediction

This repository compares sequence representations for peptide activity prediction. The original study focuses on 901 lung-cancer anticancer peptide records. The revised benchmark extends the comparison to ten peptide-activity tasks using grouped nested cross-validation.

## Revised benchmark

| Component | Design |
| --- | --- |
| Data | Ten tasks from nine named collections |
| Representations | 32 physicochemical descriptors, frozen ESM-2, frozen ProtBERT, frozen ProGen2-small |
| Classifiers | Logistic regression, RBF-SVM, random forest, XGBoost |
| Evaluation | Five grouped outer folds and four grouped inner folds per outer fold |
| Grouping | Connected sequence families at 0.80 normalized edit similarity |
| Selection | 24 candidates per classifier, ranked by mean inner-fold average precision |

The release contains 800 accepted outer evaluations and 160 complete five-fold prediction sets. QC verified 469,328 predictions and reproduced the fold-level and pooled metrics from those predictions. Preprocessing and model selection were fitted within the designated training partitions. [Evaluation protocol](revision_protocol/evaluation_protocol_v4.md) · [Final release QC](revision_runs/step21_lr_production_repair/final_repair_qc.md)

## Results and data documentation

| Resource | Start here |
| --- | --- |
| Benchmark composition and provenance | [Locked-task register](revision_data/benchmark_batch02/locked_task_register.csv) · [Dataset audit](revision_data/benchmark_batch02/batch02_audit.md) · [Exact sequence overlap](revision_data/benchmark_batch02/cross_task_exact_overlap.csv) |
| Average precision by task, classifier, and representation | [All-task AP summary](revision_runs/step21_lr_production_repair/aggregate_v2/ap_descriptive_by_task.csv) |
| Detailed metrics | [Outer-fold metrics](revision_runs/step21_lr_production_repair/aggregate_v2/fold_metrics.csv) · [Pooled OOF metrics](revision_runs/step21_lr_production_repair/aggregate_v2/pooled_oof_metrics.csv) |
| Paired comparisons and uncertainty | [Results review](revision_results/step22_paired_uncertainty/results_review.md) · [Mean-fold intervals](revision_results/step22_paired_uncertainty/mean_outer_fold_paired_comparisons.csv) · [Pooled intervals](revision_results/step22_paired_uncertainty/pooled_oof_paired_comparisons.csv) |
| Artifact provenance | [Feature manifest](revision_embeddings/feature_release_v2/feature_manifest_v2.json) · [Aggregate-v2 manifest](revision_runs/step21_lr_production_repair/aggregate_v2/results_release_manifest.json) · [Uncertainty specification](revision_results/step22_paired_uncertainty/uncertainty_spec_v1.json) |

Mean outer-fold AP weights each fold equally. Within folds, SVM ranking uses raw margins and the other classifiers use class-1 probabilities. Pooled OOF ranking uses class-1 probabilities for every classifier. The uncertainty analysis uses 5,000 paired bootstrap draws of complete sequence families within each outer fold. Its intervals describe uncertainty conditional on the fitted models and fixed predictions. They omit variability from retraining and changing partitions.

The original lung dataset has 99 active and 802 negative-labelled records. The negative class includes experimentally inactive and virtual records. Label definitions and evidence vary across tasks, and some tasks share sequences and source collections. Interpret performance within each task and consult the dataset audit when comparing across tasks. [Lung dataset](data/ACPs_Lung_cancer.csv) · [Source dependencies](revision_runs/step21_lr_production_repair/aggregate_v2/task_source_dependencies.csv)

## Repository guide

- `revision_data/` contains dataset audits, source documentation, the task register, and frozen assignments.
- `revision_protocol/` contains the evaluation protocol, metric routing, SVM workflow, and focused tests.
- `revision_embeddings/` contains feature-extraction code, checkpoint specifications, and QC.
- `revision_runs/` contains classifier evaluation and numerical repair code, plus the verified aggregate-v2 tables.
- `revision_results/step22_paired_uncertainty/` contains the bootstrap code, specification, and comparison tables.
- `data/`, `derived/`, `scripts/`, and `results/` hold the original lung workflow and its artifacts.

## Reproducibility

The published tables can be inspected directly. A full rerun requires the exact source snapshots, feature matrices, fitted artifacts, and per-peptide predictions referenced by the frozen manifests, as applicable to the stage. Some of those artifacts are kept outside Git. Use the paths and hashes in the relevant manifest to verify local inputs. The production manifest records the revised runtime, and the legacy environment is documented separately. [Grouped production manifest](revision_runs/step18_grouped_nested_cv/production_run_manifest.json) · [Original environment](software_versions.txt)

With the project dependencies installed, run the focused protocol tests from the repository root.

```bash
python -m unittest discover -s revision_protocol -p "test_*.py"
```

The grouped release leaves ordinary stratified nested CV, the measured-only sensitivity analysis, and the downstream effect of the documented ESM-2 batch variation open.

## Intended use

This repository supports computational research. Predictions require independent experimental validation before any clinical application.

Maintained by [ManiAjjat](https://github.com/ManiAjjat).
