# Step 12 · Published benchmark batch 01

All three tasks are locked for evaluation of their released labels. Each supports five outer and four inner family-disjoint folds. The locked lung pilot and HemoPI2 remain in place, and Hemolytik remains unlocked.

| Dataset | Exact task and evidence | Eligible positive / negative | Families (positive / negative) | Largest; spanning published splits | Fold feasibility | Dependence, limits and status |
|---|---|---:|---:|---|---|---|
| AntiCP 2.0 main | Literature/database anticancer positives versus author-curated AMP comparators | 861 / 861 | 1,052 (474 / 648) | 84; 100 | 5×4 | **Locked.** Reuses CancerPPD and earlier ACP/AMP benchmarks. Comparator inactivity under a common cancer assay is unverified. |
| Grisoni UCI breast | Breast-cell activity ≤50 µM versus experimental >50 µM and presumed PDB negatives | 114 / 833 | 816 (45 / 780) | 63; unavailable | 5×4 | **Locked.** Same collection as the original lung task. All 750 virtual negatives are shared. UCI provides no original per-row repeated split assignments. |
| AntiAngioPred main | Literature/patent antiangiogenic positives versus matched random Swiss-Prot fragments | 133 / 135 | 268 (133 / 135) | 1; 0 | 5×4 | **Locked.** Proxy-negative discrimination. Patent and literature source independence remains unverified. |

Class-specific family counts overlap when a family contains both classes. See the [machine-readable comparison](batch01_comparison.csv) and per-task dataset cards for original and retained counts.

## Acquisition and integrity

- **AntiCP 2.0.** A byte-preserving Git archive includes the four main sequence files, README and repository license at commit `627105e6a1d9d3e134d9cd7af7aaec9a58fb4489`. Internal and validation have 689 and 172 sequences per class, respectively. All 1,722 records are unique and retained. The paper reports random five-fold internal CV and an external holdout. The sequence files contain no chemistry metadata or a universal anticancer activity threshold. [Methods](https://doi.org/10.1093/bib/bbaa153) · [Dataset card](anticp2/dataset_card.md)
- **Grisoni breast.** UCI release 589 has 949 unique rows, including 18 very active, 98 moderately active, 83 experimentally inactive by the pooled assay criterion and 750 virtual negatives. The article reports 947 with 96 moderately active. Excluding the two released mixed-case moderate sequences yields the same counts as the paper. The UCI-to-paper row identity remains unverified, and the lock is explicitly scoped to the UCI release. Original article evaluation used ten repeated random stratified 80/20 splits with five-fold CV on training. The released table has no split identifiers. [Methods](https://doi.org/10.1007/s00894-019-4007-6) · [UCI release](https://doi.org/10.24432/C5T90F) · [Dataset card](grisoni_breast/dataset_card.md)
- **AntiAngioPred.** The 135+135 S1 main table exactly matches the combined labelled records from S2 (107+107 CV) and S3 (28+28 holdout). Table membership resolves an inconsistent cross-reference in the paper. Two CV positives contain noncanonical symbols and were excluded, leaving 133+135. S5 traces both exclusions to the same patent. [Methods and tables](https://doi.org/10.1371/journal.pone.0136990) · [Dataset card](antiangiopred/dataset_card.md)

Across the three releases, the audit found no duplicate inputs, missing class labels, or conflicting labels, either within or across each task's available partitions. Four noncanonical or mixed-case records were excluded and kept verbatim in the record mappings. Bare strings leave record-level stereochemistry and modifications unresolved. No sequences were uppercased or relabelled to resolve a conflict.

## Pairwise exact sequence overlap

Counts compare eligible, case-preserving sequence inputs. Counts on the raw releases were identical for these pairs. String identity does not verify chemical or assay identity.

| | AntiCP 2.0 | Grisoni breast | AntiAngioPred | Lung | HemoPI2 |
|---|---:|---:|---:|---:|---:|
| AntiCP 2.0 | 1,722 | 187 | 4 | 147 | 299 |
| Grisoni breast | 187 | 947 | 0 | 879 | 77 |
| AntiAngioPred | 4 | 0 | 268 | 0 | 0 |
| Lung | 147 | 879 | 0 | 901 | 68 |
| HemoPI2 | 299 | 77 | 0 | 68 | 1,926 |

Breast and lung share 750 PDB proxy negatives and 129 assay-derived sequences. Twenty of the shared assay-derived sequences carry opposite binary labels across the two tissue tasks. These are distinct endpoints. AntiCP 2.0 shares CancerPPD lineage with both Grisoni tasks. HemoPI2 drew on DBAASP and Hemolytik and has exact overlap with three of the other tasks. AntiAngioPred samples Swiss-Prot for its negative pool. It does not use the alternate AntiCP 2.0 Swiss-Prot comparator set in this audit. Publication-level independence across the collections has not been established. [Exact overlap counts](pairwise_exact_overlap.csv) · [Shared inputs](pairwise_exact_overlap_records.csv)

## Evaluation scope and progress

Global unit-cost edit similarity is one minus edit distance divided by the longer sequence length. Edges at ≥0.80 define connected families. Proposed nested CV pools retained inputs within each task, holds families out in every outer and inner fold, and checks that both classes remain in every training and validation subset. It is a reconstructed design. Paper-specific results would require the original designs and, for breast, the unreleased repeated memberships. No models were fit or embeddings extracted.

There are **five locked evaluation tasks** across **four published benchmark collections**. The four source collections are not four independent lines of evidence. No alternate comparator set or resplit adds a task. The numerical gap toward approximately ten is **about five suitable tasks**, with a separate need to establish how much independent evidence the final suite provides. Full multi-dataset evaluation remains outstanding. [Candidate inventory](candidate_dataset_inventory_v6.csv) · [Editor tracker](editor_requirements_tracker_v6.md) · [Figure revision tracker](figure_revision_tracker.md)

## Reproducibility

Run `python revision_data/benchmark_batch01/prepare_batch.py` with NumPy 1.22.0, scikit-learn 1.0.2 and RapidFuzz 3.13.0 (audited on Python 3.9.12). The preparation script checks the source split row counts and the AntiAngioPred S1/S2/S3 reconciliation, builds the mappings and exclusions, computes the families, tests fold integrity and writes overlap tables. The audit package records acquisition dates, release identifiers and byte hashes in [source provenance](source_provenance.csv) and fingerprints the locked benchmark CSVs, assignments, original inputs and scripts in [SHA-256 manifest](sha256_manifest.csv).
