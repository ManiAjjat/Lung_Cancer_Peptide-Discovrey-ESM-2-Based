# Step 11 · HemoPI2 benchmark audit

**Decision.** Lock HemoPI2 v1 for published-label evaluation. Retain all 1,926 released records. Hemolytik 2.0 remains unlocked under the [Step 10 decision](../hemolytik_label_audit/hemolytik_label_provenance_audit.md).

The endpoints are binary strong-versus-weak hemolysis and, separately, quantitative pHC50 regression. This lock covers the binary endpoint only. Published class **1** means **HC50 ≤100 µM**, including all 30 rows at exactly 100 µM. Published class **0** means **HC50 >100 µM**, or weak hemolysis under this benchmark. There is no intermediate exclusion band. HC50 is the concentration required for 50% red-blood-cell lysis. The released concentrations reproduce every binary label. The authors standardize concentrations to µM and average multiple values or ranges. Neither the final methods nor the accompanying documents specify how left- or right-censored values were handled before that averaging. Both classes are derived from reported HC50 measurements. [Paper and supplements](https://doi.org/10.1038/s42003-025-07615-w)

## Published records and 0.80 families

Numbers in parentheses are families containing at least one sample of that class. A family can contain both classes.

| Published partition | Strong | Weak | Total samples | Families |
|---|---:|---:|---:|---:|
| `cross_val_dataset.csv` | 712 (346) | 828 (350) | 1,540 | 608 |
| `independent_dataset.csv` | 179 (130) | 207 (141) | 386 | 249 |
| Pooled | 891 (407) | 1,035 (410) | 1,926 | 718 |

The release has 1,926 unique raw strings, zero exact duplicate records, zero repeated inputs after projection and zero input-level label conflicts. Four rows had boundary whitespace trimmed for analysis. Raw strings remain in the supporting table. Every trimmed string uses the uppercase canonical alphabet. Zero rows were excluded. The release has no explicit D-residue or modification notation, and bare uppercase sequences leave stereochemistry, terminal modifications and cyclization unresolved. Among exact Hemolytik 2.0 matches, 102 HemoPI2 inputs map to multiple recorded chemistry tuples in that reference. These string matches cannot assign any particular chemistry to a HemoPI2 record.

## Evaluation and overlap

The paper used random five-fold CV within its cross-validation partition and a separate 386-row holdout. There are zero exact input matches between those partitions, but 139 families span both, including 270 holdout rows in families seen in the cross-validation partition. The proposed 5-outer × 4-inner design pools both partitions and holds out connected families using the revision protocol's unit-cost edit rule. It is a reconstructed evaluation of one published task. See [fold feasibility](grouped_fold_feasibility.csv) and [proposed assignments](proposed_grouped_assignments.csv).

Exact case-preserving comparisons after boundary trimming found 68 HemoPI2 inputs in the original lung dataset (68 records), 1,024 in the local Hemolytik 2.0 export (2,298 records) and 1,853 in TPDB v6 (1,853 workbook rows). The [overlap table](exact_overlap.csv) carries local record IDs or TPDB Data sheet row numbers. Comparisons concern sequence strings. HemoPI2's documented Hemolytik source is the older database and the local 2.0 export is a lineage check. These matches and shared source lineage preclude assuming cross-dataset independence.

## Evidence and source integrity

**Published label reproduced:** 1,926 rows. **Underlying measurement independently verified:** 0 rows. The release provides sequence, HC50 aggregate and class, with no joinable assay, chemistry, PMID or source IDs. The authors acknowledge heterogeneous experimental conditions, inconsistent reporting or outcomes across studies, and modification effects. Publication-disjointness and performance under a single RBC type and assay remain unresolved. The [dataset card](dataset_card.md) documents these limits.

The raw CSVs match both the Zenodo v1 MD5s and the Git blob identifiers at commit `2b67a5c85422b25ae847100ebaa81ad586950928`. The [source manifest](source_provenance.csv) records release and commit identifiers, URLs, staging dates from file metadata, audit verification date and checksums. The paper and publisher supplements are retained through the PMC archive. Supplementary Material covers features, models and evaluation, while the Transparent Peer Review and Reporting Summary provide additional context for the same data release. [Zenodo v1](https://zenodo.org/records/14676712) · [Pinned repository](https://github.com/raghavagps/hemopi2/tree/2b67a5c85422b25ae847100ebaa81ad586950928)

## Next acquisition batch

1. **AntiCP 2.0 main.** General anticancer discrimination with experimentally supported ACP positives and author-curated AMP comparator labels. Matched anticancer inactivity remains to be checked. Acquire the main task with both original partitions. [Publication](https://doi.org/10.1093/bib/bbaa153) · [Official repository](https://github.com/raghavagps/anticp2/)
2. **Grisoni UCI breast task.** Breast cancer activity categories based on experiments alongside presumed PDB negatives. The breast task shares the source benchmark with the original lung task. [Publication](https://doi.org/10.1007/s00894-019-4007-6) · [UCI download](https://archive.ics.uci.edu/dataset/589/anticancer+peptides)
3. **AntiAngioPred main.** Cancer-adjacent antiangiogenesis discrimination with literature positives and length-matched random Swiss-Prot proxy negatives. The paper supplies labelled tables and the original holdout. [Publication](https://doi.org/10.1371/journal.pone.0136990) · [Labelled sequences](https://doi.org/10.1371/journal.pone.0136990.s003)

These are acquisition candidates. Record-level verification and overlap checks remain pending. Alternate splits, versions and resampled negative sets do not add independent benchmarks. See [inventory v5](candidate_dataset_inventory_v5.csv) and [editor tracker v5](editor_requirements_tracker_v5.md).
