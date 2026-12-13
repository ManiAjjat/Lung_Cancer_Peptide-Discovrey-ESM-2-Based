# Step 13 · Bounded benchmark batch 02

**Five new tasks passed the published-label lock criteria.** The project has **ten locked tasks from nine published benchmark collections**. This meets the numerical acquisition target. Shared inputs, comparator construction and database reuse limit how independently the results can later be interpreted. Hemolytik remains unlocked. The original lung pilot, prior assignments and locked datasets were preserved.

| Newly locked task | Positive / negative | Families (positive / negative) | Largest family | Families spanning released splits | Evidence behind class 0 |
|---|---:|---:|---:|---:|---|
| AIPpred cytokine response | 1,678 / 2,516 | 4,173 (1,668 / 2,515) | 2 | 8 | Negative IEDB cytokine assay category |
| Sanders cell penetration | 111 / 34 | 88 (68 / 26) | 13 | No separate split for this set | Literature-curated known non-penetrating analogues and hormones |
| iDPPIV-SCM DPP-IV inhibition | 658 / 658 | 1,164 (548 / 636) | 24 | 30 | Literature-drawn, author-assigned comparator |
| AHTpin medium-length | 368 / 368 | 608 (240 / 368) | 14 | No separate medium holdout released | Length-matched Swiss-Prot proxy |
| PeptideBERT nonfouling | 3,598 / 13,580 | 16,336 (3,222 / 13,267) | 16 | Row memberships unavailable | Insolubility/hemolysis-derived and scrambled proxy mixture |

Each new task has complete **five-outer/four-inner** grouped assignments. Every training and validation subset contains both classes and is family-disjoint from its complementary subset. These are reconstructed evaluations of the pooled eligible rows. The smallest Sanders validation subset has four negatives, so its feasibility does not resolve precision limits. Published memberships are recorded where released.

## Acquisition and exclusions

- **AIPpred** uses the fingerprinted PepAnno re-release because the original lab download could not be verified. Its explicit labels and per-partition counts match the primary description. The original archive's historical row identity remains unverified. The assay labels concern cytokine response under the source conditions. [Primary methods](https://doi.org/10.3389/fphar.2018.00276) · [Dataset card](aippred/dataset_card.md)
- **Sanders** uses the original unbalanced task. CellPPD's released lists exactly match the labelled sequence multisets in primary Tables 7–8. All 145 were retained. No resampled or random-negative variants contribute additional tasks. [Primary methods and tables](https://doi.org/10.1371/journal.pcbi.1002101) · [Dataset card](sanders_cpp/dataset_card.md)
- **iDPPIV-SCM** uses the UniDL4BioPep published re-release. The second StructuralDPPIV mirror matches all holdout rows and all but one training record, a literal positive `NA` in the locked workbook. The audit retains that string as a canonical dipeptide. Seven opposite-label inputs were excluded in full, removing 14 rows. Comparator labels do not establish tested inactivity. [Primary methods](https://doi.org/10.1021/acs.jproteome.0c00590) · [Dataset card](idppiv/dataset_card.md)
- **AHTpin** uses just the author-released medium-length 7–12-residue classification set, with matching text files and repository printouts. Class 1 is curated antihypertensive/ACE-inhibitory peptide evidence and there is no universal IC50 threshold. All 736 rows were retained. [Primary methods](https://doi.org/10.1038/srep12512) · [Dataset card](ahtpin/dataset_card.md)
- **PeptideBERT nonfouling** uses byte-pinned original arrays and the author's documented residue decoding. Class 1 is composition-derived. Class 0 is a mixed proxy set and its released rows do not identify the comparator subtype. Four opposing-label rows and three same-label aliases were removed from scoring. The archived split code does not store the original random membership. [Primary methods](https://doi.org/10.1021/acs.jpclett.3c02398) · [Dataset card](nonfouling/dataset_card.md)
- **ACP-Mixed-80 remained unlocked.** The ranked screening reviewed the primary article and the pinned release. The split has 606 inputs, 303 of which also occur in locked AntiCP 2.0 main. This reassembly of earlier ACP sources does not add a materially distinct endpoint. [Screening disposition](acp_mixed/dataset_card.md)

The five new locked datasets contain canonical sequence strings. Numeric padding in the nonfouling source was decoded with the released encoder metadata. The records do not establish compound-level stereochemistry, termini or other modifications. Raw source files, labels and exclusions are preserved. No label was inferred from missing activity.

## Dependence and remaining gaps

The [45 pairwise comparisons](cross_task_exact_overlap.csv) give the exact shared count and each direction's percentage of eligible sequences. The [count matrix](exact_overlap_count_matrix.csv), [directional percent matrix](directional_overlap_percent_matrix.csv) and [shared sequence table](cross_task_exact_matches.csv) cover all ten locks. Exact matching preserves sequence case. Cross-task overlaps were retained.

- **Grisoni/CancerPPD.** Breast and lung are two tissue tasks from one collection. They share 879 sequences including all 750 virtual negatives. Both share CancerPPD lineage and sequences with AntiCP 2.0.
- **AIPpred/iDPPIV-SCM.** All 345 shared inputs are AIPpred positives and iDPPIV-SCM comparators, or 8.23% of AIPpred and 26.22% of iDPPIV-SCM. The contrast is between different endpoints. The overlap identifies shared evidence even though the historical record-by-record source path remains unresolved.
- **BIOPEP.** iDPPIV-SCM and AHTpin have a shared BIOPEP source and 84 exact overlaps. Their enzymatic endpoints differ. 
- **Hemolysis.** All 123 HemoPI2/nonfouling matches occur in the nonfouling comparator set, representing 6.39% of HemoPI2 and 0.72% of nonfouling. The comparator construction includes hemolytic peptides. The public arrays do not reveal the source subtype of each shared input.
- **Swiss-Prot and CPP literature.** AntiAngioPred and AHTpin both sample Swiss-Prot, without evidence of a common drawn pool. Sanders and CellPPD's Sanders export are the same CPP collection. In general, zero exact overlap does not establish publication or assay independence.

The remaining gap is experimental evaluation. Interpretation must reflect heterogeneous endpoints, proxy prevalence, high sequence overlap and incomplete condition or chemical provenance. The next stage starts with a pinned ProtBERT extraction specification and a small embedding validation, as recorded in the [editor tracker](editor_requirements_tracker_v7.md).

## Figure reconciliation and reproducibility

The hash-pinned submission has six main figures, an unnumbered graphical abstract and nine supplementary figures with 33 captioned panels. The Step 12 inventory used the separate repository composites. The [updated tracker](figure_revision_tracker.md) inventories both versions and records panel-level dependencies. No figures were renumbered or regenerated.

[Candidate order](candidate_order.md) · [Blocker log](candidate_blocker_log.csv) · [Locked-task register](locked_task_register.csv) · [Source provenance](acquisition_provenance.csv) · [SHA-256 manifest](sha256_manifest.csv)

To rebuild, run `prepare_batch02.py` with Python 3.9.12, NumPy 1.22.0, scikit-learn 1.0.2, RapidFuzz 3.13.0, openpyxl 3.0.9 and pypdf 6.21.4. The preparation reuses the preceding batch's normalization, grouping and split logic. Run `acp_mixed/screen.py` for the rejected candidate, then `finalize_batch02.py` to independently check assignments and refresh the register, overlap and hashes. No model fitting, embeddings, final performance figures or manuscript edits were performed.
