# ProGen2-small full extraction QC

**Complete.** 27,220 unique sequences and 29,333 task rows across ten tasks. All forty representation/task matrices were verified against the locked dataset IDs, sequence order, labels, and exact shared cache slices. Every ProGen2 matrix is finite float32 with 1,024 columns. No rows were omitted, duplicated, or substituted.

The official checkpoint and implementation remain unchanged from the panel. Salesforce commit `c27a419c234a0997923761e1fe7daffcebf0eaf5`, checkpoint generation `1655759177642420`, original tokenizer and PyTorch weights. The CPU runtime used six threads, Python 3.11.16, PyTorch 2.14.0+cpu, Transformers 4.40.2 and Tokenizers 0.19.1. Inference uses evaluation mode, frozen weights, no gradients, causal attention, and the final normalized decoder output after 12 layers. Pooling averages only residue positions. The input format is literal `1`, the exact contiguous peptide, and literal `2`. Right padding is masked. The maximum is 1,024 tokens including both boundary markers. The longest locked peptide is 198 residues. No truncation was applied.

The final cache agrees with the 19 validated vectors under the unchanged elementwise tolerance of `atol=2e-4` and `rtol=2e-5`. Maximum absolute difference was **1.14e-05**.

Inference and tokenization took **1526.15 s** across 426 verified batches. The final extraction session took **1567.15 s** including preparation, model load, and receipt writes. Peak process working set was **2.36 GiB**. Recorded memory retries: **0**. Verified batches resumed in the final session: **0**.

The unique cache is **106.3 MiB**, task-ordered matrices are **114.6 MiB**, and atomic batches plus receipts are **113.3 MiB**. These totals exclude model weights and mapping tables.

[Unified row checks](cross_representation_qc.csv) · [Run metrics](progen2_full_metrics.json) · [Extraction contract](progen2_extraction_contract.json) · [Batch receipts](progen2_batch_manifest.json) · [Unique ProGen2 vectors](cache/progen2/unique_vectors.npy)
