# Step 15 complete feature extraction

All **30 task matrices** are complete. Each representation covers **29,333 task rows** from ten locked tasks, computed once for each of **27,220 distinct exact sequences**. Verification checked original row order, peptide IDs, sequences, labels, dimensions, finite values, cache equality, and all matrix hashes. Cross-task instances of the same sequence use the same cached vector. Original locks, grouped assignments, embeddings, pilot artifacts, and figure tracker were preserved.

| Representation | Unique matrix | Expected / present task rows | Committed batch compute time | Peak process working set | Peak GPU allocated |
|---|---:|---:|---:|---:|---:|
| Traditional | 27,220 × 32, float64 | 29,333 / 29,333 | 4.75 s | 0.47 GiB | CPU |
| ESM-2 | 27,220 × 1,280, float32 output | 29,333 / 29,333 | 246.86 s | 4.30 GiB | 1.84 GiB |
| ProtBERT | 27,220 × 1,024, float32 | 29,333 / 29,333 | 549.02 s | 7.65 GiB | 2.27 GiB |

The timing sums include tokenization and model computation across completed batches. They exclude loading, parity checks, assembly, and time between worker sessions. The matrices and per-task mappings occupy about **516.6 MiB**, including unique caches and task-ordered copies. The atomic batch files and receipts add about **266.6 MiB**. These figures exclude checkpoint files, runtime packages, and other supporting files.

## Extraction and verification

- **Traditional.** The 32 descriptors use the original definitions and column order. All 901 regenerated lung vectors match the prior values exactly. The fixed panel gives identical results when computed individually and as a batch.
- **ESM-2.** Used the original local snapshot at revision `08e4846e537177426273712802403f7ba8261b6c`, CUDA float16 inference and residue averaging, with float32 storage. The final cache passed the fixed 19-sequence check. The largest difference against the separately extracted panel was 0.0078125 and minimum cosine similarity was 0.9999956. 
- **ProtBERT.** Used the Step 14 weights and tokenizer, with the encoder tensors losslessly reserialized to safetensors to load in the installed GPU environment. Before the full run, the fixed panel passed the declared CPU/GPU tolerance of `atol=2e-4`, `rtol=2e-5`, and minimum cosine 0.99999. The maximum absolute difference was 0.0001130. A direct comparison of final cache rows with the Step 14 CPU vectors also passed, with a maximum difference of 0.00001121. Inference kept float32 eager attention with TF32 disabled and final residue-only pooling.

Both GPU representations ran on the RTX 3080 in the existing `acp_esm2` environment with PyTorch 2.5.0+cu121 and Transformers 5.15.0. Windows GPU allocator reservations rose during the long-input batches, so each GPU worker was restarted once from its verified receipts. Batch size remained 64. Cache receipts contain checksums and the frozen manifest fingerprint. No input was truncated, remapped, or omitted. No scaling, PCA, feature selection, or imputation was fitted across the datasets.

## ESM-2 lung batch-layout differences

Compared all 901 new length-bucketed vectors with the original lung vectors by peptide ID and exact sequence. Two inputs, IDs **744** and **878**, exceed the declared elementwise tolerance. Their maximum absolute differences are **0.05078** and **0.19531**. The minimum cosine similarity across all lung pairs was **0.99823**. Rerunning the original 64-row batches in their original order reproduced **all 901 original vectors bit-for-bit**. Rerunning each flagged sequence in the new batch layout also reproduced its new vector bit-for-bit. The changes follow the batch layout under the same float16 model and runtime. Both feature versions remain available. The new ten-task matrices use the internally consistent length-bucketed cache throughout. [Outlier diagnostics](esm2_lung_outliers.csv) · [Original layout check](esm2_lung_diagnostic.json)

## Deliverables and next stage

[Extraction manifest](feature_manifest_v1.json) · [Task matrices and mappings](tasks/) · [Unique sequence index](sequence_cache_index.csv) · [Matrix hashes](matrix_hashes.csv) · [QC by task](matrix_qc.csv) · [Independent verification](independent_qc.json) · [Run metrics](extraction_metrics.json)

On the recorded interpreter, `build_features.py` supports `traditional`, `esm2`, `protbert` and `assemble`. Existing committed batches are verified against the frozen contract before reuse. `verify_deliverables.py` checks the completed matrices against the locks and prior manifests.

[ProGen2-small passed the fixed panel](progen2_feasibility.md). Its full extraction and comparative evaluation remain open. The [updated editor tracker](editor_requirements_tracker_v9.md) records the next stage as locking the remaining classifier grids and running a small real-data integration check. No classifiers were fitted, performance figures generated, or manuscript files edited.
