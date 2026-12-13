# ProGen2-small frozen feasibility

**Passed the same 19-sequence validation panel used in Step 14.** The official ProGen2-small checkpoint loaded with no missing or unexpected tensors. The 19 × 1,024 float32 panel is finite and mapped by the Step 14 panel order. Full ProGen2 extraction has not started. It remains a feasible, panel-validated candidate for the model roster.

## Source and implementation

The official Salesforce repository was pinned to commit `c27a419c234a0997923761e1fe7daffcebf0eaf5`. The published Google Cloud Storage checkpoint is generation `1655759177642420`. The 561,673,660-byte archive matched the upstream MD5 `a36f592790680d7fd7c5cc797d3b8118` and has SHA-256 `a6e1a77ff52f47dd53c08b819cb7fe9bfb4ff2965a9df6354f15e718f0a5e7b0`. The archive, extracted model and config, tokenizer, original code and license are fingerprinted in the panel spec. The repository is BSD 3-Clause. The model implementation retains the Apache 2.0 notice for upstream components. [Pinned official release](https://github.com/salesforce/progen/tree/c27a419c234a0997923761e1fe7daffcebf0eaf5/progen2) · [Repository license](https://github.com/salesforce/progen/blob/c27a419c234a0997923761e1fe7daffcebf0eaf5/LICENSE.txt)

The 151M-parameter checkpoint uses 12 decoder layers, 1,024 hidden dimensions and a 1,024-token context. The validation uses the original tokenizer JSON and follows the release's likelihood examples with literal `1` and `2` boundary markers. Their tokenizer IDs are 3 and 4. The harness deliberately uses these verified IDs rather than the config's numeric BOS/EOS fields, which differ. The token IDs decode to one token per original residue. Right padding uses ID 0 and is masked. The cap is 1,022 residues after the two boundaries, which covers the locked collection's 198-residue maximum. [Original likelihood implementation](https://github.com/salesforce/progen/blob/c27a419c234a0997923761e1fe7daffcebf0eaf5/progen2/likelihood.py)

Pool by taking the arithmetic mean of the final normalized decoder hidden states at residue positions, excluding both boundaries and padding. Causal attention means each residue state has access to its own position and preceding positions only. The pooled vector summarizes a series of left-context representations. It therefore measures a different representation from bidirectional ESM-2 and ProtBERT even with the same pooling rule.

## Measured feasibility

The official code imports and runs under isolated Transformers 4.40.2 with installed PyTorch 2.14.0+cpu and Python 3.11.16. This avoids changing either existing environment and avoids requiring the release's older CUDA 11.1/PyTorch 1.9 stack. Inference used float32, six CPU threads, evaluation mode and no gradients or KV cache. CPU was practical for panel validation while the GPU handled the full representations. The observed wall time was **8.40 seconds**, with a **1.43 GiB** peak process working set. The GPU behavior and full-workload throughput of ProGen2 remain unmeasured.

With an elementwise tolerance of `atol=2e-4`, `rtol=2e-5`, the maximum absolute error was **1.14 × 10⁻⁵** for padded versus single input, **9.54 × 10⁻⁶** after batch reordering, and **0** on repetition. These checks establish extraction feasibility. Comparative performance remains unmeasured, and any future full ProGen2 extraction is a separate stage.

[Panel specification](progen2/panel_spec.json) · [Metrics](progen2/validation_metrics.json) · [Embeddings](progen2/validation_embeddings.npy) · [Official panel mapping](../protbert_validation/panel_id_mapping.csv)
