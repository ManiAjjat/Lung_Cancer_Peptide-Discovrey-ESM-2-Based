# ESM-2 lung batch variation

**QC disposition.** The Step 15 ESM-2 matrices are frozen as one consistently regenerated feature set. The original vectors and historical Step 6 pilot remain in place. The original comparison tolerance remains unchanged, and the two exceedances below are recorded in the release. The old pilot is outside the revised benchmark. It can only be compared as an exact-input/configuration reproduction when those are verified.

| Lung ID | Residues | Max absolute difference | Relative L2 difference | Cosine similarity | Coordinates outside the elementwise bound | Largest ratio to the allowed coordinate difference |
|---|---:|---:|---:|---:|---:|---:|
| 744 | 16 | 0.05078125 | 0.00841382 | 0.99996556 | 1 | 1.49× |
| 878 | 26 | 0.19531250 | 0.06037412 | 0.99822951 | 519 | 5.66× |

Relative L2 uses the original vector as the denominator. The Step 15 comparison criterion was `abs(new − original) <= 0.012 + 0.005 × abs(original)` for every coordinate and cosine similarity of at least 0.9999. Both rows exceed the elementwise bound, and ID 878 also falls below the cosine limit. These deviations can affect downstream scores. Their impact on the revised benchmark is unmeasured.

## Observed evidence

| Lung ID | Original batch shape | Original right-pad tokens | Regenerated batch shape | Regenerated right-pad tokens |
|---|---:|---:|---:|---:|
| 744 | 64 × 31 | 13 | 64 × 19 | 1 |
| 878 | 64 × 28 | 0 | 64 × 29 | 1 |

The original layout follows the original lung row order in batches of 64. Step 15 uses batches of 64 over the exact shared sequence index sorted by length, then sequence. Both use the original `facebook/esm2_t33_650M_UR50D` checkpoint at `08e4846e537177426273712802403f7ba8261b6c`, final hidden states, CUDA float16 forward and residue mean, and float32 output. The replay used PyTorch 2.5.0+cu121 and Transformers 5.15.0 on the NVIDIA RTX 3080, with the model selecting scaled dot-product attention (SDPA). The original historical files do not identify the lower-level dispatch kernel.

The mask audit reconstructed both batch layouts with the pinned tokenizer. For both IDs, attended IDs, ordered residue IDs, and the pooling masks over the attended spans were identical. Each mask selects only residues, excluding the start and end tokens. The full-width attention and pooling masks have different padded tails. Every padded position is masked for attention and omitted from pooling.

The original-layout replay reproduced all 901 original lung vectors bit-for-bit. The length-sorted replay reproduced both flagged vectors bit-for-bit. Single-sequence inference differed from each layout for these inputs. The evidence establishes layout-dependent numerical output with matching tokenization and pooling semantics. [Flagged-row measurements](esm2_flagged_rows.csv) · [Layout replay](../full_extraction/esm2_lung_diagnostic.json)

## Proposed numerical explanation

Batch membership and padded width can change tensor shapes, kernel dispatch or the order of floating-point accumulation in the SDPA and downstream operations. Float16 arithmetic and a subsequent float32 cast can preserve differences introduced in the forward pass. These are plausible mechanisms. The audit did not trace specific GPU kernels or localize the first layer where the vectors diverged. 

The frozen release uses the complete Step 15 ESM-2 cache for all inputs, including IDs 744 and 878. No row was replaced with a historical vector. The unchanged tolerance and both exception IDs are recorded in the manifest.
