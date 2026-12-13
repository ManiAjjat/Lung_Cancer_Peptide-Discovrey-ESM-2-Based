# Step 14 ProtBERT embedding validation

**All checks passed for 19 unique sequences and 26 task-to-peptide links.** The retained matrix has shape **19 × 1,024**, stores float32 vectors and follows the zero-based row order in the frozen panel. This is extraction validation. Comparative evaluation remains outstanding.

## Checkpoint and input contract

The standard `Rostlab/prot_bert` checkpoint is pinned to `7a894481acdc12202f0a415dd567f6cfdb698908`. The official 1,684,058,277-byte weight file matches Hugging Face's LFS SHA-256 `6ea3edd26cfefc3111176100ee2a027ed510f9c86b63e5b53a2a050b59f2af9d`. The spec holds the configuration, tokenizer and model-card hashes. The pinned Hugging Face card and repository file tree carry no explicit checkpoint license. The upstream ProtTrans project repository identifies its own license as MIT. [Pinned model card](https://huggingface.co/Rostlab/prot_bert/tree/7a894481acdc12202f0a415dd567f6cfdb698908) · [ProtTrans license](https://github.com/agemagician/ProtTrans/blob/master/LICENSE) · [Tokenizer documentation](https://huggingface.co/docs/transformers/model_doc/bert)

The contract retains exact uppercase canonical amino-acid inputs and inserts one ASCII space between residues. It rejects any other sequence notation and over-limit input. It performs no case conversion, ambiguity mapping or truncation. The configuration has 40,000 total positions (39,998 residues with two special tokens). This contract uses a conservative limit of 2,048 total tokens, or 2,046 residues, informed by the longest training phase. The observed panel covers 2–198 residues. Mean pooling uses the last encoder layer (layer 30) over attended residue tokens only. The encoder loaded with no missing or mismatched weights. The unused pretraining heads and pooler are listed in the load report.

All **29,333** locked task records across ten tasks passed the compatibility scan. There are **27,220** distinct compatible strings and **zero** incompatibilities. The label-blind panel uses per-task length extrema and the shortest shared sequence, with lexical tie-breaking and exact deduplication. The input index includes every task and peptide ID, while only rows associated with the 19 panel sequences have cached vectors. Sharing a vector does not combine task labels. [Compatibility scan](compatibility_by_task.csv) · [Frozen panel](validation_panel.csv) · [Panel ID mapping](panel_id_mapping.csv) · [Full task input index](locked_task_input_index.csv)

## Validation and resources

The predeclared elementwise agreement criterion was `abs(delta) <= 1e-4 + 1e-5 × abs(reference)`.

| Check | Result |
|---|---|
| Explicit sequence-to-ID join | Passed for all 26 task links |
| Residue tokenization and mask | Passed for every call. Decoded residue tokens match the original string in order. Both attended special tokens and all padding stayed outside pooling. |
| Output shape and finiteness | Passed. All 19 × 1,024 entries are finite float32 values. |
| Padded batch versus single sequence | Passed for all 19 sequences. Maximum absolute difference was 4.89 × 10⁻⁵. |
| Reordered versus original padded batch | Passed for all 19 sequences. Maximum absolute difference was zero. |
| Repeated versus original padded batch | Passed for all 19 sequences. Maximum absolute difference was zero. |

The run used Python 3.11.16, PyTorch 2.14.0+cpu, Transformers 5.15.0, Tokenizers 0.22.2 and NumPy 2.4.6 on the Intel i7-12700K with eight CPU threads. CPU provided an installed runtime able to load the official weight format. The model used float32 eager attention, deterministic algorithms, evaluation mode and inference mode with frozen parameters. The padded widths were 200, 69, 45, 40 and 14 tokens. Timing was **14.69 s** through model verification, loading and the repeated checks, including **3.31 s** to verify and load and **2.59 s** for one padded sweep. The process peak working set was **2.07 GiB**. The workstation has 63.76 GiB RAM and an RTX 3080 with 10 GiB VRAM. GPU runtime and numerical parity remain unmeasured. [Numeric checks](comparison_checks.csv) · [Token checks](tokenization_checks.csv) · [Batch timings](batch_timings.csv) · [Run metrics](validation_metrics.json)

Scaling the deliberately mixed-length CPU sweep to 27,220 distinct strings gives a rough **one hour** estimate for one pass under these conditions, excluding I/O and assembly. This is a planning estimate. Length bucketing and a measured workload mix should refine it. Cache keys combine the exact spaced input with the checkpoint, tokenizer files and versions, layer, pooling, precision and backend contract. Labels are held in the locked task datasets.

## Reproduction and next decisions

The versioned spec and panel hashes were written before inference. With the pinned weights under `checkpoint/`, use the existing `brain_gain_rnn` Python and the isolated `runtime/` directory on `PYTHONPATH`. Run `extract_validation.py` with `HF_HUB_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`. The script refuses to extract a panel that differs from the recorded hash or exceeds 32 unique inputs. Use `prepare_validation.py` to independently rebuild the metadata and validate the register and compatibility scan.

[Extraction spec](protbert_extraction_spec_v1.json) · [Extractor](extract_validation.py) · [Embeddings](validation_embeddings.npy) · [SHA-256 manifest](sha256_manifest.csv) · [Full-extraction plan](full_extraction_plan.md) · [Editor tracker](editor_requirements_tracker_v8.md)

ProGen2 remains a separate pending decision. ProGen2-small appears feasible by model size and context, subject to pinned implementation and tokenizer checks and a separately authorized validation run. Step 14 stopped after the ProtBERT panel. No full extraction, fine-tuning, classifier fitting, performance figures or manuscript edits were performed.
