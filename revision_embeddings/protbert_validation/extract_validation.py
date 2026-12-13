"""Extract and validate only the hash-frozen ProtBERT validation panel."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import re
import sys

import numpy as np
import psutil
import torch
from transformers import BertModel, BertTokenizer

sys.dont_write_bytecode = True
from prepare_validation import HERE, CKPT, REGISTER, cache_key, load_json, read, save_json, sha, write


class ProtBertExtractor:
    """Frozen local sequence extractor with explicit residue-token pooling."""

    def __init__(self, spec):
        self.spec = spec
        self.device = torch.device(spec["device"])
        for name, expected in spec["pinned_files"].items():
            source = CKPT / name
            if source.stat().st_size != expected["bytes"] or sha(source) != expected["sha256"]:
                raise ValueError(f"Pinned file failed integrity verification: {name}")
        self.tokenizer = BertTokenizer.from_pretrained(CKPT, local_files_only=True, do_lower_case=False)
        self.tokenizer.padding_side = spec["padding_side"]
        self.model, info = BertModel.from_pretrained(
            CKPT, local_files_only=True, use_safetensors=False, weights_only=True,
            dtype=torch.float32, add_pooling_layer=False, output_loading_info=True,
            attn_implementation=spec["attention_implementation"],
        )
        if info["missing_keys"] or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError(f"Encoder failed to load completely: {info}")
        self.load_info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        self.model.to(device=self.device, dtype=torch.float32).requires_grad_(False).eval()
        config = self.model.config
        assert config.hidden_size == spec["embedding_dimension"]
        assert config.num_hidden_layers == spec["final_layer_index_1_based"]
        assert config.max_position_embeddings == spec["architectural_max_total_tokens"]
        assert self.tokenizer.num_special_tokens_to_add(pair=False) == spec["special_tokens_per_sequence"]
        assert all(not m.training for m in self.model.modules())
        assert {p.dtype for p in self.model.parameters()} == {torch.float32}
        assert all(not p.requires_grad for p in self.model.parameters())

    @torch.inference_mode()
    def embed(self, records):
        spec = self.spec
        seqs = [r["original_sequence"] for r in records]
        for seq in seqs:
            if (not re.fullmatch(f"[{spec['alphabet']}]+", seq)
                    or len(seq) > spec["validation_max_residues"]):
                raise ValueError("Sequence violates the pinned alphabet or residue limit.")
        forms = [" ".join(seq) for seq in seqs]
        assert forms == [r["model_input"] for r in records]
        batch = self.tokenizer(forms, padding=True, truncation=False, add_special_tokens=True,
                               return_attention_mask=True, return_special_tokens_mask=True,
                               return_tensors="pt")
        special = batch.pop("special_tokens_mask").bool()
        attended = batch["attention_mask"].bool()
        residue = attended & ~special
        ids = batch["input_ids"]
        diagnostics = []
        for index, (row, seq) in enumerate(zip(records, seqs)):
            tokens = self.tokenizer.convert_ids_to_tokens(ids[index, residue[index]].tolist())
            assert tokens == list(seq), row["panel_id"]
            assert int((attended & special)[index].sum()) == 2
            assert ids[index, 0].item() == self.tokenizer.cls_token_id
            assert ids[index, len(seq)+1].item() == self.tokenizer.sep_token_id
            assert (ids[index, ~attended[index]] == self.tokenizer.pad_token_id).all()
            assert int(residue[index].sum()) == len(seq)
            diagnostics.append(dict(panel_id=row["panel_id"], residues=len(seq), residue_tokens=len(tokens),
                                    attended_special_tokens=2, pad_tokens=int((~attended[index]).sum()),
                                    padded_tokens=int(ids.shape[1]), residue_tokens_match=True))
        output = self.model(**batch.to(self.device)).last_hidden_state
        assert output.dtype == torch.float32 and not output.requires_grad
        pooled = torch.stack([output[i, residue[i].to(self.device)].mean(dim=0) for i in range(len(records))])
        vectors = pooled.cpu().numpy()
        assert vectors.shape == (len(records), spec["embedding_dimension"]) and np.isfinite(vectors).all()
        return {r["panel_id"]: v for r, v in zip(records, vectors)}, diagnostics


def mixed_batches(panel, size):
    order = []
    for i in range(len(panel) // 2):
        order.extend([panel[i], panel[-i-1]])
    if len(panel) % 2:
        order.append(panel[len(panel)//2])
    return [order[i:i+size] for i in range(0, len(order), size)]


def main():
    start = perf_counter()
    spec = load_json(HERE / "protbert_extraction_spec_v1.json")
    assert sha(REGISTER) == spec["register_sha256"]
    assert sha(HERE / "validation_panel.csv") == spec["panel_sha256"]
    assert sha(HERE / "panel_id_mapping.csv") == spec["panel_mapping_sha256"]
    panel = read(HERE / "validation_panel.csv")
    mapping = read(HERE / "panel_id_mapping.csv")
    assert 0 < len(panel) <= min(32, spec["maximum_unique_validation_sequences"])
    assert len({r["original_sequence"] for r in panel}) == len(panel)
    assert [int(r["row_index"]) for r in panel] == list(range(len(panel)))
    by_id = {row["panel_id"]: row for row in panel}
    assert len(by_id) == len(panel)
    for row in panel:
        assert row["cache_key"] == cache_key(row["original_sequence"], spec)
    assert set(by_id) == {r["panel_id"] for r in mapping}
    assert len({(r["task"], r["peptide_id"]) for r in mapping}) == len(mapping)
    for link in mapping:
        row = by_id[link["panel_id"]]
        assert all(row[key] == link[key] for key in ("row_index", "original_sequence", "cache_key"))
    assert any(len({r["task"] for r in mapping if r["panel_id"] == pid}) > 1 for pid in by_id)
    torch.set_num_threads(spec["cpu_threads"])
    torch.use_deterministic_algorithms(spec["deterministic_algorithms"])
    load_start = perf_counter()
    extractor = ProtBertExtractor(spec)
    load_seconds = perf_counter() - load_start
    timings, diagnostics = [], []

    def run(name, batches):
        result = {}
        for number, items in enumerate(batches, 1):
            before = perf_counter()
            vectors, checks = extractor.embed(items)
            elapsed = perf_counter() - before
            assert not set(result).intersection(vectors)
            result.update(vectors)
            timings.append(dict(test=name, batch=number, items=len(items), padded_tokens=checks[0]["padded_tokens"],
                                total_residues=sum(row["residues"] for row in checks), seconds=elapsed))
            diagnostics.extend(dict(test=name, batch=number, **row) for row in checks)
        return result

    batches = mixed_batches(panel, spec["batch_size"])
    # Warm once using an already selected panel batch; no new sequences are embedded.
    run("warmup", batches[:1])
    singles = run("single", [[r] for r in panel])
    padded = run("padded", batches)
    reversed_order = run("reordered", [list(reversed(b)) for b in reversed(batches)])
    repeated = run("repeated", batches)
    assert set(padded) == set(singles) == set(repeated) == set(reversed_order) == set(by_id)
    assert any(row["pad_tokens"] > 0 for row in diagnostics if row["test"] == "padded")
    assert len({r["padded_tokens"] for r in timings if r["test"] == "padded"}) > 1
    comparisons = []
    for test, observed, reference in (
        ("padded_vs_single", padded, singles),
        ("reordered_vs_padded", reversed_order, padded),
        ("repeated_vs_padded", repeated, padded),
    ):
        for row in panel:
            key = row["panel_id"]
            array, target = observed[key], reference[key]
            delta = np.abs(array.astype(np.float64) - target.astype(np.float64))
            limit = spec["tolerance"]["atol"] + spec["tolerance"]["rtol"] * np.abs(target.astype(np.float64))
            comparisons.append(dict(test=test, panel_id=key, max_abs_difference=float(delta.max()),
                                    max_fraction_of_tolerance=float((delta / limit).max()), passes=bool((delta <= limit).all())))
    write(HERE / "tokenization_checks.csv", diagnostics)
    write(HERE / "comparison_checks.csv", comparisons)
    write(HERE / "batch_timings.csv", timings)
    passed = all(row["passes"] for row in comparisons)
    if passed:
        vectors = np.stack([padded[r["panel_id"]] for r in panel])
        assert vectors.dtype == np.float32 and np.isfinite(vectors).all()
        np.save(HERE / "validation_embeddings.npy", vectors, allow_pickle=False)
    proc = psutil.Process().memory_info()
    save_json(HERE / "validation_metrics.json", dict(
        passed=passed, model_state=extractor.load_info, shape=[len(panel), spec["embedding_dimension"]],
        peptide_task_links=len(mapping), device=str(extractor.device), dtype="float32",
        time_through_inference_seconds=perf_counter()-start, verify_and_load_seconds=load_seconds,
        peak_working_set_bytes=getattr(proc, "peak_wset", getattr(proc, "peak_rss", None)),
        final_working_set_bytes=proc.rss,
        batch_seconds_by_check={name: sum(r["seconds"] for r in timings if r["test"] == name)
                                for name in Counter(r["test"] for r in timings)},
        worst_abs_difference_by_check={name: max(r["max_abs_difference"] for r in comparisons if r["test"] == name)
                                       for name in Counter(r["test"] for r in comparisons)},
        embedding_sha256=sha(HERE / "validation_embeddings.npy") if passed else None,
    ))
    if not passed:
        raise RuntimeError("Validation tolerance exceeded; see comparison_checks.csv.")
    print(f"Passed {len(panel)} unique sequences, {len(mapping)} links, {len(comparisons)} numeric comparisons.")


if __name__ == "__main__":
    main()
