"""Freeze the input panel and the ProtBERT contract before inference."""
import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REGISTER = ROOT / "revision_data/benchmark_batch02/locked_task_register.csv"
CKPT = HERE / "checkpoint"
REPO = "Rostlab/prot_bert"
REV = "7a894481acdc12202f0a415dd567f6cfdb698908"
CANONICAL = "ACDEFGHIKLMNPQRSTVWY"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cache_key(sequence, spec):
    contract = dict(model_input=" ".join(sequence), **spec["cache_contract"])
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_spec():
    import importlib.metadata as metadata
    import platform
    import torch

    config = load_json(CKPT / "config.json")
    upstream = load_json(HERE / "hub_revision.json")
    assert upstream["id"] == REPO and upstream["sha"] == REV
    files = {}
    for item in upstream["siblings"]:
        name = item["rfilename"]
        if name not in {"README.md", "config.json", "pytorch_model.bin", "special_tokens_map.json",
                        "tokenizer_config.json", "vocab.txt"}:
            continue
        if "lfs" in item:
            expected = item["lfs"]["sha256"]
        else:
            raw = (CKPT / name).read_bytes()
            git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            assert git_blob == item["blobId"], name
            expected = sha(CKPT / name)
        files[name] = dict(sha256=expected, bytes=item["size"], url=f"https://huggingface.co/{REPO}/resolve/{REV}/{name}")
    assert set(CANONICAL).issubset(set((CKPT / "vocab.txt").read_text().splitlines()))
    assert load_json(CKPT / "tokenizer_config.json")["do_lower_case"] is False
    versions = {k: metadata.version(k) for k in ("transformers", "tokenizers", "huggingface-hub",
                                                 "numpy", "safetensors", "psutil")}
    versions.update(python=platform.python_version(), torch=torch.__version__, platform=platform.platform())
    cache = dict(repository=REPO, revision=REV, weight_sha256=files["pytorch_model.bin"]["sha256"],
                 config_sha256=files["config.json"]["sha256"],
                 tokenizer_sha256={k: files[k]["sha256"] for k in ("vocab.txt", "tokenizer_config.json",
                                                                     "special_tokens_map.json")},
                 tokenizer_class="BertTokenizer", tokenizer_version=versions["tokenizers"],
                 layer="last_hidden_state", pooling="mean_residue_tokens_only", precision="float32",
                 sequence_policy="strict_canonical20_residue_spacing_v1",
                 backend="cpu", attention="eager", runtime_versions=versions)
    return dict(schema_version=1, model_repository=REPO, immutable_revision=REV, pinned_files=files,
                model_card=f"https://huggingface.co/{REPO}/tree/{REV}",
                tokenizer_docs="https://huggingface.co/docs/transformers/model_doc/bert",
                license={"checkpoint": "No explicit license in the pinned Hugging Face card or file tree",
                         "original_project": "ProtTrans repository is MIT licensed; checkpoint-specific terms unverified",
                         "project_license_url": "https://github.com/agemagician/ProtTrans/blob/master/LICENSE"},
                register_sha256=sha(REGISTER), selected_on="2026-12-09",
                runtime=versions, device="cpu", inference_precision="float32",
                cpu_threads=8, deterministic_algorithms=True, eval_mode=True, gradients=False,
                attention_implementation="eager", padding_side="right",
                alphabet=CANONICAL, sequence_transform="Insert an ASCII space between residues. Preserve exact case and symbols.",
                unsupported_rule="Reject empty, noncanonical, lowercase, whitespace-containing or over-limit inputs. No remapping or truncation.",
                card_ambiguity_rule="The card shows U/Z/O/B to X. This stricter canonical benchmark policy rejects all noncanonical symbols including X.",
                architectural_max_total_tokens=config["max_position_embeddings"],
                architectural_max_residues=config["max_position_embeddings"] - 2,
                validation_max_total_tokens=2048, validation_max_residues=2046,
                max_length_rationale="2048-token cap for this contract follows the longest training phase and avoids asserting validation at the architectural ceiling.",
                special_tokens_per_sequence=2, final_layer_index_1_based=config["num_hidden_layers"],
                embedding_dimension=config["hidden_size"], pooling="Arithmetic mean of final hidden states at attended, non-special residue positions only",
                tolerance={"atol": 0.0001, "rtol": 0.00001, "comparison": "abs(a-b) <= atol + rtol * abs(reference)"},
                batch_size=4, maximum_unique_validation_sequences=32, cache_contract=cache)


def main():
    spec = model_spec()
    register = read(REGISTER)
    assert len(register) == 10 and all(r["status"] == "locked" for r in register)
    members = {}
    all_mappings = {}
    failures = []
    coverage = []
    all_records = 0
    for task in register:
        path = ROOT / task["benchmark_path"]
        assert sha(path) == task["sha256"], path
        rows = read(path)
        assert len(rows) == int(task["sequences"])
        name = task["task"]
        accepted = set()
        sizes = []
        for row in rows:
            seq = row["sequence"]
            key = row.get("benchmark_id") or row["ID"]
            sizes.append(len(seq))
            reason = ("empty_or_unsupported_alphabet" if not re.fullmatch(f"[{CANONICAL}]+", seq)
                      else "over_declared_token_cap" if len(seq) + 2 > spec["validation_max_total_tokens"] else "")
            if reason:
                failures.append(dict(task=name, peptide_id=key, sequence=seq, length=len(seq), reason=reason))
                continue
            accepted.add(seq)
            all_mappings.setdefault(seq, []).append((name, key))
        members[name] = accepted
        all_records += len(rows)
        coverage.append(dict(task=name, records=len(rows), compatible=len(rows)-sum(r["task"] == name for r in failures),
                             min_residues=min(sizes), max_residues=max(sizes), sha256=task["sha256"]))
    write(HERE / "compatibility_by_task.csv", coverage)
    write(HERE / "incompatibilities.csv", failures, ["task", "peptide_id", "sequence", "length", "reason"])
    order = lambda seq: (len(seq), seq)
    shared = min((s for s, refs in all_mappings.items() if len({t for t, _ in refs}) > 1), key=order)
    chosen = {shared: ["shortest cross-task shared sequence"]}
    for task, sequences in members.items():
        for kind, seq in (("shortest", min(sequences, key=order)),
                          ("longest", min(sequences, key=lambda s: (-len(s), s)))):
            chosen.setdefault(seq, []).append(f"{task} {kind}")
    assert len(chosen) <= spec["maximum_unique_validation_sequences"]
    panel, mapping = [], []
    for index, seq in enumerate(sorted(chosen, key=order)):
        pid = f"PBV-{index+1:03}"
        cache = cache_key(seq, spec)
        panel.append(dict(row_index=index, panel_id=pid, original_sequence=seq, model_input=" ".join(seq),
                          residues=len(seq), selection_reason="; ".join(chosen[seq]), cache_key=cache))
        mapping.extend(dict(row_index=index, panel_id=pid, task=task, peptide_id=key, original_sequence=seq,
                            cache_key=cache) for task, key in sorted(all_mappings[seq]))
    write(HERE / "validation_panel.csv", panel)
    write(HERE / "panel_id_mapping.csv", mapping)
    spec["panel_selection"] = ("Add shortest sequence shared by two or more tasks, then shortest and longest "
                               "eligible sequence per task; break length ties lexicographically. Deduplicate by exact "
                               "string, order by length then sequence; retain all task-ID links. No labels were read for selection.")
    panel_keys = {r["original_sequence"]: r["panel_id"] for r in panel}
    eligible_index = [
        dict(task=task, peptide_id=pid, original_sequence=seq, residues=len(seq),
             cache_key=cache_key(seq, spec), validation_panel_id=panel_keys.get(seq, ""),
             compatibility="eligible")
        for seq, refs in sorted(all_mappings.items(), key=lambda item: order(item[0]))
        for task, pid in sorted(refs)
    ]
    eligible_index.extend(dict(task=r["task"], peptide_id=r["peptide_id"], original_sequence=r["sequence"],
                               residues=r["length"], cache_key="", validation_panel_id="",
                               compatibility=r["reason"]) for r in failures)
    assert len(eligible_index) == all_records == len({(r["task"],r["peptide_id"]) for r in eligible_index})
    write(HERE / "locked_task_input_index.csv", eligible_index)
    spec["locked_task_input_index_sha256"] = sha(HERE / "locked_task_input_index.csv")
    spec["panel_sha256"] = sha(HERE / "validation_panel.csv")
    spec["panel_mapping_sha256"] = sha(HERE / "panel_id_mapping.csv")
    spec["compatibility"] = dict(total_records=all_records, distinct_compatible_sequences=len(all_mappings),
                                 incompatible_records=len(failures), tasks=len(members))
    save_json(HERE / "protbert_extraction_spec_v1.json", spec)
    print(spec["compatibility"], "panel", len(panel), "links", len(mapping),
          "length range", panel[0]["residues"], panel[-1]["residues"], flush=True)


if __name__ == "__main__":
    main()

