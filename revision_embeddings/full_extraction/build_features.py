"""Freeze, extract and assemble Step 15 features without reading labels into inference."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import tempfile
from time import perf_counter

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V14 = HERE.parent / "protbert_validation"
REGISTER = ROOT / "revision_data/benchmark_batch02/locked_task_register.csv"
ESM = ROOT / "models/huggingface_cache/models--facebook--esm2_t33_650M_UR50D/snapshots/08e4846e537177426273712802403f7ba8261b6c"
PB_GPU = HERE / "protbert_gpu_snapshot"
AAS = "ACDEFGHIKLMNPQRSTVWY"
REPS = ("traditional", "esm2", "protbert")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def dump(p, obj):
    atomic(p, lambda f: f.write((json.dumps(obj, indent=2) + "\n").encode("utf-8")))


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def atomic(p, save):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        stage = Path(f.name)
        try:
            save(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            stage.unlink(missing_ok=True)
            raise
    os.replace(stage, p)


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    import io
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(p, lambda file: file.write(f.getvalue().encode("utf-8")))


def workset():
    m = psutil.Process().memory_info()
    return getattr(m, "peak_wset", getattr(m, "peak_rss", m.rss))


def collect():
    specs = read(REGISTER)
    assert len(specs) == 10 and all(r["status"] == "locked" for r in specs)
    mapping = []
    for r in specs:
        p = ROOT / r["benchmark_path"]
        assert sha(p) == r["sha256"], p
        rows = read(p)
        assert len(rows) == int(r["sequences"])
        ids, seqs = set(), set()
        for ix, row in enumerate(rows):
            s = row["sequence"]
            pid = row.get("benchmark_id") or row["ID"]
            assert pid not in ids and s not in seqs and re.fullmatch(f"[{AAS}]+", s), (p, ix)
            ids.add(pid)
            seqs.add(s)
            label = row.get("label") if r["task"] != "lung" else str(int(row["class"] in {"very active", "mod. active"}))
            assert label in {"0", "1"}
            mapping.append(dict(task=r["task"], row_index=ix, peptide_id=pid, sequence=s, label=label,
                                label_evidence=row.get("label_evidence") or row.get("class", ""),
                                family_080=row.get("family_080", ""), published_partition=row.get("published_partition", ""),
                                sequence_key=key(s)))
    unique = sorted({row["sequence"] for row in mapping}, key=lambda s: (len(s), s))
    cache = [dict(cache_row=i, sequence_key=key(s), sequence=s, residues=len(s)) for i, s in enumerate(unique)]
    assert len({r["sequence_key"] for r in cache}) == len(cache) == 27220
    return specs, mapping, cache


def versions():
    import torch
    return dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                cuda_build=torch.version.cuda, **{p: importlib.metadata.version(p) for p in
                ("numpy", "transformers", "tokenizers", "safetensors", "biopython", "modlamp", "psutil")})


def freeze():
    import torch
    assert torch.cuda.is_available()
    specs, mapping, cache = collect()
    ids = {r["sequence_key"]: r["cache_row"] for r in cache}
    for r in mapping:
        r["cache_row"] = ids[r["sequence_key"]]
    write(HERE / "sequence_cache_index.csv", cache)
    write(HERE / "task_id_mapping.csv", mapping)
    old = ROOT / "derived/traditional_features.csv"
    with old.open(encoding="utf-8-sig") as f:
        columns = next(csv.reader(f))[8:]
    assert columns == (["length"] + ["AAC_" + a for a in AAS] + [
        "molecular_weight", "net_charge_pH7_4", "isoelectric_point", "aromaticity", "instability_index",
        "mean_eisenberg_hydrophobicity", "hydrophobic_moment", "charge_density", "aliphatic_index",
        "boman_index", "hydrophobic_ratio"])
    pb = read_json(V14 / "protbert_extraction_spec_v1.json")
    assert sha(V14 / "validation_panel.csv") == pb["panel_sha256"]
    assert sha(V14 / "validation_embeddings.npy") == read_json(V14 / "validation_metrics.json")["embedding_sha256"]
    for f in ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
        assert sha(PB_GPU / f) == pb["pinned_files"][f]["sha256"]
    config = read_json(ESM / "config.json")
    assert config["hidden_size"] == 1280 and max(len(r["sequence"]) for r in cache) + 2 < config["max_position_embeddings"]
    assert max(len(r["sequence"]) for r in cache) <= pb["validation_max_residues"]
    device = torch.cuda.get_device_properties(0)
    provenance = [
        "scripts/03_traditional_features.py", "scripts/26_generate_all_esm2_embeddings.py",
        "derived/traditional_features.csv", "derived/esm2_embeddings.npy", "derived/esm2_embedding_metadata.csv",
        "results/step44_esm2_embedding_generation_summary.csv",
        "revision_embeddings/protbert_validation/protbert_extraction_spec_v1.json",
        "revision_embeddings/protbert_validation/validation_embeddings.npy",
        "revision_embeddings/protbert_validation/validation_panel.csv",
        "revision_embeddings/full_extraction/convert_protbert_snapshot.py",
    ]
    manifest = dict(version=1, date="2026-12-09", register_sha256=sha(REGISTER),
        datasets=specs, task_records=len(mapping), unique_model_inputs=len(cache),
        sequence_policy="Exact uppercase canonical 20-residue inputs; no truncation, case conversion or replacement",
        sequence_cache_index_sha256=sha(HERE / "sequence_cache_index.csv"),
        task_id_mapping_sha256=sha(HERE / "task_id_mapping.csv"),
        preparation_script_sha256=sha(Path(__file__)), software=versions(),
        workstation=dict(gpu=device.name, gpu_memory_bytes=device.total_memory, cpu=platform.processor()),
        source_hashes={f: sha(ROOT / f) for f in provenance},
        no_fitted_preprocessing=True,
        traditional=dict(device="cpu", batch_size=512, width=32, output_dtype="float64", columns=columns,
                         definitions="Original script steps 16–21: length and fractional AAC, Biopython ProtParam, modlamp Eisenberg global/moment (100 degrees) and unmodified GlobalDescriptor defaults.",
                         prior_lung_tolerance=dict(atol=1e-10, rtol=1e-10)),
        esm2=dict(device="cuda:0", batch_size=64, width=1280, output_dtype="float32", model_dtype="float16",
                  snapshot=ESM.relative_to(ROOT).as_posix(), revision=ESM.name, repository="facebook/esm2_t33_650M_UR50D",
                  files={p.name: sha(p) for p in ESM.iterdir() if p.is_file()},
                  tokenizer="AutoTokenizer from snapshot; unchanged sequence; right padding and CLS/EOS; no truncation",
                  attention="Original AutoModel default for installed runtime",
                  pooling="Last hidden state; slice 1:valid_token_count-1; mean in float16 then cast float32",
                  parity=dict(atol=0.012, rtol=0.005, minimum_cosine=0.9999)),
        protbert=dict(device="cuda:0", eligibility="GPU must pass the predeclared Step 14 panel check; otherwise CPU is a separate contract",
                      batch_size=64, width=1024, output_dtype="float32", model_dtype="float32", revision=pb["immutable_revision"],
                      converted_snapshot=PB_GPU.relative_to(ROOT).as_posix(),
                      files={p.name: sha(p) for p in PB_GPU.iterdir() if p.is_file()},
                      source_weights_sha256=pb["pinned_files"]["pytorch_model.bin"]["sha256"],
                      conversion="Lossless float32 encoder-only safetensors reserialization with official bert. prefix stripped",
                      tokenizer="BertTokenizer with ASCII residue spacing; do_lower_case=false; right padding; no truncation",
                      max_residues=pb["validation_max_residues"], attention="eager; TF32 disabled",
                      pooling=pb["pooling"], parity=dict(atol=2e-4, rtol=2e-5, minimum_cosine=0.99999)),
        batch_storage="Atomic NPZ, then atomic JSON receipt containing checksum and manifest hash; indexes are exact sequence SHA-256 keys",
        existing_feature_policy="Recompute separately and compare all original lung inputs to retained features; preserve originals.")
    out = HERE / "feature_manifest_v1.json"
    if out.exists():
        assert read_json(out) == manifest, "Frozen manifest differs"
    else:
        dump(out, manifest)
    print(f"Frozen {len(mapping)} task rows and {len(cache)} unique sequence inputs.", flush=True)


def traditional(seqs):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    from modlamp.descriptors import GlobalDescriptor, PeptideDescriptor
    rows = []
    for s in seqs:
        p = ProteinAnalysis(s)
        eisenberg = PeptideDescriptor([s], scalename="Eisenberg")
        eisenberg.calculate_global()
        hyd = float(eisenberg.descriptor[0, 0])
        eisenberg.calculate_moment(angle=100)
        rows.append([len(s), *(s.count(a) / len(s) for a in AAS), p.molecular_weight(), p.charge_at_pH(7.4),
                     p.isoelectric_point(), p.aromaticity(), p.instability_index(), hyd, float(eisenberg.descriptor[0, 0])])
    gd = GlobalDescriptor(seqs)
    tail = []
    for method in ("charge_density", "aliphatic_index", "boman_index", "hydrophobic_ratio"):
        getattr(gd, method)()
        tail.append(gd.descriptor[:, 0].copy())
    return np.column_stack((np.asarray(rows, dtype=np.float64), *tail))


class Encoder:
    def __init__(self, name, m):
        import torch
        from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
        self.torch = torch
        self.name = name
        self.cfg = m[name]
        self.device = torch.device(self.cfg["device"])
        if name == "esm2":
            path = ESM
            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model, info = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                                         output_loading_info=True)
        else:
            path = PB_GPU
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            self.tok = BertTokenizer.from_pretrained(path, local_files_only=True, do_lower_case=False)
            self.model, info = BertModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                    add_pooling_layer=False, dtype=torch.float32, output_loading_info=True, attn_implementation="eager")
        files = self.cfg["files"]
        for filename in files:
            assert sha(path / filename) == files[filename], filename
        assert not info.get("mismatched_keys") and not info.get("error_msgs")
        assert not (set(info["missing_keys"]) - {"pooler.dense.weight", "pooler.dense.bias"}), info
        self.tok.padding_side = "right"
        self.model.to(self.device).requires_grad_(False).eval()
        assert self.model.config.hidden_size == self.cfg["width"]
        assert {str(p.dtype) for p in self.model.parameters()} == {"torch." + self.cfg["model_dtype"]}
        self.attention_backend = getattr(self.model.config, "_attn_implementation", None)
        torch.cuda.synchronize()

    def __call__(self, seqs):
        torch = self.torch
        forms = seqs if self.name == "esm2" else [" ".join(s) for s in seqs]
        tok = self.tok(forms, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        width = max(map(len, seqs)) + 2
        assert tuple(tok["input_ids"].shape) == (len(seqs), width)
        for i, seq in enumerate(seqs):
            ids = tok["input_ids"][i]
            n = len(seq)
            assert self.tok.convert_ids_to_tokens(ids[1:n+1].tolist()) == list(seq)
            assert ids[0].item() == self.tok.cls_token_id
            assert ids[n+1].item() in {self.tok.sep_token_id, self.tok.eos_token_id}
            assert tok["attention_mask"][i, :n+2].sum().item() == n+2
            assert tok["attention_mask"][i, n+2:].sum().item() == 0
            assert (ids[n+2:] == self.tok.pad_token_id).all()
        with torch.inference_mode():
            hidden = self.model(**tok.to(self.device)).last_hidden_state
            assert tuple(hidden.shape) == (len(seqs), width, self.cfg["width"])
            assert str(hidden.dtype) == "torch." + self.cfg["model_dtype"]
            result = torch.stack([hidden[i, 1:len(s)+1].mean(dim=0) for i, s in enumerate(seqs)])
            return result.float().cpu().numpy()


def compare(a, b, tol):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    x, y = a.astype(np.float64), b.astype(np.float64)
    delta = np.abs(x-y)
    cos = (x*y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    return dict(rows=len(a), max_abs_difference=float(delta.max()), rms_difference=float(np.sqrt(np.mean(delta**2))),
                minimum_cosine=float(cos.min()), elementwise_pass=bool(np.allclose(x,y,atol=tol["atol"],rtol=tol["rtol"])),
                cosine_pass=bool(cos.min() >= tol.get("minimum_cosine", -1)))


def parity(name, fn, m):
    panel = read(V14 / "validation_panel.csv")
    if name == "traditional":
        ref = read(ROOT / "derived/traditional_features.csv")
        base = np.asarray([[float(r[c]) for c in m[name]["columns"]] for r in ref])
        got = fn([r["sequence"] for r in ref])
        result = compare(got, base, m[name]["prior_lung_tolerance"])
        assert result["elementwise_pass"], result
        samples = fn([r["original_sequence"] for r in panel])
        batchless = np.concatenate([fn([r["original_sequence"]]) for r in panel])
        result = {"prior_lung": result, "panel_batch_vs_single": compare(samples, batchless, m[name]["prior_lung_tolerance"])}
        assert result["panel_batch_vs_single"]["elementwise_pass"]
    elif name == "protbert":
        samples = np.concatenate([fn([r["original_sequence"] for r in panel[i:i+4]]) for i in range(0,len(panel),4)])
        base = np.load(V14 / "validation_embeddings.npy", allow_pickle=False)
        result = {"cpu_step14_vs_gpu": compare(samples, base, m[name]["parity"])}
        assert all(result["cpu_step14_vs_gpu"][test] for test in ("elementwise_pass","cosine_pass")), result
    else:
        seqs = [r["original_sequence"] for r in panel]
        samples = fn(seqs)
        unpadded = np.concatenate([fn([s]) for s in seqs])
        result = {"panel_batch_vs_single": compare(samples, unpadded, m[name]["parity"])}
        assert all(result["panel_batch_vs_single"][test] for test in ("elementwise_pass","cosine_pass")), result
    atomic(HERE / f"{name}_validation_panel.npy", lambda f: np.save(f, samples, allow_pickle=False))
    dump(HERE / f"{name}_parity.json", result)
    print(name, "parity", result, flush=True)


def check_contract(m):
    if sha(Path(__file__)) != m["preparation_script_sha256"] or versions() != m["software"]:
        raise RuntimeError("Extraction script or environment differs from frozen manifest")
    for file, expected in (("sequence_cache_index.csv", m["sequence_cache_index_sha256"]),
                           ("task_id_mapping.csv", m["task_id_mapping_sha256"])):
        assert sha(HERE / file) == expected, file


def batches(name, fn, m, cache):
    import torch
    cfg = m[name]
    fingerprint = sha(HERE / "feature_manifest_v1.json")
    directory = HERE / "cache" / name
    total, start, batch_size = len(cache), 0, cfg["batch_size"]
    while start < total:
        base = directory / f"{start:06d}"
        path, receipt = base.with_suffix(".npz"), base.with_suffix(".json")
        if path.is_file() and receipt.is_file():
            r = read_json(receipt)
            if r["manifest_sha256"] != fingerprint or r["sha256"] != sha(path) or r["start"] != start:
                raise RuntimeError(f"Resume integrity failure: {path}")
            end = r["end"]
            assert start < end <= total
            with np.load(path, allow_pickle=False) as data:
                assert data["keys"].tolist() == [r["sequence_key"] for r in cache[start:end]]
                assert data["vectors"].shape == (end-start,cfg["width"])
                assert data["vectors"].dtype == np.dtype(cfg["output_dtype"])
                assert np.isfinite(data["vectors"]).all()
            start = end
            continue
        end = min(total, start+batch_size)
        chunk = cache[start:end]
        t = perf_counter()
        try:
            if cfg["device"].startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            vectors = fn([r["sequence"] for r in chunk])
        except torch.OutOfMemoryError:
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size//2)
            print(name, "CUDA OOM, reducing batch size to", batch_size, flush=True)
            torch.cuda.empty_cache()
            continue
        seconds = perf_counter()-t
        assert vectors.shape == (len(chunk), cfg["width"]) and vectors.dtype == np.dtype(cfg["output_dtype"])
        assert np.isfinite(vectors).all()
        keys = [r["sequence_key"] for r in chunk]
        atomic(path, lambda f: np.savez(f, keys=np.asarray(keys), vectors=vectors))
        dump(receipt, dict(start=start, end=end, manifest_sha256=fingerprint, sha256=sha(path),
                           seconds=seconds, batch_size_setting=batch_size, process_peak_bytes=workset(),
                           gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if cfg["device"].startswith("cuda") else 0,
                           gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if cfg["device"].startswith("cuda") else 0))
        if start % (cfg["batch_size"]*32) == 0 or end == total:
            print(name, end, "/", total, flush=True)
        start = end


def extract(name):
    m = read_json(HERE / "feature_manifest_v1.json")
    check_contract(m)
    start = perf_counter()
    fn = traditional if name == "traditional" else Encoder(name, m)
    load_seconds = perf_counter() - start
    parity(name, fn, m)
    batches(name, fn, m, read(HERE / "sequence_cache_index.csv"))
    dump(HERE / f"{name}_run.json", dict(session_seconds=perf_counter()-start, load_seconds=load_seconds,
          process_peak_bytes=workset(), attention_backend=getattr(fn, "attention_backend", None)))


def assemble():
    m = read_json(HERE / "feature_manifest_v1.json")
    check_contract(m)
    index = read(HERE / "sequence_cache_index.csv")
    mapping = read(HERE / "task_id_mapping.csv")
    shared = defaultdict_mapping(mapping)
    panel = read(V14 / "validation_panel.csv")
    cache_by_key = {r["sequence_key"]: i for i,r in enumerate(index)}
    panel_rows = [cache_by_key[key(r["original_sequence"])] for r in panel]
    qc, hashes, summaries = [], [], {}
    for name in REPS:
        cfg = m[name]
        directory = HERE / "cache" / name
        array = np.empty((len(index), cfg["width"]), dtype=cfg["output_dtype"])
        end = 0
        timings = []
        for receipt in sorted(directory.glob("*.json")):
            log = read_json(receipt)
            start, stop = log["start"], log["end"]
            chunk = receipt.with_suffix(".npz")
            assert start == end and log["manifest_sha256"] == sha(HERE / "feature_manifest_v1.json")
            assert sha(chunk) == log["sha256"]
            with np.load(chunk, allow_pickle=False) as data:
                values = data["vectors"]
                assert data["keys"].tolist() == [r["sequence_key"] for r in index[start:stop]]
                assert values.dtype == array.dtype and values.shape == (stop-start, cfg["width"])
                assert np.isfinite(values).all()
                array[start:stop] = values
            end = stop
            timings.append(log)
        assert end == len(index)
        unique = directory / "unique_vectors.npy"
        atomic(unique, lambda f: np.save(f, array, allow_pickle=False))
        hashes.append(hash_record(unique))
        p_ref = np.load(HERE / f"{name}_validation_panel.npy", allow_pickle=False)
        panel_qc = compare(array[panel_rows], p_ref, cfg.get("parity", cfg.get("prior_lung_tolerance")))
        assert panel_qc["elementwise_pass"] and panel_qc["cosine_pass"], (name,panel_qc)
        for task, rows in shared.items():
            assert [int(r["row_index"]) for r in rows] == list(range(len(rows)))
            wanted = [int(r["cache_row"]) for r in rows]
            assert len(wanted) == len(set(wanted))
            assert all(index[i]["sequence"] == r["sequence"] and index[i]["sequence_key"] == r["sequence_key"] for i,r in zip(wanted,rows))
            values = array[wanted]
            path = HERE/"tasks"/task/f"{name}.npy"
            atomic(path, lambda f: np.save(f, values, allow_pickle=False))
            assert np.array_equal(np.load(path, allow_pickle=False), array[wanted])
            hashes.append(hash_record(path))
            qc.append(dict(task=task,representation=name,expected=len(rows),available=len(values),
                           width=values.shape[1],dtype=values.dtype,finite=True,id_sequence_alignment=True,exact_cache_match=True))
        run = read_json(HERE / f"{name}_run.json")
        summaries[name] = dict(chunks=len(timings), kernel_and_tokenization_seconds=sum(r["seconds"] for r in timings),
            peak_process_bytes=max([run["process_peak_bytes"]] + [r["process_peak_bytes"] for r in timings]),
            peak_gpu_allocated_bytes=max(r["gpu_peak_allocated_bytes"] for r in timings),
            peak_gpu_reserved_bytes=max(r["gpu_peak_reserved_bytes"] for r in timings),
            final_panel_comparison=panel_qc, **run)
        if name in {"traditional", "esm2"}:
            lung = shared["lung"]
            refrows = read(ROOT / "derived" / ("traditional_features.csv" if name == "traditional" else "esm2_embedding_metadata.csv"))
            by_id = {r["ID"]: (i,r) for i,r in enumerate(refrows)}
            assert len(by_id) == len(lung) == 901
            prior = (np.asarray([[float(r[c]) for c in cfg["columns"]] for r in refrows]) if name == "traditional"
                     else np.load(ROOT/"derived/esm2_embeddings.npy", allow_pickle=False))
            assert all(by_id[r["peptide_id"]][1]["sequence"] == r["sequence"] for r in lung)
            x = array[[int(r["cache_row"]) for r in lung]]
            y = prior[[by_id[r["peptide_id"]][0] for r in lung]]
            tol = cfg.get("parity", cfg.get("prior_lung_tolerance"))
            summaries[name]["original_lung_comparison"] = compare(x,y,tol)
            delta = np.abs(x.astype(np.float64)-y.astype(np.float64))
            per_row = [dict(peptide_id=r["peptide_id"],max_abs_difference=float(a.max()),
                            outside_tolerance=int(np.sum(a > tol["atol"] + tol["rtol"]*np.abs(v))))
                       for r,a,v in zip(lung,delta,y)]
            write(HERE/f"{name}_lung_comparison.csv", per_row)
    for task, rows in shared.items():
        path = HERE/"tasks"/task/"mapping.csv"
        write(path, rows)
        hashes.append(hash_record(path))
    assert len(qc)==30 and all(r["expected"]==r["available"] for r in qc)
    write(HERE/"matrix_qc.csv", qc)
    write(HERE/"matrix_hashes.csv", hashes)
    dump(HERE/"extraction_metrics.json", summaries)
    print("Verified 30 complete task matrices and 3 unique caches.", flush=True)


def hash_record(path):
    return dict(file=path.relative_to(HERE).as_posix(),bytes=path.stat().st_size,sha256=sha(path))


def defaultdict_mapping(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "assemble", *REPS))
    args = parser.parse_args()
    if args.operation == "freeze":
        freeze()
    elif args.operation == "assemble":
        assemble()
    else:
        extract(args.operation)
