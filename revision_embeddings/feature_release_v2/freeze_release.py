"""Assemble ProGen2 and freeze cross-representation identity against the locked register."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
STEP15=HERE.parent/"full_extraction"
STEP14=HERE.parent/"protbert_validation"
sys.dont_write_bytecode=True
sys.path.insert(0,str(STEP15))
from build_features import ROOT, atomic, dump, read, read_json, sha, write

WIDTH={"traditional":32,"esm2":1280,"protbert":1024,"progen2":1024}

def file_ref(path):
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),bytes=path.stat().st_size)

def split_path(task):
    if task=="lung":
        return ROOT/"revision_protocol/provisional_grouped_assignments.csv"
    if task=="hemopi2":
        return ROOT/"revision_data/hemopi2_audit/proposed_grouped_assignments.csv"
    batch="benchmark_batch01" if task in {"anticp2","grisoni_breast","antiangiopred"} else "benchmark_batch02"
    return ROOT/"revision_data"/batch/task/"grouped_assignments.csv"

def assemble(index):
    folder=HERE/"cache/progen2"
    contract=HERE/"progen2_extraction_contract.json"
    fingerprint=sha(contract)
    out=np.empty((len(index),1024),dtype=np.float32)
    position=0
    receipts=[]
    for p in sorted(folder.glob("*.json")):
        record=read_json(p)
        batch=p.with_suffix(".npz")
        begin,end=record["start"],record["end"]
        assert begin==position and begin<end<=len(index)
        assert record["contract_sha256"]==fingerprint and sha(batch)==record["sha256"]
        with np.load(batch,allow_pickle=False) as saved:
            assert saved["keys"].tolist()==[r["sequence_key"] for r in index[begin:end]]
            values=saved["vectors"]
            assert values.shape==(end-begin,1024) and values.dtype==np.float32 and np.isfinite(values).all()
            out[begin:end]=values
        position=end
        receipts.append(dict(batch_file=file_ref(batch),receipt=file_ref(p),**record))
    assert position==len(index)
    target=folder/"unique_vectors.npy"
    atomic(target,lambda file: np.save(file,out,allow_pickle=False))
    return target,receipts

def main():
    manifest15=STEP15/"feature_manifest_v1.json"
    m=read_json(manifest15)
    assert sha(STEP15/"sequence_cache_index.csv")==m["sequence_cache_index_sha256"]
    assert sha(STEP15/"task_id_mapping.csv")==m["task_id_mapping_sha256"]
    previous=read(STEP15/"matrix_hashes.csv")
    previous_hashes={r["file"]:r["sha256"] for r in previous}
    for r in previous:
        assert sha(STEP15/r["file"])==r["sha256"],r
    index=read(STEP15/"sequence_cache_index.csv")
    assert [int(x["cache_row"]) for x in index]==list(range(27220))
    assert len({x["sequence"] for x in index})==27220
    cache,receipts=assemble(index)
    cache_paths={k:STEP15/"cache"/k/"unique_vectors.npy" for k in WIDTH if k!="progen2"}
    cache_paths["progen2"]=cache
    matrices={k:np.load(v,allow_pickle=False,mmap_mode="r") for k,v in cache_paths.items()}
    for k,array in matrices.items():
        assert array.shape==(27220,WIDTH[k]) and np.isfinite(array).all()
        assert array.dtype==np.dtype("float64" if k=="traditional" else "float32")
    refs={r["sequence"]:int(r["cache_row"]) for r in index}
    panel=read(STEP14/"validation_panel.csv")
    selected=matrices["progen2"][[refs[r["original_sequence"]] for r in panel]]
    prior=np.load(STEP15/"progen2/validation_embeddings.npy",allow_pickle=False)
    tolerance=read_json(STEP15/"progen2/panel_spec.json")["tolerance"]
    error=float(np.abs(selected-prior).max())
    assert selected.shape==prior.shape==(19,1024) and np.allclose(selected,prior,**tolerance),error
    all_rows,checks,traces=0,[],[]
    for dataset in m["datasets"]:
        task=dataset["task"]
        path=ROOT/dataset["benchmark_path"]
        assert sha(path)==dataset["sha256"]
        canonical=read(path)
        mapped=read(STEP15/"tasks"/task/"mapping.csv")
        n=int(dataset["sequences"])
        assert len(canonical)==len(mapped)==n
        ids=[]
        take=[]
        for i,(r,q) in enumerate(zip(canonical,mapped)):
            assert int(q["row_index"])==i and q["task"]==task
            pid=r.get("benchmark_id") or r["ID"]
            assert pid==q["peptide_id"] and r["sequence"]==q["sequence"]
            label=r.get("label") if task!="lung" else str(int(r["class"] in {"very active","mod. active"}))
            assert q["label"]==label
            j=refs[r["sequence"]]
            assert int(q["cache_row"])==j and index[j]["sequence_key"]==q["sequence_key"]
            take.append(j)
            ids.append(pid)
        assert len(set(ids))==n and len(set(take))==n
        original_split=split_path(task)
        units=read(original_split)
        if task=="lung":
            units=[r for r in units if r["analysis"]=="benchmark"]
        fold_id="peptide_id" if task=="lung" else "benchmark_id"
        assert Counter(r[fold_id] for r in units)==dict.fromkeys(ids,5)
        assert {r["outer_fold"] for r in units}==set("12345")
        for fold in "12345":
            assert Counter(r[fold_id] for r in units if r["outer_fold"]==fold)==dict.fromkeys(ids,1)
        base=HERE/"tasks"/task
        base.mkdir(parents=True,exist_ok=True)
        atomic(base/"mapping.csv",lambda f: f.write((STEP15/"tasks"/task/"mapping.csv").read_bytes()))
        matrix_ref={}
        for rep,array in matrices.items():
            source=(STEP15 if rep!="progen2" else HERE)/"tasks"/task/f"{rep}.npy"
            desired=array[take]
            if rep=="progen2":
                atomic(source,lambda f: np.save(f,desired,allow_pickle=False))
            got=np.load(source,allow_pickle=False,mmap_mode="r")
            assert got.shape==(n,WIDTH[rep]) and np.isfinite(got).all()
            assert np.array_equal(got,desired)
            ref=file_ref(source)
            if rep!="progen2":
                assert ref["sha256"]==previous_hashes[source.relative_to(STEP15).as_posix()]
            matrix_ref[rep]=ref
            checks.append(dict(task=task,representation=rep,rows=n,width=WIDTH[rep],dtype=str(got.dtype),
                               id_sequence_label_order=True,exact_cache_match=True,finite=True,sha256=ref["sha256"]))
        all_rows+=n
        traces.append(dict(task=task,rows=n,dataset=file_ref(path),grouped_assignments=file_ref(original_split),
                           mapping=file_ref(base/"mapping.csv"),matrices=matrix_ref))
    assert all_rows==29333 and len(checks)==40
    write(HERE/"cross_representation_qc.csv",checks)
    run=read_json(HERE/"progen2_run.json")
    retry_log=HERE/"progen2_memory_retries.jsonl"
    metrics=dict(unique_sequences=len(index),task_rows=all_rows,task_matrices=10,dimension=1024,
                 committed_batches=len(receipts),model_and_tokenization_seconds=sum(r["seconds"] for r in receipts),
                 peak_process_bytes=max([run["peak_process_bytes"]]+[r["peak_process_bytes"] for r in receipts]),
                 storage_unique_bytes=cache.stat().st_size,
                 storage_task_matrices_bytes=sum(r["matrices"]["progen2"]["bytes"] for r in traces),
                 storage_batch_receipts_bytes=sum(r["batch_file"]["bytes"]+r["receipt"]["bytes"] for r in receipts),
                 retry_events=len(retry_log.read_text().splitlines()) if retry_log.exists() else 0,
                 final_cache_vs_validated_panel_max_abs=error,validated_panel_tolerance=tolerance,
                 final_cache_panel_pass=True,aligned_four_representation_matrices=len(checks),last_session_seconds=run["last_session_seconds"],
                 new_batches=run["new_batches"],resumed_batches=run["resumed_batches"])
    dump(HERE/"progen2_full_metrics.json",metrics)
    dump(HERE/"progen2_batch_manifest.json",receipts)
    links=[("Unified row checks","cross_representation_qc.csv"),("Run metrics","progen2_full_metrics.json"),
           ("Extraction contract","progen2_extraction_contract.json"),("Batch receipts","progen2_batch_manifest.json"),
           ("Unique ProGen2 vectors","cache/progen2/unique_vectors.npy")]
    qc=f"""# ProGen2-small full extraction QC

**Complete.** {len(index):,} unique sequences and {all_rows:,} task rows across ten tasks. All forty representation/task matrices were verified against the locked dataset IDs, sequence order, labels, and exact shared cache slices. Every ProGen2 matrix is finite float32 with 1,024 columns. No rows were omitted, duplicated, or substituted.

The official checkpoint and implementation remain unchanged from the panel. Salesforce commit `c27a419c234a0997923761e1fe7daffcebf0eaf5`, checkpoint generation `1655759177642420`, original tokenizer and PyTorch weights. The CPU runtime used six threads, Python 3.11.16, PyTorch 2.14.0+cpu, Transformers 4.40.2 and Tokenizers 0.19.1. Inference uses evaluation mode, frozen weights, no gradients, causal attention, and the final normalized decoder output after 12 layers. Pooling averages only residue positions. The input format is literal `1`, the exact contiguous peptide, and literal `2`. Right padding is masked. The maximum is 1,024 tokens including both boundary markers. The longest locked peptide is 198 residues. No truncation was applied.

The final cache agrees with the 19 validated vectors under the unchanged elementwise tolerance of `atol=2e-4` and `rtol=2e-5`. Maximum absolute difference was **{error:.3g}**.

Inference and tokenization took **{metrics['model_and_tokenization_seconds']:.2f} s** across {len(receipts)} verified batches. The final extraction session took **{run['last_session_seconds']:.2f} s** including preparation, model load, and receipt writes. Peak process working set was **{metrics['peak_process_bytes']/2**30:.2f} GiB**. Recorded memory retries: **{metrics['retry_events']}**. Verified batches resumed in the final session: **{run['resumed_batches']}**.

The unique cache is **{metrics['storage_unique_bytes']/2**20:.1f} MiB**, task-ordered matrices are **{metrics['storage_task_matrices_bytes']/2**20:.1f} MiB**, and atomic batches plus receipts are **{metrics['storage_batch_receipts_bytes']/2**20:.1f} MiB**. These totals exclude model weights and mapping tables.

{" · ".join(f"[{label}]({link})" for label,link in links)}
"""
    atomic(HERE/"progen2_full_extraction_qc.md",lambda f:f.write(qc.encode("utf-8")))
    lock=dict(schema_version=2,frozen_on="2026-12-09",status="ready_for_classifier_evaluation",
              prior_feature_manifest=file_ref(manifest15),locked_task_register=file_ref(ROOT/"revision_data/benchmark_batch02/locked_task_register.csv"),
              evaluation_protocol=file_ref(ROOT/"revision_protocol/evaluation_protocol_v4.md"),
              unique_sequences=len(index),task_rows=all_rows,sequence_cache_index=file_ref(STEP15/"sequence_cache_index.csv"),
              task_id_mapping=file_ref(STEP15/"task_id_mapping.csv"),tasks=traces,
              representations={k:dict(unique_matrix=file_ref(p),
                                  extraction=(m[k] if k!="progen2" else read_json(HERE/"progen2_extraction_contract.json")))
                               for k,p in cache_paths.items()},software=dict(step15=m["software"],
                                   progen2=read_json(HERE/"progen2_extraction_contract.json")["execution"]),
              no_dataset_fitted_preprocessing=True,
              historical_pilot=dict(included_in_revised_benchmark=False,config=file_ref(ROOT/"revision_runs/step06_svm_pilot/pilot_config_v1.json")),
              qc_exceptions=[dict(representation="esm2",task="lung",peptide_ids=["744","878"],
                                  resolution="Batch-layout numerical variation reproduced with identical residue tokenization and pooling semantics. Freeze consistently regenerated Step 15 vectors. Historical tolerance unchanged. Downstream impact unmeasured.",
                                  report=file_ref(HERE/"esm2_batch_variation_report.md"),measurements=file_ref(HERE/"esm2_flagged_rows.csv"))],
              required_checks=dict(all_four_matrices=file_ref(HERE/"cross_representation_qc.csv"),
                                   progen2=file_ref(HERE/"progen2_full_extraction_qc.md")))
    dump(HERE/"feature_manifest_v2.json",lock)
    print(metrics,flush=True)
    from verify_release import main as verify_final_release
    verify_final_release()

if __name__=="__main__":
    main()


