"""Independently verify matrix contents, frozen source receipts and task joins."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEP14 = HERE.parent/"protbert_validation"


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    manifest = load(HERE/"feature_manifest_v1.json")
    assert sha(HERE/"build_features.py")==manifest["preparation_script_sha256"]
    assert sha(HERE/"task_id_mapping.csv")==manifest["task_id_mapping_sha256"]
    assert sha(HERE/"sequence_cache_index.csv")==manifest["sequence_cache_index_sha256"]
    for rel, expected in manifest["source_hashes"].items():
        assert sha(ROOT/rel)==expected,rel
    for name in ("hemopi2_audit","benchmark_batch01","benchmark_batch02"):
        for row in read(ROOT/"revision_data"/name/"sha256_manifest.csv"):
            assert sha(ROOT/row["file"])==row["sha256"],row
    for row in read(STEP14/"sha256_manifest.csv"):
        assert sha(STEP14/row["file"])==row["sha256"],row
    representations={"traditional":(32,np.float64),"esm2":(1280,np.float32),"protbert":(1024,np.float32)}
    matrices={r:np.load(HERE/"cache"/r/"unique_vectors.npy",mmap_mode="r") for r in representations}
    index=read(HERE/"sequence_cache_index.csv")
    assert len(index)==27220 and len({x["sequence_key"] for x in index})==27220
    for r,(width,dtype) in representations.items():
        assert matrices[r].shape==(27220,width) and matrices[r].dtype==dtype and np.isfinite(matrices[r]).all()
    by_seq={r["sequence"]:i for i,r in enumerate(index)}
    qc=read(HERE/"matrix_qc.csv")
    assert len(qc)==30
    for r in manifest["datasets"]:
        path=ROOT/r["benchmark_path"]
        assert sha(path)==r["sha256"]
        raw=read(path)
        task=r["task"]
        folder=HERE/"tasks"/task
        rows=read(folder/"mapping.csv")
        assert len(raw)==len(rows)==int(r["sequences"])
        lookup=[]
        for i,(original,mapped) in enumerate(zip(raw,rows)):
            assert int(mapped["row_index"])==i
            assert original["sequence"]==mapped["sequence"]
            assert (original.get("benchmark_id") or original["ID"])==mapped["peptide_id"]
            if task=="lung":
                assert str(int(original["class"] in {"mod. active","very active"}))==mapped["label"]
            else:
                assert original["label"]==mapped["label"]
            wanted=by_seq[mapped["sequence"]]
            assert wanted==int(mapped["cache_row"]) and index[wanted]["sequence_key"]==mapped["sequence_key"]
            lookup.append(wanted)
        assert len(set(lookup))==len(rows)
        for rep in representations:
            assert np.array_equal(np.load(folder/f"{rep}.npy",mmap_mode="r"),matrices[rep][lookup])
    for r in read(HERE/"matrix_hashes.csv"):
        assert sha(HERE/r["file"])==r["sha256"]
    panel=read(STEP14/"validation_panel.csv")
    q=matrices["protbert"][[by_seq[r["original_sequence"]] for r in panel]]
    reference=np.load(STEP14/"validation_embeddings.npy",allow_pickle=False)
    tol=manifest["protbert"]["parity"]
    direct_max=float(np.abs(q.astype(np.float64)-reference.astype(np.float64)).max())
    direct_pass=bool(np.allclose(q,reference,atol=tol["atol"],rtol=tol["rtol"]))
    assert direct_pass,direct_max
    ps=load(HERE/"progen2/panel_spec.json")
    pm=load(HERE/"progen2/validation_metrics.json")
    assert ps["panel_sha256"]==sha(STEP14/"validation_panel.csv") and pm["status"]=="passed"
    for rel,expected in ps["pinned_sha256"].items():
        assert sha(HERE/"progen2"/rel)==expected
    pvec=HERE/"progen2/validation_embeddings.npy"
    assert sha(pvec)==pm["embedding_sha256"] and np.load(pvec,allow_pickle=False).shape==(19,1024)
    artifact_total=sum(int(r["bytes"]) for r in read(HERE/"matrix_hashes.csv"))
    counts=Counter(r["representation"] for r in qc)
    assert counts==dict.fromkeys(representations,10)
    out=dict(checked_task_matrices=len(qc),matrix_and_mapping_bytes=artifact_total,
             locked_data_and_prior_manifests_verified=True,
             protbert_final_cache_vs_step14_max_abs=direct_max,
             protbert_final_cache_vs_step14_pass=direct_pass,progen2_panel_verified=True)
    (HERE/"independent_qc.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
