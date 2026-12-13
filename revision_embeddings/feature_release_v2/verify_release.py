"""Verify release references and write a checksum inventory for the Step 16 artifacts."""
import csv
from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def verify_reference(value):
    if isinstance(value, dict):
        if {"path","bytes","sha256"} <= set(value):
            path=ROOT/value["path"]
            assert path.stat().st_size==value["bytes"] and sha(path)==value["sha256"],path
        for v in value.values():
            verify_reference(v)
    elif isinstance(value, list):
        for v in value:
            verify_reference(v)

def main():
    manifest=json.loads((HERE/"feature_manifest_v2.json").read_text(encoding="utf-8"))
    assert manifest["status"]=="ready_for_classifier_evaluation" and len(manifest["tasks"])==10
    assert set(manifest["representations"])=={"traditional","esm2","protbert","progen2"}
    verify_reference(manifest)
    step15=HERE.parent/"full_extraction"
    with (step15/"sha256_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            assert sha(step15/row["file"])==row["sha256"],row["file"]
    with (HERE/"cross_representation_qc.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==40 and all(r["finite"]==r["id_sequence_label_order"]==r["exact_cache_match"]=="True" for r in rows)
    outputs=sorted(p for p in HERE.rglob("*") if p.is_file() and p.name!="sha256_manifest.csv")
    with (HERE/"sha256_manifest.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","sha256","bytes"])
        for p in outputs:
            w.writerow([p.relative_to(HERE).as_posix(),sha(p),p.stat().st_size])
    print(f"Verified 40 task matrices, embedded release references and the Step 15 manifest. Fingerprinted {len(outputs)} Step 16 files.")

if __name__=="__main__":
    main()
