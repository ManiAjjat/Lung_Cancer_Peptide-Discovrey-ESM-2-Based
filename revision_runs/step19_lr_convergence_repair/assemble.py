"""Publish a complete aggregate only after five accepted amended folds."""
from collections import Counter
import shutil
from itertools import product
from statistics import mean
from unittest.mock import patch

import repair
from repair import OUT, AMENDMENT, KEYS, parent, p
import aggregate_v2_driver as aggregate
import final_verification
import verify_lineage


def release_folder(key):
    return repair.folder(key) if key in KEYS else parent.folder(key)


def status():
    m,a=repair.verify()
    results=[]
    for key in KEYS:
        dest=repair.folder(key)
        path=dest/"production_receipt.json"
        row=dict(outer_fold=key[1],status="pending",detail="",receipt="")
        if path.exists():
            receipt=p.load(path)
            assert receipt["key"]==list(key) and receipt["amendment_sha256"]==p.sha(AMENDMENT)
            assert receipt["manifest_sha256"]==p.sha(parent.MANIFEST)
            for name,digest in receipt["files"].items():
                assert p.sha(dest/name)==digest
            row.update(status=receipt["status"],receipt=path.relative_to(OUT).as_posix(),
                       detail=receipt.get("traceback","").splitlines()[-1] if receipt.get("traceback") else "")
        results.append(row)
    p.write(OUT/"repair_completion_register.csv",results)
    return m,results


def publish(m):
    verification=p.load(parent.OUT/"final_verification.json")
    assert verification["counts"]==dict(accepted=795,failed=5)
    assert {tuple(r[k] for k in ("task","outer_fold","classifier","representation"))
            for r in verification["incomplete_combinations"]}==set(KEYS)
    register=p.ROOT/"revision_data/benchmark_batch02/locked_task_register.csv"
    cards=p.read(register)
    assert {r["task"]:(int(r["sequences"]),r["sha256"]) for r in cards}=={
        r["task"]:(r["rows"],r["dataset"]["sha256"]) for r in m["tasks"]}
    expected_rows=sum(int(r["sequences"]) for r in cards)*16
    release=OUT/"aggregate_v2"
    release.mkdir(exist_ok=True)
    with patch.object(aggregate,"OUT",release),patch.object(aggregate,"folder",release_folder):
        aggregate.main(False)
    shutil.copyfile(parent.OUT / "verify_lineage.py", release / "verify_lineage.py")
    # Verify the versioned table against each parent or repaired receipt, and
    # reroute both fold and pooled metrics from disk.
    with patch.object(final_verification,"OUT",release), \
         patch.object(final_verification,"folder",release_folder), \
         patch.object(final_verification,"publication_evidence",lambda _:None), \
         patch.object(verify_lineage,"OUT",release),patch.object(verify_lineage,"folder",release_folder):
        final_verification.verify()
    final=p.load(release/"final_verification.json")
    assert final["counts"]=={"accepted":800} and final["complete_five_fold_sets"]==160
    assert final["verified_oof_rows"]==expected_rows
    pooled={(r["task"],r["classifier"],r["representation"]):float(r["value"])
            for r in p.read(release/"pooled_oof_metrics.csv") if r["metric"]=="average_precision"}
    folds={(r["task"],r["classifier"],r["representation"],int(r["outer_fold"])):float(r["value"])
           for r in p.read(release/"fold_metrics.csv") if r["metric"]=="average_precision"}
    summaries=[]
    for t,c,r in product([row["task"] for row in cards],p.CLASSES,p.REPS):
        vals=[folds[t,c,r,f] for f in parent.FOLDS]
        baseline=[folds[t,c,"traditional",f] for f in parent.FOLDS]
        diffs=[v-b for v,b in zip(vals,baseline,strict=True)]
        summaries.append(dict(task=t,classifier=c,representation=r,
                              **{f"fold_{f}_ap":v for f,v in zip(parent.FOLDS,vals,strict=True)},
                              mean_fold_ap=mean(vals),min_fold_ap=min(vals),max_fold_ap=max(vals),
                              pooled_oof_ap=pooled[t,c,r],mean_fold_ap_minus_traditional=mean(diffs),
                              pooled_oof_ap_minus_traditional=pooled[t,c,r]-pooled[t,c,"traditional"],
                              **{f"fold_{f}_ap_minus_traditional":d for f,d in zip(parent.FOLDS,diffs,strict=True)}))
    p.write(release/"ap_descriptive_by_task.csv",summaries)
    p.write(release/"task_source_dependencies.csv",
            [{k:r[k] for k in ("task","published_collection","sequences","known_dependence")} for r in cards])
    parent.atomic(release/"results_release_manifest.json",dict(
        version=2,parent_run=p.ref(parent.MANIFEST),amendment=p.ref(AMENDMENT),
        parent_final_verification=p.ref(parent.OUT/"final_verification.json"),locked_register=p.ref(register),
        assembly_script=p.ref(PathAssembler), aggregate_driver=p.ref(OUT/"aggregate_v2_driver.py"),repair_receipts=[p.ref(repair.folder(k)/"production_receipt.json") for k in KEYS],
        expected_prediction_rows=expected_rows,checks=final,
        outputs=[p.ref(path) for path in sorted(release.rglob("*")) if path.is_file() and path.name!="results_release_manifest.json"]))
    return expected_rows


def main():
    m,results=status()
    totals=Counter(r["status"] for r in results)
    complete=totals["accepted"]==5
    expected=publish(m) if complete else None
    lines=["# Step 19 repair QC","",
           f"Repaired outer combinations: {totals['accepted']} accepted, {totals['failed']} failed, {totals['pending']} pending.","",
           "The amendment raises SciPy maxfun from 15,000 to 100,000. Inner-only validation compares scaled and PCA-transformed "
           "inputs under the original and amended limits. The repair searches replay the entire candidate grid.",""]
    if complete:
        lines.extend([f"Aggregate v2 has 800 accepted combinations, 160 five-fold OOF sets, and {expected:,} predictions. "
                      "The independent verification reproduced the metrics from disk and checked fit lineage, family separation, "
                      "frozen ID/sequence alignment, and artifact hashes.","",
                      "The AP table reports five fold values, their descriptive mean and range, and separately labelled pooled OOF AP. "
                      "Representation-minus-traditional differences include zero and negative values. "
                      "The ten tasks represent nine named collections. Shared Grisoni labels and PDB pools, CancerPPD, "
                      "hemolysis sources, Swiss-Prot, and BIOPEP are among the documented dependencies. "
                      "Comparisons remain within tasks.",""])
    else:
        lines.extend(["The Step 18 aggregate remains the released result. This checkpoint does not publish a complete v2 aggregate.",""])
        lines.extend(f"- Outer fold {r['outer_fold']}: {r['status']}. {r['detail']}" for r in results)
    lines.extend(["","Ordinary stratification, measured-only analysis, ESM-2 numerical sensitivity, uncertainty analysis, and publication figures remain open."])
    (OUT/"repair_qc.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(dict(totals),flush=True)


if __name__=="__main__":
    from pathlib import Path
    PathAssembler=Path(__file__)
    main()
