"""Combine verified Step 18 and repair receipts without changing their files."""
from collections import Counter
from pathlib import Path
import shutil
from uuid import uuid4
from unittest.mock import patch

import run_repairs as current
from run_repairs import OUT,AMEND,KEYS,p,parent,old
import assemble as base
from recover_publication import recover


def main():
    m,_=current.verified()
    if not (OUT/"running.lock").exists():
        recover()
    old_folder=old.folder
    reuse_key=next(k for k in old.KEYS if k[1]==2)
    prior=old_folder(reuse_key)/"production_receipt.json"
    retained=p.load(prior)
    assert retained["status"]=="accepted" and retained["amendment_sha256"]==p.sha(old.AMENDMENT)
    for name,digest in retained["files"].items():
        assert p.sha(prior.parent/name)==digest
    index=[]
    for key in old.KEYS:
        r=retained if key==reuse_key else current.checked_receipt(key)
        path=prior if key==reuse_key else current.folder(key)/"production_receipt.json"
        detail=""
        if r and r["status"]=="failed":
            diag=path.parent/"optimizer.jsonl"
            if diag.exists():
                import json
                opt=json.loads(diag.read_text(encoding="utf-8").splitlines()[-1])
                detail=(f'{opt["candidate"]} inner {opt["inner_fold"]}: {opt["message"]}, '
                        f'{opt["iterations"]} iterations and {opt["evaluations"]} evaluations')
            else:
                detail=r.get("traceback","")
        index.append(dict(outer_fold=key[1],status=r["status"] if r else "pending",
                          origin=("step19_fold2_reused" if key==reuse_key else "step21_rerun"),
                          numerical_amendment_sha256=r["amendment_sha256"] if r else p.sha(AMEND),
                          receipt=p.ref(path)["path"] if r else "",detail=detail,
                          elapsed_seconds=r.get("elapsed_seconds","") if r else ""))
    p.write(OUT/"repair_completion_register.csv",index)
    totals=Counter(row["status"] for row in index)
    complete=totals["accepted"]==5
    report=["# Step 21 repair QC","",
            f"Nonfouling ESM-2 LR folds: {totals['accepted']} accepted, {totals['failed']} failed, {totals['pending']} pending.",
            "",
            "Step 19 fold 2 was reused byte-for-byte. Step 21 reruns the four other complete searches under maxiter "
            "100,000 and maxfun 500,000. The Step 20 training-only diagnostic provides the cap evidence.",
            ""]
    if complete:
        def choose(key):
            return old_folder(key) if key==reuse_key else current.folder(key)
        shutil.copyfile(old.OUT/"aggregate_v2_driver.py",OUT/"aggregate_v2_driver.py")
        staging=OUT/("assembly_"+uuid4().hex)
        staging.mkdir()
        shutil.copyfile(OUT/"aggregate_v2_driver.py",staging/"aggregate_v2_driver.py")
        with patch.object(base,"OUT",staging),patch.object(base,"AMENDMENT",AMEND), \
             patch.object(old,"folder",choose),patch.object(base,"PathAssembler",Path(__file__),create=True):
            expected=base.publish(m)
        assert expected==469328
        staged_release=staging/"aggregate_v2"
        final_release=OUT/"aggregate_v2"
        path=staged_release/"results_release_manifest.json"
        doc=p.load(path)
        doc.update(numerical_amendment_history=[
                    dict(stage="step18",maxiter=20000,maxfun=15000,artifact=p.ref(parent.MANIFEST)),
                    dict(stage="step19",maxiter=20000,maxfun=100000,artifact=p.ref(old.AMENDMENT)),
                    dict(stage="step20_diagnostic",maxiter=100000,maxfun=500000,
                         artifact=p.ref(current.DIAG/"diagnostic_amendment.json")),
                    dict(stage="step21_production",maxiter=100000,maxfun=500000,artifact=p.ref(AMEND))],
                   completed_provenance=dict(step18_production_fits=779,step17_verified_reuse_via_step18=16,
                                             step19_retained=1,step21_recomputed=4),
                   retained_step19_fold2=p.ref(prior),repair_completion_register=p.ref(OUT/"repair_completion_register.csv"),
                   shared_assembly_code=p.ref(Path(base.__file__)))
        doc["aggregate_driver"]=p.ref(OUT/"aggregate_v2_driver.py")
        for ref in doc["outputs"]:
            relative=(p.ROOT/ref["path"]).relative_to(staged_release)
            ref["path"]=(final_release/relative).relative_to(p.ROOT).as_posix()
        parent.atomic(path,doc)
        staged_release.rename(final_release)
        report.extend(["Aggregate v2 verified 800 accepted combinations, 160 complete five-fold OOF sets, and "
                       "469,328 predictions against the locked task register. Saved predictions reproduced fold and pooled metrics. "
                       "Fit lineage, family separation, alignment, and artifact hashes passed.","",
                       "The [AP table](aggregate_v2/ap_descriptive_by_task.csv) reports fold AP, descriptive mean and range, "
                       "pooled OOF AP, and differences from traditional descriptors. All comparisons stay within task and classifier.",""])
    else:
        report.append("Aggregate v2 remains unpublished.")
        for row in index:
            if row["status"]!="accepted":
                report.append(f"- Fold {row['outer_fold']} is {row['status']}. {row['detail']}")
        report.append("")
    report.append("Ordinary stratification, measured-only analysis, ESM-2 numerical sensitivity, uncertainty analysis, and publication figures remain outstanding.")
    (OUT/"final_repair_qc.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    state="Aggregate v2 passed independent QC." if complete else "See repair QC for current coverage and blockers."
    (OUT/"editor_requirements_tracker_v14.md").write_text(
        "# Editor requirements tracker v14\n\n"
        "Follows the [Step 19 tracker](../step19_lr_convergence_repair/editor_requirements_tracker_v13.md).\n\n"
        +state+" [Repair QC](final_repair_qc.md)\n\n"
        "Ordinary stratification, measured-only analysis, ESM-2 numerical sensitivity, uncertainty analysis, "
        "and manuscript and figure revision remain open.\n",encoding="utf-8")
    (OUT/"figure_revision_tracker.md").write_text(
        "# Figure revision tracker — Step 21 update\n\n"
        "Retain the [authoritative figure inventory](../../revision_data/benchmark_batch02/figure_revision_tracker.md) "
        "and [Step 19 dependencies](../step19_lr_convergence_repair/figure_revision_tracker.md).\n\n"
        +state+" Per-task comparisons should use the verified released table and its numerical provenance. "
        "Final plotting awaits later uncertainty and robustness work.\n",encoding="utf-8")
    print(dict(totals),flush=True)


if __name__=="__main__":
    main()
