"""Audit the bootstrap archive and write the descriptive results review."""
from collections import Counter
import csv
from itertools import product

import analyze as a
from analyze import OUT,V2,INTERVAL,p,np


def main():
    primary=p.read(OUT/"figure_source_primary_ap.csv")
    mean=p.read(OUT/"mean_outer_fold_paired_comparisons.csv")
    pooled=p.read(OUT/"pooled_oof_paired_comparisons.csv")
    all_rows=mean+pooled
    assert len(primary)==120 and len(mean)==len(pooled)==1200
    table={(q["task"],q["classifier"],q["left"],q["right"],q["scope"],q["metric"]):q for q in all_rows}
    assert len(table)==2400
    sources=p.read(V2/"task_source_dependencies.csv")
    assert len({q["published_collection"] for q in sources})==9
    diagnostics=[]
    for item in sources:
        task=item["task"]
        with np.load(OUT/f"{task}_bootstrap.npz",allow_pickle=False) as f:
            assert np.array_equal(f["replicate_id"],np.arange(1,5001))
            d=f["difference"]
            reasons=f["undefined_reason"]
            for c,pair,s,m in product(range(4),range(6),range(2),range(5)):
                l,r=a.PAIRS[pair]
                q=table[task,a.p.CLASSES[c],a.p.REPS[l],a.p.REPS[r],a.SCOPES[s],a.METRICS[m]]
                invalid_left=(reasons[:,4*c+l,:5,m]!=0).any(axis=1) if s==0 else reasons[:,4*c+l,5,m]!=0
                invalid_right=(reasons[:,4*c+r,:5,m]!=0).any(axis=1) if s==0 else reasons[:,4*c+r,5,m]!=0
                v=d[:,c,pair,s,m]
                assert np.array_equal(~np.isfinite(v),invalid_left|invalid_right)
                valid=v[np.isfinite(v)]
                assert len(valid)==int(q["valid"]) and int(q["attempted"])==5000
                if len(valid)>=4750:
                    assert np.array_equal(np.quantile(valid,[.025,.975]),[float(q["interval_low"]),float(q["interval_high"])])
                else:
                    assert q["interval_low"]==q["interval_high"]==""
                diagnostics.append(dict(task=task,classifier=q["classifier"],scope=q["scope"],metric=q["metric"],
                                        left=q["left"],right=q["right"],attempted=5000,valid=len(valid),
                                        undefined_left_only=int((invalid_left&~invalid_right).sum()),
                                        undefined_right_only=int((invalid_right&~invalid_left).sum()),
                                        undefined_both=int((invalid_left&invalid_right).sum()),unstable=len(valid)<4750))
    p.write(OUT/"bootstrap_validity_diagnostics.csv",diagnostics)
    lines=[
        "# Grouped benchmark results review","",
        "Aggregate v2 supplied 800 accepted outer combinations, 160 five-fold sets and 469,328 saved predictions. "
        "All frozen prediction, assignment, and configuration hashes matched. Analytic weighted metrics matched the released point estimates "
        "and a materialized family draw per task and fitted model matched the established metric implementation.","",
        "## Primary average-precision contrasts","",
        "The endpoint is the unweighted mean of five paired outer-fold AP differences. The table counts the observed directions across "
        "ten tasks for each contrast. These are descriptive task counts.","",
        "| Classifier | Contrast | Positive | Zero | Negative | Observed extrema across tasks |",
        "|---|---|---:|---:|---:|---|"]
    for c,r in product(a.p.CLASSES,a.p.REPS[1:]):
        subset=[q for q in primary if q["classifier"]==c and q["left"]==r]
        vals=[(q["task"],float(q["difference"])) for q in subset]
        signs=Counter(np.sign(v) for _,v in vals)
        low=min(vals,key=lambda x:x[1])
        high=max(vals,key=lambda x:x[1])
        contrast=f"{low[0]} {low[1]:+.3f}, {high[0]} {high[1]:+.3f}"
        lines.append(f"| {c} | {r} minus traditional | {signs[1]} | {signs[0]} | {signs[-1]} | {contrast} |")
    suppressed=Counter((q["scope"],q["metric"]) for q in all_rows if q["unstable"]=="True")
    changed=0
    for q in primary:
        r=table[q["task"],q["classifier"],q["left"],q["right"],"pooled_oof","average_precision"]
        changed+=np.sign(float(q["difference"]))!=np.sign(float(r["difference"]))
    lines.extend(["",f"The pooled-probability AP direction differs from the mean-fold AP direction in {changed} of 120 "
                  "primary contrasts, counting a change to or from zero. Pooled AP uses probabilities for all classifiers. "
                  "Fold AP and AUROC use SVM margins and probabilities for the other classifiers. MCC and F1 use the inclusive 0.50 threshold. "
                  "Lower Brier scores are better, so a negative left-minus-right Brier difference favors the left representation.","",
                  "## Interval interpretation","",INTERVAL,"",
                  "Each task has 5,000 attempted draws. Whole families were sampled within outer folds with full membership and multiplicity. "
                  "Every comparison within a task shares the same draws. An undefined metric on either side of any required fold invalidates that entire paired mean-fold replicate. "
                  "Pooled metrics concatenate the same resampled folds. The validity table lists every comparison and the archives retain every attempted ID and model-side reason code.","",
                  f"{sum(suppressed.values())} of {len(all_rows)} intervals were suppressed under the predeclared 95% validity safeguard. "
                  "Passing the safeguard does not establish coverage. Percentile intervals use valid paired differences. "
                  "They omit variability from repeated training and new partitions. They are descriptive and carry no multiplicity adjustment. "
                  "Interval exclusion of zero supports no blanket significance claim.",""])
    if suppressed:
        lines.extend(["Suppressed interval counts by scope and metric are "+", ".join(f"{s} {m} ({n})" for (s,m),n in sorted(suppressed.items()))+".",""])
    lines.extend(["## Known source dependence","",
                  "The ten tasks span nine named published collections. Lung and breast share the Grisoni collection, CancerPPD and PDB proxy sourcing. "
                  "AntiCP 2.0 also draws on CancerPPD and prior peptide datasets. HemoPI2 and Nonfouling have hemolysis-source links. "
                  "AntiAngioPred and AHTpin use Swiss-Prot sources, and iDPPIV and AHTpin share BIOPEP sourcing. These dependencies and exact overlaps limit cross-task interpretation. "
                  "Peptides were not pooled across tasks. Folds and tasks were not treated as independent replications.","",
                  "## Remaining revision work","",
                  "- Ordinary stratified nested-CV comparison.",
                  "- Measured-only sensitivity analysis.",
                  "- ESM-2 batch-variation impact.",
                  "- Main and supplementary figure replacement decisions.",
                  "- Scientific Contribution section and point-by-point editor response.",""])
    (OUT/"results_review.md").write_text("\n".join(lines),encoding="utf-8")
    (OUT/"editor_requirements_tracker_v15.md").write_text(
        "# Editor requirements tracker v15\n\n"
        "Follows the [Step 21 tracker](../../revision_runs/step21_lr_production_repair/editor_requirements_tracker_v14.md). "
        "The complete grouped benchmark now has audited paired descriptive uncertainty on fixed OOF predictions. "
        "[Results review](results_review.md)\n\n"
        "Ordinary stratified nested CV, measured-only sensitivity, the ESM-2 batch-variation impact, main and supplementary figure replacement, "
        "the Scientific Contribution section, and the point-by-point response remain open.\n",encoding="utf-8")
    (OUT/"figure_revision_tracker.md").write_text(
        "# Figure revision tracker — Step 22\n\n"
        "Keep the [prior figure tracker](../../revision_runs/step21_lr_production_repair/figure_revision_tracker.md) and "
        "[authoritative panel inventory](../../revision_data/benchmark_batch02/figure_revision_tracker.md).\n\n"
        "The [primary AP source table](figure_source_primary_ap.csv) is ready for grouped comparisons. "
        "Use the companion mean-fold, pooled, and validity tables for other displays. Label any plotted intervals as conditional and descriptive. "
        "Main and supplementary figure replacement decisions remain open.\n",encoding="utf-8")
    p.write(OUT/"artifact_hashes.csv",[p.ref(path) for path in sorted(OUT.iterdir())
                                     if path.is_file() and path.name!="artifact_hashes.csv"])
    print("Reviewed",len(all_rows),"comparisons and",sum(suppressed.values()),"suppressed intervals",flush=True)


if __name__=="__main__":
    main()
