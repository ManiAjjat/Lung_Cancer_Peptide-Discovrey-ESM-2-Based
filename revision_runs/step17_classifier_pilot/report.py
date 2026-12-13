""" independently verify accepted artifacts and report the bounded one-fold pilot."""
import json
from collections import Counter
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode=True
from pilot import (OUT,ROOT,CONFIG,CLASSES,REPS,LABEL,Assignment,Prediction,
                   check,get_inputs,load,read,sha,summary,validate_batch,verified_config,write)

NAMES={"lr":"Logistic regression","svm":"RBF-SVM","rf":"Random forest","xgb":"XGBoost",
       "traditional":"Traditional","esm2":"ESM-2","protbert":"ProtBERT","progen2":"ProGen2-small"}


def main():
    conf=verified_config()
    receipt=load(OUT/"execution_receipt.json")
    assert receipt["config_sha256"]==sha(CONFIG)
    focus=load(OUT/"focused_checks.json")
    assert len(focus)==3 and all(all(v is True for k,v in r.items() if k!="classifier") for r in focus)
    comparisons=[]
    statuses=[]
    baseline=None
    widths={}
    for c,r in product(CLASSES,REPS):
        folder=OUT/c/r
        s=load(folder/"status.json")
        statuses.append(s)
        row=dict(scope=LABEL,classifier=c,representation=r,status=s["status"],
                 elapsed_seconds=s["elapsed_seconds"],peak_working_set_bytes=s["peak_working_set_bytes"],
                 warnings=s["warning_count"],candidate="",pca_dimensions="",selected="",diagnostics="",
                 ap="",auroc="",mcc="",f1="",brier="",tn="",fp="",fn="",tp="")
        if s["status"]=="accepted":
            if r not in widths:
                _,roster,inner,labels=get_inputs(conf,r)
                widths[r]=(roster,inner,labels)
            roster,inner,labels=widths[r]
            outer=sorted((z for z in roster if z.fold==1),key=lambda z:z.peptide_id)
            saved=read(folder/"outer_predictions.csv")
            ids=[v["peptide_id"] for v in saved]
            if baseline is None:
                baseline=ids
            assert ids==baseline==[z.peptide_id for z in outer] and len(ids)==203
            assert all(v["scope"]==LABEL and v["sequence"]==labels[v["peptide_id"]]["sequence"] and
                       v["label_provenance"]==labels[v["peptide_id"]]["label_provenance"] and
                       int(v["prediction"])==int(float(v["probability"])>=.50) for v in saved)
            batch=validate_batch(outer,[Prediction(v["peptide_id"],int(v["label"]),int(v["fold"]),
                      float(v["probability"]),float(v["decision_score"]) if v["decision_score"] else None) for v in saved],
                      svm=c=="svm",grouped=True)
            metric=load(folder/"metrics.json")
            assert summary(batch)==metric and metric["scope"]==LABEL
            checkpoint=[json.loads(line) for line in (folder/"tuning_candidate.jsonl").read_text(encoding="utf-8").splitlines()]
            assert [p["configuration"] for p in checkpoint]==conf["grids"][c]
            assert all(set(p["fold_average_precision"])=={"1","2","3","4"} for p in checkpoint)
            assert s["selected"]==max(checkpoint,key=lambda z:z["mean_average_precision"])["configuration"]
            assert (folder/"fitted_model.joblib").stat().st_size>0
            m=metric["outer_metrics"]; counts=metric["outer_counts"]
            row.update(candidate=s["selected"]["name"],pca_dimensions=s["dimensions"],
                       selected=json.dumps({k:v for k,v in s["selected"].items() if k!="name"},separators=(",",":")),
                       diagnostics=json.dumps(s["diagnostics"],separators=(",",":")),
                       **{k:counts[k] for k in ("tn","fp","fn","tp")})
            row.update({k:m[v]["value"] for k,v in {"ap":"average_precision","auroc":"auroc","mcc":"mcc",
                                                   "f1":"f1","brier":"brier_score"}.items()})
        comparisons.append(row)
    status=Counter(s["status"] for s in statuses)
    assert status==receipt["counts"]
    write(OUT/"pilot_comparison.csv",comparisons)
    test_counts=Counter(v["label_provenance"] for v in read(next(OUT.glob("*/*/outer_predictions.csv"))))
    assert test_counts=={"active":19,"experimental":34,"virtual":150}
    lines=["# ONE-FOLD PILOT ONLY", "",
        f"**Acceptance:** {status['accepted']} of 16 combinations accepted and {status['failed']} failed. "
        "This is original lung grouped outer fold 1 with 698 training and 203 test rows and the existing four inner folds.",
        "",
        f"Outer-test counts are {test_counts['active']} active, {test_counts['experimental']} experimentally inactive "
        f"and {test_counts['virtual']} virtual negatives. Prevalence is {19/203:.4f}. "
        "Accepted outputs have identical test IDs and exact metric reproduction from saved predictions.",
        "",
        f"Configuration SHA-256 `{sha(CONFIG)}`. Locked before the focused checks and all fits. "
        f"Observed elapsed time for the scheduled combinations was {receipt['last_session_seconds']:.1f} s. "
        "Peak memory per worker includes its Python process. Runtime used four combination workers, one BLAS thread "
        "and at most two estimator threads per worker.",
        "", "## ONE-FOLD PILOT ONLY metrics", "",
        "| Classifier | Representation | Acceptance | AP | AUROC | MCC | F1 | Brier | TN / FP / FN / TP | Seconds | Peak GiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in comparisons:
        vals=["—" if r[k] in ("",None) else f"{r[k]:.4f}" for k in ("ap","auroc","mcc","f1","brier")]
        cf=" / ".join(str(r[k]) for k in ("tn","fp","fn","tp")) if r["status"]=="accepted" else "—"
        lines.append(f"| {NAMES[r['classifier']]} | {NAMES[r['representation']]} | {r['status']} | "
                     + " | ".join(vals) + f" | {cf} | {r['elapsed_seconds']:.1f} | {r['peak_working_set_bytes']/2**30:.2f} |")
    lines.extend(["","SVM fold AP and AUROC use raw margins. Its sigmoid uses the selected pipeline's "
                  "family-excluding inner out-of-fold margins. LR, RF and XGBoost use native class-1 probabilities. "
                  "Brier and the 0.50 threshold use probabilities for all four classifiers. Unavailable metrics carry a reason in the saved JSON.",
                  "", "## Selected settings and diagnostics", "",
                  "| Classifier | Representation | Selected settings | Output features | Diagnostics | Warnings |",
                  "|---|---|---|---:|---|---:|"])
    for r in comparisons:
        if r["status"]=="accepted":
            d=json.loads(r["diagnostics"])
            diag=(f"Sigmoid slope {d['slope']:.4f}, intercept {d['intercept']:.4f}, "
                  f"{d['iterations'][0]} iterations, {d['oof_rows']} OOF rows" if "slope" in d else
                  f"Outer refit converged in {d['iterations'][0]} iterations" if "iterations" in d else
                  "Native probabilities")
        else:
            diag="Stopped and recorded in status.json"
        lines.append(f"| {NAMES[r['classifier']]} | {NAMES[r['representation']]} | "
                     f"`{r['selected'] or '—'}` | {r['pca_dimensions'] or '—'} | {diag} | {r['warnings']} |")
    lines.extend(["","Output features are the actual outer-refit dimensionality. When PCA is disabled, they are the input width. "
                  "Per-combination files record inner-fold scores, fit partitions, local class weights, actual PCA widths, warning logs, "
                  "and estimator and calibration artifacts. The three focused isolation tests held selection, probabilities and fit lineage "
                  "fixed after flipping outer-test labels. They also checked fold-local preprocessing and weights, first-candidate ties, and class-1 routing.",
                  "", "## Workload and remaining decisions", "",
                  "The proposed ten-task, five-outer-fold benchmark contains 800 classifier/representation/outer-fold combinations. "
                  "At 24 candidates across four inner folds, this is 76,800 inner fits, 800 refits and 200 additional SVM sigmoid fits. "
                  "Equal candidate counts match search opportunities. Compute still varies by estimator and input.",
                  f"At this pilot's observed scheduling rate, 50 equally sized outer-fold blocks would take roughly "
                  f"{receipt['last_session_seconds']*50/3600:.1f} hours. This is a lung-sized baseline. "
                  "Larger tasks, high-dimensional PCA, tree boosting, feature widths and scheduling can scale nonlinearly.",
                  "",
                  "The [ESM-2 batch variation exception](../../revision_embeddings/feature_release_v2/esm2_batch_variation_report.md) "
                  "remains in effect. This pilot used the consistently regenerated vectors. It does not measure the exception's downstream impact.",
                  "",
                  ("**Implementation blockers:** none observed in the bounded pilot." if not status["failed"] else
                   "**Implementation blockers:** failed combinations remain excluded from acceptance and have diagnostic status files."),
                  "",
                  "The full comparative run, uncertainty estimates and figures remain outstanding."])
    (OUT/"pilot_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    references=[]
    for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="sha256_manifest.csv"):
        references.append(dict(file=path.relative_to(OUT).as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
    write(OUT/"sha256_manifest.csv",references)
    print(dict(status),f"verified {len(references)} pilot files",flush=True)

if __name__=="__main__":
    main()

