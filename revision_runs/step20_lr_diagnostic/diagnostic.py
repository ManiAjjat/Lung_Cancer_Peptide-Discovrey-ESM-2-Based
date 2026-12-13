"""Replay exactly one frozen training partition with a larger L-BFGS-B budget."""
import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "step19_lr_convergence_repair"))
import repair
from repair import p, parent, _logistic

AMEND = OUT / "diagnostic_amendment.json"


def inputs():
    repair.verify()
    conf = p.verified_config()
    candidate, = [row for row in conf["grids"]["lr"] if row["name"] == "lr_22"]
    item, labels, roster, inners = parent.dataset("nonfouling")
    findings = []
    for key in repair.KEYS:
        path = repair.folder(key)
        receipt = p.load(path / "production_receipt.json")
        assert receipt["key"] == list(key) and receipt["amendment_sha256"] == p.sha(repair.AMENDMENT)
        for name, digest in receipt["files"].items():
            assert p.sha(path / name) == digest
        if receipt["status"] == "accepted":
            assert key[1] == 2
            continue
        assert receipt["status"] == "failed"
        last = json.loads((path / "optimizer.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        event = json.loads((path / "fit_lineage.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        checkpoint = receipt["checkpoint"]
        assert checkpoint["stage"] == event["stage"] == "estimator.fit"
        assert checkpoint["candidate"] == event["configuration"] == last["candidate"] == candidate["name"]
        outer, inner = key[1], checkpoint["inner_fold"]
        _,_,_,splits = p._check_splits(labels, roster, outer, inners[outer])
        _,fit,_ = next(s for s in splits if s[0] == inner)
        assert list(fit) == event["ids"] and len(fit) == last["n0"] + last["n1"]
        assert last["status"] == 1 and last["iterations"] == last["maxiter"] == 20000
        assert "ITERATIONS REACHED LIMIT" in last["message"] and p.np.isfinite(last["objective"])
        findings.append(dict(outer=outer, inner=inner, candidate=candidate, dimensions=1280,
                             solver_record=last, warnings=(path/"warnings.jsonl").read_text(encoding="utf-8"),
                             receipt=p.ref(path/"production_receipt.json"), fit_ids=list(fit)))
    assert len(findings) == 4
    return conf, item, labels, sorted(findings, key=lambda x: (x["outer"], x["inner"]))


def lock():
    conf, item, _, findings = inputs()
    selected = findings[0]
    assert (selected["outer"], selected["inner"]) == (1,2)
    options = p.load(repair.AMENDMENT)["original_options"]
    assert selected["candidate"]["pca_variance"] is None
    amendment = dict(version=1, locked_at=datetime.now().astimezone().isoformat(),
                     prior_amendment=p.ref(repair.AMENDMENT), frozen_manifest=p.ref(parent.MANIFEST),
                     script=p.ref(Path(__file__)), input_matrix=item["matrices"]["esm2"],
                     selected=selected, failures=[{k:v for k,v in row.items() if k!="fit_ids"} for row in findings],
                     selection="Lowest failed outer fold, then lowest failed inner fold. Training partition only.",
                     prior_options=dict(options,maxfun=100000), new_options=dict(options,maxiter=100000,maxfun=500000),
                     estimator=conf["estimator_defaults"]["lr"], preprocessing=conf["preprocessing"]["scaler"],
                     acceptance="Successful SciPy termination under unchanged tolerances, finite objective, gradient, coefficients and intercept. Exactly one fit.")
    p.save(AMEND,amendment,"x")
    (OUT/"diagnostic_amendment.sha256").write_text(p.sha(AMEND)+"\n")
    lines=["# lr_22 failure diagnosis","",
           "The locked candidate is C=10,000 with a fold-local StandardScaler, no PCA, and 1,280 features. "
           "It uses balanced class weights, L2 regularization, and scikit-learn lbfgs backed by SciPy L-BFGS-B. "
           "All four failures occurred during inner training. The same frozen settings specify seed 2026, warm_start=False, "
           "and a fresh zero coefficient/intercept initialization in the installed implementation. Step 19 saved no initial vectors, "
           "final gradients, intermediate trajectories, or failed-fit coefficients.","",
           "| Outer | Inner | Negatives | Positives | Iterations | Function evaluations | Gradient evaluations | Final objective | Status |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in findings:
        r=row["solver_record"]
        lines.append(f"| {row['outer']} | {row['inner']} | {r['n0']} | {r['n1']} | {r['iterations']} | {r['evaluations']} | {r['gradient_evaluations']} | {r['objective']:.16g} | {r['status']} |")
    lines.extend(["","All four solver messages read `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`. "
                  "The evaluation counts were well below 100,000. The warning files were empty because the Step 19 wrapper raised "
                  "on the returned status before scikit-learn could emit its convergence warning. The finite endpoint objectives and explicit cap stops support "
                  "slow convergence as a working explanation. The saved records cannot establish gradient stability or rule out an optimization pathology.","",
                  "The diagnostic replays outer fold 1, inner fold 2 only. Its training IDs and all source receipts are pinned in the amendment."])
    (OUT/"lr22_failure_diagnosis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Locked diagnostic",p.sha(AMEND),flush=True)


def run():
    conf,item,labels,findings=inputs()
    a=p.load(AMEND)
    digest=p.sha(AMEND)
    assert digest == (OUT/"diagnostic_amendment.sha256").read_text().strip()
    p.check(a["script"])
    assert a["selected"]==findings[0] and a["estimator"]==conf["estimator_defaults"]["lr"]
    key=a["selected"]
    ids=key["fit_ids"]
    arr=p.np.load(p.check(a["input_matrix"]),mmap_mode="r")
    x=p.np.asarray(arr[[int(labels[i]["row_index"]) for i in ids]],dtype=p.np.float64)
    y=p.np.asarray([int(labels[i]["label"]) for i in ids])
    assert x.shape==(len(ids),1280) and p.np.isfinite(x).all()
    orig=_logistic.optimize.minimize
    report={}
    def call(fun,x0,*args,**kwargs):
        options=kwargs["options"]
        assert kwargs["method"]=="L-BFGS-B" and kwargs["jac"] is True
        assert options["maxiter"]==20000 and "maxfun" not in options
        assert all(options[k]==a["prior_options"][k] for k in ("maxls","gtol","ftol"))
        assert p.np.all(x0==0)
        report.update(initialization="all zero", initial_parameter_count=int(x0.size))
        kwargs["options"]=dict(options,maxiter=100000,maxfun=500000)
        start=perf_counter()
        res=orig(fun,x0,*args,**kwargs)
        finite = bool(p.np.isfinite(res.x).all() and p.np.isfinite(res.jac).all() and p.np.isfinite(res.fun))
        report.update(success=bool(res.success),status=int(res.status),message=str(res.message),
                      iterations=int(res.nit),function_evaluations=int(res.nfev),
                      gradient_evaluations=int(res.njev),objective=float(res.fun) if p.np.isfinite(res.fun) else None,
                      gradient_inf_norm=float(p.np.linalg.norm(res.jac,ord=p.np.inf)) if finite else None,
                      gradient_l2_norm=float(p.np.linalg.norm(res.jac)) if finite else None,
                      finite_solver_output=finite,optimizer_seconds=perf_counter()-start)
        parent.atomic(OUT/"optimization_diagnostics.json",dict(amendment_sha256=digest,**report))
        return res
    with (OUT/"fit_started.json").open("x",encoding="utf-8") as file:
        json.dump(dict(amendment_sha256=digest,started_at=datetime.now().astimezone().isoformat()),file)
    start=perf_counter()
    model=p.Pipeline([("scaler",p.StandardScaler()),("estimator",p.candidate_estimator("lr",key["candidate"],y))])
    with warnings.catch_warnings(record=True) as caught, p.threadpool_limits(1,user_api="blas"), patch.object(_logistic.optimize,"minimize",call):
        warnings.simplefilter("always")
        model.fit(x,y)
    est=model.named_steps["estimator"]
    finite=bool(p.np.isfinite(est.coef_).all() and p.np.isfinite(est.intercept_).all())
    valid=report["success"] and report["status"]==0 and report["finite_solver_output"] and finite and not any(
        issubclass(w.category,p.ConvergenceWarning) for w in caught)
    if valid:
        p.joblib.dump(model,OUT/"diagnostic_model.joblib",compress=1)
    result=dict(amendment_sha256=digest,outer=key["outer"],inner=key["inner"],candidate=key["candidate"],
                valid=valid,fit_seconds=perf_counter()-start,training_rows=len(ids),finite_coefficients=finite,
                warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught],**report)
    result["artifacts"]=[p.ref(OUT/"optimization_diagnostics.json")]
    if valid:
        result["artifacts"].append(p.ref(OUT/"diagnostic_model.joblib"))
    parent.atomic(OUT/"single_fit_result.json",result)
    previous=key["solver_record"]
    text=["# Diagnostic recommendation","",
          f"The single training fit {'passed' if valid else 'failed'} at {report['iterations']:,} iterations "
          f"and {report['function_evaluations']:,} function evaluations in {result['fit_seconds']/60:.1f} minutes. "
          f"The previous attempt stopped at {previous['iterations']:,} iterations. "
          f"The solver returned {report['message']}.",""]
    if valid:
        text.append("The larger budget is numerically viable for this partition only. "
                    f"At this fit's timing, four equally costly fits would total {4*result['fit_seconds']/60:.1f} worker-minutes. "
                    f"Replicating this cost for 384 inner fits plus four refits would total {388*result['fit_seconds']/3600:.1f} worker-hours. "
                    "These are planning scenarios. Lower-C and PCA fits have often been cheaper, while other high-C fits may take longer. "
                    "Any full-search plan should separately validate exact lineage and compatibility before reusing saved fits.")
    else:
        text.append("Keep the original aggregate and its explicit missing result. "
                    "If completing the benchmark is necessary, predeclare and independently validate an alternative solver for the same objective on training-only fits before using it.")
    text.append("No other fits were scheduled.")
    (OUT/"recommendation.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print(dict(valid=valid,**report),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("action",choices=["lock","run"])
    globals()[arg.parse_args().action]()
