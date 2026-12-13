"""Run the four remaining searches under the pinned Step 20 optimizer caps."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"step19_lr_convergence_repair"))
import repair as old
from repair import p,parent,_logistic

AMEND=OUT/"production_numerical_amendment.json"
DIAG=OUT.parent/"step20_lr_diagnostic"
KEYS=[k for k in old.KEYS if k[1]!=2]
MAXITER=100000
MAXFUN=500000


def lock():
    old.verify()
    diag=p.load(DIAG/"single_fit_result.json")
    prior=p.load(DIAG/"diagnostic_amendment.json")
    assert diag["valid"] and diag["status"]==0 and diag["amendment_sha256"]==p.sha(DIAG/"diagnostic_amendment.json")
    assert prior["new_options"]["maxiter"]==MAXITER and prior["new_options"]["maxfun"]==MAXFUN
    assert prior["prior_options"]["gtol"]==prior["new_options"]["gtol"]
    for ref in diag["artifacts"]:
        p.check(ref)
    source_paths=[Path(__file__),parent.MANIFEST,p.CONFIG,old.AMENDMENT,
                  old.OUT/"remedy_validation.json",old.OUT/"remedy_validation_pca95.json",
                  DIAG/"diagnostic_amendment.json",DIAG/"single_fit_result.json"]
    prior_receipts=[]
    for key in old.KEYS:
        receipt=old.folder(key)/"production_receipt.json"
        data=p.load(receipt)
        assert data["status"]==("accepted" if key[1]==2 else "failed")
        for name,digest in data["files"].items():
            assert p.sha(receipt.parent/name)==digest
        prior_receipts.append(p.ref(receipt))
    doc=dict(version=1,locked_at=datetime.now().astimezone().isoformat(),scope=KEYS,
             sources=[p.ref(x) for x in source_paths],prior_step19_receipts=prior_receipts,
             effective_options=prior["new_options"],workers=4,threads=p.verified_config()["runtime"]["threads"],
             solver="Same scikit-learn lbfgs using installed SciPy L-BFGS-B. Set public max_iter and pass maxfun through the local optimizer wrapper.",
             reuse="Preserve Step 19 fold 2. Recompute every inner fit and refit for folds 1, 3, 4, 5. Step 20 informs the cap only.",
             success="Every optimizer status zero, finite objective, parameters and gradient, and all unchanged workflow checks.",
             resume="Retain sealed fit receipts. An interrupted fold can restart from the beginning, retaining its unpublished attempt.")
    p.save(AMEND,doc,"x")
    (OUT/"production_numerical_amendment.sha256").write_text(p.sha(AMEND)+"\n")
    print("Locked",p.sha(AMEND),flush=True)


def verified():
    m,_=old.verify()
    a=p.load(AMEND)
    assert p.sha(AMEND)==(OUT/"production_numerical_amendment.sha256").read_text().strip()
    for ref in a["sources"]+a["prior_step19_receipts"]:
        p.check(ref)
    assert a["scope"]==[list(k) for k in KEYS]
    return m,a


def folder(key):
    return OUT/"combinations"/str(key[1])/"lr"/"esm2"


def combo(f):
    m,a=verified()
    key=next(k for k in KEYS if k[1]==f)
    real_finish=parent.finish
    real_estimator=p.candidate_estimator
    real_minimize=_logistic.optimize.minimize
    context={}
    checkpath=lambda: p.OUT/"lr"/"esm2"/"fit_lineage.jsonl"
    def estimator(name,candidate,y):
        context.update(candidate=candidate["name"],n0=int((y==0).sum()),n1=int((y==1).sum()))
        return real_estimator(name,candidate,y).set_params(max_iter=MAXITER)
    def minimize(fun,x0,*args,**kwargs):
        options=kwargs["options"]
        assert kwargs["method"]=="L-BFGS-B" and kwargs["jac"] is True
        assert options["maxiter"]==MAXITER and "maxfun" not in options
        assert all(options[k]==a["effective_options"][k] for k in ("maxls","gtol","ftol"))
        assert p.np.all(x0==0)
        kwargs["options"]=dict(options,maxfun=MAXFUN)
        start=perf_counter()
        res=real_minimize(fun,x0,*args,**kwargs)
        with checkpath().open(encoding="utf-8") as file:
            event=json.loads(list(file)[-1])
        assert event["configuration"]==context["candidate"] and event["stage"]=="estimator.fit"
        finite=bool(p.np.isfinite(res.x).all() and p.np.isfinite(res.jac).all() and p.np.isfinite(res.fun))
        record=dict(**context,outer_fold=f,inner_fold=event["inner_fold"],
                    status=int(res.status),success=bool(res.success),objective=float(res.fun) if finite else None,
                    gradient_inf_norm=float(p.np.linalg.norm(res.jac,ord=p.np.inf)) if finite else None,
                    iterations=int(res.nit),evaluations=int(res.nfev),gradient_evaluations=int(res.njev),
                    message=str(res.message),finite=finite,maxiter=MAXITER,maxfun=MAXFUN,seconds=perf_counter()-start)
        p.append(p.OUT/"lr"/"esm2"/"optimizer.jsonl",record)
        if not res.success or res.status!=0 or not finite or res.nit>=MAXITER or res.nfev>MAXFUN:
            raise RuntimeError(f"L-BFGS-B failed on {event['configuration']}, inner fold {event['inner_fold']}: {res.message}")
        return res
    def finish(dest,stage,status,key):
        status.update(amendment_sha256=p.sha(AMEND),origin="step21_numerical_repair")
        if status["status"]=="accepted":
            records=[json.loads(line) for line in (stage/"optimizer.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(records)==97 and all(r["status"]==0 and r["finite"] for r in records)
        real_finish(dest,stage,status,key)
    with patch.object(parent,"OUT",OUT),patch.object(parent,"folder",folder), \
         patch.object(parent,"verify_inputs",lambda:m),patch.object(parent,"finish",finish), \
         patch.object(p,"candidate_estimator",estimator),patch.object(_logistic.optimize,"minimize",minimize):
        parent.execute(key)


def checked_receipt(key):
    path=folder(key)/"production_receipt.json"
    if not path.exists():
        return None
    r=p.load(path)
    assert r["key"]==list(key) and r["amendment_sha256"]==p.sha(AMEND)
    assert r["manifest_sha256"]==p.sha(parent.MANIFEST)
    for name,digest in r["files"].items():
        assert p.sha(path.parent/name)==digest
    return r


def run():
    _,a=verified()
    lock_path=OUT/"running.lock"
    with lock_path.open("x") as file:
        file.write(str(os.getpid()))
    try:
        def worker(key):
            if checked_receipt(key) is not None:
                return
            with (OUT/f"outer_{key[1]}_{uuid4().hex}.log").open("x",encoding="utf-8") as log:
                proc=subprocess.run([sys.executable,__file__,"combo",str(key[1])],stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode:
                print("Worker interruption",key,proc.returncode,log.name,flush=True)
            else:
                print(key,checked_receipt(key)["status"],flush=True)
        with ThreadPoolExecutor(max_workers=a["workers"]) as pool:
            list(pool.map(worker,KEYS))
    finally:
        lock_path.unlink()


if __name__=="__main__":
    if sys.argv[1]=="combo":
        combo(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
