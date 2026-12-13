"""Lock and run a scoped L-BFGS-B budget amendment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "step18_grouped_nested_cv"))
import production as parent
from production import p
from sklearn.linear_model import _logistic
from scipy.optimize import _lbfgsb_py, _minimize

AMENDMENT = OUT / "numerical_amendment_v1.json"
TOL = dict(objective=1e-12, coefficient=1e-10, decision=1e-10, probability=1e-12)
LIMIT = 100000
KEYS = [("nonfouling", f, "lr", "esm2") for f in parent.FOLDS]


def evidence():
    item, labels, roster, inner = parent.dataset("nonfouling")
    config = p.verified_config()
    evidence = []
    for key in KEYS:
        _, outer, _, _ = key
        path = parent.folder(key)
        receipt = p.load(path / "production_receipt.json")
        assert receipt["status"] == "failed"
        for name, digest in receipt["files"].items():
            assert p.sha(path / name) == digest
        warning = json.loads((path / "warnings.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        event = json.loads((path / "production_fit_lineage.jsonl" if (path / "production_fit_lineage.jsonl").exists()
                            else path / "fit_lineage.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        candidate, = [row for row in config["grids"]["lr"] if row["name"] == warning["candidate"]]
        assert candidate["pca_variance"] is None and event["configuration"] == candidate["name"]
        assert warning["category"] == "ConvergenceWarning" and "EVALUATIONS EXCEEDS LIMIT" in warning["message"]
        _, _, _, splits = p._check_splits(labels, roster, outer, inner[outer])
        f, ids, _ = next(s for s in splits if s[0] == warning["inner_fold"])
        assert f == event["inner_fold"] and list(ids) == event["ids"]
        assert event["n1"] == sum(int(labels[i]["label"]) for i in ids)
        assert event["n0"] == len(ids) - event["n1"]
        evidence.append(dict(outer_fold=outer, inner_fold=f, candidate=candidate, inputs=1280,
                             n0=event["n0"], n1=event["n1"], warning=warning,
                             original_receipt=p.ref(path / "production_receipt.json")))
    return evidence


def lock():
    parent.verify_inputs(deep=True)
    diag = evidence()
    paths = [Path(mod.__file__) for mod in (_logistic, _minimize, _lbfgsb_py)]
    assert inspect.signature(_lbfgsb_py._minimize_lbfgsb).parameters["maxfun"].default == 15000
    config = p.verified_config()
    assert config["estimator_defaults"]["lr"]["max_iter"] == 20000
    assert config["estimator_defaults"]["lr"]["tol"] == 1e-6
    data = dict(version=1, locked_at=datetime.now().astimezone().isoformat(), scope=KEYS,
                original_manifest=p.ref(parent.MANIFEST), original_config=p.ref(p.CONFIG),
                code=p.ref(Path(__file__)), installed_sources={str(path):p.sha(path) for path in paths},
                diagnosis=diag, original_options=dict(maxiter=20000,maxfun=15000,maxls=50,gtol=1e-6,
                                                       ftol=64*p.np.finfo(float).eps),
                amendment=dict(maxfun=LIMIT,maxiter=20000,
                   reason="Raise the function-evaluation cap. The solver, iteration cap, and termination tolerances are unchanged.",
                   implementation="Process-local interception of the existing SciPy minimize call from scikit-learn. Supply only maxfun, preserve all other arguments."),
                validation=dict(tolerances=TOL, panel=[[1,1,"lr_01"],[2,2,"lr_08"],[3,1,"lr_16"]],
                                selection="One previously converged actual inner fit per preprocessing setting, selected by fixed candidate IDs and prefix membership."),
                execution=dict(workers=5, full_research=True, reuse_inner_fits=False),
                success="Require solver status zero and all 24 candidates with four finite inner APs, plus converged refit; one locked amendment only.")
    p.save(AMENDMENT,data,"x")
    (OUT / "numerical_amendment_v1.sha256").write_text(p.sha(AMENDMENT)+"\n")
    lines=["# Logistic-regression convergence diagnosis","",
           "All five Nonfouling ESM-2 failures hit the joint objective/gradient evaluation budget. "
           "The installed scikit-learn L-BFGS-B call passes maxiter=20,000, maxls=50, gtol=1e-6, and "
           "ftol=64 times float64 epsilon. It omits maxfun. SciPy 1.17.1 dispatches with maxfun=15,000 "
           "and returns stop code 502 when the evaluation count exceeds that value at an iteration boundary. "
           "The recorded iteration counts are below 20,000. The original logs record the termination message and iteration counts. "
           "They contain no exact objective evaluation count.","",
           "| Outer | Inner | Candidate | C | PCA | Dimensions | Training negatives | Training positives | Iterations |",
           "|---:|---:|---|---:|---|---:|---:|---:|---:|"]
    for row in diag:
        c=row["candidate"]
        n=row["warning"]["message"].split("after ")[1].split(" ")[0]
        lines.append(f"| {row['outer_fold']} | {row['inner_fold']} | {c['name']} | {c['C']} | None | {row['inputs']} | {row['n0']} | {row['n1']} | {n} |")
    lines.extend(["","The five warnings reported status 1 and the same function/gradient evaluation stop. "
                  "The versioned amendment records the precise runtime source hashes and original receipts."])
    (OUT / "convergence_diagnosis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Locked amendment",p.sha(AMENDMENT),flush=True)


def verify():
    m = parent.verify_inputs(deep=True)
    a = p.load(AMENDMENT)
    assert p.sha(AMENDMENT) == (OUT / "numerical_amendment_v1.sha256").read_text().strip()
    for ref in (a["code"],a["original_config"],a["original_manifest"]):
        p.check(ref)
    for path,digest in a["installed_sources"].items():
        assert p.sha(Path(path)) == digest
    assert evidence() == a["diagnosis"]
    return m,a


@contextmanager
def optimizer(amended, callback):
    minimize = _logistic.optimize.minimize
    def call(fun,x0,*args,**kwargs):
        assert kwargs["method"] == "L-BFGS-B" and kwargs["jac"] is True
        options = kwargs["options"]
        assert options["maxiter"] == 20000 and "maxfun" not in options
        assert options["maxls"] == 50 and options["gtol"] == 1e-6 and options["ftol"] == 64*p.np.finfo(float).eps
        if amended:
            kwargs["options"] = dict(options,maxfun=LIMIT)
        res = minimize(fun,x0,*args,**kwargs)
        callback(dict(status=int(res.status),iterations=int(res.nit),evaluations=int(res.nfev),
                      gradient_evaluations=int(res.njev),objective=float(res.fun),message=str(res.message),
                      maxiter=kwargs["options"]["maxiter"],maxfun=kwargs["options"].get("maxfun",15000)))
        if amended and (res.status != 0 or res.nit >= 20000 or res.nfev > LIMIT):
            raise RuntimeError(f"Amended L-BFGS-B convergence failed: {res.message}")
        return res
    with patch.object(_logistic.optimize,"minimize",call):
        yield


def validate():
    _, a = verify()
    config = p.verified_config()
    item, labels, roster, inner = parent.dataset("nonfouling")
    arr = p.np.load(p.check(item["matrices"]["esm2"]),mmap_mode="r")
    rows = {pid:int(r["row_index"]) for pid,r in labels.items()}
    output=[]
    for outer,fold,name in a["validation"]["panel"]:
        path=parent.folder(("nonfouling",outer,"lr","esm2"))
        prior=[json.loads(line) for line in (path/"fit_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(row["candidate"]==name and row["inner_fold"]==fold for row in prior)
        _,_,_,splits = p._check_splits(labels,roster,outer,inner[outer])
        _,fit,val = next(s for s in splits if s[0]==fold)
        x, z = (p.np.asarray(arr[[rows[i] for i in ids]],dtype=p.np.float64) for ids in (fit,val))
        y = p.np.array([int(labels[i]["label"]) for i in fit])
        c, = [row for row in config["grids"]["lr"] if row["name"]==name]
        steps=[("scaler",p.StandardScaler())]
        if c["pca_variance"] is not None:
            steps.append(("pca",p.PCA(n_components=c["pca_variance"],svd_solver="full")))
        with p.threadpool_limits(1,user_api="blas"), warnings.catch_warnings():
            warnings.simplefilter("error",p.ConvergenceWarning)
            transform=p.Pipeline(steps)
            xf,zf=transform.fit_transform(x,y),transform.transform(z)
            records=[]
            models=[]
            for amend in (False,True):
                with optimizer(amend,records.append):
                    model=p.candidate_estimator("lr",c,y).fit(xf,y)
                models.append(model)
        l,r=models
        maximum=lambda a,b:float(p.np.max(p.np.abs(a-b)))
        differences=dict(objective=abs(records[0]["objective"]-records[1]["objective"]),
                         coefficient=max(maximum(l.coef_,r.coef_),maximum(l.intercept_,r.intercept_)),
                         decision=maximum(l.decision_function(zf),r.decision_function(zf)),
                         probability=maximum(p.positive(l,zf),p.positive(r,zf)))
        assert len(records)==2 and all(r["status"]==0 for r in records)
        assert all(differences[k] <= TOL[k] for k in TOL)
        output.append(dict(outer_fold=outer,inner_fold=fold,candidate=name,counts=[int((y==0).sum()),int((y==1).sum())],
                           transformed_dimensions=xf.shape[1],fit_ids=list(fit),validation_ids=list(val),
                           differences=differences,optimizer=records))
    parent.atomic(OUT/"remedy_validation.json",dict(amendment_sha256=p.sha(AMENDMENT),passed=True,panel=output))
    print("Three original/amended inner-only validation fits passed",flush=True)


def folder(key):
    return OUT/"combinations"/str(key[1])/"lr"/"esm2"


def combo(f):
    m,a=verify()
    validation=p.load(OUT/"remedy_validation.json")
    assert validation["passed"] and validation["amendment_sha256"]==p.sha(AMENDMENT)
    key=KEYS[f-1]
    original_finish=parent.finish
    def finish(dest,stage,status,key):
        status["amendment_sha256"]=p.sha(AMENDMENT)
        status["origin"]="step19_numerical_repair"
        if status["status"]=="accepted":
            records=[json.loads(line) for line in (stage/"optimizer.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(records)==97 and all(record["status"]==0 for record in records)
        original_finish(dest,stage,status,key)
    context={}
    original_candidate=p.candidate_estimator
    def tagged(name,candidate,y):
        context.update(candidate=candidate["name"],n0=int((y==0).sum()),n1=int((y==1).sum()))
        return original_candidate(name,candidate,y)
    def record(value):
        p.append(p.OUT/"lr"/"esm2"/"optimizer.jsonl",dict(**context,**value))
    with patch.object(parent,"OUT",OUT), patch.object(parent,"folder",folder), \
         patch.object(parent,"verify_inputs",lambda:m), patch.object(parent,"finish",finish), \
         patch.object(p,"candidate_estimator",tagged), optimizer(True,record):
        parent.execute(key)


def run():
    verify()
    lock_path=OUT/"running.lock"
    with lock_path.open("x") as file:
        file.write(str(os.getpid()))
    try:
        def worker(key):
            f=key[1]
            dest=folder(key)
            if dest.exists():
                receipt=p.load(dest/"production_receipt.json")
                assert receipt["key"]==list(key) and receipt["amendment_sha256"]==p.sha(AMENDMENT)
                for name,digest in receipt["files"].items():
                    assert p.sha(dest/name)==digest
                return
            with (OUT/f"outer_{f}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log").open("x") as log:
                subprocess.run([sys.executable,__file__,"combo",str(f)],stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker,KEYS))
    finally:
        lock_path.unlink()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["lock","validate","run","combo"])
    parser.add_argument("fold",type=int,nargs="?")
    args=parser.parse_args()
    if args.action=="combo":
        combo(args.fold)
    else:
        globals()[args.action]()
