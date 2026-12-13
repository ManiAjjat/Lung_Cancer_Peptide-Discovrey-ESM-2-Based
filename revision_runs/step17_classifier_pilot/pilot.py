"""Lock before fitting, then run and audit only the grouped lung outer fold 1."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
import csv
from hashlib import file_digest
import importlib.metadata as metadata
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter
import traceback
import warnings

os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path[:0]=[str(ROOT/"revision_protocol"),str(ROOT/"revision_runs/step06_svm_pilot")]

import joblib
import numpy as np
import psutil
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from audited_svm_workflow import Candidate, Event, _check_splits, _new_sigmoid, evaluation_counts, fit_grouped_svm
from prediction_routing import Assignment, Prediction, evaluate, tuning_average_precision, validate_batch

MANIFEST=ROOT/"revision_embeddings/feature_release_v2/feature_manifest_v2.json"
CONFIG=OUT/"classifier_pilot_config_v1.json"
CLASSES=("lr","svm","rf","xgb")
REPS=("traditional","esm2","protbert","progen2")
SEED=2026
LABEL="ONE-FOLD PILOT ONLY"


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path,value,mode="w"):
    with path.open(mode,encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def append(path,value):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,allow_nan=False)+"\n")


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ref(path):
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path))


def check(item):
    path=ROOT/item["path"]
    assert sha(path)==item["sha256"],path
    return path


def runtime():
    return dict(executable=sys.executable,python=sys.version,platform=sys.platform,
        packages={name:metadata.version(name) for name in ("scikit-learn","xgboost","numpy","scipy","joblib","psutil","threadpoolctl")},
        workers=4,threads=dict(blas=1,openmp=2,forest=2,xgboost=2),seed=SEED,device="cpu")


def ordered():
    axes={
        "lr":dict(C=[.001,.01,.1,1,10,100,1000,10000],pca_variance=[None,.90,.95]),
        "svm":dict(C=[.1,1,10,100],gamma=["scale","auto"],pca_variance=[None,.90,.95]),
        "rf":dict(max_depth=[None,10,30],min_samples_leaf=[1,2,5,10],max_features=["sqrt",.5]),
        "xgb":dict(max_depth=[2,3,5],learning_rate=[.03,.1],n_estimators=[200,500],colsample_bytree=[.6,1.0]),
    }
    results={}
    for name, dimensions in axes.items():
        settings=[dict(zip(dimensions,choice)) for choice in product(*dimensions.values())]
        assert len(settings)==len({json.dumps(x,sort_keys=True) for x in settings})==24
        results[name]=[dict(name=f"{name}_{i:02d}",**s) for i,s in enumerate(settings,1)]
    prior=load(ROOT/"revision_runs/step06_svm_pilot/pilot_config_v1.json")["ordered_candidates"]
    assert [{k:v for k,v in r.items() if k!="name"} for r in prior]==[
        {k:v for k,v in r.items() if k!="name"} for r in results["svm"]]
    return results


def defaults():
    return dict(lr=LogisticRegression(solver="lbfgs",l1_ratio=0.0,class_weight="balanced",
                    random_state=SEED,fit_intercept=True,max_iter=20000,tol=1e-6).get_params(),
          svm=SVC(kernel="rbf",class_weight="balanced").get_params(),
          rf=RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=SEED,n_jobs=2).get_params(),
          xgb=XGBClassifier(objective="binary:logistic",tree_method="hist",device="cpu",subsample=.8,
                            random_state=SEED,n_jobs=2,base_score=.5,eval_metric="logloss",
                            sampling_method="uniform",validate_parameters=True,verbosity=0).get_params() | {"missing":"NaN"})


def lock():
    m=load(MANIFEST)
    assert m["status"]=="ready_for_classifier_evaluation"
    lung,=[r for r in m["tasks"] if r["task"]=="lung"]
    selected=[lung[k] for k in ("dataset","grouped_assignments","mapping")]+list(lung["matrices"].values())
    for row in selected:
        check(row)
    sources=[MANIFEST,Path(__file__),ROOT/"revision_protocol/prediction_routing.py",
             ROOT/"revision_protocol/svm_workflow.py",ROOT/"revision_runs/step06_svm_pilot/audited_svm_workflow.py",
             ROOT/"revision_runs/step06_svm_pilot/pilot_config_v1.json"]
    conf=dict(version=1,locked_at=datetime.now().astimezone().isoformat(),scope=LABEL,
        task="lung",outer_fold=1,inner_folds=[1,2,3,4],representations=list(REPS),runtime=runtime(),
        sources=[ref(p) for p in sources],lung_inputs=lung,grids=ordered(),estimator_defaults=defaults(),
        preprocessing=dict(scaler=StandardScaler().get_params(),pca=PCA(svd_solver="full").get_params(),
                           applied_to=["lr","svm"],fitted_only_on_current_fit_partition=True),
        class_weights="Balanced estimator weights on fit labels for LR/SVM/RF; XGBoost fit-local negatives/positives.",
        svm_sigmoid=dict(estimator=_new_sigmoid().get_params(),
                         fitting="Selected configuration's family-excluding inner OOF margins, outer-train only.",
                         checks="Finite nonconstant margins; convergence and strictly positive slope."),
        selection="First exact tie wins. Mean of four inner-fold AP scores. Raw margin for SVM, class-1 probability otherwise.",
        threshold=0.5,xgboost_no_early_stopping=True,
        computation_note="Equal candidate counts provide matched search opportunities, with distinct compute costs and no claim of universally optimal tuning.")
    save(CONFIG,conf,"x")
    (OUT/"classifier_pilot_config_v1.sha256").write_text(sha(CONFIG)+"\n")
    print("Locked",sha(CONFIG),flush=True)


def verified_config():
    conf=load(CONFIG)
    assert sha(CONFIG)==(OUT/"classifier_pilot_config_v1.sha256").read_text().strip()
    assert conf["runtime"]==runtime() and conf["grids"]==ordered() and conf["estimator_defaults"]==defaults()
    for r in conf["sources"]: check(r)
    return conf


def get_inputs(conf, rep):
    lung=conf["lung_inputs"]
    original=read(check(lung["dataset"]))
    mapping=read(check(lung["mapping"]))
    fold_rows=[r for r in read(check(lung["grouped_assignments"])) if r["analysis"]=="benchmark"]
    arr=np.load(check(lung["matrices"][rep]),allow_pickle=False)
    assert arr.shape==(901,dict(traditional=32,esm2=1280,protbert=1024,progen2=1024)[rep])
    assert np.isfinite(arr).all()
    labels={r["peptide_id"]:r for r in mapping}
    assert len(original)==len(labels)==901
    feat={}
    for i,(a,b) in enumerate(zip(original,mapping,strict=True)):
        assert a["ID"]==b["peptide_id"] and a["sequence"]==b["sequence"] and int(b["row_index"])==i
        assert str(int(a["class"] in {"very active","mod. active"}))==b["label"]
        feat[b["peptide_id"]]=arr[i]
    outer=[r for r in fold_rows if r["role"]=="outer_test"]
    assert len(outer)==len({r["peptide_id"] for r in outer})==901
    roster=[Assignment(r["peptide_id"],int(r["label"]),r["sequence_group"],int(r["outer_fold"])) for r in outer]
    frozen={r.peptide_id:r for r in roster}
    subset=[r for r in fold_rows if r["outer_fold"]=="1"]
    assert len(subset)==len({r["peptide_id"] for r in subset})==901
    for a in subset:
        pid=a["peptide_id"]
        assert (int(labels[pid]["label"]),a["sequence_group"],int(a["label"]))==(
            frozen[pid].label,frozen[pid].group,frozen[pid].label)
        assert (a["role"]=="outer_test")== (frozen[pid].fold==1)
        labels[pid]["label_provenance"]=a["label_provenance"]
    inner={r["peptide_id"]:int(r["inner_validation_fold"]) for r in subset if r["role"]=="inner"}
    assert len(inner)==698 and set(inner.values())=={1,2,3,4}
    assert Counter(labels[i]["label_provenance"] for i in set(labels)-set(inner))=={
        "active":19,"experimental":34,"virtual":150}
    return feat,roster,inner,labels


def positive(estimator, x):
    classes=np.flatnonzero(np.asarray(estimator.classes_)==1)
    if len(classes)!=1:
        raise ValueError("Expected exactly one class-1 probability column")
    return estimator.predict_proba(x)[:,classes[0]]


def candidate_estimator(name, candidate, y):
    params=defaults()[name]
    params.update({k:v for k,v in candidate.items() if k not in {"name","pca_variance"}})
    if name=="xgb":
        params["scale_pos_weight"]=int((y==0).sum())/int((y==1).sum())
        params["missing"]=np.nan
    return {"lr":LogisticRegression,"rf":RandomForestClassifier,"xgb":XGBClassifier}[name](**params)


def fit_native(name,features,assignments,inner,candidates,record,checkpoint):
    roster,train,test,splits=_check_splits(features,assignments,1,inner)
    inner_assign=[Assignment(i,roster[i].label,roster[i].group,inner[i]) for i in train]
    def fit_predict(c,fold,fit,score):
        x=np.asarray([features[i] for i in fit],dtype=np.float64 if name=="lr" else np.float32)
        y=np.asarray([roster[i].label for i in fit])
        counts=np.bincount(y,minlength=2)
        z=np.asarray([features[i] for i in score],dtype=x.dtype)
        est=candidate_estimator(name,c,y)
        steps=[]
        if name=="lr":
            record(Event("scaler.fit",1,fold,c["name"],fit))
            steps.append(("scaler",StandardScaler()))
            if c["pca_variance"] is not None:
                record(Event("pca.fit",1,fold,c["name"],fit))
                steps.append(("pca",PCA(n_components=c["pca_variance"],svd_solver="full")))
        steps.append(("estimator",est))
        pipeline=Pipeline(steps)
        record(Event("estimator.fit",1,fold,c["name"],fit))
        start=perf_counter()
        pipeline.fit(x,y)
        diag=dict(candidate=c["name"],inner_fold=fold,fit_count=len(fit),n0=int(counts[0]),n1=int(counts[1]),
                  seconds=perf_counter()-start,dimensions=int(pipeline.named_steps["pca"].n_components_) if "pca" in pipeline.named_steps else x.shape[1],
                  class_weight={str(i):len(fit)/(2*int(counts[i])) for i in (0,1)} if name!="xgb" else None,
                  scale_pos_weight=est.get_params().get("scale_pos_weight") if name=="xgb" else None,
                  iterations=est.n_iter_.tolist() if name=="lr" else None)
        if name=="lr":
            scaler=pipeline.named_steps["scaler"]
            assert np.allclose(scaler.mean_,x.mean(axis=0)) and scaler.n_samples_seen_==len(fit)
            if "pca" in pipeline.named_steps:
                assert pipeline.named_steps["pca"].n_samples_==len(fit)
            assert est.class_weight=="balanced"
        if name=="rf":
            assert est.class_weight=="balanced"
        if name=="xgb":
            assert diag["scale_pos_weight"]==counts[0]/counts[1]
        checkpoint("fit_diagnostics",diag)
        if name=="lr" and max(diag["iterations"])>=est.max_iter:
            raise RuntimeError("Logistic regression reached the iteration limit")
        record(Event("estimator.predict_proba",1,fold,c["name"],score))
        return pipeline,positive(pipeline,z)
    scores=[]
    for candidate in candidates:
        tuning=[]
        for fold,fit,val in splits:
            _,probs=fit_predict(candidate,fold,fit,val)
            rows=[Prediction(i,roster[i].label,fold,float(p)) for i,p in zip(val,probs,strict=True)]
            vb=validate_batch([Assignment(i,roster[i].label,roster[i].group,fold) for i in val],
                              rows,svm=False,grouped=True,tuning=True)
            checkpoint("inner_fold_score",dict(candidate=candidate["name"],fold=fold,
                                               average_precision=tuning_average_precision(vb)[fold].value))
            tuning.extend(rows)
        score=tuning_average_precision(validate_batch(inner_assign,tuning,svm=False,grouped=True,tuning=True))
        scalar=mean(v.value for v in score.values())
        scores.append(scalar)
        checkpoint("tuning_candidate",dict(configuration=candidate,fold_average_precision={f:asdict(v) for f,v in score.items()},
                                           mean_average_precision=scalar))
    selected=candidates[max(range(len(scores)),key=scores.__getitem__)]
    checkpoint("selected_configuration",selected)
    model,p=fit_predict(selected,None,train,test)
    rows=[Prediction(i,roster[i].label,1,float(z)) for i,z in zip(test,p,strict=True)]
    return selected,model,validate_batch([roster[i] for i in test],rows,svm=False,grouped=True)


def focus(conf):
    # Tiny two-fold exercise with unequal fit class counts and duplicated effective candidates for tie isolation.
    rng=np.random.default_rng(SEED)
    ids=[f"T{i:02}" for i in range(28)]
    x={i:rng.normal(size=5) for i in ids}
    roster=[Assignment(i,int(n%5 in (0,1)),i,2 if n<20 else 1) for n,i in enumerate(ids)]
    altered=[replace(r,label=1-r.label) if r.fold==1 else r for r in roster]
    inner={i:1 if j<9 else 2 for j,i in enumerate(ids[:20])}
    findings=[]
    class Swapped:
        classes_=np.array([1,0])
        def predict_proba(self, x):
            return np.tile([.72,.28],(len(x),1))
    assert np.array_equal(positive(Swapped(),np.zeros((2,3))),[.72,.72])
    for name in ("lr","rf","xgb"):
        first=next(c for c in conf["grids"][name] if c.get("pca_variance")==.90) if name=="lr" else conf["grids"][name][0]
        candidates=[first,dict(first,name="exact_tie")]
        results=[]
        for assignments in (roster,altered):
            recorded=[]
            diagnostics=[]
            def checkpoint(stage,payload):
                if stage=="fit_diagnostics":
                    diagnostics.append(payload)
            with threadpool_limits(1,user_api="blas"):
                choice,model,batch=fit_native(name,x,assignments,inner,candidates,recorded.append,checkpoint)
            assert choice==first
            assert all(set(r.ids)<=inner.keys() for r in recorded if r.stage.endswith(".fit"))
            assert len(diagnostics)==5
            weights=[d["scale_pos_weight"] if name=="xgb" else d["class_weight"]["1"] for d in diagnostics]
            assert len(set(weights))>1
            results.append(([r.probability for r in batch.predictions],recorded,
                           [{k:v for k,v in d.items() if k!="seconds"} for d in diagnostics]))
        assert results[0]==results[1]
        findings.append(dict(classifier=name,outer_label_flip_same_selection_probabilities_and_lineage=True,
                             fold_local_weights=True,fold_local_transforms=True,exact_tie_first=True,class1_extraction=True))
    save(OUT/"focused_checks.json",findings)
    print("Focused isolation checks passed for LR, RF and XGBoost.",flush=True)


def summary(batch):
    folds, probability=evaluate(batch)
    counts, pooled=evaluation_counts(batch)
    return dict(scope=LABEL,outer_counts=asdict(counts[1]),outer_metrics={k:asdict(v) for k,v in folds[1].items()},
                probability_ranking={k:asdict(v) for k,v in probability.items() if k in {"average_precision","auroc"}})


def combo(name,rep,conf):
    dest=OUT/name/rep
    dest.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    events=Counter()
    last={}
    results=[]
    warning_count=0
    try:
        feat,roster,inner,labels=get_inputs(conf,rep)
        by_id,train,test,splits=_check_splits(feat,roster,1,inner)
        validation={fold:set(val) for fold,_,val in splits}
        training={fold:set(ids) for fold,ids,_ in splits}
        def record(e):
            is_score=e.stage.endswith((".score","decision_function","predict_proba"))
            allowed=(set(test) if is_score else set(train)) if e.inner_fold is None else (
                    validation[e.inner_fold] if is_score else training[e.inner_fold])
            assert set(e.ids)==allowed and len(e.ids)==len(allowed) and e.outer_fold==1
            events[e.stage]+=1
            last.update(stage=e.stage,candidate=e.configuration,inner_fold=e.inner_fold)
            if e.stage.endswith(".fit"):
                data=asdict(e)
                data.update(n1=sum(by_id[i].label for i in e.ids),
                            n0=sum(1-by_id[i].label for i in e.ids))
                append(dest/"fit_lineage.jsonl",data)
        def checkpoint(stage,value):
            if stage=="tuning_candidate":
                results.append(value)
            append(dest/f"{stage}.jsonl",dict(scope=LABEL,**value) if isinstance(value,dict) else value)
        def warn(message,category,filename,lineno,file=None,line=None):
            nonlocal warning_count
            warning_count+=1
            append(dest/"warnings.jsonl",dict(category=category.__name__,message=str(message),file=filename,line=lineno,**last))
            if issubclass(category,ConvergenceWarning):
                raise RuntimeError(f"Convergence warning at {last}: {message}")
        (dest/"warnings.jsonl").touch()
        with warnings.catch_warnings(), threadpool_limits(1,user_api="blas"):
            warnings.simplefilter("always")
            warnings.showwarning=warn
            if name=="svm":
                result=fit_grouped_svm(feat,roster,outer_fold=1,inner_folds=inner,
                                        candidates=[Candidate(**r) for r in conf["grids"][name]],
                                        on_event=record,on_checkpoint=checkpoint)
                selected=asdict(result.selected)
                model=dict(scaler=result.scaler,pca=result.pca,svm=result.svm,calibrator=result.calibrator)
                batch=result.batch
                assert result.svm.fit_status_==0 and len(result.calibration_rows)==len(train)
                assert {r.peptide_id:r.fold for r in result.calibration_rows}==inner
                assert events["svm.fit"]==97 and events["scaler.fit"]==97 and events["sigmoid.fit"]==1
                dims=result.pca.n_components_ if result.pca is not None else len(next(iter(feat.values())))
                diagnostics=dict(slope=float(result.calibrator.coef_[0,0]),intercept=float(result.calibrator.intercept_[0]),
                                 iterations=result.calibrator.n_iter_.tolist(),oof_rows=len(result.calibration_rows))
            else:
                selected,model,batch=fit_native(name,feat,roster,inner,conf["grids"][name],record,checkpoint)
                assert events["estimator.fit"]==97
                dims=model.named_steps["pca"].n_components_ if "pca" in model.named_steps else len(next(iter(feat.values())))
                estimator=model.named_steps["estimator"]
                diagnostics=dict(iterations=estimator.n_iter_.tolist()) if name=="lr" else {}
                if name=="xgb":
                    (dest/"xgboost_effective_booster.json").write_text(estimator.get_booster().save_config(),encoding="utf-8")
        assert len(results)==24 and selected["name"]==max(results,key=lambda r:r["mean_average_precision"])["configuration"]["name"]
        predicted=[dict(scope=LABEL,**asdict(p),sequence=labels[p.peptide_id]["sequence"],
                        label_provenance=labels[p.peptide_id]["label_provenance"],sequence_group=by_id[p.peptide_id].group,
                        threshold=.5,prediction=int(p.probability>=.5),configuration=selected["name"])
                   for p in batch.predictions]
        write(dest/"outer_predictions.csv",predicted)
        report=summary(batch)
        save(dest/"metrics.json",report)
        saved=read(dest/"outer_predictions.csv")
        assert [r["peptide_id"] for r in saved]==list(test)
        assert all(int(r["prediction"])==int(float(r["probability"])>=.5) and float(r["threshold"])==.5 for r in saved)
        verified=validate_batch([by_id[i] for i in test],[
            Prediction(r["peptide_id"],int(r["label"]),int(r["fold"]),float(r["probability"]),
                       float(r["decision_score"]) if r["decision_score"] else None) for r in saved],svm=name=="svm",grouped=True)
        assert report==summary(verified)
        joblib.dump(dict(pipeline=model,selected=selected,config_sha256=sha(CONFIG)),dest/"fitted_model.joblib",compress=1)
        record_out=dict(status="accepted",scope=LABEL,selected=selected,dimensions=int(dims),
                        diagnostics=diagnostics,inner_candidates=len(results),fit_counts=dict(events),
                        test_id_sha256=__import__("hashlib").sha256("\n".join(test).encode()).hexdigest(),
                        exact_metric_reproduction=True,warning_count=warning_count)
    except Exception:
        record_out=dict(status="failed",scope=LABEL,checkpoint=last,completed_candidates=len(results),
                        fit_counts=dict(events),warning_count=warning_count,traceback=traceback.format_exc())
    mem=psutil.Process().memory_info()
    record_out.update(elapsed_seconds=perf_counter()-start,peak_working_set_bytes=getattr(mem,"peak_wset",mem.rss))
    save(dest/"status.json",record_out)
    print(name,rep,record_out["status"],f"{record_out['elapsed_seconds']:.1f}s",flush=True)
    return int(record_out["status"]!="accepted")


def run_all(conf):
    focus(conf)
    start=perf_counter()
    pairs=list(product(CLASSES,REPS))
    def worker(pair):
        name,rep=pair
        path=OUT/name/rep
        if (path/"status.json").exists():
            return
        assert not path.exists(),f"Incomplete prior combination, preserve its files before a versioned recovery: {path}"
        with (OUT/f"{name}_{rep}.worker.log").open("w",encoding="utf-8") as log:
            subprocess.run([sys.executable,str(Path(__file__)),"combo",name,rep],stdout=log,stderr=subprocess.STDOUT,check=False)
        print(name,rep,load(path/"status.json")["status"],flush=True)
    with ThreadPoolExecutor(max_workers=conf["runtime"]["workers"]) as pool:
        list(pool.map(worker,pairs))
    statuses=[load(OUT/c/r/"status.json") for c,r in pairs]
    totals=Counter(s["status"] for s in statuses)
    accepted={s["test_id_sha256"] for s in statuses if s["status"]=="accepted"}
    assert len(accepted)<=1
    save(OUT/"execution_receipt.json",dict(scope=LABEL,counts=totals,unique_test_id_hashes=sorted(accepted),
                                           last_session_seconds=perf_counter()-start,config_sha256=sha(CONFIG)))
    print(totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["lock","run","combo"])
    p.add_argument("classifier",nargs="?",choices=CLASSES)
    p.add_argument("representation",nargs="?",choices=REPS)
    args=p.parse_args()
    if args.action=="lock":
        lock()
    elif args.action=="run":
        run_all(verified_config())
    else:
        sys.exit(combo(args.classifier,args.representation,verified_config()))

