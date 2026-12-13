"""Paired family-cluster uncertainty for frozen grouped predictions."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "revision_runs/step18_grouped_nested_cv"))
import production as original
from production import p
from prediction_routing import _evaluate
import numpy as np

V2 = ROOT / "revision_runs/step21_lr_production_repair/aggregate_v2"
RELEASE = V2 / "results_release_manifest.json"
SPEC = OUT / "uncertainty_spec_v1.json"
METRICS = ("average_precision", "auroc", "mcc", "f1", "brier_score")
SCOPES = ("mean_outer_fold", "pooled_oof")
PAIRS = ((1,0),(2,0),(3,0),(2,1),(3,1),(3,2))
MODELS = list(itertools.product(p.CLASSES,p.REPS))
N = 5000
BATCH = 32
INTERVAL = "Descriptive family-cluster bootstrap intervals conditional on fitted models and fixed OOF predictions."
REASONS = {"0":"defined","1":"requires both true classes","2":"requires both true and both predicted classes",
           "3":"no true or predicted positives"}


def verified():
    r=p.load(RELEASE)
    assert r["version"]==2 and r["checks"]["counts"]=={"accepted":800}
    assert r["checks"]["complete_five_fold_sets"]==160
    assert r["expected_prediction_rows"]==r["checks"]["verified_oof_rows"]==469328
    for ref in r["outputs"] + r["repair_receipts"] + [r[k] for k in ("parent_run","amendment","locked_register")]:
        p.check(ref)
    config=p.verified_config()
    assert config["threshold"]==.5
    m=original.verify_inputs(deep=True)
    assert len(p.read(V2/"completion_register.csv"))==800
    assert all(v["status"]=="accepted" for v in p.read(V2/"completion_register.csv"))
    assert len(list((V2/"oof").glob("*/*.csv")))==160
    return r,m


def lock():
    r,m=verified()
    seed={t["task"]:int.from_bytes(hashlib.sha256(("step22-20261212:"+t["task"]).encode()).digest()[:8],"little")
          for t in m["tasks"]}
    spec=dict(version=1,release=p.ref(RELEASE),script=p.ref(Path(__file__)),rng="NumPy PCG64",
              numpy=np.__version__,seeds=seed,attempts=N,batch_size=BATCH,
              comparisons=[dict(left=p.REPS[l],right=p.REPS[r],family="primary" if i<3 else "secondary")
                           for i,(l,r) in enumerate(PAIRS)],
              primary="Unweighted mean of the five paired outer-fold average precision differences.",
              routing="SVM raw decision margins for within-fold AP and AUROC. All other ranking uses class-1 probabilities. MCC and F1 use the inclusive 0.50 threshold. Brier is mean squared probability error, with lower better.",
              metrics=list(METRICS),scopes=list(SCOPES),
              resampling="For each replicate and fold draw the original number of families uniformly with replacement, represented as multinomial family multiplicities in sorted family order. Apply the same multiplicities across models, retaining full family membership. Pooled uses the concatenated fold weights.",
              invalidity="Undefined on either side in any required fold makes the entire paired mean-fold replicate undefined. Pooled undefinedness evaluated on pooled weights. Store reasons per side and required fold; no replacements.",
              reasons=REASONS,interval=dict(label=INTERVAL,percentiles=[.025,.975],method="linear",minimum_valid=4750),
              replicate_archive="NPZ axes and reason codes in bootstrap_layout.json. Rows 1 to 5000 are all attempted IDs. Per-fold multiplicities are stored alongside the differences.",
              dependencies="Each task evaluated separately. No fitting, cross-task peptide pooling, multiplicity-adjusted inference, or repeated partitions.")
    p.save(SPEC,spec,"x")
    (OUT/"uncertainty_spec_v1.sha256").write_text(p.sha(SPEC)+"\n")
    print("Locked",p.sha(SPEC),flush=True)


def rankings(scores):
    order=np.argsort(-scores,kind="stable")
    starts=np.r_[0,np.flatnonzero(np.diff(scores[order])!=0)+1]
    return order,starts


def ratio(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b!=0)


def evaluate(y,prob,rank,w):
    order,starts=rank
    ordered=w[:,order]
    positive=np.add.reduceat(ordered*y[order],starts,axis=1,dtype=np.int64)
    negative=np.add.reduceat(ordered*(1-y[order]),starts,axis=1,dtype=np.int64)
    cp=np.cumsum(positive,axis=1)
    cn=np.cumsum(negative,axis=1)
    n1,n0=cp[:,-1],cn[:,-1]
    ap=ratio(np.sum(positive*np.divide(cp,cp+cn,out=np.zeros_like(cp,dtype=float),where=cp+cn!=0),axis=1),n1)
    auc=ratio(np.sum(positive*(n0[:,None]-cn+.5*negative),axis=1),n0*n1)
    single=(n1==0)|(n0==0)
    ap[single]=auc[single]=np.nan
    predicted=prob>=.5
    tp=w@(y*predicted)
    fp=w@((1-y)*predicted)
    fn=n1-tp
    tn=n0-fp
    mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn)))
    f1=ratio(2*tp,2*tp+fp+fn)
    brier=np.einsum("ij,j->i",w,(prob-y)**2)/(n0+n1)
    values=np.stack((ap,auc,mcc,f1,brier),axis=-1)
    reasons=np.isnan(values)*np.array([1,1,2,3,0],dtype=np.uint8)
    assert np.array_equal(np.isnan(values),reasons!=0)
    return values,reasons


def data_for(task,release_hash):
    _, labels, roster, _ = original.dataset(task)
    by_id={x.peptide_id:x for x in roster}
    ids=sorted(by_id)
    y=np.array([by_id[i].label for i in ids],dtype=np.int64)
    folds=np.array([by_id[i].fold for i in ids])
    groups=np.array([by_id[i].group for i in ids])
    assert len(set(groups))==sum(len(set(groups[folds==f])) for f in range(1,6))
    probs,margins=[],[]
    for c,r in MODELS:
        rows=p.read(V2/"oof"/task/f"{c}_{r}.csv")
        assert [q["peptide_id"] for q in rows]==ids
        assert all(q["sequence"]==labels[i]["sequence"] and q["sequence_group"]==by_id[i].group
                   and int(q["label"])==by_id[i].label and int(q["fold"])==by_id[i].fold
                   and q["run_manifest_sha256"]==release_hash and q["task"]==task
                   and float(q["threshold"])==.5 and int(q["prediction"])==int(float(q["probability"])>=.5)
                   for i,q in zip(ids,rows,strict=True))
        pr=np.array([float(q["probability"]) for q in rows])
        assert np.isfinite(pr).all() and ((0<=pr)&(pr<=1)).all()
        if c=="svm":
            ma=np.array([float(q["decision_score"]) for q in rows])
            assert np.isfinite(ma).all()
        else:
            assert not any(q["decision_score"] for q in rows)
            ma=pr
        probs.append(pr)
        margins.append(ma)
    return y,folds,groups,probs,margins


def bundled(arrays,path):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file,**arrays)
    os.replace(tmp,path)


def task_run(task,seed,release_hash,central):
    y,folds,groups,probs,margins=data_for(task,release_hash)
    idx=[np.flatnonzero(folds==f) for f in range(1,6)]
    local=[np.unique(groups[j],return_inverse=True) for j in idx]
    g=np.random.Generator(np.random.PCG64(seed))
    draws=[g.multinomial(len(names),np.full(len(names),1/len(names)),size=N).astype(np.uint16)
           for names,_ in local]
    for d,(names,_) in zip(draws,local,strict=True):
        assert np.all(d.sum(axis=1)==len(names))
    order=[[rankings(m[j]) for j in idx]+[rankings(pr)] for m,pr in zip(margins,probs,strict=True)]
    point=np.empty((16,6,5))
    reasons=np.empty((N,16,6,5),dtype=np.uint8)
    aggregate=np.empty((N,16,2,5))
    for model,((classifier,rep),pr,ma) in enumerate(zip(MODELS,probs,margins,strict=True)):
        for slot,j in enumerate(idx+[np.arange(len(y))]):
            point[model,slot],_=evaluate(y[j],pr[j],order[model][slot],np.ones((1,len(j)),dtype=np.int64))
            for metric,value in zip(METRICS,point[model,slot],strict=True):
                expected=central[(task,classifier,rep,str(slot+1) if slot<5 else "pooled",metric)]
                assert (np.isnan(value) if expected is None else np.isclose(value,expected,atol=2e-12,rtol=0))
    for start in range(0,N,BATCH):
        end=min(N,start+BATCH)
        w=np.empty((end-start,len(y)),dtype=np.int64)
        for j,d,(_,inverse) in zip(idx,draws,local,strict=True):
            w[:,j]=d[start:end,inverse]
        for model,(pr,ma) in enumerate(zip(probs,margins,strict=True)):
            values=np.empty((len(w),6,5))
            for slot,j in enumerate(idx+[np.arange(len(y))]):
                values[:,slot],reasons[start:end,model,slot]=evaluate(y[j],pr[j],order[model][slot],w[:,j])
                # Independently check one materialized draw against the established metric routing.
                if start==0:
                    repeated=np.repeat(j,w[0,j])
                    samples=[p.Prediction(str(k),int(y[k]),slot+1,float(pr[k]),float(ma[k])) for k in repeated]
                    check=_evaluate(samples,margins=slot<5 and MODELS[model][0]=="svm")
                    for metric,v,reason in zip(METRICS,values[0,slot],reasons[0,model,slot],strict=True):
                        assert (check[metric].reason==REASONS[str(reason)] if reason else
                                np.isclose(v,check[metric].value,atol=2e-12,rtol=0))
            aggregate[start:end,model,0]=values[:,:5].mean(axis=1)
            aggregate[start:end,model,1]=values[:,5]
    rows=[]
    differences=np.empty((N,4,6,2,5))
    for c,classifier in enumerate(p.CLASSES):
        for pair,(l,r) in enumerate(PAIRS):
            left,right=4*c+l,4*c+r
            d=aggregate[:,left]-aggregate[:,right]
            differences[:,c,pair]=d
            for s,scope in enumerate(SCOPES):
                for q,metric in enumerate(METRICS):
                    lv=point[left,:5,q].mean() if s==0 else point[left,5,q]
                    rv=point[right,:5,q].mean() if s==0 else point[right,5,q]
                    valid=d[:,s,q][np.isfinite(d[:,s,q])]
                    lo,hi=np.quantile(valid,[.025,.975],method="linear") if len(valid)>=4750 else (None,None)
                    rows.append(dict(task=task,classifier=classifier,scope=scope,metric=metric,left=p.REPS[l],
                                     right=p.REPS[r],comparison_family="primary" if pair<3 and s==0 and q==0 else "secondary",
                                     left_estimate=float(lv) if np.isfinite(lv) else None,
                                     right_estimate=float(rv) if np.isfinite(rv) else None,
                                     difference=float(lv-rv) if np.isfinite(lv-rv) else None,
                                     interval_low=lo,interval_high=hi,valid=len(valid),attempted=N,unstable=len(valid)<4750,
                                     n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),families=len(set(groups)),
                                     interval_label=INTERVAL))
    bundled(dict(replicate_id=np.arange(1,N+1),difference=differences,undefined_reason=reasons,
                 **{f"draw_fold_{i+1}":d for i,d in enumerate(draws)},
                 **{f"family_fold_{i+1}":names for i,(names,_) in enumerate(local)}),OUT/f"{task}_bootstrap.npz")
    p.write(OUT/f"{task}_comparisons.csv",rows)
    return rows


def run():
    r,m=verified()
    spec=p.load(SPEC)
    assert p.sha(SPEC)==(OUT/"uncertainty_spec_v1.sha256").read_text().strip()
    p.check(spec["release"])
    p.check(spec["script"])
    central={}
    for file in ("fold_metrics.csv","pooled_oof_metrics.csv"):
        for q in p.read(V2/file):
            if q["metric"] in METRICS:
                central[q["task"],q["classifier"],q["representation"],q.get("outer_fold","pooled"),q["metric"]]=float(q["value"]) if q["value"] else None
    rows=[]
    count=0
    with p.threadpool_limits(1,user_api="blas"):
        for item in m["tasks"]:
            task=item["task"]
            count+=item["rows"]*16
            rows.extend(task_run(task,spec["seeds"][task],r["parent_run"]["sha256"],central))
            print(task,"verified and complete",flush=True)
    assert count==469328 and len(rows)==2400
    for scope in SCOPES:
        p.write(OUT/f"{scope}_paired_comparisons.csv",[q for q in rows if q["scope"]==scope])
    p.write(OUT/"figure_source_primary_ap.csv",[q for q in rows if q["comparison_family"]=="primary"])
    p.save(OUT/"bootstrap_layout.json",dict(differences_axes=["attempt","classifier","comparison","scope","metric"],
           reasons_axes=["attempt","classifier_representation","fold_or_pooled","metric"],models=MODELS,
           classifiers=p.CLASSES,comparisons=spec["comparisons"],scopes=SCOPES,metrics=METRICS,
           fold_or_pooled=[1,2,3,4,5,"pooled"],reasons=REASONS,
           invalid_difference="NaN. Check the two model-side reason arrays for the relevant folds or pooled slot."))
    print("Saved all",len(rows),"comparisons",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["lock","run"])
    globals()[parser.parse_args().action]()
