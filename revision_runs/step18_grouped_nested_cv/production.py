"""Run the frozen grouped benchmark using the Step 17 fit workflows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "step17_classifier_pilot"))
import pilot as p

MANIFEST = OUT / "production_run_manifest.json"
FOLDS = range(1, 6)
INNER = {1, 2, 3, 4}
WIDTH = dict(traditional=32, esm2=1280, protbert=1024, progen2=1024)


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    p.save(tmp, value)
    os.replace(tmp, path)


@lru_cache(maxsize=10)
def dataset(task):
    name = task["task"] if isinstance(task, dict) else task
    item = next(x for x in p.load(p.MANIFEST)["tasks"] if x["task"] == name)
    original = p.read(p.check(item["dataset"]))
    mapping = p.read(p.check(item["mapping"]))
    ids = {}
    for i, (a, b) in enumerate(zip(original, mapping, strict=True)):
        lung = name == "lung"
        pid = a["ID" if lung else "benchmark_id"]
        label = int(a["class"] in {"very active", "mod. active"}) if lung else int(a["label"])
        assert (pid, a["sequence"], label, i, name) == (
            b["peptide_id"], b["sequence"], int(b["label"]), int(b["row_index"]), b["task"])
        assert pid not in ids
        ids[pid] = dict(b, label_provenance=b["label_evidence"] or "published_hc50_label")
    assert len(ids) == item["rows"] == len({v["sequence"] for v in ids.values()})
    outer = {}
    parts = {f: {} for f in FOLDS}
    roles = {f: set() for f in FOLDS}
    for row in p.read(p.check(item["grouped_assignments"])):
        lung = name == "lung"
        if lung and row["analysis"] != "benchmark":
            continue
        f = int(row["outer_fold"])
        pid = row["peptide_id" if lung else "benchmark_id"]
        group = row["sequence_group" if lung else "family_080"]
        label = int(ids[pid]["label"])
        role = row["role" if lung else "outer_role"]
        assert role in ({"inner", "outer_test"} if lung else {"train", "test"})
        assert pid not in roles[f]
        roles[f].add(pid)
        if lung:
            assert int(row["label"]) == label
            ids[pid]["label_provenance"] = row["label_provenance"]
        else:
            assert ids[pid]["family_080"] == group
        if role in {"outer_test", "test"}:
            assert pid not in outer
            outer[pid] = p.Assignment(pid, label, group, f)
        else:
            parts[f][pid] = int(row["inner_validation_fold"])
    assert outer.keys() == ids.keys()
    roster = list(outer.values())
    for f in FOLDS:
        assert roles[f] == ids.keys()
        assert set(parts[f]) == {r.peptide_id for r in roster if r.fold != f}
        assert set(parts[f].values()) == INNER
        p._check_splits(ids, roster, f, parts[f])
    return item, ids, roster, parts


def jobs(m):
    for item in m["tasks"]:
        for f, c, r in product(FOLDS, p.CLASSES, p.REPS):
            yield item["task"], f, c, r


def folder(key):
    task, f, c, r = key
    return OUT / "combinations" / task / str(f) / c / r


def pilot_files():
    index = p.OUT / "sha256_manifest.csv"
    refs = {row["file"]: dict(path=(p.OUT / row["file"]).relative_to(p.ROOT).as_posix(),
                             sha256=row["sha256"]) for row in p.read(index)}
    required = ("status.json", "outer_predictions.csv", "metrics.json", "fitted_model.joblib",
                "fit_lineage.jsonl", "tuning_candidate.jsonl", "warnings.jsonl")
    for c, r in product(p.CLASSES, p.REPS):
        base = f"{c}/{r}/"
        files = [x for k, x in refs.items() if k.startswith(base)]
        for file in required:
            assert base + file in refs
        for file in files:
            p.check(file)
        assert p.load(p.OUT / base / "status.json")["status"] == "accepted"
        yield f"{c}/{r}", files


def lock():
    conf = p.verified_config()
    release = p.load(p.MANIFEST)
    tasks = sorted(release["tasks"], key=lambda item: item["rows"])
    assert len(tasks) == 10 and sum(t["rows"] for t in tasks) == 29333
    for task in tasks:
        dataset(task["task"])
        for rep, ref in task["matrices"].items():
            a = p.np.load(p.check(ref), mmap_mode="r", allow_pickle=False)
            assert a.shape == (task["rows"], WIDTH[rep]) and p.np.isfinite(a).all()
    assert conf["lung_inputs"] == next(t for t in tasks if t["task"] == "lung")
    assert conf["threshold"] == .5 and conf["outer_fold"] == 1 and set(conf["inner_folds"]) == INNER
    for artifact in ("execution_receipt.json", "focused_checks.json"):
        assert (p.OUT / artifact).exists()
    assert p.load(p.OUT / "execution_receipt.json")["config_sha256"] == p.sha(p.CONFIG)
    m = dict(version=1, scope="Ten-task grouped nested CV", tasks=tasks, outer_folds=list(FOLDS),
             inner_folds=sorted(INNER), expected_combinations=800, planned_candidate_fits=76800,
             classifier_config=p.ref(p.CONFIG), sources=conf["sources"] + [
                 p.ref(Path(__file__)), p.ref(OUT / "aggregate.py"),
                 p.ref(p.OUT / "sha256_manifest.csv"), p.ref(p.OUT / "execution_receipt.json")],
             specs=dict(grids=conf["grids"], selection=conf["selection"], threshold=.5,
                        runtime=conf["runtime"], production_workers_max=8),
             reused_lung_fold1=dict(pilot_files()),
             scope_limits="Grouped only. No stratified comparison, measured-only sensitivity, or ESM-2 variation assessment.",
             qc_exceptions=release.get("qc_exceptions", release.get("unresolved_qc_exceptions", [])),
             execution="Fold-number adapter for unchanged Step 17 fitting functions. CPU with up to 8 workers, 1 BLAS thread and 2 estimator threads each.")
    assert len(list(jobs(m))) == 800
    p.save(MANIFEST, m, "x")
    (OUT / "production_run_manifest.sha256").write_text(p.sha(MANIFEST) + "\n")
    print("Production lock", p.sha(MANIFEST), flush=True)


def verify_inputs(deep=False):
    assert p.sha(MANIFEST) == (OUT / "production_run_manifest.sha256").read_text().strip()
    m = p.load(MANIFEST)
    p.check(m["classifier_config"])
    for row in m["sources"]:
        p.check(row)
    if deep:
        for item in m["tasks"]:
            for row in [item["dataset"], item["grouped_assignments"], item["mapping"], *item["matrices"].values()]:
                p.check(row)
    return m


def finish(dest, stage, status, key):
    status["manifest_sha256"] = p.sha(MANIFEST)
    status["key"] = list(key)
    status["files"] = {file.name: p.sha(file) for file in stage.iterdir() if file.is_file()}
    p.save(stage / "production_receipt.json", status)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(dest)


def execute(key):
    task, f, c, r = key
    m = verify_inputs()
    conf = p.verified_config()
    dest = folder(key)
    assert not dest.exists()
    scratch = OUT / "attempts" / (f"{task}_{f}_{c}_{r}_" + uuid4().hex)
    scratch.mkdir(parents=True)
    item, labels, roster, inner = dataset(task)
    fpath = p.check(item["matrices"][r])
    reuse = task == "lung" and f == 1
    if reuse:
        stage = scratch / c / r
        stage.mkdir(parents=True)
        for ref in m["reused_lung_fold1"][f"{c}/{r}"]:
            source = p.check(ref)
            shutil.copyfile(source, stage / source.name)
    else:
        a = p.np.load(fpath, mmap_mode="r", allow_pickle=False)
        feat = {pid: a[int(row["row_index"])] for pid, row in labels.items()}
        # The audited native workflow expects test fold 1. Renumber the outer
        # roster bijectively for the fit call, then restore canonical IDs below.
        remap = {1: f, f: 1}
        adapted = [replace(row, fold=remap.get(row.fold, row.fold)) for row in roster]
        p.get_inputs = lambda config, rep: (feat, adapted, inner[f], labels)
        p.OUT = scratch
        p.LABEL = "GROUPED NESTED CV"
        p.combo(c, r, conf)
        stage = scratch / c / r
    status = p.load(stage / "status.json")
    status["origin"] = "step17_verified_reuse" if reuse else "production_fit"
    if status["status"] == "accepted":
        raw = p.read(stage / "outer_predictions.csv")
        expected = {q.peptide_id: q for q in roster if q.fold == f}
        assert len(raw) == len(expected) and {q["peptide_id"] for q in raw} == expected.keys()
        for q in raw:
            pid = q["peptide_id"]
            assert int(q["fold"]) == 1
            assert (q["sequence"], q["label_provenance"], q["sequence_group"]) == (
                labels[pid]["sequence"], labels[pid]["label_provenance"], expected[pid].group)
            q.update(task=task, fold=f, scope="GROUPED NESTED CV",
                     feature_sha256=item["matrices"][r]["sha256"], run_manifest_sha256=p.sha(MANIFEST))
        p.write(stage / "production_predictions.csv", raw)
        lineage = stage / "fit_lineage.jsonl"
        with lineage.open(encoding="utf-8") as src, (stage / "production_fit_lineage.jsonl").open("w", encoding="utf-8") as out:
            for line in src:
                record = json.loads(line)
                assert record["outer_fold"] == 1
                record["outer_fold"] = f
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
    finish(dest, stage, status, key)
    scratch.joinpath(c).rmdir()
    scratch.rmdir()


def run(workers):
    m = verify_inputs(deep=True)
    assert 1 <= workers <= 8
    lock_path = OUT / "running.lock"
    with lock_path.open("x") as guard:
        guard.write(str(os.getpid()))
    try:
        def one(key):
            dest = folder(key)
            if dest.exists():
                receipt = p.load(dest / "production_receipt.json")
                assert receipt["manifest_sha256"] == p.sha(MANIFEST) and receipt["key"] == list(key)
                for name, digest in receipt["files"].items():
                    assert p.sha(dest / name) == digest
                return
            task, f, c, r = key
            logs = OUT / "workers" / task
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{f}_{c}_{r}_{uuid4().hex}.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run([sys.executable, __file__, "combo", task, str(f), c, r],
                                      stdout=log, stderr=subprocess.STDOUT, check=False)
            if not dest.exists():
                stage = OUT / "attempts" / uuid4().hex
                stage.mkdir(parents=True)
                shutil.copyfile(log.name, stage / "worker.log")
                finish(dest, stage, dict(status="failed", origin="worker_process", exit_code=proc.returncode), key)
            receipt = p.load(dest / "production_receipt.json")
            print(*key, receipt["status"], receipt["origin"], flush=True)
        all_jobs = list(jobs(m))
        reuse_jobs = [key for key in all_jobs if key[:2] == ("lung", 1)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, reuse_jobs))
            for item in m["tasks"]:
                batch = [key for key in all_jobs if key[0] == item["task"] and key not in reuse_jobs]
                list(pool.map(one, batch))
        verify_inputs(deep=True)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["lock", "run", "combo"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    if args.action == "lock":
        lock()
    elif args.action == "run":
        run(int(args.args[0]) if args.args else 8)
    else:
        task, f, c, r = args.args
        execute((task, int(f), c, r))
