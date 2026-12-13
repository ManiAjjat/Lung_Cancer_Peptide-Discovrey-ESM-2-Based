"""Independently validate receipts and summarize saved grouped predictions."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations, product
import json
import os
from statistics import mean

import production as run
from production import OUT, MANIFEST, dataset, folder, jobs, p, verify_inputs


def publish(name, rows):
    path = OUT / name
    if rows:
        tmp = path.with_suffix(".tmp")
        p.write(tmp, rows)
        os.replace(tmp, path)


def batch_for(key, dest, manifest):
    task, f, c, r = key
    item, labels, roster, _ = dataset(task)
    expected = [q for q in roster if q.fold == f]
    rows = p.read(dest / "production_predictions.csv")
    for q in rows:
        label = labels[q["peptide_id"]]
        assert q["task"] == task and int(q["fold"]) == f
        assert q["feature_sha256"] == item["matrices"][r]["sha256"]
        assert q["run_manifest_sha256"] == manifest
        assert (q["sequence"], q["label_provenance"]) == (label["sequence"], label["label_provenance"])
        assert q["sequence_group"] == next_assignment[q["peptide_id"]].group
        assert float(q["threshold"]) == .5 and int(q["prediction"]) == int(float(q["probability"]) >= .5)
    batch = p.validate_batch(expected, predictions(rows), svm=c == "svm", grouped=True)
    metrics, pooled = p.evaluate(batch)
    counts, _ = p.evaluation_counts(batch)
    original = p.load(dest / "metrics.json")
    assert original["outer_metrics"] == {k: asdict(v) for k, v in metrics[f].items()}
    assert original["outer_counts"] == asdict(counts[f])
    assert original["probability_ranking"] == {k: asdict(pooled[k]) for k in ("average_precision", "auroc")}
    return rows, metrics[f], counts[f]


def predictions(rows):
    return [p.Prediction(q["peptide_id"], int(q["label"]), int(q["fold"]),
                         float(q["probability"]), float(q["decision_score"]) if q["decision_score"] else None)
            for q in rows]


def metric_rows(key, metric, count):
    return [dict(**key, metric=name, **asdict(value), **asdict(count)) for name, value in metric.items()]


def main(partial):
    global next_assignment
    m = verify_inputs(deep=True)
    digest = p.sha(MANIFEST)
    register, fold_table, pooled_table, descriptive, pairs, strata, matrix = [], [], [], [], [], [], []
    grouped = defaultdict(dict)
    metric_index = {}
    prior_task = None
    for key in jobs(m):
        task, f, c, r = key
        path = folder(key)
        if task != prior_task:
            _, _, roster, _ = dataset(task)
            next_assignment = {q.peptide_id: q for q in roster}
            prior_task = task
        base = dict(task=task, classifier=c, representation=r, outer_fold=f)
        entry = dict(**base, status="pending", origin="", seconds="", peak_bytes="", reason="", artifact="")
        rp = path / "production_receipt.json"
        if rp.exists():
            receipt = p.load(rp)
            assert receipt["key"] == list(key) and receipt["manifest_sha256"] == digest
            for name, sha256 in receipt["files"].items():
                assert p.sha(path / name) == sha256
            entry.update(status=receipt["status"], origin=receipt["origin"], seconds=receipt.get("elapsed_seconds", ""),
                         peak_bytes=receipt.get("peak_working_set_bytes", ""), artifact=rp.relative_to(p.ROOT).as_posix())
            if receipt["status"] == "accepted":
                scores = [json.loads(v) for v in (path / "tuning_candidate.jsonl").read_text(encoding="utf-8").splitlines()]
                assert [v["configuration"] for v in scores] == m["specs"]["grids"][c]
                assert all({int(f) for f in v["fold_average_precision"]} == run.INNER for v in scores)
                assert receipt["selected"] == max(scores, key=lambda v: v["mean_average_precision"])["configuration"]
                rows, metrics, counts = batch_for(key, path, digest)
                grouped[task,c,r][f] = rows
                fold_table.extend(metric_rows(base, metrics, counts))
                metric_index[task,c,r,f] = metrics
            else:
                entry["reason"] = receipt.get("traceback", "").strip().splitlines()[-1] if receipt.get("traceback") else f"Worker exit {receipt.get('exit_code')}"
        register.append(entry)

    for item in m["tasks"]:
        task = item["task"]
        _, _, roster, _ = dataset(task)
        for c, r in product(p.CLASSES, p.REPS):
            per_fold = grouped[task,c,r]
            base = dict(task=task, classifier=c, representation=r)
            matrix.append(dict(**base, accepted_folds=len(per_fold), complete=len(per_fold) == 5))
            if len(per_fold) != 5:
                continue
            rows = sorted([row for v in per_fold.values() for row in v], key=lambda row: row["peptide_id"])
            batch = p.validate_batch(roster, predictions(rows), svm=c == "svm", grouped=True)
            folds, pooled = p.evaluate(batch)
            _, counts = p.evaluation_counts(batch)
            dest = OUT / "oof" / task
            dest.mkdir(parents=True, exist_ok=True)
            publish((dest / f"{c}_{r}.csv").relative_to(OUT), rows)
            pooled_table.extend(metric_rows(dict(**base, scope="pooled_oof"), pooled, counts))
            metric_index[task,c,r,"pooled_oof"] = pooled
            for name in pooled:
                vals = [metrics[name].value for metrics in folds.values() if metrics[name].value is not None]
                descriptive.append(dict(**base, metric=name, defined_folds=len(vals),
                                        mean=mean(vals) if vals else None, minimum=min(vals) if vals else None,
                                        maximum=max(vals) if vals else None))
            if task in {"lung", "grisoni_breast"}:
                buckets = defaultdict(list)
                for q in rows:
                    if int(q["label"]) == 0:
                        buckets[q["label_provenance"]].append(q)
                for provenance, subset in sorted(buckets.items()):
                    fp = sum(int(q["prediction"]) for q in subset)
                    strata.append(dict(**base, provenance=provenance, n=len(subset), fp=fp,
                                       tn=len(subset)-fp, false_positive_rate=fp/len(subset),
                                       mean_probability=mean(float(q["probability"]) for q in subset)))
        for c in p.CLASSES:
            for left, right in combinations(p.REPS, 2):
                for f in (*run.FOLDS, "pooled_oof"):
                    l = metric_index.get((task,c,left,f))
                    r = metric_index.get((task,c,right,f))
                    if l is None or r is None:
                        continue
                    for name, value in l.items():
                        lv, rv = value.value, r[name].value
                        pairs.append(dict(task=task, classifier=c, left_representation=left,
                                          right_representation=right, scope=f, metric=name,
                                          left_value=lv, right_value=rv, left_minus_right=lv-rv if lv is not None and rv is not None else None))
    for name, rows in [
        ("completion_register.csv", register), ("fold_metrics.csv", fold_table), ("pooled_oof_metrics.csv", pooled_table),
        ("fold_descriptive_summary.csv", descriptive), ("paired_representation_differences.csv", pairs),
        ("negative_provenance_summary.csv", strata), ("task_classifier_representation.csv", matrix)]:
        publish(name, rows)
    totals = Counter(row["status"] for row in register)
    assert sum(totals.values()) == 800
    fitted = [r for r in register if r["origin"] == "production_fit"]
    reused = [r for r in register if r["origin"] == "step17_verified_reuse"]
    run.atomic(OUT / "runtime_summary.json", dict(counts=dict(totals), reused=len(reused),
               production_worker_seconds=sum(r["seconds"] for r in fitted if r["seconds"] != ""),
               peak_worker_bytes=max((r["peak_bytes"] for r in fitted if r["peak_bytes"] != ""), default=0)))
    report = (
        f"# Grouped nested-CV benchmark QC\n\n"
        f"Accepted {totals['accepted']} of 800 outer combinations, including {len(reused)} verified Step 17 reuses. "
        f"Failed {totals['failed']}. Pending {totals['pending']}. "
        f"Complete five-fold OOF sets: {sum(r['complete'] for r in matrix)} of 160.\n\n"
        "Accepted folds passed ID, group, sequence, label, feature hash, candidate order, and saved-metric checks. "
        "Full OOF metrics are published only for complete five-fold sets. Paired differences use within-task predictions "
        "on the same frozen assignment. AP and AUROC use SVM margins within folds and probabilities for every pooled analysis. "
        "Threshold-based metrics use 0.50. These summaries describe performance without treating folds as independent replicates. "
        "The ten tasks include shared source collections and sequence overlaps documented in the locked-task register.\n\n"
        "The ESM-2 exception, ordinary stratified comparison, and measured-only sensitivity analysis remain open.\n")
    failures = [r for r in register if r["status"] == "failed"]
    if failures:
        report += "\n## Failed combinations\n\n" + "".join(
            f"- {r['task']} fold {r['outer_fold']}, {r['classifier']} / {r['representation']}: {r['reason']}\n"
            for r in failures)
    report += f"\nProduction manifest SHA-256 `{digest}`.\n"
    (OUT / "full_benchmark_qc.md").write_text(report, encoding="utf-8")
    print(dict(totals), flush=True)
    if totals["pending"] and not partial:
        raise SystemExit("Pending combinations remain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
