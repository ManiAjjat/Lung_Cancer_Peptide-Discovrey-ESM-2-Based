"""Verify the frozen run and final saved tables independently of model fitting."""
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import aggregate as agg
from production import OUT, MANIFEST, FOLDS, atomic, dataset, folder, jobs, p, verify_inputs
import verify_lineage


def publication_evidence(digest):
    records = []
    for archive in sorted((OUT / "publication_failures").glob("*")):
        failed = p.load(archive / "production_receipt.json")
        key = tuple(failed["key"])
        dest = folder(key)
        sealed = p.load(dest / "production_receipt.json")
        assert failed["manifest_sha256"] == sealed["manifest_sha256"] == digest
        assert sealed["status"] == "accepted" and sealed["key"] == list(key)
        assert "PermissionError: [WinError 5]" in (archive / "worker.log").read_text(encoding="utf-8")
        for name, checksum in failed["files"].items():
            assert p.sha(archive / name) == checksum
        candidates = (OUT / "attempts").glob("*/*/*/production_receipt.json")
        original, = [path.parent for path in candidates
                     if p.sha(path) == p.sha(dest / "production_receipt.json")]
        for name, checksum in sealed["files"].items():
            assert p.sha(dest / name) == p.sha(original / name) == checksum
        records.append(dict(key=list(key), preserved_failed_publication=p.ref(archive / "production_receipt.json"),
                            worker_log=p.ref(archive / "worker.log"),
                            sealed_attempt=p.ref(original / "production_receipt.json"),
                            recovered_receipt=p.ref(dest / "production_receipt.json"),
                            verified_matching_files=sealed["files"]))
    atomic(OUT / "windows_publication_recovery_evidence.json", dict(run_manifest_sha256=digest, recoveries=records))


def index_metrics(path, fields):
    rows = p.read(path) if path.exists() else []
    results = {tuple(row[f] for f in fields): row for row in rows}
    assert len(results) == len(rows)
    return results


def check_metrics(rows, fields, key, values, counts):
    for name, metric in values.items():
        row = rows.pop((*key, name))
        assert (float(row["value"]) if row["value"] else None) == metric.value
        assert row["source"] == metric.source
        assert row["reason"] == (metric.reason or "")
        for field, count in asdict(counts).items():
            assert float(row[field]) == count


def verify():
    manifest = verify_inputs(deep=True)
    digest = p.sha(MANIFEST)
    publication_evidence(digest)
    expected = list(jobs(manifest))
    assert len(expected) == len(set(expected)) == 800
    register = index_metrics(OUT / "completion_register.csv", ("task", "outer_fold", "classifier", "representation"))
    fold_table = index_metrics(OUT / "fold_metrics.csv", ("task", "outer_fold", "classifier", "representation", "metric"))
    pooled_table = index_metrics(OUT / "pooled_oof_metrics.csv", ("task", "classifier", "representation", "metric"))
    assert len(register) == 800
    counter = Counter()
    missing = []
    num_oof = 0
    num_sets = 0
    for item in manifest["tasks"]:
        task = item["task"]
        _, labels, roster, _ = dataset(task)
        by_id = {a.peptide_id: a for a in roster}
        for c, r in product(p.CLASSES, p.REPS):
            accepted = {}
            for f in FOLDS:
                key = (task, f, c, r)
                row = register.pop((task, str(f), c, r))
                state = row["status"]
                counter[state] += 1
                if state != "accepted":
                    assert state in {"pending", "failed"}
                    missing.append(dict(task=task, outer_fold=f, classifier=c, representation=r,
                                        status=state, reason=row["reason"]))
                    continue
                dest = folder(key)
                receipt = p.load(dest / "production_receipt.json")
                assert receipt["manifest_sha256"] == digest and receipt["key"] == list(key)
                for name, checksum in receipt["files"].items():
                    assert p.sha(dest / name) == checksum
                agg.next_assignment = by_id
                predictions, values, counts = agg.batch_for(key, dest, digest)
                check_metrics(fold_table, (), (task, str(f), c, r), values, counts)
                accepted.update({q["peptide_id"]: q for q in predictions})
            path = OUT / "oof" / task / f"{c}_{r}.csv"
            if len(accepted) != len(roster):
                assert not path.exists()
                continue
            rows = p.read(path)
            assert len(rows) == len(roster)
            for q in rows:
                stored = dict(accepted[q["peptide_id"]])
                stored["fold"] = str(stored["fold"])
                assert q == stored
            batch = p.validate_batch(roster, agg.predictions(rows), svm=c == "svm", grouped=True)
            _, pooled = p.evaluate(batch)
            _, counts = p.evaluation_counts(batch)
            check_metrics(pooled_table, (), (task, c, r), pooled, counts)
            num_sets += 1
            num_oof += len(rows)
    assert not register and not fold_table and not pooled_table
    verify_lineage.main()
    assert p.load(OUT / "lineage_qc.json")["accepted_combinations"] == counter["accepted"]
    atomic(OUT / "final_verification.json", dict(run_manifest_sha256=digest, counts=dict(counter),
           complete_five_fold_sets=num_sets, verified_oof_rows=num_oof, incomplete_combinations=missing))
    if counter["accepted"] == 800:
        assert num_sets == 160 and num_oof == 469328
    print(dict(counter), num_sets, num_oof, flush=True)


if __name__ == "__main__":
    import sys
    if "--publication-only" in sys.argv:
        verify_inputs()
        publication_evidence(p.sha(MANIFEST))
    else:
        verify()
