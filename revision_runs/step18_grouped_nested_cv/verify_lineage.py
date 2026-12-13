"""Independently check saved fit IDs and class counts against frozen splits."""
from collections import Counter
import json

from production import OUT, MANIFEST, atomic, dataset, folder, jobs, p, verify_inputs


def main():
    manifest = verify_inputs()
    run_hash = p.sha(MANIFEST)
    checked = Counter()
    fit_events = Counter()
    for key in jobs(manifest):
        task, outer_fold, classifier, representation = key
        dest = folder(key)
        path = dest / "production_receipt.json"
        if not path.exists():
            continue
        receipt = p.load(path)
        if receipt["status"] != "accepted":
            continue
        assert receipt["manifest_sha256"] == run_hash
        _, labels, roster, inner = dataset(task)
        train = inner[outer_fold]
        outer_groups = {row.group for row in roster if row.fold == outer_fold}
        train_groups = {row.group for row in roster if row.peptide_id in train}
        assert not outer_groups.intersection(train_groups)
        fold_ids = {None: set(train)}
        for f in set(train.values()):
            fold_ids[f] = {pid for pid, assigned in train.items() if assigned != f}
        counts = {f: sum(int(labels[pid]["label"]) for pid in ids) for f, ids in fold_ids.items()}
        lineage = dest / "production_fit_lineage.jsonl"
        assert p.sha(lineage) == receipt["files"][lineage.name]
        per_combo = Counter()
        with lineage.open(encoding="utf-8") as src:
            for line in src:
                row = json.loads(line)
                f = row["inner_fold"]
                assert row["outer_fold"] == outer_fold
                assert row["stage"].endswith(".fit")
                assert set(row["ids"]) == fold_ids[f] and len(row["ids"]) == len(fold_ids[f])
                assert row["n1"] == counts[f] and row["n0"] == len(fold_ids[f])-counts[f]
                per_combo[row["stage"]] += 1
        fit_stage = "svm.fit" if classifier == "svm" else "estimator.fit"
        assert per_combo[fit_stage] == 97
        assert per_combo["sigmoid.fit"] == int(classifier == "svm")
        assert per_combo == {k: v for k, v in receipt["fit_counts"].items() if k.endswith(".fit")}
        fit_events.update(per_combo)
        checked[task] += 1
    result = dict(run_manifest_sha256=run_hash, script_sha256=p.sha(OUT / "verify_lineage.py"),
                  checked=dict(checked), accepted_combinations=sum(checked.values()),
                  fit_events=dict(fit_events))
    atomic(OUT / "lineage_qc.json", result)
    print(result)


if __name__ == "__main__":
    main()
