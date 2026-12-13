"""Reproduce the HemoPI2 release labels and build family-disjoint assignments."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from rapidfuzz.distance import Levenshtein
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
ROOT = HERE.parents[1]
CANONICAL = re.compile("[ACDEFGHIKLMNPQRSTVWY]+")
PARTITIONS = {
    "cross_val_dataset.csv": ("cross_validation", "73087fc770af8cbdc1021c040ec9601d"),
    "independent_dataset.csv": ("independent", "55de6e07dbf1d3a33e4ed02960f2674a"),
}
LUNG = ROOT / "data/ACPs_Lung_cancer.csv"
HEMO = HERE.parent / "hemolytik_audit/raw/Hemolytik2_complete_data.csv"
TPDB = HERE.parent / "source_audit/originals/main.xlsx"


def digest(path, algorithm="sha256"):
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows, columns=None):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(records, column, key):
    result = defaultdict(list)
    for record in records:
        result[record[column].strip()].append(record[key])
    return result


def load_records():
    records = []
    for name, (partition, md5) in PARTITIONS.items():
        path = RAW / name
        assert digest(path, "md5") == md5
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            assert next(reader) == ["SEQUENCE", "\u03bcM", "label"]
            for line, (raw_sequence, concentration, label) in enumerate(reader, 2):
                value = Decimal(concentration)
                assert value.is_finite() and value > 0 and label in {"0", "1"}
                assert int(label) == int(value <= 100), (name, line)
                sequence = raw_sequence.strip()
                records.append(dict(record_id=f"{partition}:{line}", source_file=name,
                                    source_line=line, published_partition=partition,
                                    raw_sequence=raw_sequence, sequence=sequence,
                                    raw_hc50=concentration, raw_label=label,
                                    published_label_reproduced="yes",
                                    underlying_measurement_independently_verified="no",
                                    chemistry_metadata="not supplied",
                                    normalization="trim_boundary_whitespace" if sequence != raw_sequence else "none"))
    return records


def assign_families(sequences):
    ordered = sorted(sequences, key=lambda seq: (len(seq), seq))
    parent = list(range(len(ordered)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, sequence in enumerate(ordered):
        max_distance = len(sequence) // 5
        for j in range(i - 1, -1, -1):
            other = ordered[j]
            if len(other) < len(sequence) - max_distance:
                break
            if Levenshtein.distance(sequence, other, score_cutoff=max_distance) <= max_distance:
                a, b = sorted((find(i), find(j)))
                parent[b] = a
    return {seq: f"F{find(i) + 1:04d}" for i, seq in enumerate(ordered)}


def best_split(indices, labels, groups, k):
    y, g = labels[indices], groups[indices]
    target = np.bincount(y, minlength=2) / k
    best = None
    for seed in range(2026, 2090):
        splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                      .split(np.zeros(len(y)), y, g))
        counts = np.array([np.bincount(y[val], minlength=2) for _, val in splits])
        if np.any(counts == 0):
            continue
        score = float(np.sum(((counts - target) / target) ** 2))
        if best is None or (score, seed) < best[:2]:
            best = (score, seed, splits)
    if best is None:
        return None
    _, seed, splits = best
    for train, val in splits:
        assert set(g[train]).isdisjoint(g[val])
        assert set(y[train]) == set(y[val]) == {0, 1}
    assert sorted(np.concatenate([val for _, val in splits])) == list(range(len(indices)))
    return seed, [(indices[train], indices[val]) for train, val in splits]


def make_assignments(benchmark):
    y = np.array([int(row["label"]) for row in benchmark])
    g = np.array([row["family_080"] for row in benchmark])
    universe = np.arange(len(y))
    checks, assignments = [], []

    def validate(split, outer_k, inner_k, outer_fold=0):
        if split is None:
            checks.append(dict(outer_k=outer_k, inner_k=inner_k, outer_fold=outer_fold,
                               validation_fold="", seed="", both_classes=False,
                               train_0="", train_1="", validation_0="", validation_1="",
                               train_families="", validation_families="", shared_families=""))
            return
        seed, splits = split
        for i, (train, val) in enumerate(splits, 1):
            n0, n1 = np.bincount(y[train], minlength=2)
            v0, v1 = np.bincount(y[val], minlength=2)
            checks.append(dict(outer_k=outer_k, inner_k=inner_k, outer_fold=outer_fold or i,
                               validation_fold=i, seed=seed, both_classes=True,
                               train_0=n0, train_1=n1, validation_0=v0, validation_1=v1,
                               train_families=len(set(g[train])), validation_families=len(set(g[val])),
                               shared_families=0))

    for k in (2, 3, 4, 5):
        outer = best_split(universe, y, g, k)
        validate(outer, k, 0)
        if outer is None:
            continue
        for j, (outer_train, outer_test) in enumerate(outer[1], 1):
            for inner_k in (2, 3, 4, 5):
                inner = best_split(outer_train, y, g, inner_k)
                validate(inner, k, inner_k, j)
                if k != 5 or inner_k != 4:
                    continue
                assert inner is not None
                inner_validation = {}
                for iv, (train, val) in enumerate(inner[1], 1):
                    assert set(g[outer_test]).isdisjoint(g[train]) and set(g[outer_test]).isdisjoint(g[val])
                    inner_validation.update((int(index), iv) for index in val)
                assert set(inner_validation) == set(outer_train)
                assignments.extend(dict(benchmark_id=row["benchmark_id"], family_080=row["family_080"],
                                        outer_fold=j, outer_role="train" if i in inner_validation else "test",
                                        inner_validation_fold=inner_validation.get(i, ""))
                                   for i, row in enumerate(benchmark))
    assert len(assignments) == 5 * len(benchmark)
    write("grouped_fold_feasibility.csv", checks)
    write("proposed_grouped_assignments.csv", assignments)
    return checks


def main():
    records = load_records()
    assert len(records) == 1926
    by_sequence = defaultdict(list)
    for row in records:
        sequence = row["sequence"]
        if len(sequence) >= 6 and CANONICAL.fullmatch(sequence):
            by_sequence[sequence].append(row)
        else:
            row["disposition"] = "invalid_sequence_only_input"
    retained, exclusions = [], []
    for sequence, members in sorted(by_sequence.items()):
        conflict = len({row["raw_label"] for row in members}) > 1
        for i, row in enumerate(members):
            row["disposition"] = ("conflicting_labels" if conflict else
                                  "same_label_repeated_input" if i else "retained")
            if row["disposition"] == "retained":
                retained.append(row)
    exclusions = [r for r in records if r["disposition"] != "retained"]
    groups = assign_families(row["sequence"] for row in retained)
    refs = {"lung": index(read(LUNG), "sequence", "ID"), "hemolytik2": index(read(HEMO), "seq", "id")}
    hemolytik_chemistry = defaultdict(set)
    for row in read(HEMO):
        hemolytik_chemistry[row["seq"].strip()].add(tuple(row[k].strip() for k in
                                                        ["MAP", "cter", "nter", "lyn_cyc", "ldmix", "non_nat"]))
    workbook = load_workbook(TPDB, read_only=True, data_only=True)
    refs["tpdb"] = defaultdict(list)
    for i, (sequence,) in enumerate(workbook["Data"].iter_rows(min_row=2, min_col=4, max_col=4, values_only=True), 2):
        if isinstance(sequence, str):
            refs["tpdb"][sequence.strip()].append(str(i))
    workbook.close()
    for row in records:
        seq = row["sequence"]
        row["family_080"] = groups.get(seq, "")
        for name, lookup in refs.items():
            row[f"{name}_match_count"] = len(lookup.get(seq, []))
            row[f"{name}_match_ids"] = "|".join(lookup.get(seq, []))
        row["hemolytik2_exact_distinct_chemistry_tuples"] = len(hemolytik_chemistry.get(seq, []))
    write("supporting_records.csv", records)
    write("exclusions.csv", exclusions, list(records[0]))
    write("exact_overlap.csv", [r for r in records if any(r[f"{k}_match_count"] for k in refs)])
    benchmark = [dict(benchmark_id=f"HP2-{i:04d}", sequence=r["sequence"], label=r["raw_label"],
                      published_hc50_uM=r["raw_hc50"], published_partition=r["published_partition"],
                      source_record_id=r["record_id"], family_080=r["family_080"])
                 for i, r in enumerate(retained, 1)]
    assert len({r["sequence"] for r in benchmark}) == len(benchmark)
    make_assignments(benchmark)
    write("hemopi2_benchmark_v1.csv", benchmark)
    summary = []
    for partition in ["all", "cross_validation", "independent"]:
        subset = [r for r in retained if partition in {"all", r["published_partition"]}]
        for label in ["all", "0", "1"]:
            selected = [r for r in subset if label in {"all", r["raw_label"]}]
            summary.append(dict(partition=partition, label=label, samples=len(selected),
                                families=len({r["family_080"] for r in selected})))
    write("class_family_counts.csv", summary)
    partition_families = {p: {r["family_080"] for r in retained if r["published_partition"] == p}
                          for p, _ in PARTITIONS.values()}
    shared = set.intersection(*partition_families.values())
    family_labels = defaultdict(set)
    for r in retained:
        family_labels[r["family_080"]].add(r["raw_label"])
    stats = dict(raw_rows=len(records), raw_unique_strings=len({r["raw_sequence"] for r in records}),
                 exact_raw_duplicate_records=len(records)-len({(r["raw_sequence"],r["raw_hc50"],r["raw_label"]) for r in records}),
                 projected_inputs=len(by_sequence), repeated_projected_inputs=sum(len(x)>1 for x in by_sequence.values()),
                 projected_label_conflicts=sum(len({r["raw_label"] for r in x})>1 for x in by_sequence.values()),
                 trimmed_rows=sum(r["normalization"]!="none" for r in records),
                 excluded_rows=len(exclusions), rows_at_100_uM=sum(Decimal(r["raw_hc50"])==100 for r in records),
                 mixed_label_families=sum(len(x)>1 for x in family_labels.values()),
                 shared_published_partition_families=len(shared),
                 independent_rows_in_shared_families=sum(r["published_partition"]=="independent" and r["family_080"] in shared for r in retained),
                 exact_overlap={k: {"inputs": sum(bool(r[f"{k}_match_count"]) for r in retained),
                                    "matched_records": sum(r[f"{k}_match_count"] for r in retained)}
                                for k in refs},
                 hemolytik_exact_hits_with_multiple_chemistry_tuples=sum(
                     r["hemolytik2_exact_distinct_chemistry_tuples"]>1 for r in retained),
                 sklearn_version=sklearn.__version__)
    (HERE / "audit_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    files = [Path(__file__), LUNG, HEMO, TPDB, *sorted(RAW.iterdir()),
             *[HERE / name for name in ("supporting_records.csv", "exclusions.csv", "exact_overlap.csv",
                 "class_family_counts.csv", "grouped_fold_feasibility.csv", "proposed_grouped_assignments.csv",
                 "hemopi2_benchmark_v1.csv", "audit_statistics.json")]]
    write("sha256_manifest.csv", [dict(file=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                                    for p in files if p.is_file()])


if __name__ == "__main__":
    main()

