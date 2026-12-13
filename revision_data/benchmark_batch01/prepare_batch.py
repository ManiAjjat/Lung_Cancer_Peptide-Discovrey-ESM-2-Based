"""Prepare published sequence-label tasks and family-disjoint nested assignments.

Requires Python 3.9+, numpy, scikit-learn and rapidfuzz. Reads only pinned inputs
from raw directories and the existing lung and HemoPI2 benchmark files.
"""
import csv
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANON = re.compile("[ACDEFGHIKLMNPQRSTVWY]+")
NAMES = ("anticp2", "grisoni_breast", "antiangiopred")
BREAST_LABELS = {
    "very active": (1, "very_active_measurement_derived"),
    "mod. active": (1, "moderately_active_measurement_derived"),
    "inactive - exp": (0, "experimental_inactive_threshold_category"),
    "inactive - virtual": (0, "pdb_proxy_negative"),
}


def write(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def record(source, locator, partition, sequence, raw_label, label, evidence, **extra):
    return dict(source=source, source_locator=locator, published_partition=partition,
                raw_sequence=sequence, raw_label=raw_label, label=label,
                label_evidence=evidence, published_full_table_locator="", **extra)


def anticp():
    result = []
    source = "main_source.zip"
    with ZipFile(HERE / "anticp2/raw" / source) as archive:
        for partition, split in [("internal", "train"), ("validation", "test")]:
            for prefix, label, evidence in [
                ("pos", 1, "author_curated_experimental_acp"),
                ("neg", 0, "author_curated_amp_comparator"),
            ]:
                entry = f"datasets/{prefix}_{split}_main"
                for line, sequence in enumerate(archive.read(entry).decode("utf-8").splitlines(), 1):
                    result.append(record(source, f"{entry}:{line}", partition, sequence, prefix, label, evidence))
    assert Counter((r["published_partition"], r["label"]) for r in result) == {
        ("internal", 1): 689, ("internal", 0): 689, ("validation", 1): 172, ("validation", 0): 172}
    return result


def breast():
    archive_name = "uci589.zip"
    member = "ACPs_Breast_cancer.csv"
    result = []
    with ZipFile(HERE / "grisoni_breast/raw" / archive_name) as archive:
        with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as text:
            for line, row in enumerate(csv.DictReader(text), 2):
                raw = row["class"]
                label, evidence = BREAST_LABELS.get(raw, (None, "unresolved"))
                result.append(record(archive_name, f"{member}:{line}; ID={row['ID']}",
                                     "not_released", row["sequence"], raw, label, evidence))
    assert len(result) == 949
    return result


def angio_table(path, partition):
    with ZipFile(path) as archive:
        doc = ET.fromstring(archive.read("word/document.xml"))
    table, = doc.findall(".//{*}tbl")
    header, *body = table.findall("{*}tr")

    def cells(row):
        return ["".join(node.text or "" for node in cell.findall(".//{*}t"))
                for cell in row.findall("{*}tc")]

    positive, negative = cells(header)
    assert positive.startswith("Positive") and negative.startswith("Negative")
    result = []
    for number, row in enumerate(body, 2):
        pos, neg = cells(row)
        result.extend([record(path.name, f"table1:row{number}:col1", partition, pos, positive, 1,
                              "literature_or_patent_positive"),
                       record(path.name, f"table1:row{number}:col2", partition, neg, negative, 0,
                              "length_matched_swiss_prot_proxy_negative")])
    return result


def angio():
    raw = HERE / "antiangiopred/raw"
    full = angio_table(raw / "s003.docx", "whole_main")
    cv = angio_table(raw / "s004.docx", "cross_validation")
    holdout = angio_table(raw / "s005.docx", "independent")
    assert (len(full), len(cv), len(holdout)) == (270, 214, 56)
    def key(row):
        return (row["label"], row["raw_sequence"].strip())
    assert Counter(map(key, full)) == Counter(map(key, cv + holdout))
    locators = defaultdict(list)
    for row in full:
        locators[key(row)].append(row["source_locator"])
    for row in cv + holdout:
        row["published_full_table_locator"] = "s003.docx:" + locators[key(row)].pop(0)
    return cv + holdout


def families(sequences):
    seqs = sorted(sequences, key=lambda s: (len(s), s))
    parent = list(range(len(seqs)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, seq in enumerate(seqs):
        bound = len(seq) // 5
        for j in range(i - 1, -1, -1):
            other = seqs[j]
            if len(other) + bound < len(seq):
                break
            if Levenshtein.distance(seq, other, score_cutoff=bound) <= bound:
                a, b = sorted((find(i), find(j)))
                parent[b] = a
    return {s: f"F{find(i)+1:04d}" for i, s in enumerate(seqs)}


def nested(bench, outer_k, inner_k):
    y = np.array([r["label"] for r in bench])
    strata = np.array([r["label_evidence"] for r in bench])
    groups = np.array([r["family_080"] for r in bench])
    checks, assignments = [], []

    def split(indices, k):
        local_y, local_s, local_g = y[indices], strata[indices], groups[indices]
        kinds, encoded = np.unique(local_s, return_inverse=True)
        totals = np.bincount(encoded)
        target = totals / k
        required = np.array([len(set(local_g[encoded == i])) >= k for i in range(len(kinds))])
        best = None
        for seed in range(2026, 2090):
            folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                         .split(np.zeros(len(indices)), encoded, local_g))
            if not all(set(local_y[val]) == set(local_y[train]) == {0, 1} for train, val in folds):
                continue
            counts = np.array([np.bincount(encoded[val], minlength=len(kinds)) for _, val in folds])
            score = (int(np.sum(counts[:, required] == 0)),
                     float(np.sum(((counts - target) / target) ** 2)), seed)
            if best is None or score < best[0]:
                best = score, folds
            if seed >= 2033 and best[0][0] == 0:
                break
        if best is None:
            return None
        (_, _, seed), folds = best
        assert sorted(np.concatenate([v for _, v in folds])) == list(range(len(indices)))
        return seed, [(indices[t], indices[v]) for t, v in folds]

    def check(outer, inner, seed, train, val):
        assert set(groups[train]).isdisjoint(groups[val])
        assert set(train).isdisjoint(val)
        assert set(y[train]) == set(y[val]) == {0, 1}
        n0, n1 = np.bincount(y[val], minlength=2)
        return dict(outer_fold=outer, inner_fold=inner, seed=seed, train_samples=len(train),
                    validation_samples=len(val), validation_neg=n0, validation_pos=n1,
                    train_families=len(set(groups[train])), validation_families=len(set(groups[val])),
                    shared_families=0, validation_provenance=json.dumps(dict(Counter(strata[val])), sort_keys=True))

    outer = split(np.arange(len(bench)), outer_k)
    if outer is None:
        return None
    seed, folds = outer
    for i, (train, test) in enumerate(folds, 1):
        checks.append(check(i, "", seed, train, test))
        inner = split(train, inner_k)
        if inner is None:
            return None
        inner_seed, inner_folds = inner
        membership = {}
        for j, (it, iv) in enumerate(inner_folds, 1):
            assert set(it) | set(iv) == set(train)
            assert set(groups[test]).isdisjoint(groups[iv])
            checks.append(check(i, j, inner_seed, it, iv))
            membership.update({idx: j for idx in iv})
        assert set(membership) == set(train)
        for idx, row in enumerate(bench):
            assignments.append(dict(benchmark_id=row["benchmark_id"], family_080=row["family_080"],
                                    outer_fold=i, outer_role="train" if idx in membership else "test",
                                    inner_validation_fold=membership.get(idx, "")))
    assert Counter(r["benchmark_id"] for r in assignments if r["outer_role"] == "test") == {
        r["benchmark_id"]: 1 for r in bench}
    return checks, assignments


def audit(name, records):
    target = HERE / name
    eligible = defaultdict(list)
    for i, row in enumerate(records, 1):
        seq = row["raw_sequence"].strip()
        row.update(record_id=f"R{i:04d}", sequence=seq, benchmark_id="", family_080="",
                   whitespace_trimmed=seq != row["raw_sequence"],
                   lowercase_present=any(ch.islower() for ch in seq),
                   noncanonical_characters="".join(sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWY"))),
                   disposition="")
        if row["label"] not in {0, 1}:
            row["disposition"] = "missing_or_ambiguous_label"
        elif not CANON.fullmatch(seq):
            row["disposition"] = "empty_or_noncanonical_sequence"
        else:
            eligible[seq].append(row)
    family = families(eligible)
    proposed = []
    for sequence, aliases in sorted(eligible.items()):
        labels = {r["label"] for r in aliases}
        for row in aliases:
            row["family_080"] = family[sequence]
        if len(labels) != 1:
            for row in aliases:
                row["disposition"] = "conflicting_labels_same_sequence"
            continue
        # Keep every alias in the mapping. Preserve provenance from all aliases.
        evidence = "|".join(sorted({r["label_evidence"] for r in aliases}))
        parts = "|".join(sorted({r["published_partition"] for r in aliases}))
        benchmark_id = f"B{len(proposed)+1:04d}"
        proposed.append(dict(benchmark_id=benchmark_id, sequence=sequence, label=next(iter(labels)),
                             label_evidence=evidence, published_partition=parts, family_080=family[sequence]))
        for i, row in enumerate(aliases):
            row["benchmark_id"] = benchmark_id
            row["disposition"] = "duplicate_input_alias" if i else "retained"
    # If a conflict is excluded, it cannot bridge the retained evaluation inputs.
    regroup = families(r["sequence"] for r in proposed) if len(proposed) != len(eligible) else family
    for row in proposed:
        row["family_080"] = regroup[row["sequence"]]
    for row in records:
        if row["benchmark_id"]:
            row["family_080"] = regroup[row["sequence"]]
    counts = []
    for partition in ["all", *sorted({r["published_partition"] for r in records})]:
        rows = [r for r in records if partition in ("all", r["published_partition"])]
        for raw_label in ["all", *sorted({r["raw_label"] for r in rows})]:
            subset = [r for r in rows if raw_label in ("all", r["raw_label"])]
            kept = {r["sequence"]: r["family_080"] for r in subset if r["benchmark_id"]}
            counts.append(dict(published_partition=partition, raw_label=raw_label, rows=len(subset),
                               unique_raw_strings=len({r["raw_sequence"] for r in subset}),
                               unique_trimmed_strings=len({r["sequence"] for r in subset}),
                               eligible_inputs=len(kept), eligible_families=len(set(kept.values()))))
    write(target / "sequence_counts.csv", counts)
    write(target / "source_record_mapping.csv", records)
    write(target / "exclusions.csv", [r for r in records if r["disposition"] != "retained"], list(records[0]))
    by_family = defaultdict(list)
    for r in proposed:
        by_family[r["family_080"]].append(r)
    fam_rows = []
    for group, members in sorted(by_family.items(), key=lambda item: (-len(item[1]), item[0])):
        parts = sorted({p for r in members for p in r["published_partition"].split("|")})
        fam_rows.append(dict(family_080=group, inputs=len(members), positive=sum(r["label"] for r in members),
                             negative=sum(r["label"] == 0 for r in members),
                             published_partitions="|".join(parts), spans_partitions=len(parts)>1))
    write(target / "family_summary.csv", fam_rows)
    design = None
    if all(r["label"] in {0, 1} for r in records):
        for candidate in [(5, 4), (4, 3), (3, 2)]:
            result = nested(proposed, *candidate)
            if result:
                design = candidate
                checks, assignments = result
                write(target / "fold_integrity.csv", checks)
                write(target / "grouped_assignments.csv", assignments)
                write(target / "benchmark_v1.csv", proposed)
                break
    stats = dict(raw_rows=len(records), unique_raw_strings=len({r["raw_sequence"] for r in records}),
                 raw_by_label=dict(Counter(r["raw_label"] for r in records)),
                 raw_unique_by_label={label: len({r["raw_sequence"] for r in records if r["raw_label"] == label})
                                      for label in sorted({r["raw_label"] for r in records})},
                 raw_exact_duplicate_records=len(records)-len({(r["raw_sequence"],r["raw_label"],r["published_partition"]) for r in records}),
                 repeated_model_inputs=sum(len(x)>1 for x in eligible.values()),
                 identical_inputs_spanning_partitions=sum(len({r["published_partition"] for r in rs})>1 for rs in eligible.values()),
                 conflict_inputs=sum(len({r["label"] for r in rs})>1 for rs in eligible.values()),
                 exclusions=dict(Counter(r["disposition"] for r in records if r["disposition"]!="retained")),
                 whitespace_trims=sum(r["whitespace_trimmed"] for r in records),
                 lowercase_rows=sum(r["lowercase_present"] for r in records),
                 positive=sum(r["label"] for r in proposed), negative=sum(r["label"]==0 for r in proposed),
                 positive_families=len({r["family_080"] for r in proposed if r["label"]==1}),
                 negative_families=len({r["family_080"] for r in proposed if r["label"]==0}),
                 families=len(by_family), largest_family_sizes=[r["inputs"] for r in fam_rows[:5]],
                 families_spanning_partitions=None if name=="grisoni_breast" else sum(r["spans_partitions"] for r in fam_rows),
                 folds=design, status="locked" if design else "unlocked", sklearn=sklearn.__version__)
    (target / "audit_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return records, proposed


def overlap(audits):
    lung = {r["sequence"].strip() for r in read(ROOT / "data/ACPs_Lung_cancer.csv")}
    hemo = {r["sequence"] for r in read(HERE.parent / "hemopi2_audit/hemopi2_benchmark_v1.csv")}
    eligible = {name: {r["sequence"] for r in bench} for name, (_, bench) in audits.items()}
    raw = {name: {r["sequence"] for r in records if r["sequence"]} for name, (records, _) in audits.items()}
    eligible.update(lung=lung, hemopi2=hemo)
    raw.update(lung=lung, hemopi2=hemo)
    counts, details = [], []
    for a, b in combinations(eligible, 2):
        shared = eligible[a] & eligible[b]
        raw_shared = raw[a] & raw[b]
        counts.append(dict(dataset_a=a, dataset_b=b, eligible_a=len(eligible[a]), eligible_b=len(eligible[b]),
                           exact_eligible_overlap=len(shared), exact_released_overlap=len(raw_shared)))
        details.extend(dict(dataset_a=a, dataset_b=b, sequence=s, both_eligible=s in shared)
                       for s in sorted(raw_shared))
    write(HERE / "pairwise_exact_overlap.csv", counts)
    write(HERE / "pairwise_exact_overlap_records.csv", details)


def main():
    overlap({name: audit(name, load()) for name, load in zip(NAMES, (anticp, breast, angio))})


if __name__ == "__main__":
    main()
