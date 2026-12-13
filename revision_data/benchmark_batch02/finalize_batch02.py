"""Verify the five locks, write the full overlap matrix, and fingerprint the batch."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B1 = HERE.parent / "benchmark_batch01"
B0 = HERE.parent / "hemopi2_audit"
TASKS = {
    "lung": ("Grisoni 2019", ROOT / "data/ACPs_Lung_cancer.csv", "CancerPPD; shared Grisoni PDB pool"),
    "hemopi2": ("HemoPI2 2025", B0 / "hemopi2_benchmark_v1.csv", "DBAASP; Hemolytik; hemolysis lineage"),
    "anticp2": ("AntiCP 2.0", B1 / "anticp2/benchmark_v1.csv", "CancerPPD; prior ACP/AMP datasets"),
    "grisoni_breast": ("Grisoni 2019", B1 / "grisoni_breast/benchmark_v1.csv", "CancerPPD; shared Grisoni PDB pool"),
    "antiangiopred": ("AntiAngioPred 2015", B1 / "antiangiopred/benchmark_v1.csv", "Literature/patents; Swiss-Prot source"),
    "aippred": ("AIPpred 2018", HERE / "aippred/benchmark_v1.csv", "IEDB; PepAnno re-release"),
    "sanders_cpp": ("Sanders 2011", HERE / "sanders_cpp/benchmark_v1.csv", "Sanders tables and CellPPD mirror"),
    "idppiv": ("iDPPIV-SCM 2020", HERE / "idppiv/benchmark_v1.csv", "BIOPEP-UWM; UniDL4BioPep re-release"),
    "ahtpin": ("AHTpin 2015", HERE / "ahtpin/benchmark_v1.csv", "AHTPDB; BIOPEP; ACEpepDB; Swiss-Prot source"),
    "nonfouling": ("PeptideBERT 2023", HERE / "nonfouling/benchmark_v1.csv", "Peptide Dashboard/Barrett; hemolysis sources"),
}
NEW = tuple(TASKS)[5:]


def read(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(name, benchmark):
    path = HERE / name
    stats = json.loads((path / "audit_statistics.json").read_text(encoding="utf-8"))
    assert stats["status"] == "locked" and stats["folds"] == [5, 4]
    mapped = read(path / "source_record_mapping.csv")
    assert len(mapped) == stats["raw_rows"]
    assert {r["record_id"] for r in mapped if r["disposition"] != "retained"} == {
        r["record_id"] for r in read(path / "exclusions.csv")}
    assert {r["benchmark_id"] for r in mapped if r["benchmark_id"]} == {r["benchmark_id"] for r in benchmark}
    assignments = read(path / "grouped_assignments.csv")
    ids = {r["benchmark_id"]: r for r in benchmark}
    checks = read(path / "fold_integrity.csv")
    assert len(checks) == 25 and all(r["shared_families"] == "0" for r in checks)
    assert Counter(r["benchmark_id"] for r in assignments if r["outer_role"] == "test") == dict.fromkeys(ids, 1)
    for outer in map(str, range(1, 6)):
        subset = [r for r in assignments if r["outer_fold"] == outer]
        assert len(subset) == len(ids) and {r["benchmark_id"] for r in subset} == set(ids)
        family_roles, labels = defaultdict(set), defaultdict(set)
        for r in subset:
            item = ids[r["benchmark_id"]]
            assert r["family_080"] == item["family_080"]
            inner = r["inner_validation_fold"]
            assert r["outer_role"] == ("train" if inner else "test")
            family_roles[item["family_080"]].add(inner)
            labels[inner].add(item["label"])
        assert set(labels) == {"", "1", "2", "3", "4"}
        assert all(v == {"0", "1"} for v in labels.values())
        assert all(len(v) == 1 for v in family_roles.values())
    return stats


def register_and_overlap():
    register, sets = [], {}
    for name, (collection, path, dependence) in TASKS.items():
        rows = read(path)
        sets[name] = {r["sequence"].strip() for r in rows}
        assert len(sets[name]) == len(rows)
        stats = verify(name, rows) if name in NEW else {}
        if name == "lung":
            positive = sum("active" in r["class"] and "inactive" not in r["class"] for r in rows)
            family_count = len({r["sequence_group"] for r in read(ROOT / "revision_protocol/provisional_grouped_assignments.csv") if r["analysis"] == "benchmark"})
            family_count = family_count or ""
        else:
            positive = sum(r["label"] == "1" for r in rows)
            family_count = len({r["family_080"] for r in rows})
        register.append(dict(task=name, published_collection=collection, status="locked",
                             sequences=len(rows), positive=positive, negative=len(rows)-positive,
                             families=family_count, largest_family=stats.get("largest_family_sizes", [""])[0],
                             families_spanning_released_partitions=stats.get("families_spanning_partitions"),
                             grouped_folds="5 outer / 4 inner", known_dependence=dependence,
                             benchmark_path=path.relative_to(ROOT).as_posix(), sha256=digest(path)))
    assert len(register) == 10 and len({r["published_collection"] for r in register}) == 9
    write(HERE / "locked_task_register.csv", register)
    pairs, details = [], []
    for a, b in combinations(sets, 2):
        shared = sets[a] & sets[b]
        count = len(shared)
        pairs.append(dict(task_a=a, task_b=b, inputs_a=len(sets[a]), inputs_b=len(sets[b]), shared_inputs=count,
                          shared_pct_of_a=f"{100*count/len(sets[a]):.6f}", shared_pct_of_b=f"{100*count/len(sets[b]):.6f}"))
        details.extend(dict(task_a=a, task_b=b, sequence=s) for s in sorted(shared))
    assert len(pairs) == 45
    write(HERE / "cross_task_exact_overlap.csv", pairs)
    write(HERE / "cross_task_exact_matches.csv", details)
    for direction, file in [(False, "exact_overlap_count_matrix.csv"), (True, "directional_overlap_percent_matrix.csv")]:
        write(HERE / file, [dict(task=a, **{b: (f"{100*len(sa & sb)/len(sa):.6f}" if direction else len(sa & sb))
                                           for b, sb in sets.items()}) for a, sa in sets.items()])


def provenance():
    specification = read(HERE / "acquisition_sources.csv")
    observed = {p.relative_to(HERE).as_posix() for p in HERE.glob("*/raw/*") if p.is_file()}
    assert observed == {r["file"] for r in specification}, (observed, {r["file"] for r in specification})
    for row in specification:
        path = HERE / row["file"]
        assert path.stat().st_size > 0
        row.update(bytes=path.stat().st_size, sha256=digest(path))
    write(HERE / "acquisition_provenance.csv", specification)
    for folder in (*NEW, "acp_mixed"):
        write(HERE / folder / "source_provenance.csv",
              [row for row in specification if row["file"].startswith(folder + "/")])


def manifests():
    shared = [HERE / "prepare_batch02.py", HERE / "finalize_batch02.py", B1 / "prepare_batch.py"]
    for folder in (*NEW, "acp_mixed"):
        path = HERE / folder
        files = [p for p in path.iterdir() if p.is_file() and p.name != "sha256_manifest.csv"]
        files += [p for p in (path / "raw").iterdir() if p.is_file()]
        write(path / "sha256_manifest.csv",
              [dict(file=p.relative_to(ROOT).as_posix(), sha256=digest(p)) for p in sorted(files + shared)])
    files = [p for p in HERE.iterdir() if p.is_file() and p.name != "sha256_manifest.csv"]
    files += [p for p in HERE.glob("*/*") if p.is_file() and p.parent.name in {*NEW, "acp_mixed"}]
    files += [p for p in HERE.glob("*/raw/*") if p.is_file()]
    files += [p for _, p, _ in TASKS.values() if HERE not in p.parents] + [B1 / "prepare_batch.py"]
    write(HERE / "sha256_manifest.csv",
          [dict(file=p.relative_to(ROOT).as_posix(), sha256=digest(p)) for p in sorted(set(files))])
    for r in read(HERE / "sha256_manifest.csv"):
        assert digest(ROOT / r["file"]) == r["sha256"]
    print(f"Verified {len(set(files))} file hashes, 45 overlap pairs, and all new assignment sets.")


if __name__ == "__main__":
    provenance()
    register_and_overlap()
    manifests()

