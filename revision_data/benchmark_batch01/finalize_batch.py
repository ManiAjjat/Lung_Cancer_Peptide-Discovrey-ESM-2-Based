"""Verify staged outputs and record the acquisition and file hashes."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "627105e6a1d9d3e134d9cd7af7aaec9a58fb4489"
NAMES = ("anticp2", "grisoni_breast", "antiangiopred")
DAY = "2026-12-09"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


source_rows = []


def source(dataset, file, url, release, license_note, member=""):
    path = HERE / dataset / "raw" / file
    with ZipFile(path) if member else open(path, "rb") as stream:
        data = stream.read(member) if member else stream.read()
    assert data, file
    source_rows.append(dict(dataset=dataset, local_file=f"{dataset}/raw/{file}",
                            archive_member=member, source_url=url, release=release,
                            retrieved_on=DAY, license=license_note, bytes=len(data),
                            sha256=sha256(data).hexdigest()))


def provenance():
    r = "https://github.com/raghavagps/anticp2"
    source("anticp2", "main_source.zip", r + "/tree/" + COMMIT, COMMIT,
           "GPL-3.0 repository license included; Git archive of selected original blobs")
    with ZipFile(HERE / "anticp2/raw/main_source.zip") as z:
        assert z.comment.decode() == COMMIT
        for member in z.namelist():
            if not member.endswith("/"):
                source("anticp2", "main_source.zip", r + "/blob/" + COMMIT + "/" + member,
                       COMMIT, "GPL-3.0 repository license; separate dataset grant unverified", member)
    source("anticp2", "paper.pdf", "https://webs.iiitd.edu.in/raghava/reprints/AntiCP2.pdf",
           "10.1093/bib/bbaa153", "Publisher copyright; author-hosted copy")
    source("anticp2", "download.html", "https://webs.iiitd.edu.in/raghava/anticp2/download.php",
           "Official download page", "Site documentation; separate license unverified")
    uci = "https://archive.ics.uci.edu/static/public/589/anticancer"
    for file, url in [("uci589.zip", uci + "+peptides.zip"),
                      ("uci589_encoded.zip", uci + "%2Bpeptides.zip")]:
        source("grisoni_breast", file, url, "UCI 589; 10.24432/C5T90F", "CC BY 4.0")
    assert digest(HERE / "grisoni_breast/raw/uci589.zip") == digest(HERE / "grisoni_breast/raw/uci589_encoded.zip")
    source("grisoni_breast", "uci589.zip", uci + "+peptides.zip", "UCI 589; 10.24432/C5T90F",
           "CC BY 4.0", "ACPs_Breast_cancer.csv")
    source("grisoni_breast", "uci589.html", "https://archive.ics.uci.edu/dataset/589/anticancer+peptides",
           "UCI 589 documentation", "UCI page notes CC BY 4.0 for the dataset")
    source("grisoni_breast", "paper.pdf", "https://link.springer.com/content/pdf/10.1007/s00894-019-4007-6.pdf",
           "10.1007/s00894-019-4007-6", "Publisher copyright; dataset license is separate")
    plos = "https://journals.plos.org/plosone/article/file?"
    doi = "10.1371/journal.pone.0136990"
    source("antiangiopred", "paper.xml", f"{plos}id={doi}&type=manuscript", doi, "CC BY")
    for number in ("003", "004", "005", "007"):
        item = f"{doi}.s{number}"
        source("antiangiopred", f"s{number}.docx", f"{plos}type=supplementary&id={item}", item, "CC BY")
    write(HERE / "source_provenance.csv", source_rows)
    for name in NAMES:
        write(HERE / name / "source_provenance.csv", [r for r in source_rows if r["dataset"] == name])


def verify(name):
    folder = HERE / name
    bench = read(folder / "benchmark_v1.csv")
    mapping = read(folder / "source_record_mapping.csv")
    assignments = read(folder / "grouped_assignments.csv")
    checks = read(folder / "fold_integrity.csv")
    assert len({r["sequence"] for r in bench}) == len(bench)
    assert len({r["record_id"] for r in mapping}) == len(mapping)
    assert Counter(r["benchmark_id"] for r in assignments if r["outer_role"] == "test") == {
        r["benchmark_id"]: 1 for r in bench}
    assert {r["benchmark_id"] for r in bench} == {r["benchmark_id"] for r in mapping if r["benchmark_id"]}
    assert {r["record_id"] for r in mapping if r["disposition"] != "retained"} == {
        r["record_id"] for r in read(folder / "exclusions.csv")}
    assert len(checks) == 25 and all(r["shared_families"] == "0" for r in checks)
    index = {r["benchmark_id"]: r for r in bench}
    for outer in range(1, 6):
        rows = [r for r in assignments if int(r["outer_fold"]) == outer]
        assert len(rows) == len(bench) and {r["benchmark_id"] for r in rows} == set(index)
        family = defaultdict(set)
        labels = defaultdict(set)
        for row in rows:
            item = index[row["benchmark_id"]]
            assert item["family_080"] == row["family_080"]
            slot = row["inner_validation_fold"]
            assert row["outer_role"] == ("train" if slot else "test")
            family[item["family_080"]].add(slot)
            labels[slot].add(item["label"])
        assert all(len(items) == 1 for items in family.values())
        assert set(labels) == {"", "1", "2", "3", "4"} and all(items == {"0", "1"} for items in labels.values())
    return json.loads((folder / "audit_statistics.json").read_text(encoding="utf-8"))


def inventory(stats):
    metadata = {
        "anticp2": ("AntiCP 2.0 main", "General anticancer peptide discrimination",
                   "Experiment-supported positive; author-curated AMP comparator",
                   "CancerPPD and earlier ACP/AMP datasets; exact overlap with all reference tasks",
                   "No harmonized anticancer assay evidence for comparator inactivity"),
        "grisoni_breast": ("UCI Grisoni breast subset", "Breast cancer assay-derived activity categories",
                          "Measurement-derived active and experimental inactive; PDB proxy negative",
                          "Same collection as lung, 879 exact inputs including all 750 virtual negatives",
                          "No released repeated split IDs; paper/UCI row identity unverified"),
        "antiangiopred": ("AntiAngioPred source", "Literature antiangiogenesis versus matched random fragments",
                          "Literature/patent positive; Swiss-Prot proxy negative",
                          "Four exact matches with AntiCP 2.0; publication-level independence unverified",
                          "No measured non-antiangiogenic comparator class"),
    }
    comparisons = []
    for name, (candidate, task, evidence, dependence, limitation) in metadata.items():
        s = stats[name]
        comparisons.append(dict(dataset=candidate, task=task, label_evidence_type=evidence,
                                positive=s["positive"], negative=s["negative"], family_count=s["families"],
                                positive_families=s["positive_families"], negative_families=s["negative_families"],
                                largest_family=s["largest_family_sizes"][0],
                                families_spanning_published_partitions=s["families_spanning_partitions"],
                                fold_feasibility="5 outer / 4 inner", known_dependence=dependence,
                                lock_status="locked for published-label evaluation",
                                lock_blockers="none for stated released-label task", limitations=limitation))
    write(HERE / "batch01_comparison.csv", comparisons)
    rows = read(HERE.parent / "hemopi2_audit/candidate_dataset_inventory_v5.csv")
    lookup = {r["dataset"]: r for r in comparisons}
    for row in rows:
        row["step12_label_evidence"] = ""
        status = lookup.get(row["candidate"])
        if status is None:
            continue
        row.update(status=status["lock_status"], acquisition_rank="",
                   counts=f"{status['positive']} positive / {status['negative']} negative, {status['family_count']} families",
                   overlap_and_dependence=status["known_dependence"], limitations=status["limitations"],
                   step12_label_evidence=status["label_evidence_type"])
    write(HERE / "candidate_dataset_inventory_v6.csv", rows)


def manifests():
    shared = [HERE / "prepare_batch.py", HERE / "finalize_batch.py"]
    for name in NAMES:
        folder = HERE / name
        files = sorted(folder.glob("raw/*")) + sorted(
            p for p in folder.iterdir() if p.is_file() and p.name != "sha256_manifest.csv") + shared
        write(folder / "sha256_manifest.csv",
              [dict(file=p.relative_to(ROOT).as_posix(), sha256=digest(p)) for p in files])
    inputs = [ROOT / "data/ACPs_Lung_cancer.csv",
              HERE.parent / "hemopi2_audit/hemopi2_benchmark_v1.csv",
              ROOT / "results/step86e_high_impact_main_figure_architecture.csv",
              ROOT / "results/step86f_high_impact_supplementary_architecture.csv"]
    files = [p for p in HERE.iterdir() if p.is_file() and p.name != "sha256_manifest.csv"]
    for name in NAMES:
        folder = HERE / name
        files.extend(p for p in folder.iterdir() if p.is_file())
        files.extend(p for p in (folder / "raw").iterdir() if p.is_file())
    write(HERE / "sha256_manifest.csv",
          [dict(file=p.relative_to(ROOT).as_posix(), sha256=digest(p)) for p in sorted(files + inputs)])
    for item in read(HERE / "sha256_manifest.csv"):
        assert digest(ROOT / item["file"]) == item["sha256"], item["file"]
    print(f"Verified {len(files + inputs)} file hashes and three nested assignment sets.")


if __name__ == "__main__":
    provenance()
    inventory({name: verify(name) for name in NAMES})
    manifests()
