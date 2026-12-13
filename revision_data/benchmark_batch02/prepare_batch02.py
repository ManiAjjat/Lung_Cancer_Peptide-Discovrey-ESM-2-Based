"""Parse the bounded Batch 02 releases and reuse the Batch 01 audit rules."""
import argparse
from collections import Counter
import csv
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import openpyxl
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("batch01_audit", HERE.parent / "benchmark_batch01/prepare_batch.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
audit.HERE = HERE


def aippred(raw):
    result = []
    for suffix, partition, expected in [("Train", "benchmarking", {0: 1887, 1: 1258}),
                                         ("Test", "independent", {0: 629, 1: 420})]:
        file = f"aip{suffix}.csv"
        rows = audit.read(raw / file)
        assert Counter(int(row["y_func"]) for row in rows) == expected
        for i, row in enumerate(rows, 2):
            label = int(row["y_func"])
            assert ("Positive" if label else "Negative") in row["name"].split("_")
            result.append(audit.record(file, f"row:{i}; {row['name']}", partition, row["seq"],
                                       row["y_func"], label, "iedb_cytokine_response" if label else
                                       "iedb_cytokine_test_negative"))
    return result


def sanders(raw):
    paper = ET.parse(raw / "paper.xml")
    result = []
    for table_no, file, label, expected in [(7, "pos.txt", 1, 111), (8, "neg.txt", 0, 34)]:
        tables = [table for table in paper.findall(".//{*}table-wrap")
                  if (table.findtext("{*}label") or "").strip().rstrip(".") == f"Table {table_no}"]
        table, = tables
        entries = table.findall(".//{*}tbody/{*}tr")
        source = ["".join(entry.find("{*}td").itertext()).strip() for entry in entries]
        rows = (raw / file).read_text(encoding="utf-8-sig").splitlines()
        assert len(rows) == expected == len(source)
        assert Counter(s.strip() for s in rows) == Counter(source)
        for line, sequence in enumerate(rows, 1):
            result.append(audit.record(file, f"line:{line}; paper table {table_no}", "unbalanced_dataset_1",
                                       sequence, "known_CPP" if label else "known_non_CPP", label,
                                       "literature_vendor_known_cpp" if label else "literature_known_non_cpp"))
    return result


def idppiv(raw):
    result = []
    for tag, expected in [("train", 532), ("test", 133)]:
        file = f"DPPIV_{tag}.xlsx"
        w = openpyxl.load_workbook(raw / file, read_only=True, data_only=True)
        sheet = w.active
        iterator = iter(sheet.values)
        assert next(iterator) == ("sequence", "label")
        rows = list(iterator)
        w.close()
        assert Counter(label for _, label in rows) == {0: expected, 1: expected}
        for i, (sequence, label) in enumerate(rows, 2):
            result.append(audit.record(file, f"{sheet.title}:{i}", "DPPIV-CV" if tag == "train" else "DPPIV-IND",
                                       sequence, label, label, "literature_biopep_inhibitor" if label else
                                       "literature_drawn_noninhibitor_comparator"))
    return result


def ahtpin(raw):
    result = []
    with ZipFile(raw / "source.zip") as repository:
        member, = [n for n in repository.namelist() if n.endswith(".zip")]
        with ZipFile(io.BytesIO(repository.read(member))) as data:
            for tag, label in [("pos", 1), ("neg", 0)]:
                filename = f"medium{tag}.txt"
                path, = [n for n in data.namelist() if n.endswith(filename + ".pdf")]
                pages = PdfReader(io.BytesIO(data.read(path))).pages
                extracted = []
                for i, page in enumerate(pages, 1):
                    for j, line in enumerate(page.extract_text().splitlines(), 1):
                        if not line.strip() or re.search(r"https?://|08/05/2026|^\d/6$", line.strip()):
                            continue
                        extracted.append((i, j, line))
                assert len(extracted) == 368, (tag, len(extracted))
                text_file = raw / filename
                if text_file.exists() and text_file.stat().st_size:
                    assert [s.strip() for _, _, s in extracted] == text_file.read_text().split()
                for i, j, sequence in extracted:
                    result.append(audit.record("source.zip", f"{path}:page{i}:line{j}", "not_released",
                                               sequence, tag, label, "curated_antihypertensive" if label else
                                               "length_matched_swiss_prot_proxy"))
    return result


def nonfouling(raw):
    # PeptideBERT convert_encodings.py defines this input alphabet.
    alphabet = " ARNDCQEGHILKMFPSTWYV"
    result = []
    for role, array_key, expected, label in [
        ("positive", "arr_0", 3600, 1), ("negative", "seqs", 13585, 0),
    ]:
        file = f"human-{role}.npz"
        with np.load(raw / file, allow_pickle=False) as archive:
            encoded = archive[array_key]
            assert encoded.shape == (expected, 200)
            assert np.all(np.isfinite(encoded)) and np.all(encoded == encoded.astype(np.int32))
            assert encoded.min() == 0 and encoded.max() < len(alphabet)
            for i, row in enumerate(encoded.astype(np.uint8)):
                sequence = "".join(alphabet[k] for k in row).rstrip()
                assert " " not in sequence, (role, i)
                result.append(audit.record(file, f"{array_key}[{i}]", "not_released", sequence, role,
                                           label, "composition_defined_nonfouling_reference" if label else
                                           "mixed_solubility_hemolysis_scrambled_proxy"))
    return result


LOADERS = {"aippred": aippred, "sanders_cpp": sanders, "idppiv": idppiv,
           "ahtpin": ahtpin, "nonfouling": nonfouling}


def prepare(name):
    path = HERE / name
    records = LOADERS[name](path / "raw")
    for row in records:
        row["chemical_identity"] = "sequence_only; stereochemistry_and_modifications_unresolved"
    audit.audit(name, records)
    status_file = path / "audit_statistics.json"
    status = json.loads(status_file.read_text(encoding="utf-8"))
    status["released_partitions"] = dict(Counter(r["published_partition"] for r in records))
    if len(status["released_partitions"]) < 2:
        status["families_spanning_partitions"] = None
    status_file.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(name, status["status"], status["positive"], status["negative"], status["families"],
          status["folds"], status["exclusions"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="*", choices=tuple(LOADERS))
    args = cli.parse_args()
    for candidate in args.tasks or LOADERS:
        prepare(candidate)

