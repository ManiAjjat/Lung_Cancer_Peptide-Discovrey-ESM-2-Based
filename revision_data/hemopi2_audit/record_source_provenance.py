"""Verify retained upstream bytes and record their source identifiers."""
import csv
from datetime import datetime
from hashlib import md5, sha1, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
tree = json.loads((RAW / "github_tree.json").read_text(encoding="utf-8-sig"))
commit = tree["sha"]
blobs = {Path(entry["path"]).name: entry for entry in tree["tree"] if entry["type"] == "blob"}
zenodo = json.loads((RAW / "zenodo_metadata.json").read_text(encoding="utf-8-sig"))
release = {entry["key"]: entry for entry in zenodo["files"]}
pmc = "https://pmc-oa-opendata.s3.amazonaws.com/"
prefix = "PMC11794569.1/"
pmc_listing = ET.parse(RAW / "pmc_index.xml")
etags = {item.findtext("{*}Key"): item.findtext("{*}ETag").strip('"')
         for item in pmc_listing.findall("{*}Contents")}
rows = []
for path in sorted(RAW.iterdir()):
    data = path.read_bytes()
    github_url = zenodo_url = pmc_url = git_blob = archive_md5 = pmc_etag = ""
    if path.name in blobs:
        blob = blobs[path.name]
        git_blob = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert git_blob == blob["sha"], path.name
        github_url = f"https://raw.githubusercontent.com/raghavagps/hemopi2/{commit}/{blob['path']}"
    if path.name in release and path.name.endswith("_dataset.csv"):
        entry = release[path.name]
        archive_md5 = md5(data).hexdigest()
        assert entry["checksum"] == f"md5:{archive_md5}", path.name
        zenodo_url = entry["links"]["self"]
    if path.name in {"article.xml", "pmc_index.xml"} or path.suffix == ".pdf":
        key = prefix + ("PMC11794569.1.xml" if path.name == "article.xml" else path.name)
        if path.name == "pmc_index.xml":
            pmc_url = pmc + "?list-type=2&prefix=PMC11794569.1%2F"
        else:
            pmc_url = pmc + key
            pmc_etag = etags[key]
            assert md5(data).hexdigest() == pmc_etag, path.name
    if path.name == "github_tree.json":
        github_url = tree["url"] + "?recursive=1"
    if path.name == "zenodo_metadata.json":
        zenodo_url = "https://zenodo.org/api/records/14676712"
    assert github_url or zenodo_url or pmc_url, path.name
    rows.append(dict(file=f"raw/{path.name}", github_url=github_url, zenodo_url=zenodo_url,
                     pmc_url=pmc_url, github_commit=commit if github_url else "",
                     zenodo_release="14676712 v1" if zenodo_url else "",
                     pmc_version="PMC11794569.1" if pmc_url else "",
                     staged_file_date=datetime.fromtimestamp(path.stat().st_mtime).date().isoformat(),
                     verified_date="2026-12-09", bytes=len(data), github_blob_sha1=git_blob,
                     zenodo_md5=archive_md5, pmc_etag=pmc_etag, sha256=sha256(data).hexdigest()))
with (HERE / "source_provenance.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
