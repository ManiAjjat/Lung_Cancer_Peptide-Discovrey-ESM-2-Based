"""Publish hash-verified completed attempts after a Windows directory rename failure."""
from pathlib import Path
import shutil
from time import sleep
from uuid import uuid4

from production import OUT, MANIFEST, folder, p, verify_inputs


def move(source, destination):
    for attempt in range(7):
        try:
            source.rename(destination)
            return
        except PermissionError:
            if attempt == 6:
                raise
            sleep(.25 * (attempt + 1))


def main():
    verify_inputs()
    digest = p.sha(MANIFEST)
    for path in (OUT / "attempts").glob("*/*/*/production_receipt.json"):
        receipt = p.load(path)
        key = tuple(receipt["key"])
        dest = folder(key)
        if not dest.exists() or receipt["status"] != "accepted":
            continue
        failed = p.load(dest / "production_receipt.json")
        log = dest / "worker.log"
        if failed["origin"] != "worker_process" or not log.exists():
            continue
        traceback = log.read_text(encoding="utf-8")
        if "stage.rename(dest)" not in traceback or "PermissionError: [WinError 5]" not in traceback:
            continue
        assert receipt["manifest_sha256"] == failed["manifest_sha256"] == digest
        assert failed["key"] == list(key)
        for name, sha256 in receipt["files"].items():
            assert p.sha(path.parent / name) == sha256
        archive = OUT / "publication_failures" / ("_".join(map(str, key)) + "_" + uuid4().hex)
        archive.parent.mkdir(exist_ok=True)
        copy = dest.with_name(dest.name + "_publish_" + uuid4().hex)
        shutil.copytree(path.parent, copy)
        for name, sha256 in receipt["files"].items():
            assert p.sha(copy / name) == sha256
        move(dest, archive)
        try:
            move(copy, dest)
        except Exception:
            move(archive, dest)
            raise
        print(*key, "recovered already-sealed outputs", flush=True)


if __name__ == "__main__":
    main()
