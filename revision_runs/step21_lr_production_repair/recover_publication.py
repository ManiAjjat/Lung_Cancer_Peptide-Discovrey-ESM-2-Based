"""Recover only sealed Step 21 attempts if a Windows rename failed."""
import json
from time import sleep

from run_repairs import OUT,AMEND,KEYS,p,parent,folder,checked_receipt


def recover():
    for key in KEYS:
        if checked_receipt(key) is not None:
            continue
        logs=sorted(OUT.glob(f"outer_{key[1]}_*.log"))
        blocked=[f for f in logs if "stage.rename(dest)" in f.read_text(encoding="utf-8")
                 and "PermissionError: [WinError 5]" in f.read_text(encoding="utf-8")]
        if not blocked:
            continue
        candidates=list((OUT/"attempts").glob(f"nonfouling_{key[1]}_lr_esm2_*/lr/esm2/production_receipt.json"))
        matching=[f for f in candidates if p.load(f)["manifest_sha256"]==p.sha(parent.MANIFEST)
                  and p.load(f)["amendment_sha256"]==p.sha(AMEND) and p.load(f)["key"]==list(key)]
        if len(matching)!=1:
            continue
        receipt=matching[0]
        r=p.load(receipt)
        for name,digest in r["files"].items():
            assert p.sha(receipt.parent/name)==digest
        digest=p.sha(receipt)
        dest=folder(key)
        dest.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(7):
            try:
                receipt.parent.rename(dest)
                break
            except PermissionError:
                if attempt==6:
                    raise
                sleep(.25*(attempt+1))
        assert p.sha(dest/receipt.name)==digest and checked_receipt(key)==r
        p.append(OUT/"publication_recovery.jsonl",dict(key=list(key),receipt=p.ref(dest/receipt.name),
                 windows_error_logs=[p.ref(log) for log in blocked],verified_files=r["files"]))
