"""Verify and stage only the official ProGen2-small files used by the panel."""
from pathlib import Path
from zipfile import ZipFile
from tarfile import open as taropen
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
archive = HERE / "progen2-small.tar.gz"
with archive.open("rb") as f:
    assert archive.stat().st_size == 561673660
    assert hashlib.file_digest(f,"md5").hexdigest() == "a36f592790680d7fd7c5cc797d3b8118"
code = HERE / "official_code"
code.mkdir(exist_ok=True)
with ZipFile(HERE / "official_code.zip") as z:
    assert z.comment.decode() == "c27a419c234a0997923761e1fe7daffcebf0eaf5"
    for name in z.namelist():
        if name.endswith("/"):
            continue
        dest = (code/name).resolve()
        assert code in dest.parents
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(z.read(name))
checkpoint = HERE / "checkpoint"
checkpoint.mkdir(exist_ok=True)
with taropen(archive,"r:gz") as t:
    for item in t:
        if item.name in ("./config.json","./pytorch_model.bin"):
            with t.extractfile(item) as f, (checkpoint / Path(item.name).name).open("wb") as out:
                shutil.copyfileobj(f,out)
config = json.loads((checkpoint/"config.json").read_text())
print(json.dumps(config,indent=2))
