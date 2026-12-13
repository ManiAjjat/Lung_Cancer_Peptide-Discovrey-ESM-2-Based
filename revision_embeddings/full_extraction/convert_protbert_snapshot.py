"""Reserialize the verified Step 14 encoder exactly as float32 safetensors."""
from pathlib import Path
from hashlib import file_digest
from shutil import copyfile

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
source = HERE.parent / "protbert_validation/checkpoint"
output = HERE / "protbert_gpu_snapshot"
with (source / "pytorch_model.bin").open("rb") as f:
    assert file_digest(f, "sha256").hexdigest() == "6ea3edd26cfefc3111176100ee2a027ed510f9c86b63e5b53a2a050b59f2af9d"
state = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
encoder = {k.removeprefix("bert."): value.contiguous() for k, value in state.items()
           if k.startswith("bert.") and not k.startswith("bert.pooler.")}
assert len(encoder) > 0 and all(value.dtype == torch.float32 for value in encoder.values())
output.mkdir(exist_ok=True)
save_file(encoder, output / "model.safetensors", metadata={"format": "pt"})
for name in ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
    copyfile(source / name, output / name)
