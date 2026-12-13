"""Validate the official ProGen2-small encoder view on the frozen Step 14 panel."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import psutil
import torch
import transformers
import tokenizers
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
CODE = HERE/"official_code/progen2"
CKPT = HERE/"checkpoint"
PANEL = HERE.parents[1]/"protbert_validation/validation_panel.csv"
sys.dont_write_bytecode = True
sys.path.insert(0,str(CODE))
from models.progen.configuration_progen import ProGenConfig
from models.progen.modeling_progen import ProGenForCausalLM


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run():
    t0 = perf_counter()
    cpu_threads = 6
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    with PANEL.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==19
    config = ProGenConfig.from_json_file(CKPT/"config.json")
    assert config.n_layer == 12 and config.n_embd == 1024 and config.n_positions == 1024
    tok = Tokenizer.from_file(str(CODE/"tokenizer.json"))
    atol, rtol = 2e-4, 2e-5
    assert (tok.token_to_id("1"),tok.token_to_id("2"),tok.token_to_id("<|pad|>")) == (3,4,0)
    params = dict(repository="https://github.com/salesforce/progen",
                  official_commit="c27a419c234a0997923761e1fe7daffcebf0eaf5",
                  checkpoint="progen2-small",
                  source="https://storage.googleapis.com/sfr-progen-research/checkpoints/progen2-small.tar.gz",
                  source_generation="1655759177642420", upstream_md5="a36f592790680d7fd7c5cc797d3b8118",
                  pinned_sha256={p.relative_to(HERE).as_posix():digest(p) for p in
                     [HERE/"official_code.zip", HERE/"progen2-small.tar.gz", CKPT/"config.json",
                      CKPT/"pytorch_model.bin", CODE/"tokenizer.json", HERE/"official_code/LICENSE.txt"]},
                  panel_sha256=digest(PANEL), dimension=config.n_embd, max_total_tokens=config.n_positions,
                  max_residues=config.n_positions-2, residue_tokenization="literal 1 + contiguous sequence + literal 2; no added tokens",
                  literal_boundary_token_ids=[3,4], right_pad_id=0, attention="causal",
                  pooling="mean over residue positions only from final normalized transformer hidden state",
                  dtype="float32", device="cpu", cpu_threads=cpu_threads, use_cache=False,
                  tolerance=dict(atol=atol,rtol=rtol), python=platform.python_version(), torch=torch.__version__,
                  transformers=transformers.__version__, tokenizers=tokenizers.__version__)
    (HERE/"panel_spec.json").write_text(json.dumps(params,indent=2)+"\n",encoding="utf-8")
    state = torch.load(CKPT/"pytorch_model.bin",map_location="cpu",weights_only=True)
    model = ProGenForCausalLM(config).to(dtype=torch.float32)
    result = model.load_state_dict(state,strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    del state
    model.eval().requires_grad_(False)
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    loaded = perf_counter()
    encoded = {}
    for r in rows:
        s=r["original_sequence"]
        seq=tok.encode("1"+s+"2",add_special_tokens=False)
        assert seq.tokens == ["1",*s,"2"] and len(seq.ids) <= config.n_positions
        encoded[r["panel_id"]] = seq.ids

    @torch.inference_mode()
    def extract(order, batch_size):
        out = {}
        for lo in range(0,len(order),batch_size):
            part=order[lo:lo+batch_size]
            batch=[encoded[r["panel_id"]] for r in part]
            width=max(map(len,batch))
            input_ids=torch.tensor([s+[0]*(width-len(s)) for s in batch])
            mask=torch.tensor([[1]*len(s)+[0]*(width-len(s)) for s in batch])
            hidden=model.transformer(input_ids=input_ids,attention_mask=mask,use_cache=False,
                                      return_dict=True).last_hidden_state
            assert hidden.shape==(len(part),width,1024) and hidden.dtype==torch.float32
            for i,r in enumerate(part):
                out[r["panel_id"]]=hidden[i,1:len(batch[i])-1].mean(0).numpy()
        return np.stack([out[r["panel_id"]] for r in rows])

    mixed=[r for pair in zip(rows[:9], reversed(rows[10:])) for r in pair]+[rows[9]]
    ref=extract(rows,1)
    batch=extract(mixed,4)
    reversed_batch=extract(list(reversed(mixed)),4)
    repeat=extract(mixed,4)
    assert batch.shape==(19,1024) and np.isfinite(batch).all()
    checks={name: dict(max_abs_difference=float(np.abs(a-b).max()),passes=bool(np.allclose(a,b,atol=atol,rtol=rtol)))
            for name,a,b in [("padded_vs_single",batch,ref),("order_vs_padded",reversed_batch,batch),
                             ("repeated_vs_padded",repeat,batch)]}
    print(checks,flush=True)
    assert all(r["passes"] for r in checks.values())
    np.save(HERE/"validation_embeddings.npy",batch,allow_pickle=False)
    memory=psutil.Process().memory_info()
    metrics=dict(status="passed",shape=list(batch.shape),checks=checks,model_load_and_hash_seconds=loaded-t0,
                 elapsed_seconds=perf_counter()-t0,peak_process_bytes=getattr(memory,"peak_wset",memory.rss),
                 embedding_sha256=digest(HERE/"validation_embeddings.npy"))
    (HERE/"validation_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(metrics,flush=True)


if __name__=="__main__":
    run()
