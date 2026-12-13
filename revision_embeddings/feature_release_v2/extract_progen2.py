"""Resume frozen ProGen2-small inference on the Step 15 sequence index."""
from pathlib import Path
import os
import platform
import sys
from time import perf_counter

import numpy as np
import torch
import tokenizers
import transformers

HERE = Path(__file__).resolve().parent
STEP15 = HERE.parent / "full_extraction"
PG = STEP15 / "progen2"
CODE = PG / "official_code/progen2"
STEP14 = HERE.parent / "protbert_validation"
sys.dont_write_bytecode = True
sys.path[:0] = [str(STEP15), str(CODE)]
from build_features import atomic, dump, read, read_json, sha, workset, write
from models.progen.configuration_progen import ProGenConfig
from models.progen.modeling_progen import ProGenForCausalLM
from tokenizers import Tokenizer


def context():
    frozen = read_json(STEP15 / "feature_manifest_v1.json")
    spec = read_json(PG / "panel_spec.json")
    current = dict(python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, tokenizers=tokenizers.__version__)
    assert all(spec[k] == v for k, v in current.items())
    for name, digest in spec["pinned_sha256"].items():
        assert sha(PG / name) == digest, name
    import zipfile
    with zipfile.ZipFile(PG / "official_code.zip") as code:
        for path in ("models/progen/configuration_progen.py", "models/progen/modeling_progen.py"):
            assert (CODE / path).read_bytes() == code.read("progen2/" + path)
    paths = [STEP15 / "sequence_cache_index.csv", STEP15 / "task_id_mapping.csv"]
    for path in paths:
        assert sha(path) == frozen[path.stem + "_sha256"], path
    assert sha(STEP14 / "validation_panel.csv") == spec["panel_sha256"]
    assert sha(PG / "validation_embeddings.npy") == read_json(PG / "validation_metrics.json")["embedding_sha256"]
    contract = dict(panel_spec_sha256=sha(PG/"panel_spec.json"),
                    step15_manifest_sha256=sha(STEP15/"feature_manifest_v1.json"),
                    cache_index_sha256=sha(paths[0]), task_mapping_sha256=sha(paths[1]),
                    implementation_sha256=sha(__file__), atomic_helpers_sha256=sha(STEP15/"build_features.py"),
                    execution=dict(**current, cpu_threads=6, initial_batch_size=64, deterministic=True, numpy=np.__version__),
                    extraction=spec)
    receipt = HERE / "progen2_extraction_contract.json"
    if receipt.exists():
        assert read_json(receipt) == contract
    else:
        dump(receipt, contract)
    return contract, sha(receipt), read(paths[0])


class Inference:
    def __init__(self, contract):
        self.spec = contract["extraction"]
        torch.set_num_threads(self.spec["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        config = ProGenConfig.from_json_file(PG/"checkpoint/config.json")
        assert (config.n_layer,config.n_embd,config.n_positions) == (12,1024,self.spec["max_total_tokens"])
        self.tok = Tokenizer.from_file(str(CODE/"tokenizer.json"))
        assert [self.tok.token_to_id(t) for t in ["1","2","<|pad|>"]] == [3,4,0]
        state = torch.load(PG/"checkpoint/pytorch_model.bin", map_location="cpu", weights_only=True)
        self.model = ProGenForCausalLM(config).to(dtype=torch.float32)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        assert {p.dtype for p in self.model.parameters()} == {torch.float32}
        assert all(not m.training for m in self.model.modules())

    @torch.inference_mode()
    def __call__(self, seqs):
        enc = []
        for seq in seqs:
            tokens = self.tok.encode("1"+seq+"2",add_special_tokens=False)
            assert tokens.tokens == ["1",*seq,"2"] and len(tokens.ids) <= self.spec["max_total_tokens"]
            enc.append(tokens.ids)
        width = max(map(len,enc))
        ids=torch.tensor([s+[0]*(width-len(s)) for s in enc])
        mask=torch.tensor([[1]*len(s)+[0]*(width-len(s)) for s in enc])
        h=self.model.transformer(input_ids=ids, attention_mask=mask, use_cache=False,
                                 return_dict=True).last_hidden_state
        assert h.shape == (len(seqs),width,self.spec["dimension"]) and h.dtype==torch.float32 and not h.requires_grad
        return torch.stack([h[i,1:len(s)-1].mean(0) for i,s in enumerate(enc)]).numpy()


def compare(array, ref, tol):
    assert array.shape == ref.shape
    assert np.isfinite(array).all() and np.isfinite(ref).all()
    return dict(rows=len(array),max_abs_difference=float(np.abs(array-ref).max()),
                passes=bool(np.allclose(array,ref,**tol)))


def main():
    t = perf_counter()
    contract,fingerprint,index = context()
    assert len(index) == 27220 and len({r["sequence_key"] for r in index}) == len(index)
    spec = contract["extraction"]
    fn = Inference(contract)
    panel = read(STEP14/"validation_panel.csv")
    ref=np.load(PG/"validation_embeddings.npy",allow_pickle=False)
    baseline=compare(np.concatenate([fn([r["original_sequence"] for r in panel[i:i+4]]) for i in range(0,len(panel),4)]),
                     ref,spec["tolerance"])
    assert baseline["passes"],baseline
    dump(HERE/"progen2_preflight.json",baseline)
    directory = HERE/"cache/progen2"
    directory.mkdir(parents=True,exist_ok=True)
    start,new_batches,resumed=0,0,0
    batch_size=contract["execution"]["initial_batch_size"]
    while start < len(index):
        path = directory/f"{start:06d}.npz"
        receipt=path.with_suffix(".json")
        if receipt.exists():
            saved=read_json(receipt)
            end=saved["end"]
            assert saved["contract_sha256"]==fingerprint and saved["sha256"]==sha(path)
            assert saved["start"]==start and start<end<=len(index)
            with np.load(path,allow_pickle=False) as chunk:
                assert chunk["keys"].tolist()==[r["sequence_key"] for r in index[start:end]]
                assert chunk["vectors"].shape==(end-start,spec["dimension"])
                assert chunk["vectors"].dtype==np.float32 and np.isfinite(chunk["vectors"]).all()
            start=end
            resumed+=1
            continue
        end=min(start+batch_size,len(index))
        rows=index[start:end]
        timer=perf_counter()
        try:
            array=fn([r["sequence"] for r in rows])
        except (MemoryError, RuntimeError) as error:
            if not isinstance(error,MemoryError) and not any(s in str(error).lower() for s in
                    ("out of memory","can't allocate memory","not enough memory")):
                raise
            if batch_size==1:
                raise
            old=batch_size
            batch_size=max(1,batch_size//2)
            with (HERE/"progen2_memory_retries.jsonl").open("a",encoding="utf-8") as dest:
                import json
                dest.write(json.dumps(dict(start=start,prior_batch_size=old,reduced_batch_size=batch_size,error=str(error)))+"\n")
            continue
        elapsed=perf_counter()-timer
        assert array.shape==(len(rows),spec["dimension"]) and array.dtype==np.float32 and np.isfinite(array).all()
        keys=np.asarray([r["sequence_key"] for r in rows])
        atomic(path,lambda file: np.savez(file,keys=keys,vectors=array))
        dump(receipt,dict(start=start,end=end,contract_sha256=fingerprint,sha256=sha(path),
                          seconds=elapsed,peak_process_bytes=workset(),batch_size_setting=batch_size))
        new_batches+=1
        start=end
        if new_batches%16==1 or end==len(index):
            print(f"Committed {end}/{len(index)} sequences",flush=True)
    dump(HERE/"progen2_run.json",dict(new_batches=new_batches,resumed_batches=resumed,
                                     last_session_seconds=perf_counter()-t,peak_process_bytes=workset()))
    print("ProGen2 extraction complete.",flush=True)


if __name__=="__main__":
    main()
