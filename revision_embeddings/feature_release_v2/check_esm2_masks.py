"""Compare masks and numerical differences for the two flagged lung rows."""
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
STEP15=HERE.parent/"full_extraction"
sys.dont_write_bytecode=True
sys.path.insert(0,str(STEP15))
from build_features import ROOT, read, read_json, sha, write

def main():
    m=read_json(STEP15/"feature_manifest_v1.json")
    esm=m["esm2"]
    checkpoint=ROOT/esm["snapshot"]
    for name,expected in esm["files"].items():
        assert sha(checkpoint/name)==expected
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    assert tok.padding_side=="right"
    orig=read(ROOT/"derived/esm2_embedding_metadata.csv")
    seqs=[r["sequence"] for r in orig]
    old=np.load(ROOT/"derived/esm2_embeddings.npy",allow_pickle=False)
    new=np.load(STEP15/"cache/esm2/unique_vectors.npy",mmap_mode="r",allow_pickle=False)
    index=read(STEP15/"sequence_cache_index.csv")
    where={r["sequence"]:int(r["cache_row"]) for r in index}
    tol=esm["parity"]
    out=[]
    for pid in ("744","878"):
        j,= [i for i,r in enumerate(orig) if r["ID"]==pid]
        sequence=seqs[j]
        k=where[sequence]
        batch_start=int(k//64)*64
        rec=read_json(STEP15/"cache/esm2"/f"{batch_start:06d}.json")
        assert rec["start"]==batch_start
        before=seqs[(j//64)*64:(j//64)*64+64]
        after=[row["sequence"] for row in index[rec["start"]:rec["end"]]]
        def evidence(batch):
            em=tok(batch,return_tensors="pt",add_special_tokens=True,padding=True,truncation=False)
            ii=batch.index(sequence)
            at=em["attention_mask"][ii].bool()
            ids=em["input_ids"][ii]
            pool=torch.zeros_like(at)
            pool[1:int(at.sum())-1]=True
            assert int(at.sum())==len(sequence)+2
            assert ids[0].item()==tok.cls_token_id and ids[int(at.sum())-1].item()==tok.eos_token_id
            assert bool((ids[~at]==tok.pad_token_id).all())
            assert tok.convert_ids_to_tokens(ids[pool].tolist())==list(sequence)
            return dict(rows=len(batch),width=len(ids),pad=int((~at).sum()),
                        ids=ids[at].tolist(), mask=pool[at].tolist(), residue_ids=ids[pool].tolist())
        left,right=evidence(before),evidence(after)
        assert all(left[name]==right[name] for name in ("ids","mask","residue_ids"))
        x=old[j].astype(np.float64)
        y=new[k].astype(np.float64)
        delta=np.abs(y-x)
        bound=tol["atol"]+tol["rtol"]*np.abs(x)
        out.append(dict(peptide_id=pid,residue_count=len(sequence),
            original_batch_rows=left["rows"],original_batch_tokens=left["width"],original_right_pad=left["pad"],
            regenerated_batch_rows=right["rows"],regenerated_batch_tokens=right["width"],regenerated_right_pad=right["pad"],
            max_abs_difference=float(delta.max()),relative_l2=float(np.linalg.norm(y-x)/np.linalg.norm(x)),
            cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))),
            coordinates_outside_elementwise_tolerance=int((delta>bound).sum()),
            max_elementwise_exceedance_ratio=float((delta/bound).max()),
            attended_and_pooled_token_ids_identical=True,attended_span_pool_mask_identical=True))
    write(HERE/"esm2_flagged_rows.csv",out)
    for row in out:
        print(row)

if __name__=="__main__":
    main()
