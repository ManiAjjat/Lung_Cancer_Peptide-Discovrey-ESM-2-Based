"""Investigate ESM-2 lung differences using the original 64-row batch layout."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.dont_write_bytecode = True
from build_features import HERE, ROOT, Encoder, compare, dump, read, read_json, sha, write

def main():
    start = perf_counter()
    m = read_json(HERE / "feature_manifest_v1.json")
    t = m["esm2"]["parity"]
    meta = read(ROOT / "derived/esm2_embedding_metadata.csv")
    expect = np.load(ROOT / "derived/esm2_embeddings.npy", allow_pickle=False)
    index = read(HERE / "sequence_cache_index.csv")
    locations = {r["sequence"]: int(r["cache_row"]) for r in index}
    new = np.load(HERE / "cache/esm2/unique_vectors.npy", mmap_mode="r")
    seqs = [r["sequence"] for r in meta]
    assert [int(r["embedding_row"]) for r in meta] == list(range(901))
    assert len(set(seqs)) == 901
    model = Encoder("esm2", m)
    groups = [seqs[i:i+64] for i in range(0, len(seqs), 64)]
    rerun = []
    for group in groups:
        torch.cuda.empty_cache()
        rerun.append(model(group))
    rerun = np.concatenate(rerun)
    length_sorted = new[[locations[s] for s in seqs]]
    rows, flagged = [], []
    for i, (row, x, y, z) in enumerate(zip(meta, length_sorted, rerun, expect)):
        early = compare(x[None], z[None], t)
        if not (early["elementwise_pass"] and early["cosine_pass"]):
            a = compare(y[None], z[None], t)
            group = groups[i // 64]
            lo=(locations[row["sequence"]]//64)*64
            alt = index[lo:lo+64]
            ids=[ob["sequence"] for ob in alt]
            exact_sweep = model(ids)[ids.index(row["sequence"])]
            single = model([row["sequence"]])[0]
            flagged.append(dict(peptide_id=row["ID"], residues=len(row["sequence"]),
                original_batch_width=max(map(len,group))+2, sorted_batch_width=max(map(len,ids))+2,
                sorted_vs_original_max_abs=early["max_abs_difference"],
                original_layout_rerun_vs_original_max_abs=a["max_abs_difference"],
                original_layout_exact=bool(np.array_equal(y,z)),
                sorted_layout_rerun_vs_sorted_max_abs=float(np.abs(exact_sweep-x).max()),
                single_vs_original_max_abs=float(np.abs(single-z).max()),
                single_vs_sorted_max_abs=float(np.abs(single-x).max())))
        rows.append(dict(peptide_id=row["ID"], original_layout_reproduced=bool(np.array_equal(y,z)),
                         original_layout_max_abs=float(np.abs(y-z).max())))
    write(HERE/"esm2_original_layout_comparison.csv",rows)
    write(HERE/"esm2_lung_outliers.csv",flagged)
    out=dict(original_layout_vs_original=compare(rerun,expect,t),
        original_layout_bit_identical_rows=sum(r["original_layout_reproduced"] for r in rows),
        originally_flagged_rows=flagged,device=str(model.device),attention=model.attention_backend,
        elapsed_seconds=perf_counter()-start)
    dump(HERE/"esm2_lung_diagnostic.json",out)
    print(out)

if __name__=="__main__":
    main()
