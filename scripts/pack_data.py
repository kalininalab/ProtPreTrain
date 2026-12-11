"""Pack a processed foldcomp database into flat arrays that training memory-maps.

Reading one structure out of the HDF5 chunks costs tens of ms on a network filesystem; from these it is a slice of two
arrays (``processed*/packed/``), which hpc/warm.sh can pull into the page cache before training:

    python scripts/pack_data.py --dataset highquality_clust30 --min_length 17 --num_workers 16
"""

import argparse
import os

import h5py
import numpy as np
import torch_geometric.transforms as T
from joblib import Parallel, delayed

from step.data import FoldCompDataModule


def read_chunk(path: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    """Residue types and coordinates of the entries of one HDF5 chunk, concatenated in index order."""
    with h5py.File(path, "r") as f:
        groups = [f[name] for i in range(start, end) if (name := f"data_{i}") in f]
        if not groups:
            return np.empty(0, np.uint8), np.empty((0, 3), np.float32)
        x = np.concatenate([g["x"][:] for g in groups]).astype(np.uint8)
        return x, np.concatenate([g["pos"][:] for g in groups]).astype(np.float32)


def main():
    """Write offsets.npy, x.npy and pos.npy, then compare random entries with the HDF5 chunks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--min_length", type=int, default=0, help="As used to process the database")
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    dm = FoldCompDataModule(
        db_name=args.dataset,
        pre_transforms=[T.Center(), T.NormalizeRotation()],  # as in train.py: only locates the processed chunks
        num_workers=args.num_workers,
        min_length=args.min_length,
    )
    ds = dm._dataset()
    lengths = ds.lengths()
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    path = f"{ds.processed_dir}/packed"
    os.makedirs(path, exist_ok=True)
    if os.path.exists(f"{path}/offsets.npy"):
        raise FileExistsError(f"{path} is already packed; remove it to pack again")
    x = np.lib.format.open_memmap(f"{path}/x.npy", mode="w+", dtype=np.uint8, shape=(int(offsets[-1]),))
    pos = np.lib.format.open_memmap(f"{path}/pos.npy", mode="w+", dtype=np.float32, shape=(int(offsets[-1]), 3))
    chunks = ds._get_chunks()
    results = Parallel(n_jobs=args.num_workers, return_as="generator")(
        delayed(read_chunk)(ds._chunk_name(start), start, end) for start, end in chunks
    )
    for i, ((start, end), (chunk_x, chunk_pos)) in enumerate(zip(chunks, results, strict=True)):
        a, b = offsets[start], offsets[end]
        assert len(chunk_x) == b - a, f"chunk {start}: {len(chunk_x)} residues, lengths.npy says {b - a}"
        x[a:b], pos[a:b] = chunk_x, chunk_pos
        if i % 500 == 0:
            print(f"{i}/{len(chunks)} chunks", flush=True)
    x.flush(), pos.flush()

    check = np.random.default_rng(0).choice(np.flatnonzero(lengths), min(500, (lengths > 0).sum()), replace=False)
    for i in check:
        want = ds.get(int(i))  # still HDF5: this object looked for packed files before they existed
        a, b = offsets[i], offsets[i + 1]
        assert np.array_equal(x[a:b], want.x.numpy()) and np.array_equal(pos[a:b], want.pos.numpy()), f"entry {i}"
    np.save(f"{path}/offsets.npy", offsets)  # last: its presence marks the pack as complete
    print(
        f"packed {(lengths > 0).sum()} structures, {offsets[-1]} residues into {path}; {len(check)} entries verified"
    )


if __name__ == "__main__":
    main()
