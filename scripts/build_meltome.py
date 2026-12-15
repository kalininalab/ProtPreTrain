"""Build the Meltome Atlas melting-temperature regression dataset (cluster split) with AlphaFold structures.

    python scripts/build_meltome.py

Writes the raw files step.data.MeltomeDataset reads to data/meltome/raw/:

- ``meltome_{train,valid,test}.json``: one record per unique sequence, ``id`` (UniProt accession), ``y`` (melting
  temperature, deg C) and ``sequence``.
- ``meltome_structures.h5``: ``id`` -> float32 (N, 3) CA coordinates of its AlphaFold structure.

Source: Jarzab et al., Nat Methods 17:495 (2020), as split by the HuggingFace dataset
``cradle-bio/meltome_cluster_split`` (train/valid/test parquet files; ``seq_id`` is ``<UniProt accession>_<species>``).
This is the Meltome Atlas PLMSommelier used (arXiv:2608.12090, Table 3: 30,231 proteins), so STEP's numbers are
comparable with its. The test split has one row per sequence and is not touched, except for proteins without a
matching AlphaFold model. Differences from the HF table, all deliberate:

- A sequence measured several times in train/valid is one row with the mean Tm.
- All lengths are kept, as in PLMSommelier; ``--max_length N`` drops longer sequences.
- Structures are the current AlphaFold DB models (v6; v4 files are gone). A protein is kept only if the model's
  sequence equals the measured one: this drops UniProt sequence updates and the fragment-modelled giants.
"""

import argparse
import collections
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from build_deeploc import download  # same directory: pinned-hash downloader

from step.data.parsers import ProtStructure

HF = "https://huggingface.co/datasets/cradle-bio/meltome_cluster_split/resolve/12096fd3f70feb8d35cd5b0532e38f359293c28e/data/"
SHA256 = {
    "train": "0ccf5723eab5012dfb4b08c0947cfd780542296f583cf4326719b668a9c2391e",
    "valid": "46d3f65d4469f9dfa629fc81da2bd9f3fea9d926576336a2c8a5692add824b0b",
    "test": "d61324103eddd497c09a3001c4759a035fe9e49c8b7ce6729b0fb184210eb5fc",
}
AFDB = "https://alphafold.ebi.ac.uk/files/AF-{}-F1-model_v6.pdb"
USER_AGENT = "STEP-build_meltome/1.0 (https://github.com/kalininalab/ProtPreTrain)"


def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sequence: mean target, split test/valid/train (valid only if every row of it is)."""
    df = df.assign(valid=df["validation"].fillna(False).astype(bool))
    rows = df.groupby("sequence", sort=False).agg(y=("target", "mean"), set=("set", "first"), valid=("valid", "all"))
    assert (df.groupby("sequence")["set"].nunique() == 1).all(), "a sequence is in both train and test"
    rows["split"] = np.where(rows["set"] == "test", "test", np.where(rows["valid"], "valid", "train"))
    return rows.reset_index()[["sequence", "y", "split"]]


def fetch_ca(acc: str, cache: Path):
    """(sequence, CA coordinates) of the AlphaFold model of acc, or None if there is none (HTTP 404).

    Answers are cached in ``cache``, so a build interrupted by a flaky connection resumes where it stopped.
    """
    hit, miss = cache / f"{acc}.npz", cache / f"{acc}.none"
    if miss.exists():
        return None
    if hit.exists():
        with np.load(hit) as z:
            return str(z["seq"]), z["ca"]
    err = None
    for attempt in range(10):
        try:
            req = urllib.request.Request(AFDB.format(acc), headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                struct = ProtStructure(resp.read().decode())
            seq, ca = struct.get_sequence(), struct.get_coords().numpy().astype(np.float32)
            np.savez(hit, seq=seq, ca=ca)
            return seq, ca
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.touch()
                return None
            err = e
        except OSError as e:
            err = e
        time.sleep(min(2**attempt, 60))  # 429 = rate limited: back off
    raise RuntimeError(f"{acc}: AlphaFold DB did not answer after 10 tries, last error: {err!r}")


def main():
    """Download, match accessions, fetch structures, write raw files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/meltome", help="Dataset root; raw files go to <root>/raw")
    parser.add_argument(
        "--max_length", type=int, default=0, help="Drop longer sequences; 0 (default) keeps all, as PLMSommelier did"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel AlphaFold DB requests (more only get HTTP 429)"
    )
    args = parser.parse_args()
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    parts = []
    for split, sha in SHA256.items():
        path = download(f"{HF}{split}-00000-of-00001.parquet", root / "download" / f"{split}.parquet", sha)
        parts.append(pd.read_parquet(path).assign(split=split))
    hf = pd.concat(parts, ignore_index=True)
    seq2acc = hf.groupby("sequence")["seq_id"].agg(lambda ids: sorted({i.split("_")[0] for i in ids})).to_dict()
    hf = hf.assign(validation=hf["split"] == "valid", set=np.where(hf["split"] == "test", "test", "train"))
    df = collapse(hf)
    print(f"cluster split: {len(hf)} rows, {len(df)} unique sequences")
    if args.max_length:
        df = df[df.sequence.str.len() <= args.max_length]
        print(f"{len(df)} with at most {args.max_length} residues")

    cands = {s: seq2acc[s] for s in df.sequence}
    accs = sorted({a for v in cands.values() for a in v})
    print(f"{len(accs)} candidate accessions; fetching AlphaFold DB models with {args.workers} workers")
    cache = root / "download" / "af"
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        structs = dict(zip(accs, pool.map(lambda a: fetch_ca(a, cache), accs), strict=True))

    records = {s: [] for s in ("train", "valid", "test")}
    coords, no_model, mismatch = {}, 0, 0
    for row in df.itertuples():
        found = [a for a in cands[row.sequence] if structs[a] is not None]
        no_model += not found
        ok = [a for a in found if structs[a][0] == row.sequence]
        mismatch += bool(found) and not ok
        if ok:
            coords[ok[0]] = structs[ok[0]][1]
            records[row.split].append({"id": ok[0], "y": row.y, "sequence": row.sequence})
    print(f"dropped: {no_model} without an AlphaFold model, {mismatch} whose model sequence differs")

    out_h5 = raw / "meltome_structures.h5"
    with h5py.File(out_h5.with_name(out_h5.name + ".part"), "w") as h5:
        for acc, ca in sorted(coords.items()):
            h5.create_dataset(acc, data=ca)
    out_h5.with_name(out_h5.name + ".part").replace(out_h5)
    for split, recs in records.items():
        recs.sort(key=lambda r: hashlib.md5(r["id"].encode()).hexdigest())  # a fixed shuffle
        y = np.array([r["y"] for r in recs])
        print(f"{split:<6} {len(recs):>6}  Tm mean {y.mean():.1f} std {y.std():.1f}")
        path = raw / f"meltome_{split}.json"
        path.with_name(path.name + ".part").write_text(json.dumps(recs))
        path.with_name(path.name + ".part").replace(path)
    for path in sorted(raw.iterdir()):
        print(
            f"{path}: {path.stat().st_size / 2**20:.1f} MiB  sha256 {hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()}"
        )


if __name__ == "__main__":
    main()
