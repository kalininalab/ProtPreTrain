"""Build the Meltome Atlas melting-temperature regression dataset (FLIP "mixed" split) with AlphaFold structures.

    python scripts/build_meltome.py

Writes the raw files step.data.MeltomeDataset reads to data/meltome/raw/:

- ``meltome_{train,valid,test}.json``: one record per unique sequence, ``id`` (UniProt accession), ``y`` (melting
  temperature, deg C) and ``sequence``.
- ``meltome_structures.h5``: ``id`` -> float32 (N, 3) CA coordinates of its AlphaFold structure.

Source: Jarzab et al., Nat Methods 17:495 (2020), as packaged by FLIP (Dallago et al., NeurIPS 2021 Datasets and
Benchmarks): ``splits/meltome/splits.zip`` (``mixed_split.csv``, sequence/target/set/validation) and
``full_dataset_sequences.fasta.zip`` (headers ``<UniProt accession>_<species or cell line>``; the splits carry sequences
only, so accessions come from matching sequences). Differences from FLIP's table, all deliberate:

- A sequence measured in several runs is one row with the mean Tm (FLIP keeps a row per measurement, and the same
  sequence then sits in train and validation). It is validation only if all its rows are.
- Sequences over ``--max_length`` (1022, the pretraining limit) are dropped.
- Structures are the current AlphaFold DB models (v6; v4 files are gone). A protein is kept only if the model's
  sequence equals the measured one: this drops UniProt sequence updates and the fragment-modelled giants.
"""

import argparse
import collections
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from build_deeploc import download  # same directory: pinned-hash downloader

from step.data.parsers import ProtStructure

FLIP = "https://raw.githubusercontent.com/J-SNACKKB/FLIP/e74069fe09490c6a44a8d7ff8c2811b61f24ec82/splits/meltome/"
SPLITS_SHA256 = "6da88cb6f699f814054a998e7b2a5c6796a6907de391f50aa156a5b4c1ed7152"
FASTA_SHA256 = "45b4a9735040add8685e12338d485fada0616f569ef3f3fd2d088b79e23758b0"
AFDB = "https://alphafold.ebi.ac.uk/files/AF-{}-F1-model_v6.pdb"
USER_AGENT = "STEP-build_meltome/1.0 (https://github.com/kalininalab/ProtPreTrain)"


def read_fasta_accessions(zip_path: Path) -> dict:
    """full_dataset_sequences.fasta.zip -> {sequence: sorted accessions}."""
    out = collections.defaultdict(set)
    with zipfile.ZipFile(zip_path) as z, z.open("full_dataset_sequences.fasta") as f:
        acc, buf = None, []
        for line in io.TextIOWrapper(f):
            if line.startswith(">"):
                if acc:
                    out["".join(buf)].add(acc)
                acc, buf = line[1:].split()[0].split("_")[0], []
            else:
                buf.append(line.strip())
        out["".join(buf)].add(acc)
    return {s: sorted(a) for s, a in out.items()}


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
    parser.add_argument("--max_length", type=int, default=1022)
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel AlphaFold DB requests (more only get HTTP 429)"
    )
    args = parser.parse_args()
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    splits_zip = download(FLIP + "splits.zip", root / "download" / "splits.zip", SPLITS_SHA256)
    fasta_zip = download(
        FLIP + "full_dataset_sequences.fasta.zip", root / "download" / "full_dataset_sequences.fasta.zip", FASTA_SHA256
    )
    with zipfile.ZipFile(splits_zip) as z:
        flip = pd.read_csv(z.open("splits/mixed_split.csv"))
    df = collapse(flip)
    print(f"FLIP mixed: {len(flip)} rows, {len(df)} unique sequences")
    df = df[df.sequence.str.len() <= args.max_length]
    print(f"{len(df)} with at most {args.max_length} residues")

    seq2acc = read_fasta_accessions(fasta_zip)
    cands = {s: seq2acc[s] for s in df.sequence}  # KeyError would mean the split and the FASTA disagree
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
