"""Build the Meltome Atlas datasets (melting temperature and species) with AlphaFold structures.

    python scripts/build_meltome.py

Writes the raw files step.data.MeltomeDataset and MeltomeSpeciesDataset read to data/meltome/raw/:

- ``meltome_{train,valid,test}.json``: one record per unique sequence, ``id`` (UniProt accession), ``y`` (melting
  temperature, deg C), ``species`` (class 0-11, -1 for human cell lines, which the species task leaves out) and
  ``sequence``.
- ``meltome_structures.h5``: ``id`` -> float32 (N, 3) CA coordinates of its AlphaFold structure.

Source: the processed dataset of PLMSommelier (Joeres et al., arXiv:2608.12090; Zenodo 10.5281/zenodo.21869126,
``meltome_atlas_species.csv``), so STEP is probed on exactly the paper's sequences, labels and split: 30,231 unique
sequences, a random 70/10/20 split (the paper's code draws it without a seed, so only this file reproduces it). The CSV
has no accessions; they come from ``cradle-bio/meltome_cluster_split`` (the paper's raw data, ``seq_id`` is
``<UniProt accession>_<species>``), which contains every sequence. Differences from the paper, all forced by the need
for a structure: a protein is kept only if AlphaFold DB (v6; v4 files are gone) has a model whose sequence equals the
measured one, which drops UniProt sequence updates and the fragment-modelled giants. ``--max_length N`` drops longer
sequences too (default: all lengths, as in the paper).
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
HF_SHA256 = {
    "train": "0ccf5723eab5012dfb4b08c0947cfd780542296f583cf4326719b668a9c2391e",
    "valid": "46d3f65d4469f9dfa629fc81da2bd9f3fea9d926576336a2c8a5692add824b0b",
    "test": "d61324103eddd497c09a3001c4759a035fe9e49c8b7ce6729b0fb184210eb5fc",
}
ZENODO = "https://zenodo.org/records/21869126/files/meltome_atlas_species.csv?download=1"
ZENODO_SHA256 = "efc436db736adc66fe42e1ca2ab38d60b3e77939b02a81666f659f3e50291b20"
AFDB = "https://alphafold.ebi.ac.uk/files/AF-{}-F1-model_v6.pdb"
USER_AGENT = "STEP-build_meltome/1.0 (https://github.com/kalininalab/ProtPreTrain)"


def read_dataset(paper: pd.DataFrame, hf: pd.DataFrame) -> pd.DataFrame:
    """The paper's table (sequence, Tm, split, species class) with the candidate UniProt accessions of each sequence.

    Fails loudly when a sequence is missing from the HF table or its mean Tm there differs from the paper's.
    """
    acc = hf.groupby("sequence")["seq_id"].agg(lambda ids: sorted({i.split("_")[0] for i in ids}))
    tm = hf.groupby("sequence")["target"].mean()
    missing = set(paper.sequence) - set(acc.index)
    assert not missing, f"{len(missing)} sequences of the paper's table are not in the HF table"
    assert np.allclose(tm.reindex(paper.sequence).to_numpy(), paper["Tm"].to_numpy()), "Tm differs from the HF table"
    df = pd.DataFrame(
        {
            "sequence": paper.sequence,
            "y": paper.Tm,
            "split": paper.split.replace({"val": "valid"}),
            "species": paper.label.fillna(-1).astype(int),
            "accs": paper.sequence.map(acc),
        }
    )
    assert df.sequence.is_unique and set(df.split) <= {"train", "valid", "test"}
    return df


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

    hf = pd.concat(
        [
            pd.read_parquet(download(f"{HF}{k}-00000-of-00001.parquet", root / "download" / f"{k}.parquet", sha))
            for k, sha in HF_SHA256.items()
        ],
        ignore_index=True,
    )
    paper = pd.read_csv(download(ZENODO, root / "download" / "meltome_atlas_species.csv", ZENODO_SHA256))
    df = read_dataset(paper, hf)
    print(f"{len(df)} unique sequences: {df.split.value_counts().to_dict()}")
    if args.max_length:
        df = df[df.sequence.str.len() <= args.max_length]
        print(f"{len(df)} with at most {args.max_length} residues")

    cands = dict(zip(df.sequence, df.accs, strict=True))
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
            records[row.split].append({"id": ok[0], "y": row.y, "species": row.species, "sequence": row.sequence})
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
