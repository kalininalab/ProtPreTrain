"""Build the Enzyme Class dataset (ProteinShake): top-level EC number (7 classes) of experimental PDB chains.

    uv run --no-project --with fastavro python scripts/build_enzymeclass.py    # or download_downstream.py enzymeclass

Writes data/enzymeclass/raw/enzymeclass_{train,valid,test}.json, the files step.data.EnzymeClassDataset reads: one
record per chain with ``id`` (PDB), ``label`` (first EC digit - 1), ``sequence`` and CA coordinates ``pos``.

Source: ProteinShake's residue-level EnzymeCommissionDataset (Kucera et al., NeurIPS 2023 Datasets and Benchmarks),
Zenodo record 15259912, CC-BY 4.0, pinned by SHA-256. The split is the one stored in the records,
``structure_split_0.7`` by default (``--split``): ProteinShake's default similarity threshold (0.7) applied to its
structure split, because its default *random* split lets near-identical chains into train and test. Chains the split
marks ``none`` are left out. Records are shuffled with a fixed seed.

ProteinShake lists every alternate conformation of a residue as a further residue (same ``residue_number``, CA within a
fraction of an angstrom), which corrupts sequence and graph; only the first is kept (``one_per_residue``).

Needs only fastavro, which is not a project dependency, hence ``uv run --with``.
"""

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import urllib.error
import urllib.request
from pathlib import Path

NAME = "EnzymeCommissionDataset.residue.avro.gz"
URL = f"https://zenodo.org/records/15259912/files/{NAME}?download=1"
SHA256 = "82adcaae9ba2459565428f88827bab7dc82b8f453d48b3c2d53206d2a4a7f776"
SIZE = 94329377
SPLITS = {"train": "train", "val": "valid", "test": "test"}  # name in the records -> our file suffix


def download(path: Path, attempts: int = 80) -> Path:
    """Fetch the pinned file, resuming from a .part file: Zenodo often drops the connection partway."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        for _ in range(attempts):
            have = part.stat().st_size if part.exists() else 0
            if have >= SIZE:
                break
            headers = {"User-Agent": "STEP-build_enzymeclass/1.0", "Range": f"bytes={have}-"}
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=120) as resp:
                    # 200 instead of 206 means the server ignored the range: start over
                    with open(part, "ab" if resp.status == 206 else "wb") as f:
                        while chunk := resp.read(1 << 16):
                            f.write(chunk)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                print(f"download interrupted ({error}), resuming")
        part.rename(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != SHA256:
        raise RuntimeError(f"{path}: sha256 {actual} is not the pinned {SHA256}; delete it to download again")
    return path


def one_per_residue(numbers, pos, max_distance: float = 2.0) -> list:
    """Indices to keep: drop a record numbered like the last kept one and closer to it than ``max_distance`` A.

    The distance test keeps insertion-coded residues, which share a number but sit a peptide bond (3.8 A) apart.
    """
    keep = []
    for i, number in enumerate(numbers):
        if not (keep and number == numbers[keep[-1]] and math.dist(pos[i], pos[keep[-1]]) < max_distance):
            keep.append(i)
    return keep


def main():
    """Download, convert to one json per split."""
    import fastavro

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/enzymeclass", help="Dataset root; raw files go to <root>/raw")
    parser.add_argument("--split", default="structure_split_0.7", help="Split column of the ProteinShake records")
    args = parser.parse_args()
    root = Path(args.root)

    splits = {name: [] for name in SPLITS}
    dropped = 0
    conformers = 0
    with gzip.open(download(root / "download" / NAME), "rb") as f:
        for record in fastavro.reader(f):
            protein, residue = record["protein"], record["residue"]
            split = protein[args.split]
            if split == "none":
                dropped += 1
                continue
            pos = [[round(c, 3) for c in xyz] for xyz in zip(residue["x"], residue["y"], residue["z"], strict=True)]
            assert len(pos) == len(residue["residue_type"]) == len(residue["residue_number"]), protein["ID"]
            keep = one_per_residue(residue["residue_number"], pos)
            conformers += len(pos) - len(keep)
            sequence = "".join(residue["residue_type"][i] for i in keep)
            pos = [pos[i] for i in keep]
            label = int(protein["EC"].split(".")[0]) - 1
            assert 0 <= label < 7, (protein["ID"], protein["EC"])
            splits[split].append(dict(id=protein["ID"], label=label, sequence=sequence, pos=pos))

    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    print(f"{args.split}: {dropped} chains marked 'none' left out, {conformers} alternate conformations removed")
    for split, records in splits.items():
        records.sort(key=lambda r: r["id"])
        random.Random(0).shuffle(records)
        counts = collections.Counter(r["label"] for r in records)
        print(f"{SPLITS[split]}: {len(records)} chains, per class {[counts[i] for i in range(7)]}")
        path = raw / f"enzymeclass_{SPLITS[split]}.json"
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(records))
        tmp.replace(path)


if __name__ == "__main__":
    main()
