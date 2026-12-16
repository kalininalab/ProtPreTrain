"""Build the SCOPe40 2.08 fold and superfamily classification dataset with ASTRAL structures.

    python scripts/build_scope40.py

Writes the raw files step.data.Scope40FoldDataset and Scope40SuperfamilyDataset read to data/scope40/raw/:
``scope40_{train,valid,test}.json`` with one record per domain (``id`` the SCOPe domain id, ``fold`` and ``superfamily``
class indices, ``sequence``) and ``scope40_structures.h5`` (domain id -> float32 (N, 3) CA coordinates).

Source: the processed dataset of PLMSommelier (Joeres et al., arXiv:2608.12090; Zenodo 10.5281/zenodo.21869126,
``scope_40_208.csv``): the 15,177 domains of ASTRAL's 40%-identity set of SCOPe 2.08, with the paper's labels (classes
indexed by frequency) and its random 80/10/10 split. Unlike TAPE's remote-homology split, folds and superfamilies of the
test domains mostly also occur in training (63 of its folds and 100 of its superfamilies do not). Structures are the
ASTRAL domain files (``pdbstyle-sel-gs-bib-40-2.08.tgz``, experimental PDB chains cut to the domain). The domain's
sequence comes from its structure, not from the paper's table: ASTRAL's sequence file leaves out some residues that the
structure has (insertion codes), and omits others, so the two differ in most domains.
"""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from build_deeploc import download
from rawio import write_raw

from step.data.parsers import ProtStructure

ZENODO = "https://zenodo.org/records/21869126/files/scope_40_208.csv?download=1"
ZENODO_SHA256 = "b58c2cfacf7eed33a8227d57798926e5d8202bcf1cedc2e43916019839334452"
ASTRAL = "https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.08.tgz"
ASTRAL_SHA256 = "136057f807fcb00ec1aad39aaeac0353d9e9dd504443d0b7f02039488ac24c27"


def read_domains(tgz: Path, wanted: set) -> dict:
    """{domain id: (sequence, CA coordinates)} of the wanted domains, read in one pass over the archive."""
    out = {}
    with tarfile.open(tgz, "r|gz") as tar:
        for member in tar:
            sid = Path(member.name).stem
            if sid not in wanted and "g" + sid[1:] in wanted:  # the table writes d1aht.1 as g1aht.1
                sid = "g" + sid[1:]
            if member.isfile() and sid in wanted:
                struct = ProtStructure(tar.extractfile(member).read().decode())
                out[sid] = (struct.get_sequence(), struct.get_coords().numpy().astype(np.float32))
    missing = wanted - set(out)
    assert not missing, f"{len(missing)} domains are not in the archive, e.g. {sorted(missing)[:3]}"
    return out


def main():
    """Download, read the domains, write raw files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/scope40", help="Dataset root; raw files go to <root>/raw")
    args = parser.parse_args()
    root = Path(args.root)

    df = pd.read_csv(download(ZENODO, root / "download" / "scope_40_208.csv", ZENODO_SHA256))
    df["split"] = df["split"].replace({"val": "valid"})
    assert df.scope_id.is_unique
    domains = read_domains(download(ASTRAL, root / "download" / "pdbstyle.tgz", ASTRAL_SHA256), set(df.scope_id))
    same = sum(domains[r.scope_id][0] == r.sequence for r in df.itertuples())
    print(f"{len(df)} domains; the structure's sequence equals the paper's table for {same}")

    empty = sorted(sid for sid, (seq, _) in domains.items() if not seq)  # no standard residue (e.g. d6a1ia1)
    print(f"dropping {len(empty)} domains without residues: {empty}")
    domains = {sid: v for sid, v in domains.items() if sid not in empty}
    df = df[df.scope_id.isin(domains)]

    records = {
        split: [
            {
                "id": r.scope_id,
                "fold": int(r.fold),
                "superfamily": int(r.superfamily),
                "sequence": domains[r.scope_id][0],
            }
            for r in df[df["split"] == split].itertuples()
        ]
        for split in ("train", "valid", "test")
    }
    write_raw(root / "raw", "scope40", records, {sid: ca for sid, (_, ca) in domains.items()})


if __name__ == "__main__":
    main()
