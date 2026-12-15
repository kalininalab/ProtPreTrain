"""Build the GB1 fitness dataset (four-site deep mutational scan of protein G's B1 domain) with its structure.

    python scripts/build_gb1.py

Writes the raw files step.data.GB1Dataset reads to data/gb1/raw/ (same layout as build_tsuboyama.py, with ``source``
always ``gb1``): ``gb1_{train,valid,test}.json`` with ``id``, ``source``, ``mutant`` (``V39A:D40G:G41L:V54F``, 1-based on
the wild type), ``y`` (fitness relative to the wild type) and ``sequence``, and ``gb1_structures.h5`` with the wild
type's CA coordinates.

Source: the processed dataset of PLMSommelier (Joeres et al., arXiv:2608.12090; Zenodo 10.5281/zenodo.21869126,
``gb1.csv``; 149,361 variants of Olson et al., Curr Biol 2014, via ``SaProtHub/Dataset-GB1-fitness``), so STEP is probed
on the paper's variants, labels and split (a random 80/10/10 split). The structure is PDB 1PGA, chain A (the 56
residues, equal to the wild type). Every variant is a substitution at the four scanned sites, so it has the wild type's
coordinates and its own residue types.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from build_deeploc import download
from rawio import write_raw

from step.data.parsers import ProtStructure

ZENODO = "https://zenodo.org/records/21869126/files/gb1.csv?download=1"
ZENODO_SHA256 = "df16010c3c28645fc1154e3ee28cfd23592a00acaf53c31fe24452039982e4e5"
PDB = "https://files.rcsb.org/download/1PGA.pdb"
PDB_SHA256 = "908f8dbf3bb7567f36eec4683eb8cfab5ac0c011dfee1b9c940cab7f482bc841"
WILD_TYPE = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def mutations(wild_type: str, sequence: str) -> str:
    """``A10C:G12H``-style list of the substitutions turning ``wild_type`` into ``sequence`` (equal lengths)."""
    assert len(sequence) == len(wild_type), "a variant of a different length"
    diff = [f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(wild_type, sequence, strict=True)) if a != b]
    assert diff, "a variant equal to the wild type"
    return ":".join(diff)


def main():
    """Download, check, write raw files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/gb1", help="Dataset root; raw files go to <root>/raw")
    args = parser.parse_args()
    root = Path(args.root)

    df = pd.read_csv(download(ZENODO, root / "download" / "gb1.csv", ZENODO_SHA256))
    df["split"] = df["split"].replace({"val": "valid"})
    positions = {i for s in df.sequence for i, (a, b) in enumerate(zip(WILD_TYPE, s, strict=True)) if a != b}
    print(
        f"{len(df)} variants, sequences differ from the wild type only at 1-based positions {sorted(i + 1 for i in positions)}"
    )

    pdb = download(PDB, root / "download" / "1PGA.pdb", PDB_SHA256)
    struct = ProtStructure(pdb.read_text())
    assert struct.get_sequence() == WILD_TYPE, "1PGA is not the wild type"
    ca = struct.get_coords().numpy().astype(np.float32)

    records = {
        split: [
            {
                "id": r.ID,
                "source": "gb1",
                "mutant": mutations(WILD_TYPE, r.sequence),
                "y": float(r.label),
                "sequence": r.sequence,
            }
            for r in df[df["split"] == split].itertuples()
        ]
        for split in ("train", "valid", "test")
    }
    write_raw(root / "raw", "gb1", records, {"gb1": ca})


if __name__ == "__main__":
    main()
