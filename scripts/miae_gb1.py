"""Probe MiAE on GB1 fitness, frozen, the same way paper_probe.py scores STEP. See miae_tsuboyama.py for the pattern.

Usage: .venv/bin/python scripts/miae_gb1.py --model miae-b-seq --out data/miae_gb1_bseq.json

Single wild-type structure (PDB 1PGA), every variant a substitution at one of four scanned sites.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from build_deeploc import download  # noqa: E402
from miae_common import backbone_ncac, embed  # noqa: E402
from paper_probe import probe  # noqa: E402

ZENODO = "https://zenodo.org/records/21869126/files/gb1.csv?download=1"
ZENODO_SHA256 = "df16010c3c28645fc1154e3ee28cfd23592a00acaf53c31fe24452039982e4e5"
PDB = "https://files.rcsb.org/download/1PGA.pdb"
PDB_SHA256 = "908f8dbf3bb7567f36eec4683eb8cfab5ac0c011dfee1b9c940cab7f482bc841"
WILD_TYPE = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="miae-b", choices=["miae-s", "miae-b", "miae-b-seq", "miae-l"])
    parser.add_argument("--root", default="data/gb1_miae", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import tedbench

    df = pd.read_csv(download(ZENODO, args.root / "download" / "gb1.csv", ZENODO_SHA256))
    df["split"] = df["split"].replace({"val": "valid"})
    pdb = download(PDB, args.root / "download" / "1PGA.pdb", PDB_SHA256)
    coords, seq = backbone_ncac(pdb.read_text())
    assert seq == WILD_TYPE, "1PGA is not the wild type"

    model = tedbench.load_model(args.model)
    splits = {}
    for split in ("train", "valid", "test"):
        sub = df[df["split"] == split]
        x = embed(model, coords, list(sub["sequence"]), args.device)
        y = sub["label"].to_numpy()
        splits[split] = (x, y)
        print(f"{split}: {x.shape}")

    result = probe(splits["train"], splits["valid"], splits["test"], task="regression", standardize=True)
    result["model"] = args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
