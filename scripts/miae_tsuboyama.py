"""Probe MiAE (Chen et al., ICML 2026) on Tsuboyama stability, frozen, the same way paper_probe.py scores STEP.

Usage: .venv/bin/python scripts/miae_tsuboyama.py --model miae-b --out data/miae_tsuboyama_b.json
       .venv/bin/python scripts/miae_tsuboyama.py --model miae-b-seq --out data/miae_tsuboyama_bseq.json

Re-downloads the same ProteinGym AF2 structures build_tsuboyama.py uses, but keeps N/CA/C (MiAE needs full backbone
frames; everywhere else in this repo keeps only CA). A domain's backbone is identical across its variants (every
variant is a substitution), so "miae-b" (structure-only) necessarily gives every variant of a domain the same
embedding -- it cannot see the mutation at all. "miae-b-seq" adds the mutated sequence as per-residue tokens.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from build_deeploc import download  # noqa: E402
from miae_common import backbone_ncac, embed  # noqa: E402
from paper_probe import probe  # noqa: E402

ZENODO = "https://zenodo.org/records/21869126/files/tsuboyama.csv?download=1"
ZENODO_SHA256 = "4a20a61a8843528302571055e044d12dfd5e8e6a55e31069cd25ca1193da915f"
PROTEINGYM = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/144fe22b07dfaeec2b366f2346203a9838a55b4c/"
REFERENCE_SHA256 = "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308"
STRUCTURES = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip"
STRUCTURES_SHA256 = "ed8611bf12cfb840ea1c2561be36254901008610a49b1be475e917b6c5d6d56a"


def fetch_structures(root: Path) -> tuple[dict, dict]:
    """(wild_type sequences, backbone coords) keyed by ProteinGym DMS_id, for the 64 Tsuboyama domains."""
    df = pd.read_csv(download(ZENODO, root / "download" / "tsuboyama.csv", ZENODO_SHA256))
    ref = pd.read_csv(
        download(PROTEINGYM + "reference_files/DMS_substitutions.csv", root / "download" / "ref.csv", REFERENCE_SHA256)
    ).set_index("DMS_id")
    sources = df["source"].unique() if "source" in df else df["DMS_id"].unique()
    zip_path = download(STRUCTURES, root / "download" / "structures.zip", STRUCTURES_SHA256)
    wild_type, coords = {}, {}
    with zipfile.ZipFile(zip_path) as z:
        for source in sources:
            name = f"ProteinGym_AF2_structures/{ref.loc[source, 'pdb_file']}"
            coords[source], wild_type[source] = backbone_ncac(z.read(name).decode())
    df["split"] = df["split"].replace({"val": "valid"})
    return df, wild_type, coords


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="miae-b", choices=["miae-s", "miae-b", "miae-b-seq", "miae-l"])
    parser.add_argument("--root", default="data/tsuboyama_miae", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import tedbench

    df, wild_type, coords = fetch_structures(args.root)
    model = tedbench.load_model(args.model)

    splits = {}
    for split in ("train", "valid", "test"):
        sub = df[df["split"] == split]
        sources = sorted(sub["source"].unique())
        x = np.concatenate(
            [embed(model, coords[s], list(sub.loc[sub["source"] == s, "sequence"]), args.device) for s in sources]
        )
        y = np.concatenate([sub.loc[sub["source"] == s, "label"].to_numpy() for s in sources])
        splits[split] = (x, y)
        print(f"{split}: {x.shape}")

    result = probe(splits["train"], splits["valid"], splits["test"], task="regression", standardize=True)
    result["model"] = args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
