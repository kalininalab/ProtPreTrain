"""Build the Tsuboyama stability dataset (ProteinGym's mega-scale folding stability DMS) with structures.

    python scripts/build_tsuboyama.py

Writes the raw files step.data.TsuboyamaDataset reads to data/tsuboyama/raw/:

- ``tsuboyama_{train,valid,test}.json``: one record per variant, ``id``, ``source`` (the ProteinGym assay, one per
  domain), ``mutant`` (``A10C`` or ``A10C:G12H``, 1-based on the wild type), ``y`` (DMS score, a folding stability) and
  ``sequence`` (the whole mutated sequence).
- ``tsuboyama_structures.h5``: ``source`` -> float32 (N, 3) CA coordinates of the wild-type domain.

Source: the processed dataset of PLMSommelier (Joeres et al., arXiv:2608.12090; Zenodo 10.5281/zenodo.21869126,
``tsuboyama.csv``), so STEP is probed on exactly the paper's 117,811 variants of 64 domains and its random 70/20/10
split (its code draws the split without a seed, so only this file reproduces it). Tsuboyama et al., Nature 620:434
(2023), curated by ProteinGym (Notin et al., NeurIPS 2023). The structures are ProteinGym's AlphaFold2 models of the
wild types, whose sequences must equal the assay's ``target_seq``. Every variant is a substitution, so a variant has
its wild type's coordinates and only its residue types differ; the build checks that the mutations listed for a variant
are exactly where its sequence differs from the wild type.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from build_deeploc import download  # same directory: pinned-hash downloader

from step.data.parsers import ProtStructure

ZENODO = "https://zenodo.org/records/21869126/files/tsuboyama.csv?download=1"
ZENODO_SHA256 = "4a20a61a8843528302571055e044d12dfd5e8e6a55e31069cd25ca1193da915f"
PROTEINGYM = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/144fe22b07dfaeec2b366f2346203a9838a55b4c/"
REFERENCE_SHA256 = "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308"
STRUCTURES = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip"
STRUCTURES_SHA256 = "ed8611bf12cfb840ea1c2561be36254901008610a49b1be475e917b6c5d6d56a"


def check_variants(df: pd.DataFrame, wild_type: dict):
    """Fail loudly unless every variant's sequence is its wild type with exactly the listed substitutions."""
    for row in df.itertuples():
        wt = wild_type[row.source]
        assert len(row.sequence) == len(wt), f"{row.ID}: length differs from the wild type"
        listed = {(int(m[1:-1]) - 1, m[0], m[-1]) for m in row.mutant.split(":")}
        found = {(i, a, b) for i, (a, b) in enumerate(zip(wt, row.sequence, strict=True)) if a != b}
        assert listed == found, f"{row.ID}: mutations {row.mutant} do not match the sequence"


def main():
    """Download, check, write raw files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/tsuboyama", help="Dataset root; raw files go to <root>/raw")
    args = parser.parse_args()
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(download(ZENODO, root / "download" / "tsuboyama.csv", ZENODO_SHA256))
    df["split"] = df["split"].replace({"val": "valid"})
    ref = pd.read_csv(
        download(PROTEINGYM + "reference_files/DMS_substitutions.csv", root / "download" / "ref.csv", REFERENCE_SHA256)
    )
    ref = ref.set_index("DMS_id")
    wild_type = {s: ref.loc[s, "target_seq"] for s in df["source"].unique()}
    check_variants(df, wild_type)
    print(f"{len(df)} variants of {len(wild_type)} domains: {df.split.value_counts().to_dict()}")

    zip_path = download(STRUCTURES, root / "download" / "structures.zip", STRUCTURES_SHA256)
    coords = {}
    with zipfile.ZipFile(zip_path) as z:
        for source, wt in wild_type.items():
            name = f"ProteinGym_AF2_structures/{ref.loc[source, 'pdb_file']}"
            struct = ProtStructure(z.read(name).decode())
            assert struct.get_sequence() == wt, f"{source}: the AlphaFold model's sequence is not the wild type"
            coords[source] = struct.get_coords().numpy().astype(np.float32)
    out_h5 = raw / "tsuboyama_structures.h5"
    with h5py.File(out_h5.with_name(out_h5.name + ".part"), "w") as h5:
        for source, ca in sorted(coords.items()):
            h5.create_dataset(source, data=ca)
    out_h5.with_name(out_h5.name + ".part").replace(out_h5)
    for split in ("train", "valid", "test"):
        part = df[df["split"] == split]
        recs = [
            {"id": r.ID, "source": r.source, "mutant": r.mutant, "y": float(r.label), "sequence": r.sequence}
            for r in part.itertuples()
        ]
        print(f"{split:<6} {len(recs):>6}  score mean {part.label.mean():.2f} std {part.label.std():.2f}")
        path = raw / f"tsuboyama_{split}.json"
        path.with_name(path.name + ".part").write_text(json.dumps(recs))
        path.with_name(path.name + ".part").replace(path)
    for path in sorted(raw.iterdir()):
        print(
            f"{path}: {path.stat().st_size / 2**20:.1f} MiB  sha256 {hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()}"
        )


if __name__ == "__main__":
    main()
