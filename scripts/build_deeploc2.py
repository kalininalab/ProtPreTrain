"""Build the DeepLoc 2.0 subcellular-localization datasets (10 locations, multi-label; membrane, binary) with structures.

    python scripts/build_deeploc2.py

Writes the raw files step.data.DeepLoc2Dataset and DeepLoc2BinDataset read to data/deeploc2/raw/:
``deeploc2_{train,valid,test}.json`` with one record per protein (``id`` UniProt accession, ``labels`` the 0/1 vector of the
10 locations, ``membrane`` 0/1, ``sequence``) and ``deeploc2_structures.h5`` (accession -> float32 (N, 3) CA coordinates
of its AlphaFold model).

Source: the processed datasets of PLMSommelier (Joeres et al., arXiv:2608.12090; Zenodo 10.5281/zenodo.21869126,
``deeploc2.csv`` and ``deeploc2_bin.csv``), i.e. DeepLoc 2.0's train/validation/test tables (Thumuluri et al.,
Nucleic Acids Res 2022, via ``bloyal/deeploc``) with the paper's labels and split. The paper's files hide the UniProt
accessions; the HF tables are row for row the same and carry them, which the build asserts. A protein is kept only if
AlphaFold DB (v6; v4 files are gone) has a model whose sequence equals the measured one, which drops sequence updates
and the fragment-modelled giants (DeepLoc 2.0 holds proteins of up to 34,350 residues).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from build_deeploc import download
from build_meltome import fetch_ca
from rawio import write_raw

HF = "https://huggingface.co/datasets/bloyal/deeploc/resolve/51a44a75f920a68a1d18dbb6e232e7666f039f9a/"
HF_FILES = {  # split -> (file name in the HF repo, sha256)
    "train": ("deeploc-train.parquet", "cdff9d5baef6dd562f54f0bed098f8c5d40a9062c9110639337ae7f014fcdf1c"),
    "valid": ("deploc-val.parquet", "88e50248e25b3900459ad6f43e9052c55206aedefc4fb76ebf4c6db6be7ab632"),
    "test": ("deeploc-test.parquet", "8e0443338716860843f3babf782119aa5999f36125f4d8e467c363f04acdacb1"),
}
ZENODO = "https://zenodo.org/records/21869126/files/{}.csv?download=1"
ZENODO_SHA256 = {
    "deeploc2": "aad8cff3ff1af1bea9eff34c788b4a70b369b29dd62d08b4bc7c8008f5b3d503",
    "deeploc2_bin": "ad90a6f6973750287d4c94383104e4d7e2b64718145d1306dcbd61ab8a9d3fbb",
}
LOCATIONS = [
    "Cytoplasm",
    "Nucleus",
    "Extracellular",
    "Cell membrane",
    "Mitochondrion",
    "Plastid",
    "Endoplasmic reticulum",
    "Lysosome/Vacuole",
    "Golgi apparatus",
    "Peroxisome",
]


def read_dataset(paper: pd.DataFrame, paper_bin: pd.DataFrame, hf: pd.DataFrame) -> pd.DataFrame:
    """The paper's tables with the HF table's accessions; fails loudly unless the HF table is row for row the same."""
    assert len(paper) == len(paper_bin) == len(hf), "the tables have different numbers of rows"
    assert (paper.sequence.values == hf.Sequence.values).all(), "sequences differ between the paper's and the HF table"
    assert (paper.split.values == hf.split.values).all(), "splits differ between the paper's and the HF table"
    assert (paper[LOCATIONS].values == hf[LOCATIONS].astype(int).values).all(), "labels differ"
    assert (paper_bin.label.values == hf.Membrane.astype(int).values).all(), "membrane labels differ"
    assert hf.ACC.is_unique
    df = paper[["sequence", "split", *LOCATIONS]].assign(acc=hf.ACC.values, membrane=paper_bin.label.values)
    df["split"] = df["split"].replace({"val": "valid"})
    return df


def main():
    """Download, check, fetch structures, write raw files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/deeploc2", help="Dataset root; raw files go to <root>/raw")
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel AlphaFold DB requests (more only get HTTP 429)"
    )
    args = parser.parse_args()
    root = Path(args.root)

    hf = pd.concat(
        [
            pd.read_parquet(download(HF + name, root / "download" / name, sha)).assign(split=split)
            for split, (name, sha) in HF_FILES.items()
        ],
        ignore_index=True,
    )
    paper, paper_bin = (
        pd.read_csv(download(ZENODO.format(n), root / "download" / f"{n}.csv", sha))
        for n, sha in ZENODO_SHA256.items()
    )
    df = read_dataset(paper, paper_bin, hf)
    print(f"{len(df)} proteins: {df.split.value_counts().to_dict()}")

    cache = root / "download" / "af"
    cache.mkdir(parents=True, exist_ok=True)
    print(f"fetching {len(df)} AlphaFold DB models with {args.workers} workers")
    with ThreadPoolExecutor(args.workers) as pool:
        structs = list(pool.map(lambda a: fetch_ca(a, cache), df.acc))
    records = {s: [] for s in ("train", "valid", "test")}
    coords, no_model, mismatch = {}, 0, 0
    all_labels = df[LOCATIONS].astype(int).values.tolist()  # itertuples would rename the columns with spaces
    for row, labels, struct in zip(
        df[["sequence", "split", "acc", "membrane"]].itertuples(), all_labels, structs, strict=True
    ):
        if struct is None:
            no_model += 1
        elif struct[0] != row.sequence:
            mismatch += 1
        else:
            coords[row.acc] = struct[1]
            records[row.split].append(
                {"id": row.acc, "labels": labels, "membrane": int(row.membrane), "sequence": row.sequence}
            )
    print(f"dropped: {no_model} without an AlphaFold model, {mismatch} whose model sequence differs")
    write_raw(root / "raw", "deeploc2", records, coords)


if __name__ == "__main__":
    main()
