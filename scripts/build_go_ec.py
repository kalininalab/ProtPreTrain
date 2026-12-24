"""Build the EC-number and Gene-Ontology tasks (DeepFRI's nrPDB benchmark) from experimental PDB chains.

    python scripts/build_go_ec.py                 # both archives, all four tasks

Writes the raw files step.data.{ECDataset,GOMFDataset,GOBPDataset,GOCCDataset} read:

- ``data/ec/raw/ec_{train,valid,test}.json`` and ``data/go/raw/go_{mf,bp,cc}_{train,valid,test}.json``: one record per
  PDB chain with ``id`` (``4PR3-A``), ``sequence`` and ``y`` (multi-hot over the task's classes).
- ``data/{ec,go}/raw/{ec,go}_structures.h5``: chain id -> float32 (L, 3) CA coordinates.
- ``data/{ec,go}/backbones.pt`` and ``backbone_extra.pt``: sha1 of the CA bytes -> (sequence, (L, 3, 3) N/CA/C), the cache
  ``step.data.backbones.lookup`` reads, so the structure baselines need no second pass over the archives.

Source: Gligorijevic et al., "Structure-based protein function prediction using graph convolutional networks",
Nat Commun 12:3168 (2021), as redistributed with GearNet (Zhang et al., ICLR 2023) on Zenodo record 6622158. These are
the splits every structure-pretraining paper reports F1max on: 538 EC classes and 489/1943/320 GO MF/BP/CC terms,
chains clustered at 95% sequence identity. Structures are experimental, unlike five of our other nine datasets.

The three GO ontologies share one structure file and one backbone cache (their chain sets are identical), hence the
single ``data/go`` root; the dataset classes point their ``raw_dir`` at it.
"""

import argparse
import collections
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step.data.parsers import aminoacids  # noqa: E402

ARCHIVES = {
    "ec": ("EnzymeCommission.zip", "EnzymeCommission", "nrPDB-EC"),
    "go": ("GeneOntology.zip", "GeneOntology", "nrPDB-GO"),
}
SPLITS = {"train": "train", "valid": "valid", "test": "test"}
BACKBONE_ATOMS = ("N", "CA", "C")
KEPT_ATOMS = BACKBONE_ATOMS + ("CB",)  # Foldseek's 3Di needs the real CB, not an idealised one
COORD = re.compile(r"-?\d+\.\d{3}")


def read_annotations(text: str) -> tuple:
    """(ontology -> class list, ontology -> {chain: [class, ...]}) from an nrPDB ``_annot.tsv``.

    The file is a run of blocks: a ``###`` header naming the ontology, a tab-separated list of its classes, a
    ``### PDB-chain`` header, then one chain per line with a comma-separated label column per ontology. The GO file
    carries a human-readable ``GO-names`` block after each ``GO-terms`` block, with no column of its own; skip it.
    """
    lines = text.splitlines()
    classes, order = {}, []
    i = 0
    while i < len(lines) and not lines[i].startswith("### PDB-chain"):
        header = lines[i].lstrip("# ").strip().lower()
        if "-names" not in header:
            name = "".join(w[0] for w in header.split("(")[1].rstrip(")").split("_")) if "(" in header else "ec"
            classes[name] = [c for c in lines[i + 1].split("\t") if c]
            order.append(name)
        i += 2
    columns = lines[i].lstrip("# ").split("\t")[1:]
    assert len(columns) == len(order), (columns, order)
    labels = {name: {} for name in order}
    for line in lines[i + 1 :]:
        if not line.strip():
            continue
        chain, *cells = line.split("\t")
        for name, cell in zip(order, cells, strict=False):
            labels[name][chain] = [c for c in cell.split(",") if c]
    return classes, labels


def parse_chain(text: str) -> tuple:
    """(sequence, (L, 3) CA, (L, 3, 3) N/CA/C, (L, 3) CB or NaN, CA count) of a chain; incomplete residues dropped."""
    residues = {}
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        atom = line[12:16].strip()
        if atom in KEPT_ATOMS:
            found = COORD.findall(line[20:])  # a two-character chain id (5XTH-AH) shifts every later column
            if len(found) < 3:
                continue
            key = " ".join(line[20:].split(found[0])[0].split())  # the field's width varies with the sign of x
            residues.setdefault(key, {})[atom] = tuple(float(v) for v in found[:3])
            residues[key]["name"] = line[17:20]
    keys = [k for k in residues if all(a in residues[k] for a in BACKBONE_ATOMS)]
    sequence = "".join(aminoacids(residues[k]["name"], "one") for k in keys)
    backbone = np.array([[residues[k][a] for a in BACKBONE_ATOMS] for k in keys], dtype=np.float32).reshape(-1, 3, 3)
    cb = np.array([residues[k].get("CB", (np.nan,) * 3) for k in keys], dtype=np.float32).reshape(-1, 3)
    cas = sum(1 for line in text.splitlines() if line.startswith("ATOM") and line[12:16].strip() == "CA")
    return sequence, np.ascontiguousarray(backbone[:, 1], dtype=np.float32), backbone, cb, cas


def build(task: str, root: Path, download: Path) -> None:
    """Extract one archive and write every raw file of the task(s) it holds."""
    name, folder, prefix = ARCHIVES[task]
    archive = zipfile.ZipFile(download / name)
    classes, labels = read_annotations(archive.read(f"{folder}/{prefix}_annot.tsv").decode())
    index = {name: {c: i for i, c in enumerate(cs)} for name, cs in classes.items()}
    print(f"{task}: ontologies {', '.join(f'{k} ({len(v)} classes)' for k, v in classes.items())}")

    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = {name: {split: [] for split in SPLITS} for name in classes}
    backbones, extra, missing, short = {}, {}, [], 0
    unannotated = collections.Counter()
    seen = kept = 0
    with h5py.File(raw / f"{task}_structures.h5", "w") as h5:
        for split in SPLITS:
            inner = zipfile.ZipFile(io.BytesIO(archive.read(f"{folder}/{split}.zip")))
            members = [m for m in inner.namelist() if m.endswith(".pdb")]
            for member in tqdm(members, desc=f"{task}/{split}"):
                chain = Path(member).name.split("_")[0]
                sequence, ca, backbone, cb, cas = parse_chain(inner.read(member).decode(errors="replace"))
                seen += cas
                kept += len(sequence)
                if len(sequence) < 2:
                    short += 1
                    continue
                assert len(sequence) == len(ca) == len(backbone), chain
                h5.create_dataset(chain, data=ca)
                key = hashlib.sha1(ca.tobytes()).hexdigest()
                backbones[key] = (sequence, backbone)
                extra[key] = (cb, None)  # experimental structures: B-factors are not pLDDT, so SaProt masks nothing
                for ontology, per_chain in labels.items():
                    if chain not in per_chain:
                        missing.append(chain)
                        continue
                    if not per_chain[chain]:  # a chain unannotated in this ontology is not part of its task
                        unannotated[ontology] += 1
                        continue
                    y = [0.0] * len(classes[ontology])
                    for term in per_chain[chain]:
                        y[index[ontology][term]] = 1.0
                    records[ontology][split].append(dict(id=chain, sequence=sequence, y=y))

    assert kept > 0.95 * seen, f"{task}: kept only {kept} of {seen} CA atoms; residue keys are being split"
    print(f"{task}: kept {kept} of {seen} CA atoms ({kept / seen:.1%})")
    torch.save(backbones, root / "backbones.pt")
    torch.save(extra, root / "backbone_extra.pt")
    print(f"{task}: {len(backbones)} structures, {short} too short, {len(set(missing))} chains with no annotation")
    print(f"{task}: chains dropped as unannotated in that ontology: {dict(unannotated)}")
    for ontology, per_split in records.items():
        stem = task if len(records) == 1 else f"{task}_{ontology.split('_')[-1]}"
        for split, rows in per_split.items():
            positives = sum(sum(r["y"]) for r in rows) / max(len(rows), 1)
            print(f"  {stem}_{SPLITS[split]}: {len(rows)} chains, {positives:.1f} labels each")
            path = raw / f"{stem}_{SPLITS[split]}.json"
            tmp = path.with_name(path.name + ".part")
            tmp.write_text(json.dumps(rows))
            tmp.replace(path)


def main():
    """Build every task of every archive present."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", default="data/go_ec/download", help="Where the two Zenodo zips are")
    parser.add_argument("--tasks", nargs="+", default=list(ARCHIVES), choices=list(ARCHIVES))
    args = parser.parse_args()
    for task in args.tasks:
        build(task, Path("data") / task, Path(args.download))


if __name__ == "__main__":
    main()
