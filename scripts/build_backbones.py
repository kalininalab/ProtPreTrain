"""Write ``data/<dataset>/backbones.pt``: true N/CA/C coordinates for every protein of a downstream dataset.

    python scripts/build_backbones.py deeploc homology ...      # build
    python scripts/build_backbones.py --verify deeploc ...      # check every row of every split against the cache

The processed datasets keep only CA. Structure-aware baselines (3Di tokens, inverse folding, ...) need the backbone, which
the raw sources still hold: foldcomp bytes/DBs (deeploc, homology, stability), a PDB (fluorescence, gb1), ProteinGym's zip
(tsuboyama) and ASTRAL (scope40). The file maps ``sha1(CA float32 bytes)`` to ``(sequence, [L, 3, 3] float32)``, so
``step.data.backbones.lookup(data)`` finds the backbone of any row from its ``pos`` and a missing one fails loudly.
Fluorescence mutants get the same insert/delete edits as in ``FluorescenceDataset``, applied to all three atoms.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miae_common import backbone_ncac, foldcomp_backbone  # noqa: E402

DATASETS = {
    "deeploc": ["train", "val", "test"],
    "homology": ["train", "val", "test_fold", "test_superfamily", "test_family"],
    "stability": ["train", "val", "test"],
    "fluorescence": ["train", "val", "test"],
    "gb1": ["train", "val", "test"],
    "tsuboyama": ["train", "val", "test"],
    "scope40_fold": ["train", "val", "test"],
    "enzymeclass": ["train", "val", "test"],
}


def key(ca) -> str:
    """Hash of a [L, 3] CA array, the cache key."""
    return hashlib.sha1(np.ascontiguousarray(ca, dtype=np.float32).tobytes()).hexdigest()


EXTRA = {}


def put(cache: dict, seq: str, bb: np.ndarray, cb=None, plddt=None):
    """Add one structure; ``bb`` is [L, 3, 3] N/CA/C, ``cb`` [L, 3] (NaN where absent), ``plddt`` [L] in 0-100 or None.

    CB and pLDDT go to ``backbone_extra.pt`` under the same key: Foldseek's 3Di needs the real CB, and SaProt's AF2
    models are meant to be given '#' for residues with pLDDT < 70 (experimental structures have none).
    """
    k = key(bb[:, 1])
    cache[k] = (seq, bb.astype(np.float32))
    EXTRA[k] = (
        None if cb is None else np.asarray(cb, dtype=np.float32),
        None if plddt is None else np.asarray(plddt, dtype=np.float16),
    )


def pdb_cb_plddt(pdb_text: str) -> tuple:
    """CB coordinates ([L, 3], NaN where absent) and the CA's B-factor ([L]) in ``backbone_ncac``'s residue order."""
    cb, b, order = {}, {}, []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom, resseq = line[12:16].strip(), line[22:26].strip()
        if atom == "CA" and resseq not in b:
            order.append(resseq)
        if atom == "CA":
            b[resseq] = float(line[60:66])
        elif atom == "CB":
            cb[resseq] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    return np.array([cb.get(r, [np.nan] * 3) for r in order], dtype=np.float32), np.array([b[r] for r in order])


def raw_ids(root: Path, name: str, splits: list) -> list:
    """All record ids of a dataset, from its raw jsons."""
    files = sorted((root / "raw").glob(f"{name}_*.json")) or sorted((root / "raw").glob("remote_homology_*.json"))
    return sorted({i for f in files for i in pd.read_json(f)["id"]})


def build_deeploc(root: Path, cache: dict):
    """AlphaFold structures stored as foldcomp bytes."""
    import foldcomp
    import h5py

    from step.data.utils import HEAVY_ATOMS

    with h5py.File(root / "raw/deeploc_structures.h5", "r") as h5:
        for k in h5:
            raw = h5[k][()].tobytes()
            seq, bb = foldcomp_backbone(raw)
            data = foldcomp.get_data(raw)
            counts = np.array([HEAVY_ATOMS[aa] for aa in seq])
            starts = np.cumsum(counts) - counts
            coords = np.asarray(data["coordinates"], dtype=np.float32)
            cb = np.where(
                (np.array(list(seq)) != "G")[:, None], coords[np.minimum(starts + 4, len(coords) - 1)], np.nan
            )
            put(cache, seq, bb, cb, data["b_factors"])


def build_foldcomp_db(root: Path, cache: dict, db: str, ids: list):
    """A foldcomp database of PDB texts (homology, stability)."""
    import foldcomp

    with foldcomp.open(str(root / "raw" / db), ids=ids) as handle:
        for _, pdb in handle:
            bb, seq = backbone_ncac(pdb)
            put(cache, seq, bb, *pdb_cb_plddt(pdb))


def build_fluorescence(root: Path, cache: dict):
    """The GFP wild type, and every mutant with the dataset's own insert/delete handling."""
    from torch_geometric.data import Data

    from step.data.parsers import aminoacids
    from step.data.utils import apply_edits, compute_edits

    text = (root / "raw/AF-P42212-F1-model_v4.pdb").read_text()
    bb, wt = backbone_ncac(text)
    cb, plddt = pdb_cb_plddt(text)
    # N, CA, C, CB and pLDDT ride along as five "atoms" so apply_edits treats them like the dataset's CA
    packed = np.concatenate([bb, cb[:, None], np.stack([plddt, plddt, plddt], 1)[:, None].astype(np.float32)], axis=1)
    base = Data(x=torch.tensor([aminoacids(a, "code") for a in wt]), pos=torch.from_numpy(packed))
    for split in ("train", "valid", "test"):
        for seq in pd.read_json(root / f"raw/fluorescence_{split}.json")["primary"]:
            m = apply_edits(base, compute_edits(wt, seq)).pos.numpy()
            put(cache, seq, m[:, :3], m[:, 3], m[:, 4, 0])


def build_gb1(root: Path, cache: dict):
    """Protein G B1 (PDB 1PGA); every variant shares its coordinates."""
    path = root.parent / "gb1_miae/download/1PGA.pdb"
    bb, seq = backbone_ncac(path.read_text())
    put(cache, seq, bb, pdb_cb_plddt(path.read_text())[0])


def build_tsuboyama(root: Path, cache: dict):
    """ProteinGym's AlphaFold models of the 64 wild-type domains."""
    ref = pd.read_csv(root.parent / "tsuboyama_miae/download/ref.csv").set_index("DMS_id")
    sources = {s for f in (root / "raw").glob("tsuboyama_*.json") for s in pd.read_json(f)["source"]}
    with zipfile.ZipFile(root.parent / "tsuboyama_miae/download/structures.zip") as z:
        for s in sources:
            text = z.read(f"ProteinGym_AF2_structures/{ref.loc[s, 'pdb_file']}").decode()
            bb, seq = backbone_ncac(text)
            put(cache, seq, bb, *pdb_cb_plddt(text))


def backbone_per_ca(pdb_text: str) -> tuple:
    # returns ((N/CA/C [L, 3, 3], CB [L, 3]), sequence)
    """Like ``ProtStructure``: one residue per CA line (insertion codes and alternate locations not merged).

    Only the first MODEL of an NMR ensemble, as ``ProtStructure``. N and C come from the same model and residue (``line[17:27]``), preferring the CA's own alternate location; an atom the file
    lacks is NaN.
    """
    from step.data.parsers import aminoacids

    atoms, cas, model = {}, [], 0
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM") and line[12:16].strip() in ("N", "CA", "C", "CB"):
            res, name, alt = (model, line[17:27]), line[12:16].strip(), line[16]
            atoms.setdefault(res, {}).setdefault(name, {})[alt] = [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]
            if name == "CA":
                cas.append((res, alt))
    coords = []
    for res, alt in cas:
        row = []
        for name in ("N", "CA", "C", "CB"):
            options = atoms[res].get(name, {})
            row.append(options.get(alt) or next(iter(options.values()), [np.nan] * 3))
        coords.append(row)
    coords = np.array(coords, dtype=np.float32)
    return (coords[:, :3], coords[:, 3]), "".join(aminoacids(r[1][:3].strip(), "one") for r, _ in cas)


def fill_gaps(cache: dict, gaps: dict):
    """Add structures with missing N/C atoms: true atoms kept, only the absent ones taken from a PULCHRA rebuild."""
    import multiprocessing as mp

    from run_miae_overnight import _init_worker, _reconstruct

    items = list(gaps.values())
    with mp.get_context("spawn").Pool(initializer=_init_worker) as pool:
        rebuilt = pool.starmap(_reconstruct, [(bb[:, 1].astype(np.float64), seq) for seq, bb, _ in items], chunksize=4)
    filled = failed = 0
    for (seq, bb, cb), rec in zip(items, rebuilt, strict=True):
        if isinstance(rec, str):
            failed += 1
            continue
        rec = np.array(rec, dtype=np.float32)
        hole = np.isnan(bb)
        filled += int(hole.any(axis=(1, 2)).sum())
        put(cache, seq, np.where(hole, rec, bb), cb)
    print(
        f"{len(items)} domains with absent N/C atoms: {filled} residues filled from PULCHRA, {failed} domains failed"
    )


def build_enzymeclass(root: Path, cache: dict):
    """ProteinShake's atom-level EnzymeCommissionDataset, with the residue-level file's conventions (needs fastavro).

    Each CA is one residue: N is the last N before it and C the first C after it with the same residue number. As in
    ``build_enzymeclass.py`` CA are rounded to 3 decimals and only the first of several conformations is kept.
    """
    import gzip

    import fastavro
    from build_enzymeclass import one_per_residue

    wanted = {str(i) for f in (root / "raw").glob("enzymeclass_*.json") for i in pd.read_json(f)["id"]}
    gaps = {}
    with gzip.open(root / "download/EnzymeCommissionDataset.atom.avro.gz", "rb") as f:
        for record in fastavro.reader(f):
            if record["protein"]["ID"] not in wanted:
                continue
            a = record["atom"]
            xyz = list(zip(a["x"], a["y"], a["z"], strict=True))
            num, typ = a["residue_number"], a["atom_type"]
            last_n, rows = {}, []
            for i, t in enumerate(typ):
                if t == "N":
                    last_n[num[i]] = i
                elif t == "CA":
                    c = next((j for j in range(i + 1, len(typ)) if num[j] == num[i] and typ[j] == "C"), None)
                    cb = next((j for j in range(i + 1, len(typ)) if num[j] == num[i] and typ[j] == "CB"), None)
                    rows.append((num[i], a["residue_type"][i], last_n.get(num[i]), i, c, cb))
            ca = [[round(v, 3) for v in xyz[r[3]]] for r in rows]
            keep = one_per_residue([r[0] for r in rows], ca)
            bb = np.full((len(keep), 3, 3), np.nan, dtype=np.float32)
            cbs = np.full((len(keep), 3), np.nan, dtype=np.float32)
            for out, k in enumerate(keep):
                _, _, n, c_a, c, cb_i = rows[k]
                if cb_i is not None:
                    cbs[out] = xyz[cb_i]
                bb[out, 1] = ca[k]
                if n is not None:
                    bb[out, 0] = xyz[n]
                if c is not None:
                    bb[out, 2] = xyz[c]
            seq = "".join(rows[k][1] for k in keep)
            if np.isnan(bb).any():
                gaps[record["protein"]["ID"]] = (seq, bb, cbs)
            else:
                put(cache, seq, bb, cbs)
    fill_gaps(cache, gaps)


def build_scope40(root: Path, cache: dict):
    """ASTRAL domain files (experimental chains cut to the domain)."""
    import tarfile

    from build_deeploc import download
    from build_scope40 import ASTRAL, ASTRAL_SHA256

    wanted = {i for f in (root / "raw").glob("scope40_*.json") for i in pd.read_json(f)["id"]}
    gaps = {}
    tgz = download(ASTRAL, root / "download" / "pdbstyle.tgz", ASTRAL_SHA256)
    with tarfile.open(tgz, "r|gz") as tar:
        for member in tar:
            sid = Path(member.name).stem
            if sid not in wanted and "g" + sid[1:] in wanted:
                sid = "g" + sid[1:]
            if member.isfile() and sid in wanted:
                (bb, cb), seq = backbone_per_ca(tar.extractfile(member).read().decode())
                if not seq:
                    continue
                if np.isnan(bb).any():
                    gaps[sid] = (seq, bb, cb)
                else:
                    put(cache, seq, bb, cb)
    fill_gaps(cache, gaps)


def build(name: str):
    """Write the cache of one dataset."""
    root = Path("data") / name.replace("_fold", "")
    cache = {}
    EXTRA.clear()
    if name == "deeploc":
        build_deeploc(root, cache)
    elif name in ("homology", "stability"):
        build_foldcomp_db(root, cache, f"{name}_db", raw_ids(root, name, DATASETS[name]))
    elif name == "fluorescence":
        build_fluorescence(root, cache)
    elif name == "gb1":
        build_gb1(root, cache)
    elif name == "tsuboyama":
        build_tsuboyama(root, cache)
    elif name == "scope40_fold":
        build_scope40(root, cache)
    elif name == "enzymeclass":
        build_enzymeclass(root, cache)
    for obj, fname in ((cache, "backbones.pt"), (EXTRA, "backbone_extra.pt")):
        torch.save(obj, root / (fname + ".tmp"))
        (root / (fname + ".tmp")).replace(root / fname)
    print(f"{name}: {len(cache)} structures -> {root / 'backbones.pt'}")


def verify(name: str):
    """Every row of every split must find its backbone, with matching length (and sequence unless a variant)."""
    from step.data.backbones import lookup
    from step.data.datasets import (
        DeepLocDataset,
        EnzymeClassDataset,
        FluorescenceDataset,
        GB1Dataset,
        HomologyDataset,
        Scope40FoldDataset,
        StabilityDataset,
        TsuboyamaDataset,
    )

    cls = dict(
        deeploc=DeepLocDataset,
        homology=HomologyDataset,
        stability=StabilityDataset,
        fluorescence=FluorescenceDataset,
        gb1=GB1Dataset,
        tsuboyama=TsuboyamaDataset,
        scope40_fold=Scope40FoldDataset,
        enzymeclass=EnzymeClassDataset,
    )[name]
    n = same = missing = 0
    for split in DATASETS[name]:
        ds = cls(split, processed_name="processed_raw")
        for d in ds:
            try:
                seq, bb = lookup(d, name)
            except KeyError:
                missing += 1
                continue
            assert len(seq) == len(d.seq) == bb.shape[0] == d.pos.shape[0], (name, split)
            assert np.array_equal(bb[:, 1], d.pos.numpy()), (name, split, "CA differs")
            n += 1
            same += seq == d.seq
    print(f"{name}: {n} rows found, {missing} MISSING, sequence equals the structure's in {same}")
    assert not missing, f"{name}: {missing} rows have no backbone"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=sorted(DATASETS))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for ds in args.datasets:
        (verify if args.verify else build)(ds)
