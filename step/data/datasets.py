import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, List, Optional

import foldcomp
import h5py
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from joblib import Parallel, delayed
from torch_geometric.data import Data, Dataset, InMemoryDataset
from tqdm.auto import tqdm

from .parsers import ProtStructure, aminoacids
from .utils import apply_edits, compute_edits, extract_uniprot_id, foldcomp_ca, smiles_to_ecfp


@lru_cache(maxsize=None)
def _open_db(path: str):
    """One foldcomp handle per process: opening reads the whole index, which takes long for tens of millions."""
    return foldcomp.open(path, decompress=False)


class FoldCompDataset(Dataset):
    """Save FoldSeekDB as a PyTorch Geometric dataset, using the on-disk format."""

    def __init__(
        self,
        db_name: str = "afdb_rep_v4",
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        num_workers: int = 16,
        chunk_size: int = 4096,
        min_length: int = 0,
    ) -> None:
        self.db_name = db_name
        self.pre_transform = pre_transform
        self.num_workers = num_workers
        self.chunk_size = chunk_size
        self._num_entries = None
        self._packed = None
        # foldcomp segfaults on single-residue entries, so those are always skipped
        self.min_length = max(min_length, 2)
        root = f"data/{db_name}"
        os.makedirs(root, exist_ok=True)
        # Concurrent jobs on a fresh database would download and process it simultaneously; one does, the rest wait
        with FileLock(f"{root}/.prepare.lock"):
            super().__init__(root=root, transform=transform, pre_transform=pre_transform)

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory, foldcomp database."""
        return [self.db_name + x for x in self._db_extensions]

    @property
    def processed_file_names(self):
        """Files that have to be present in the processed directory, skip some for speed."""
        return [f"data/chunk_{a}.h5" for a, _ in self._get_chunks()]

    @property
    def _db_extensions(self):
        """Extensions of the files that make up the foldcomp database.

        ``.source`` is left out: foldcomp.setup fetches it when the server has one, but only afdb_rep_v4 does, so
        requiring it made every other database re-download on each load.
        """
        return ["", ".dbtype", ".index", ".lookup"]

    def download(self):
        """Download the database using foldcomp.setup."""
        print("Downloading database...")
        current_dir = os.getcwd()
        os.chdir(self.raw_dir)
        foldcomp.setup(self.raw_file_names[0])
        os.chdir(current_dir)

    def process_chunk(self, start_num: int, end_num: int):
        """Process a single chunk of the database. This is done in parallel."""
        # not in __init__: that would also pin the training process
        torch.set_num_threads(1)
        data_dict = {}
        db = _open_db(self.raw_paths[0])
        for idx in range(start_num, end_num):
            raw = db[idx]
            # Residue count from the header ("FCMP" + uint16), so short entries are never decompressed
            if int.from_bytes(raw[4:6], "little") < self.min_length:
                continue
            name, pdb = foldcomp.decompress(raw)
            ps = ProtStructure(pdb)
            data = Data.from_dict(ps.get_graph())
            data.uniprot_id = extract_uniprot_id(name)
            if self.pre_transform:
                data = self.pre_transform(data)
            data_dict[idx] = data
        # Written under another name and renamed, so an existing chunk is always complete and a rerun can skip it
        tmp = self._chunk_name(start_num) + ".tmp"
        with h5py.File(tmp, "w") as h5py_file:
            for idx, data in data_dict.items():
                group = h5py_file.create_group(f"data_{idx}")
                for k, v in data.items():
                    group.create_dataset(k, data=v)
        os.replace(tmp, self._chunk_name(start_num))

    def _get_chunks(self) -> List[tuple[int, int]]:
        num_entries = self.len()
        chunks = [(x, x + self.chunk_size) for x in range(0, num_entries, self.chunk_size)]
        chunks[-1] = (chunks[-1][0], num_entries)
        return chunks

    def _chunk_name(self, start_num: int) -> str:
        return f"{self.processed_dir}/data/chunk_{start_num}.h5"

    def process(self) -> None:
        """Process the whole dataset for the dataset."""
        os.makedirs(f"{self.processed_dir}/data", exist_ok=True)
        print("Processing chunks in parallel...")
        Parallel(n_jobs=max(self.num_workers, 1))(
            delayed(self.process_chunk)(start, finish)
            for start, finish in self._get_chunks()
            if not os.path.exists(self._chunk_name(start))
        )

    def _chunk_lengths(self, start_num: int, end_num: int) -> np.ndarray:
        with h5py.File(self._chunk_name(start_num), "r") as h5py_file:
            names = [f"data_{idx}" for idx in range(start_num, end_num)]
            return np.array([h5py_file[n]["x"].shape[0] if n in h5py_file else 0 for n in names])

    def lengths(self) -> np.ndarray:
        """Number of residues per structure (0 for skipped ones), read from HDF5 shapes and cached in the processed dir."""
        path = f"{self.processed_dir}/lengths.npy"
        with FileLock(f"{path}.lock"):
            if not os.path.exists(path):
                chunks = Parallel(n_jobs=max(self.num_workers, 1))(
                    delayed(self._chunk_lengths)(start, finish) for start, finish in self._get_chunks()
                )
                np.save(path, np.concatenate(chunks))
        return np.load(path)

    def get(self, idx: int) -> Any:
        """Get a single datapoint from the dataset."""
        if self._packed is None:  # opened here, in the loader worker, on first use
            self._packed = self._open_packed()
        if self._packed:
            offsets, x, pos = self._packed
            a, b = offsets[idx], offsets[idx + 1]
            return Data(x=torch.from_numpy(x[a:b].astype(np.int64)), pos=torch.from_numpy(np.array(pos[a:b])))
        filename = self._chunk_name(idx // self.chunk_size * self.chunk_size)
        with h5py.File(filename, "r") as h5py_file:
            group = h5py_file[f"data_{idx}"]
            return Data.from_dict(
                {k: str(v[()], "utf-8") if v.shape == () else torch.from_numpy(v[:]) for k, v in group.items()}
            )

    def _open_packed(self):
        """(offsets, residue types, coordinates) memory maps written by scripts/pack_data.py, or False without them."""
        path = f"{self.processed_dir}/packed"
        if not os.path.exists(f"{path}/offsets.npy"):
            return False
        return tuple(np.load(f"{path}/{name}.npy", mmap_mode="r") for name in ("offsets", "x", "pos"))

    def len(self):
        """Number of entries, read once: PyG asks on every item access of an unindexed dataset."""
        if self._num_entries is None:
            with foldcomp.open(self.raw_paths[0]) as db:
                self._num_entries = len(db)
        return self._num_entries


class DownstreamDataset(InMemoryDataset):
    """Abstract class for downstream datasets. self._prepare_data should be implemented."""

    splits = {"train": 0, "val": 1, "test": 2}
    root = None

    def __init__(
        self, split: str, *, transform=None, pre_transform=None, pre_filter=None, processed_name: str = "processed"
    ):
        self.processed_name = processed_name
        os.makedirs(self.root, exist_ok=True)
        # Parallel finetune jobs would otherwise process the same files at once; one does, the rest wait and load
        with FileLock(os.path.join(self.root, f".{processed_name}.lock")):
            super().__init__(self.root, transform, pre_transform, pre_filter)
        # pickled PyG Data objects: torch>=2.6 refuses them with the default weights_only=True
        self.data, self.slices = torch.load(self.processed_paths[self.splits[split]], weights_only=False)

    @property
    def hint(self) -> str:
        """What to run to get the raw files."""
        return f"Fetch them with `python scripts/download_downstream.py {Path(self.root).name}`."

    def download(self):
        """Downstream datasets are not downloaded implicitly: their raw files are fetched and verified by a script."""
        missing = [f for f in self.raw_file_names if not os.path.exists(os.path.join(self.raw_dir, f))]
        raise FileNotFoundError(
            f"{type(self).__name__}: missing raw files in {self.raw_dir}: {', '.join(missing)}\n" + self.hint
        )

    @property
    def processed_dir(self) -> str:
        """Processed dir is configurable, so differently pre-transformed versions do not overwrite each other."""
        return os.path.join(self.root, self.processed_name)

    @property
    def processed_file_names(self):
        """Files that have to be present in the processed directory."""
        return ["train.pt", "valid.pt", "test.pt"]

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        raise NotImplementedError

    def process(self):
        """Do the full run for the dataset."""
        for idx in self.splits.values():
            df = pd.read_json(self.raw_paths[idx])
            data_list = self._prepare_data(df)

            if self.pre_filter is not None:
                data_list = [data for data in data_list if self.pre_filter(data)]

            if self.pre_transform is not None:
                data_list = [self.pre_transform(data) for data in data_list]

            data, slices = self.collate(data_list)
            torch.save((data, slices), self.processed_paths[idx])


class FluorescenceDataset(DownstreamDataset):
    """Predict fluorescence for GFP mutants."""

    root = "data/fluorescence"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [
            "fluorescence_train.json",
            "fluorescence_valid.json",
            "fluorescence_test.json",
            "AF-P42212-F1-model_v4.pdb",
        ]

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        ps = ProtStructure(self.raw_paths[3])
        orig_sequence = ps.get_sequence()
        orig_graph = Data(**ps.get_graph())
        df["edits"] = df.apply(lambda row: compute_edits(orig_sequence, row["primary"]), axis=1)
        df["graph"] = df.apply(lambda row: apply_edits(orig_graph, row["edits"]), axis=1)
        data_list = [
            Data(
                y=row["log_fluorescence"][0],
                num_mutations=row["num_mutations"],
                id=row["id"],
                seq=row["primary"],
                **row["graph"].to_dict(),
            )
            for _, row in df.iterrows()
        ]
        return data_list


class StabilityDataset(DownstreamDataset):
    """Predict stability for various proteins."""

    root = "data/stability"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [
            "stability_train.json",
            "stability_valid.json",
            "stability_test.json",
            "stability_db",
            "stability_db.index",
            "stability_db.lookup",
            "stability_db.dbtype",
        ]

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        data_list = []
        # TAPE's train split reuses ~1.5k ids for different designs; the DB has one structure per id, so take the row whose sequence matches
        rows = {name: group for name, group in df.groupby("id", sort=False)}

        with foldcomp.open(self.raw_paths[3], ids=list(rows)) as db:
            for name, pdb in tqdm(db):
                struct = ProtStructure(pdb)
                seq = struct.get_sequence()
                group = rows[name]
                match = group[group["primary"] == seq]
                row = (match if len(match) else group).iloc[0]
                graph = Data(**struct.get_graph())
                score = row["stability_score"]
                graph["y"] = score[0] if isinstance(score, list) else score
                graph["seq"] = seq
                data_list.append(graph)
        return data_list


class HomologyDataset(DownstreamDataset):
    splits = {"train": 0, "val": 1, "test_fold": 2, "test_superfamily": 3, "test_family": 4}
    root = "data/homology"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [
            "remote_homology_train.json",
            "remote_homology_valid.json",
            "remote_homology_test_fold_holdout.json",
            "remote_homology_test_superfamily_holdout.json",
            "remote_homology_test_family_holdout.json",
            "homology_db",
            "homology_db.index",
            "homology_db.lookup",
            "homology_db.dbtype",
        ]

    @property
    def processed_file_names(self):
        """Has some extra files for the test splits."""
        return ["train.pt", "valid.pt", "test_fold.pt", "test_superfamily.pt", "test_family.pt"]

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        data_list = []
        ids = df["id"].tolist()
        df.set_index("id", inplace=True)

        with foldcomp.open(self.raw_paths[5], ids=ids) as db:
            for name, pdb in tqdm(db):
                struct = ProtStructure(pdb)
                graph = Data(**struct.get_graph())
                graph["y"] = torch.tensor(df.loc[name, "fold_label"], dtype=torch.long)
                graph["seq"] = struct.get_sequence()
                data_list.append(graph)
        return data_list


class CaH5Dataset(DownstreamDataset):
    """Records with a ``sequence`` and CA coordinates in ``raw_paths[3]`` (an HDF5 keyed by ``_key``)."""

    def _key(self, row) -> str:
        return row.id

    def _y(self, row) -> torch.Tensor:
        return torch.tensor(row.y, dtype=torch.float32)

    def _extra(self, row) -> dict:
        return {}

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        with h5py.File(self.raw_paths[3], "r") as h5:
            ca = {key: torch.from_numpy(h5[key][()]) for key in df.apply(self._key, axis=1).unique()}
        return [
            Data(
                x=torch.tensor([aminoacids(aa, "code") for aa in row.sequence]),
                pos=ca[self._key(row)].clone(),
                y=self._y(row),
                seq=row.sequence,
                id=row.id,
                **self._extra(row),
            )
            for row in tqdm(df.itertuples(), total=len(df))
        ]


class DeepLocDataset(DownstreamDataset):
    """Subcellular localization, 10 classes (DeepLoc 1.0), on AlphaFold structures.

    Data: Almagro Armenteros et al., "DeepLoc: prediction of protein subcellular localization using deep learning",
    Bioinformatics 33(21):3387-3395 (2017), https://services.healthtech.dtu.dk/services/DeepLoc-1.0/deeploc_data.fasta
    (14,004 SwissProt proteins, 2,773 of them marked test).

    Split: PEER (Xu et al., "PEER: A Comprehensive and Multi-Task Benchmark for Protein Sequence Understanding",
    NeurIPS 2022 Datasets and Benchmarks), the one TorchDrug's ``SubcellularLocalization`` loads: DeepLoc's test set,
    and its training set split into train/valid. The released files hold 8,420 / 2,811 / 2,773 proteins (the paper's
    table says 8,945 / 2,248 / 2,768). Labels follow PEER's order (``LOCATIONS``); DeepLoc's "Cytoplasm-Nucleus"
    proteins are Cytoplasm.

    Structures are AlphaFold DB v4 predictions from the foldcomp database afdb_swissprot_v4; proteins without one are
    left out: 8,302 / 2,776 / 2,747 remain (13,825 of 14,004, 98.7%; the build script lists what is missing).
    ``scripts/build_deeploc.py`` makes the raw files: one json of records (``id``, ``label``, ``location``, ...) per
    split, and ``deeploc_structures.h5`` mapping each accession to its foldcomp-compressed structure. Graphs carry CA
    positions (``pos``), residue types (``x``), ``y``, ``seq`` and ``id``.
    """

    root = "data/deeploc"
    LOCATIONS = [
        "Cell.membrane",
        "Cytoplasm",
        "Endoplasmic.reticulum",
        "Golgi.apparatus",
        "Lysosome/Vacuole",
        "Mitochondrion",
        "Nucleus",
        "Peroxisome",
        "Plastid",
        "Extracellular",
    ]

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return ["deeploc_train.json", "deeploc_valid.json", "deeploc_test.json", "deeploc_structures.h5"]

    hint = "Build them with `python scripts/build_deeploc.py` (downloads DeepLoc, the PEER split and the ~3 GB afdb_swissprot_v4 foldcomp database)."

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        data_list = []
        with h5py.File(self.raw_paths[3], "r") as h5:
            for row in tqdm(df.itertuples(), total=len(df)):
                seq, ca = foldcomp_ca(h5[row.id][()].tobytes())
                graph = Data(
                    x=torch.tensor([aminoacids(aa, "code") for aa in seq]),
                    pos=torch.from_numpy(ca),
                    y=torch.tensor(row.label, dtype=torch.long),
                    seq=seq,
                    id=row.id,
                )
                data_list.append(graph)
        return data_list


class MeltomeDataset(CaH5Dataset):
    """Melting temperature (deg C) of natural proteins, Meltome Atlas as processed for PLMSommelier (arXiv:2608.12090): its sequences, labels and random 70/10/20 split.

    Data: Jarzab et al., "Meltome atlas - thermal proteome stability across the tree of life", Nat Methods 17:495
    (2020).
    ``scripts/build_meltome.py`` makes the raw files: one json of records (``id`` UniProt accession, ``y``,
    ``sequence``) per split and ``meltome_structures.h5`` mapping each accession to its AlphaFold CA coordinates.
    Graphs carry ``pos``, ``x``, ``y``, ``seq`` and ``id``.
    """

    root = "data/meltome"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return ["meltome_train.json", "meltome_valid.json", "meltome_test.json", "meltome_structures.h5"]

    hint = "Build them with `python scripts/build_meltome.py` (downloads the HF split and ~20k AlphaFold models)."


class MeltomeSpeciesDataset(MeltomeDataset):
    """Which of 12 species a Meltome Atlas protein comes from; the same proteins and split as MeltomeDataset.

    The human cell lines have no species class in PLMSommelier's table and are left out. Raw files are MeltomeDataset's.
    """

    root = "data/meltome_species"

    @property
    def raw_dir(self) -> str:
        """The raw files are the regression task's, not a second copy."""
        return os.path.join(MeltomeDataset.root, "raw")

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        df = df[df["species"] >= 0]
        data_list = super()._prepare_data(df)
        for graph, species in zip(data_list, df["species"], strict=True):
            graph.y = torch.tensor(int(species))
        return data_list


class TsuboyamaDataset(CaH5Dataset):
    """Folding stability of 64 small domains' substitution variants (Tsuboyama et al. 2023, as curated by ProteinGym).

    The proteins and the random 70/20/10 split are PLMSommelier's (arXiv:2608.12090). ``scripts/build_tsuboyama.py``
    makes the raw files: one json of records (``id``, ``source``, ``mutant``, ``y``, ``sequence``) per split and
    ``tsuboyama_structures.h5`` with the wild type's CA coordinates per ``source``. A variant has its wild type's
    coordinates and its own residue types. Graphs carry ``pos``, ``x``, ``y``, ``seq``, ``id`` and ``source``.
    """

    root = "data/tsuboyama"
    name = "tsuboyama"  # raw file prefix and build script

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [f"{self.name}_{split}.json" for split in ("train", "valid", "test")] + [f"{self.name}_structures.h5"]

    @property
    def hint(self) -> str:
        """What to run to get the raw files."""
        return f"Build them with `python scripts/build_{self.name}.py` (downloads PLMSommelier's table and the structures)."

    def _key(self, row) -> str:
        return row.source

    def _extra(self, row) -> dict:
        return {"source": row.source}


class GB1Dataset(TsuboyamaDataset):
    """Fitness of 149,361 four-site variants of protein G's B1 domain (Olson et al. 2014), PLMSommelier's table and split.

    Raw files are made by ``scripts/build_gb1.py`` and laid out like Tsuboyama's, with the single source ``gb1``.
    """

    root = "data/gb1"
    name = "gb1"


class DeepLoc2Dataset(CaH5Dataset):
    """Subcellular localization of DeepLoc 2.0 proteins: ``y`` is the 0/1 vector of 10 locations (multi-label).

    The proteins, labels and split are PLMSommelier's (arXiv:2608.12090). ``scripts/build_deeploc2.py`` makes the raw
    files: one json of records (``id`` UniProt accession, ``labels``, ``membrane``, ``sequence``) per split and
    ``deeploc2_structures.h5`` mapping each accession to its AlphaFold CA coordinates.
    """

    root = "data/deeploc2"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [f"deeploc2_{split}.json" for split in ("train", "valid", "test")] + ["deeploc2_structures.h5"]

    hint = "Build them with `python scripts/build_deeploc2.py` (downloads PLMSommelier's tables and ~28k AlphaFold models)."

    def _y(self, row) -> torch.Tensor:
        return torch.tensor(row.labels, dtype=torch.float32)


class DeepLoc2BinDataset(DeepLoc2Dataset):
    """Membrane-bound (1) or soluble (0) protein; the same proteins and split as DeepLoc2Dataset."""

    root = "data/deeploc2_bin"

    @property
    def raw_dir(self) -> str:
        """The raw files are DeepLoc2Dataset's, not a second copy."""
        return os.path.join(DeepLoc2Dataset.root, "raw")

    def _y(self, row) -> torch.Tensor:
        return torch.tensor(int(row.membrane))


class Scope40FoldDataset(CaH5Dataset):
    """SCOPe 2.08 fold (1257 classes) of an ASTRAL 40% domain; PLMSommelier's labels and random 80/10/10 split.

    ``scripts/build_scope40.py`` makes the raw files: one json of records (``id`` SCOPe domain id, ``fold``,
    ``superfamily``, ``sequence``) per split and ``scope40_structures.h5`` with each domain's CA coordinates.
    """

    root = "data/scope40"
    label = "fold"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [f"scope40_{split}.json" for split in ("train", "valid", "test")] + ["scope40_structures.h5"]

    @property
    def raw_dir(self) -> str:
        """Both label variants read the fold dataset's raw files."""
        return os.path.join(Scope40FoldDataset.root, "raw")

    hint = "Build them with `python scripts/build_scope40.py` (downloads PLMSommelier's table and ASTRAL's domains)."

    def _y(self, row) -> torch.Tensor:
        return torch.tensor(int(getattr(row, self.label)))


class Scope40SuperfamilyDataset(Scope40FoldDataset):
    """SCOPe 2.08 superfamily (2065 classes) of an ASTRAL 40% domain; the same domains and split as the fold task."""

    root = "data/scope40_superfamily"
    label = "superfamily"


class ECDataset(CaH5Dataset):
    """EC number of an experimental PDB chain: ``y`` is the 0/1 vector of 538 classes (multi-label).

    DeepFRI's nrPDB-EC benchmark (Gligorijevic et al., Nat Commun 2021), the splits structure-pretraining papers
    report F1max on, clustered at 95% sequence identity. ``scripts/build_go_ec.py`` makes the raw files.
    """

    root = "data/ec"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [f"ec_{split}.json" for split in ("train", "valid", "test")] + ["ec_structures.h5"]

    hint = "Build them with `python scripts/build_go_ec.py --tasks ec` (downloads a 1 GB archive from Zenodo)."


class GOMFDataset(CaH5Dataset):
    """Gene Ontology molecular-function terms of an experimental PDB chain: 489 classes (multi-label).

    DeepFRI's nrPDB-GO benchmark; the three ontologies share one structure file. ``scripts/build_go_ec.py``.
    """

    root = "data/go_mf"
    ontology = "mf"

    @property
    def raw_dir(self) -> str:
        """The structures and the other ontologies' labels live in one place, not a copy per ontology."""
        return os.path.join("data/go", "raw")

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [f"go_{self.ontology}_{split}.json" for split in ("train", "valid", "test")] + ["go_structures.h5"]

    hint = "Build them with `python scripts/build_go_ec.py --tasks go` (downloads a 1.7 GB archive from Zenodo)."


class GOBPDataset(GOMFDataset):
    """Gene Ontology biological-process terms: 1,943 classes; the same chains and split as GOMFDataset."""

    root = "data/go_bp"
    ontology = "bp"


class GOCCDataset(GOMFDataset):
    """Gene Ontology cellular-component terms: 320 classes; the same chains and split as GOMFDataset."""

    root = "data/go_cc"
    ontology = "cc"


class EnzymeClassDataset(DownstreamDataset):
    """Top-level enzyme class (EC 1-7) of experimental PDB chains: ProteinShake's EnzymeCommissionDataset.

    ``scripts/build_enzymeclass.py`` makes the raw files, one json of records (``id``, ``label``, ``sequence``, CA
    coordinates ``pos``) per split of ``structure_split_0.7``: 11,488 / 1,496 / 1,560 chains. ProteinShake's metric is
    accuracy. Graphs carry ``pos``, ``x``, ``y``, ``seq`` and ``id``.
    """

    root = "data/enzymeclass"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return ["enzymeclass_train.json", "enzymeclass_valid.json", "enzymeclass_test.json"]

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        return [
            Data(
                x=torch.tensor([aminoacids(aa, "code") for aa in row.sequence]),
                pos=torch.tensor(row.pos, dtype=torch.float32),
                y=torch.tensor(row.label, dtype=torch.long),
                seq=row.sequence,
                id=str(row.id),
            )
            for row in tqdm(df.itertuples(), total=len(df))
        ]


class DTIDataset(DownstreamDataset):
    """LP-PDBBind, molecules as ECFP."""

    root = "data/dti"

    @property
    def raw_file_names(self):
        """Files that have to be present in the raw directory."""
        return [
            "dti_train.json",
            "dti_valid.json",
            "dti_test.json",
            "dti_db",
            "dti_db.index",
            "dti_db.lookup",
            "dti_db.dbtype",
        ]

    hint = "DTI has no pinned source: the W&B collection rindti/dti/dti_dataset holds no versions, so these files have to come from an existing copy."

    def _prepare_data(self, df: pd.DataFrame) -> List[Data]:
        data_list = []
        df.set_index("ids", inplace=True)
        ids = df.index.to_list()

        with foldcomp.open(self.raw_paths[3], ids=ids) as db:
            for name, pdb in tqdm(db):
                struct = ProtStructure(pdb)
                graph = Data(**struct.get_graph())
                graph["y"] = float(df.loc[name, "y"])
                graph["ecfp"] = smiles_to_ecfp(df.loc[name, "Ligand"], nbits=1024)
                graph["seq"] = struct.get_sequence()
                data_list.append(graph)
        return data_list
