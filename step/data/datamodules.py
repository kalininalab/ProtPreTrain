import json
import os
from typing import List, Literal, Optional

import numpy as np
import torch
import torch_geometric.transforms as T
from filelock import FileLock
from lightning.pytorch import LightningDataModule, Trainer
from torch.utils.data import Subset
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform
from tqdm import tqdm

from ..models import DenoiseModel
from .datasets import (
    DeepLoc2BinDataset,
    DeepLoc2Dataset,
    DeepLocDataset,
    DTIDataset,
    ECDataset,
    EnzymeClassDataset,
    FluorescenceDataset,
    FoldCompDataset,
    GB1Dataset,
    GOBPDataset,
    GOCCDataset,
    GOMFDataset,
    HomologyDataset,
    MeltomeDataset,
    MeltomeSpeciesDataset,
    Scope40FoldDataset,
    Scope40SuperfamilyDataset,
    StabilityDataset,
    TsuboyamaDataset,
)
from .samplers import BucketBatchSampler, CellBatchSampler, DynamicBatchSampler
from .transforms import SequenceOnly, StructureOnly, graph_transforms

EMBED_MAX_CELLS = 2**26  # padded residue pairs per embedding batch; ~40 GB-safe for 20 heads without gradients


def hf_embed(pipe, seq: str) -> torch.Tensor:
    """Mean-pooled residue embedding of ``seq`` from a feature-extraction pipeline.

    Cuts at 1024 tokens (ESM-2 has 1026 positions; ``truncation`` alone is a no-op when the tokenizer has no max
    length) and drops the BOS/EOS tokens from the mean, so only residues contribute.
    """
    out = pipe(seq, tokenize_kwargs={"truncation": True, "max_length": 1024})
    return torch.tensor(out).squeeze(0)[1:-1].mean(dim=0)


def hf_layers(pipe, seq: str) -> torch.Tensor:
    """Mean-pooled residue embedding of every hidden state, ``[n_layers + 1, d]``, cut and pooled as ``hf_embed``.

    The pipeline returns the last hidden state only, so this calls the model behind it; the last row therefore
    reproduces ``hf_embed``.
    """
    inputs = pipe.tokenizer(seq, truncation=True, max_length=1024, return_tensors="pt").to(pipe.device)
    with torch.no_grad():
        states = pipe.model(**inputs, output_hidden_states=True).hidden_states
    return torch.stack([h.squeeze(0)[1:-1].mean(dim=0) for h in states]).float().cpu()


GEOMETRY_FEATURES = (
    "n_res",
    "log_n_res",
    "radius_of_gyration",
    "rg_over_cbrt_n",
    "contact_density_8A",
    "relative_contact_order",
    "end_to_end",
    "gyration_axis_1",
    "gyration_axis_2",
    "gyration_axis_3",
)


def geometry_embed(pos: torch.Tensor) -> torch.Tensor:
    """Ten size-and-shape descriptors of a CA trace, as a no-pre-training control for the structure side.

    Every feature is invariant to rotation and translation and needs no learning, so a probe that scores well on
    these alone is reading protein size and compactness rather than anything a pretrained encoder contributed.
    """
    pos = pos.float()
    n = pos.shape[0]
    centred = (pos - pos.mean(0)).double()  # sqrt of a near-zero eigenvalue is ill-conditioned in float32
    eig = torch.linalg.eigvalsh(centred.T @ centred / max(n, 1)).clamp(min=0)
    distances = torch.cdist(pos, pos)
    contacts = (distances < 8.0).float().fill_diagonal_(0)
    total = contacts.sum()
    index = torch.arange(n, dtype=torch.float32)
    separation = (index[:, None] - index[None, :]).abs()
    return torch.tensor(
        [
            float(n),
            float(np.log(max(n, 1))),
            float(eig.sum().sqrt()),
            float(eig.sum().sqrt() / max(n, 1) ** (1 / 3)),
            float(total / max(n, 1)),
            float((contacts * separation).sum() / total.clamp(min=1) / max(n, 1)),
            float((pos[0] - pos[-1]).norm()) if n > 1 else 0.0,
            float(eig[0].sqrt()),
            float(eig[1].sqrt()),
            float(eig[2].sqrt()),
        ]
    )


class FoldCompDataModule(LightningDataModule):
    """Base data module, contains all the datasets for train, val and test."""

    def __init__(
        self,
        db_name: str = "afdb_rep_v4",
        transforms: Optional[List[BaseTransform]] = None,
        pre_transforms: Optional[List[BaseTransform]] = None,
        batch_size: int = 128,
        num_workers: int = 1,
        shuffle: bool = True,
        batch_sampling: bool = False,
        max_num_nodes: int = 0,
        subset: int = None,
        max_length: int = None,
        val_size: int = 0,
        min_length: int = 0,
        length_bucketing: bool = False,
    ):
        super().__init__()
        self.length_bucketing = length_bucketing
        self.min_length = min_length
        self.db_name = db_name
        self.transforms = list(transforms or [])
        self.pre_transforms = list(pre_transforms or [])
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.batch_sampling = batch_sampling
        self.max_num_nodes = max_num_nodes
        self.subset = subset
        self.max_length = max_length
        self.val_size = val_size
        self.val = None

    def _get_dataloader(self, ds: Dataset, shuffle: bool = False) -> DataLoader:
        if self.batch_sampling:
            batch_sampler = DynamicBatchSampler(self.lengths, self.max_num_nodes, shuffle=self.shuffle)
            return DataLoader(ds, batch_sampler=batch_sampler, num_workers=self.num_workers, pin_memory=True)
        if self.length_bucketing and shuffle:
            batch_sampler = BucketBatchSampler(self.lengths, self.batch_size)
            return DataLoader(ds, batch_sampler=batch_sampler, num_workers=self.num_workers, pin_memory=True)
        return DataLoader(ds, **self._dl_kwargs(shuffle))

    def train_dataloader(self):
        """Train dataloader."""
        return self._get_dataloader(self.train, shuffle=True)

    def val_dataloader(self):
        """Held-out structures, in fixed-size batches (only when val_size > 0)."""
        if self.val is None:
            return []
        return DataLoader(self.val, **self._dl_kwargs(shuffle=False))

    def _dataset(self) -> FoldCompDataset:
        return FoldCompDataset(
            db_name=self.db_name,
            transform=T.Compose(self.transforms),
            pre_transform=T.Compose(self.pre_transforms),
            num_workers=self.num_workers,
            min_length=self.min_length,
        )

    def prepare_data(self):
        """Process the dataset and cache lengths on a single process, so DDP ranks don't race on first use."""
        self._dataset().lengths()

    def setup(self, stage: str = None):
        """Load the individual datasets."""
        self.train = self._dataset()
        # lengths stay aligned with self.train, the batch sampler sizes batches from them
        self.lengths = self.train.lengths()
        # Skipped entries have length 0 and must never be loaded
        keep = np.flatnonzero(
            (self.lengths >= max(self.min_length, 1)) & (self.lengths <= (self.max_length or np.inf))
        )
        keep = keep[: self.subset]
        # The val split is a fixed random draw, independent of the training seed
        keep = np.random.default_rng(0).permutation(keep) if self.val_size else keep
        val, keep = keep[: self.val_size], keep[self.val_size :]
        full = self.train
        # Not index_select: it holds the indices as a Python list, which every loader worker ends up copying
        self.train = Subset(full, keep)
        self.val = Subset(full, val) if self.val_size else None
        if self.batch_sampling or self.length_bucketing:
            self.lengths = self.lengths[keep]

    def _dl_kwargs(self, shuffle: bool = False):
        return dict(
            batch_size=self.batch_size,
            shuffle=self.shuffle if shuffle else False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class DownstreamDataModule(LightningDataModule):
    """Abstract class for downstream tasks.

    ``setup`` embeds every split with the frozen feature extractor, then (``standardize``) z-scores the embeddings
    per feature with the train split's mean and std. Embeddings are cached raw, so the cache does not depend on it.

    ``layer`` (our checkpoint only) probes the mean-pooled output of that GPS layer instead of the last one (0 = the
    input embedding). The cache then stores every layer per protein (``layers``) for the other layers' probes.
    """

    dataset_class = None
    test_splits = ("test",)
    # Bump when the embeddings of an unchanged encoder change; caches written under another key are recomputed
    EMBED_CACHE_VERSION = 2

    def __init__(
        self,
        feature_extract_model: str,
        feature_extract_model_source: str,
        batch_size: int = 128,
        num_workers: int = 8,
        shuffle: bool = True,
        ablation: Literal["none", "sequence", "structure"] = "none",
        ablation_maskfrac: float = 1.0,
        random_init: bool = False,
        random_init_seed: int = 0,
        bn_calib_batches: int = 50,
        calibrate_bn: bool = False,
        standardize: bool = True,
        embed_cache: str = None,
        layer: int = None,
        radius: int = 10,
        walk_length: int = 20,
        **kwargs,
    ):
        super().__init__()
        self.feature_extract_model = feature_extract_model
        self.feature_extract_model_source = feature_extract_model_source
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.ablation = ablation
        self.ablation_maskfrac = ablation_maskfrac
        self.random_init = random_init
        self.random_init_seed = random_init_seed
        self.bn_calib_batches = bn_calib_batches
        self.calibrate_bn = calibrate_bn
        self.standardize = standardize
        self.embed_cache = embed_cache
        self.layer = layer
        self.radius = radius
        self.walk_length = walk_length
        self.kwargs = kwargs
        self.model = None
        self._transforms = None
        self.embed_stats = None
        if ablation == "sequence" and feature_extract_model_source == "checkpoint":
            # Changes the pre_transform (straight-line positions), so they need their own processed files
            self.kwargs["processed_name"] = "processed_sequence"

    @property
    def _uses_denoise_model(self) -> bool:
        return self.feature_extract_model_source == "checkpoint"

    def _optional_add_transform(self, hparams: dict):
        if self._uses_denoise_model:
            # SequenceOnly goes first, so that edges and PE are built from the straight-line positions
            pre_transform = [SequenceOnly()] if self.ablation == "sequence" else []
            pre_transform = T.Compose(pre_transform + [T.Center(), T.NormalizeRotation()])
            # graph built from the encoder's own hparams at embedding time, so processed files never go stale
            transform = [StructureOnly(self.ablation_maskfrac)] if self.ablation == "structure" else []
            transform += graph_transforms(
                hparams.get("radius", self.radius),
                hparams.get("pe", "rw"),
                hparams.get("walk_length", self.walk_length),
            )
            transform = T.Compose(transform)
        elif self.feature_extract_model_source == "geometry":
            pre_transform = T.Compose([T.Center(), T.NormalizeRotation()])
            transform = None
        else:
            pre_transform = None
            transform = None
        return transform, pre_transform

    def _get_dataloader(self, ds: Dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(ds, **self._dl_kwargs(shuffle))

    def train_dataloader(self):
        """Train dataloader."""
        return self._get_dataloader(self.train, shuffle=True)

    def val_dataloader(self):
        """Validation dataloader."""
        return self._get_dataloader(self.val)

    def test_dataloader(self):
        """Test dataloader."""
        return self._get_dataloader(self.test)

    def _load_denoise_model(self):
        model = DenoiseModel.load_from_checkpoint(self.feature_extract_model, map_location="cpu")
        if self.random_init:
            # no-pretraining control: seeded on its own, independent of the head seed and the global RNG
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.random_init_seed)
                model = DenoiseModel(**model.hparams)
        model.eval()
        return model

    def _calibrate_batchnorm(self, transform, pre_transform):
        """Set the encoder's BatchNorm running stats from forward passes over the train split (random init, step 0).

        A fresh BatchNorm has running mean 0 / var 1, so in eval mode it is the identity and activations grow through
        the residual GPS blocks (embeddings of magnitude ~100 for a 4-layer model). A trained encoder's stats match its
        activations; this gives the random control the same, as in SWA's ``update_bn``: reset the stats, cumulative
        average (momentum None) over up to ``bn_calib_batches`` shuffled train batches, every other layer in eval.
        """
        bns = [m for m in self.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        if not bns or self.bn_calib_batches <= 0:
            return
        dataset = self.dataset_class("train", transform=transform, pre_transform=pre_transform, **self.kwargs)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_init_seed),
            num_workers=self.num_workers,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self.model.to(device).eval()
        momenta = [bn.momentum for bn in bns]
        for bn in bns:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
        # Same precision as the embedding pass (bf16-mixed on GPU); BatchNorm itself runs in fp32 under autocast
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for i, batch in enumerate(loader):
                if i >= self.bn_calib_batches:
                    break
                model.predict_step(batch.to(device), i)
        for bn, momentum in zip(bns, momenta, strict=True):
            bn.momentum = momentum
        self.model = model.eval().cpu()

    def load_pretrained_model(self):
        """Load the pretrained model."""
        if self._uses_denoise_model:
            return self._load_denoise_model()
        elif self.feature_extract_model_source == "huggingface":
            from transformers import pipeline

            return pipeline(
                "feature-extraction",
                model=self.feature_extract_model,
                device=0,
            )
        elif self.feature_extract_model_source == "ankh":
            import ankh

            if self.feature_extract_model == "ankh-base":
                model, tokenizer = ankh.load_base_model()
            elif self.feature_extract_model == "ankh-large":
                model, tokenizer = ankh.load_large_model()
            model.eval()
            return model, tokenizer
        elif self.feature_extract_model_source == "prostt5":
            from transformers import T5EncoderModel, T5Tokenizer

            model = T5EncoderModel.from_pretrained("Rostlab/ProstT5")
            model = model.eval().half()
            vocab = T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False)
            return model, vocab
        else:
            raise ValueError(f"Unknown feature extract model source {self.feature_extract_model_source}")

    def _load_model_and_transforms(self):
        """Load our encoder (if used) first, since its hyperparameters decide how the graphs are built.

        Loaded once and kept: fit and test call ``setup`` separately, and every split must be embedded by the same
        encoder (a random-init control re-drawn per stage would embed train and test with different networks).
        BatchNorm calibration waits for the first split that is actually embedded, so cached runs skip it.
        """
        if self._transforms is None:
            self.model = self.load_pretrained_model() if self._uses_denoise_model else None
            self._transforms = self._optional_add_transform(dict(self.model.hparams) if self.model else {})
            self._needs_calibration = self.model is not None and (self.random_init or self.calibrate_bn)
        return self._transforms

    def setup(self, stage: str = None):
        """Load the datasets for ``stage``, embed them, and standardize the embeddings."""
        transform, pre_transform = self._load_model_and_transforms()
        splits = []
        if stage == "fit" or stage is None:
            splits += ["train", "val"]
        if stage == "test" or stage is None:
            splits += list(self.test_splits)
        if self.standardize and self.embed_stats is None and "train" not in splits:
            splits.insert(0, "train")
        for split in splits:
            setattr(
                self, split, self.dataset_class(split, transform=transform, pre_transform=pre_transform, **self.kwargs)
            )
        self.embed_splits(splits)
        if self.layer is not None:
            for split in splits:
                for d in getattr(self, split):
                    d.x = d.layers[self.layer].float()
                    del d.layers
        if self.standardize:
            self._standardize(splits)

    def _standardize(self, splits: List[str]):
        """Z-score each embedding feature with the train split's mean and std (constant features keep std 1)."""
        if self.embed_stats is None:
            x = torch.stack([d.x.float().cpu() for d in self.train])
            std = x.std(0)
            self.embed_stats = (x.mean(0), torch.where(std > 1e-6, std, torch.ones_like(std)))
        mean, std = self.embed_stats
        for split in splits:
            for d in getattr(self, split):
                d.x = (d.x.float().cpu() - mean) / std

    def _cache_key(self) -> dict:
        """What the cached embeddings depend on beyond the cache path: random-init weights and recalibrated BN stats.

        Pretrained encoders keep the empty key, so their caches from before the key existed stay valid.
        """
        if not (self._uses_denoise_model and (self.random_init or self.calibrate_bn)):
            return {}
        key = {
            "version": self.EMBED_CACHE_VERSION,
            "random_init_seed": self.random_init_seed,
            "bn_calib_batches": self.bn_calib_batches,
        }
        if self.calibrate_bn and not self.random_init:
            key["calibrate_bn"] = True
        return key

    def embed_splits(self, splits: List[str]):
        """Embed the splits, reusing per-split embeddings from `embed_cache` when present and current."""
        if not self.embed_cache:
            self._embed(splits)
            return
        os.makedirs(self.embed_cache, exist_ok=True)
        # head-seed jobs sharing a cache: the first embeds, the others wait and load
        with FileLock(os.path.join(self.embed_cache, ".lock")):
            key_path = os.path.join(self.embed_cache, "key.json")
            key = self._cache_key()
            stored = {}
            if os.path.exists(key_path):
                with open(key_path) as f:
                    stored = json.load(f)
            if stored != key:
                # another encoder setup wrote it: drop every split
                for name in os.listdir(self.embed_cache):
                    if name.endswith(".pt"):
                        os.remove(os.path.join(self.embed_cache, name))
                with open(key_path, "w") as f:
                    json.dump(key, f)
            cached = {}
            for split in splits:
                path = os.path.join(self.embed_cache, f"{split}.pt")
                if os.path.exists(path):
                    data_list = torch.load(path, weights_only=False)
                    # A cache written without --layer has no per-layer embeddings: embed this split again
                    if self.layer is None or "layers" in data_list[0]:
                        cached[split] = data_list
            todo = [split for split in splits if split not in cached]
            if todo:
                self._embed(todo)
                for split in todo:
                    torch.save(getattr(self, split), os.path.join(self.embed_cache, f"{split}.pt"))
        for split, data_list in cached.items():
            self._assign_data(split, data_list)

    def _embed(self, splits: List[str]):
        if self._uses_denoise_model:
            self._embed_with_denoise_model(splits)
        elif self.feature_extract_model_source == "huggingface":
            self._embed_with_huggingface(splits)
        elif self.feature_extract_model_source == "ankh":
            self._embed_with_ankh(splits)
        elif self.feature_extract_model_source == "prostt5":
            self._embed_with_prostt5(splits)
        elif self.feature_extract_model_source == "geometry":
            self._embed_with_geometry(splits)
        else:
            raise ValueError(f"Unknown feature extract model source {self.feature_extract_model_source}")

    def _dl_kwargs(self, shuffle: bool = False):
        return dict(
            batch_size=self.batch_size,
            shuffle=self.shuffle if shuffle else False,
            num_workers=self.num_workers,
        )

    def _assign_data(self, split: str, data_list: List[Data]):
        setattr(self, split, data_list)

    def _embed_with_denoise_model(self, splits: List[str]) -> List[Data]:
        if self._needs_calibration:
            self._calibrate_batchnorm(*self._transforms)
            self._needs_calibration = False
        trainer = Trainer(
            callbacks=[],
            logger=False,
            accelerator="auto",
            # CPUs without native bf16 run bf16 autocast several times slower than fp32
            precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        )
        self.model.layer_embeddings = self.layer is not None
        for split in splits:
            ds = getattr(self, split)
            if self.model.hparams.get("arch") == "transformer":
                # all-pairs attention bias is (batch, heads, L, L): bound it instead of padding 256 proteins to the longest
                lengths = (
                    ds.slices["pos"].diff().numpy() if hasattr(ds, "slices") else np.array([d.num_nodes for d in ds])
                )
                dl = DataLoader(
                    ds,
                    batch_sampler=CellBatchSampler(lengths, self.batch_size, EMBED_MAX_CELLS),
                    num_workers=self.num_workers,
                )
            else:
                dl = self._get_dataloader(ds)
            result = trainer.predict(self.model, dataloaders=dl)
            data_list = []
            for batch in result:
                for i in range(len(batch)):
                    k = batch[i]
                    k.x = batch.aggr_x[i]
                    if self.layer is not None:
                        k.layers = batch.layer_x[i]
                    data_list.append(k)
            self._assign_data(split, data_list)

    def _embed_with_geometry(self, splits: List[str]) -> List[Data]:
        for split in splits:
            data_list = []
            for i in tqdm(getattr(self, split), desc=f"geometry {split}"):
                i.x = geometry_embed(i.pos)
                data_list.append(i)
            self._assign_data(split, data_list)

    def _embed_with_huggingface(self, splits: List[str]) -> List[Data]:
        pipe = self.load_pretrained_model()
        for split in splits:
            print(split)
            ds = getattr(self, split)
            data_list = []
            for i in tqdm(ds):
                if self.layer is None:
                    i.x = hf_embed(pipe, i.seq)
                else:
                    i.layers = hf_layers(pipe, i.seq)
                    i.x = i.layers[-1]
                data_list.append(i)
            self._assign_data(split, data_list)

    def _embed_with_ankh(self, splits: List[str]) -> List[Data]:
        model, tokenizer = self.load_pretrained_model()
        model.to("cuda")
        for split in splits:
            print(split)
            ds = getattr(self, split)
            data_list = []
            for i in tqdm(ds):
                outputs = tokenizer.batch_encode_plus(
                    [list(i.seq)],
                    add_special_tokens=True,
                    padding=True,
                    is_split_into_words=True,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    embeddings = model(
                        input_ids=outputs["input_ids"].to("cuda"),
                        attention_mask=outputs["attention_mask"].to("cuda"),
                    )
                i.x = embeddings["last_hidden_state"][0].squeeze(0).mean(dim=0).cpu()
                data_list.append(i)
            self._assign_data(split, data_list)

    def _embed_with_prostt5(self, splits: List[str]) -> List[Data]:
        """Based on https://github.com/mheinzinger/ProstT5/blob/bfc140799e3aed6d0e2f9e0e8965a8746f2dbbc2/scripts/embed.py#L54"""
        model, vocab = self.load_pretrained_model()
        model.to("cuda")
        for split in splits:
            print(split)
            ds = getattr(self, split)
            data_list = []
            for i in tqdm(ds):
                seq = i.seq.replace("U", "X").replace("Z", "X").replace("O", "X")
                seq = " ".join(["<fold2AA>"] + list(seq))
                token_encoding = vocab.batch_encode_plus(
                    [seq], add_special_tokens=True, padding="longest", return_tensors="pt"
                ).to("cuda")
                with torch.no_grad():
                    embedding_repr = model(token_encoding.input_ids, attention_mask=token_encoding.attention_mask)
                i.x = embedding_repr.last_hidden_state[0, 1 : len(i.seq) + 1].mean(dim=0)
                data_list.append(i)
            self._assign_data(split, data_list)


class FluorescenceDataModule(DownstreamDataModule):
    """Predict fluorescence change."""

    dataset_class = FluorescenceDataset


class StabilityDataModule(DownstreamDataModule):
    """Predict peptide stability."""

    dataset_class = StabilityDataset


class DeepLocDataModule(DownstreamDataModule):
    """Predict subcellular localization (10 classes)."""

    dataset_class = DeepLocDataset


class MeltomeDataModule(DownstreamDataModule):
    """Predict melting temperature."""

    dataset_class = MeltomeDataset


class MeltomeSpeciesDataModule(DownstreamDataModule):
    """Predict the species a Meltome Atlas protein comes from (12 classes)."""

    dataset_class = MeltomeSpeciesDataset


class TsuboyamaDataModule(DownstreamDataModule):
    """Predict the folding stability of a domain variant."""

    dataset_class = TsuboyamaDataset


class GB1DataModule(DownstreamDataModule):
    """Predict the fitness of a GB1 variant."""

    dataset_class = GB1Dataset


class DeepLoc2DataModule(DownstreamDataModule):
    """Predict the 10 subcellular locations of a DeepLoc 2.0 protein (multi-label)."""

    dataset_class = DeepLoc2Dataset


class DeepLoc2BinDataModule(DownstreamDataModule):
    """Predict whether a DeepLoc 2.0 protein is membrane-bound."""

    dataset_class = DeepLoc2BinDataset


class ECDataModule(DownstreamDataModule):
    """Predict the EC numbers of a PDB chain (multi-label)."""

    dataset_class = ECDataset


class GOMFDataModule(DownstreamDataModule):
    """Predict the GO molecular-function terms of a PDB chain (multi-label)."""

    dataset_class = GOMFDataset


class GOBPDataModule(DownstreamDataModule):
    """Predict the GO biological-process terms of a PDB chain (multi-label)."""

    dataset_class = GOBPDataset


class GOCCDataModule(DownstreamDataModule):
    """Predict the GO cellular-component terms of a PDB chain (multi-label)."""

    dataset_class = GOCCDataset


class Scope40FoldDataModule(DownstreamDataModule):
    """Predict the SCOPe fold of a domain."""

    dataset_class = Scope40FoldDataset


class Scope40SuperfamilyDataModule(DownstreamDataModule):
    """Predict the SCOPe superfamily of a domain."""

    dataset_class = Scope40SuperfamilyDataset


class EnzymeClassDataModule(DownstreamDataModule):
    """Predict the top-level enzyme class (7 classes)."""

    dataset_class = EnzymeClassDataset


class DTIDataModule(DownstreamDataModule):
    """Predict drug-target binding affinity."""

    dataset_class = DTIDataset


class HomologyDataModule(DownstreamDataModule):
    """Predict remote homology."""

    dataset_class = HomologyDataset
    test_splits = ("test_fold", "test_superfamily", "test_family")

    def test_dataloader(self):
        """One test dataloader per holdout set, in ``HomologyModel.test_step``'s dataloader_idx order."""
        return [self._get_dataloader(getattr(self, split)) for split in self.test_splits]
